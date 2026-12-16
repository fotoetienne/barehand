//! Editable transcript store with two-stage rollback.
//!
//! `TranscriptStore` owns `transcript.json` plus the files that make external edits safe:
//! `.state/transcript.last_good.json`, `.state/pending_tail.json`, and `.state/inflight.json`.
//! The model can rewrite `transcript.json` mid-turn. The store detects that, decides whether
//! it matters, keeps the turn's tail, and can roll back in two stages. The lifecycle is
//! modelled by `verification/tla/TranscriptLifecycle.tla`.
//!
//! [`TranscriptStore::commit`] owns the Step 10 persistence order: while
//! `meta.transcript_edit_pending` is true, `meta.json` is persisted *before*
//! `transcript.json`, so a crash between the two renames never pairs an unaccepted
//! `transcript.json` with `transcript_edit_pending == false`; `meta.json` is persisted again
//! afterward with the updated `transcript_sha`, and `inflight.json` is cleared last.

use std::io::ErrorKind;
use std::path::{Path, PathBuf};
use std::sync::Mutex;

use barehand_core::images::{parse_image_dimensions, sniff_image_mime};
use barehand_core::types::EditState;
use std::collections::{BTreeMap, VecDeque};

use serde_json::{Map, Value, json};

use crate::config::Meta;
use crate::images::{snapshot_file, snapshot_path_images};
use crate::session::{SessionError, sha256_hex, write_bytes_atomic, write_json_atomic};

/// Fixed token estimate for one image block.
pub const IMAGE_TOKEN_ESTIMATE: u64 = 1500;
/// Rough characters per token for image-stripped JSON.
const CHARS_PER_TOKEN: u64 = 4;
/// Maximum text added alongside a new image for the edit to still count as a view.
const VIEW_LABEL_CHARS: usize = 400;

/// Atomic renames a crash can fall between, in the order a turn performs them.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum CrashPoint {
    /// After `.state/inflight.json` is renamed into place.
    Inflight,
    /// After `.state/pending_tail.json` is renamed into place.
    PendingTail,
    /// After `.state/meta.json` is renamed into place (reported by the caller).
    Meta,
    /// After `transcript.json` is renamed into place.
    Transcript,
    /// After `.state/transcript.last_good.json` is renamed into place.
    LastGood,
}

impl CrashPoint {
    pub const ALL: [CrashPoint; 5] = [
        CrashPoint::Inflight,
        CrashPoint::PendingTail,
        CrashPoint::Meta,
        CrashPoint::Transcript,
        CrashPoint::LastGood,
    ];
}

/// Size and kind of an image the model just viewed.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ImageInfo {
    pub path: String,
    pub mime: Option<String>,
    pub width: Option<u32>,
    pub height: Option<u32>,
    pub bytes: Option<usize>,
    /// Set when the block carries `snapshot.error` or its snapshot file is unreadable.
    pub error: Option<String>,
}

#[derive(Debug, Clone, PartialEq)]
pub enum EditOutcome {
    Unchanged,
    NoOpReformat,
    Invalid {
        error: String,
    },
    Adopted {
        old_items: Vec<Value>,
        new_items: Vec<Value>,
        first_changed_idx: usize,
        tail_kept: usize,
        grew_context: bool,
        tokens_before: Option<u64>,
        tokens_after_est: Option<u64>,
        images_before: usize,
        images_after: usize,
        viewed: Option<Vec<ImageInfo>>,
    },
}

/// What [`TranscriptStore::recover_on_start`] found.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StartRecovery {
    /// `transcript.json` matches `meta.transcript_sha`; nothing to repair.
    Consistent,
    /// `transcript.json` equals `last_good` but `meta.json` lagged (crash after promoting
    /// `last_good`). `meta.transcript_sha` was advanced and any stale pending state cleared.
    CommittedLastGood,
    /// Valid `transcript.json` differs from both `meta.transcript_sha` and `last_good`: it is
    /// an unconfirmed edit, so `meta` was marked pending and `last_good` left untouched.
    PendingEdit,
    /// `transcript.json` was missing or unparsable; `last_good` was restored and pending
    /// state cleared.
    RestoredLastGood,
}

/// Whether `pending_tail.json` still belongs to the current `last_good`.
#[derive(Clone, Copy, PartialEq, Eq)]
enum TailState {
    None,
    Current,
    /// Recorded against an older `last_good`: the edit was already accepted.
    Stale,
    /// Marked accepted, and the loaded transcript is exactly the accepted candidate.
    Accepted,
    /// Marked accepted and `last_good` already is the accepted candidate (a byte-identical
    /// promotion changes no digest), whatever the loaded transcript is.
    Promoted,
    /// No readable header (corrupt or legacy): proves nothing about acceptance.
    Invalid,
}

struct TailHeader {
    base: String,
    with_sha: String,
    without_sha: String,
    /// Per-item hashes of the transcript on disk without the tail: the baseline whose
    /// occurrences an offline-edited file keeps, so older messages never satisfy unsaved ones.
    without_keys: Vec<String>,
    /// Indices into the tail of the entries that exist only in the tail file, not yet in
    /// `transcript.json` (not always the trailing ones after a recovery).
    unsaved_idx: Vec<usize>,
    /// Fingerprint of the on-disk `meta.json` this tail supersedes: an interrupted acceptance
    /// was finished by recovery, and only that exact metadata version predates the tail.
    /// Once a different `meta.json` is durable the marker is obsolete. Cleared by commit.
    stale_meta: Option<String>,
    /// Set once `transcript.json` holds the Stage 1 restoration (`last_good + tail`).
    restored_saved: bool,
    /// Hash of the exact transcript `commit` is about to save as accepted.
    accepted_sha: Option<String>,
}

type CrashHook = Box<dyn FnMut(CrashPoint) -> bool + Send>;

pub struct TranscriptStore {
    pub path: PathBuf,
    pub last_good_path: PathBuf,
    pub pending_tail_path: PathBuf,
    /// `.state/inflight.json`, written atomically before spawning bash.
    pub inflight_path: PathBuf,
    /// `.state/images/` for immutable `<sha256>.<ext>` snapshots.
    pub images_dir: PathBuf,
    pub items: Vec<Value>,
    pub transcript_sha: String,
    pub saved_len: usize,
    pub saved_bytes: usize,
    pub context_est: Option<u64>,
    /// Items past `saved_len` already recorded in `pending_tail.json` by an adopted edit
    /// that has not been saved yet, so a second edit never records them twice.
    tail_recorded: usize,
    /// Token estimate of the accepted transcript while an edit is pending.
    baseline_tokens: Option<u64>,
    /// Set when a restart lost the calibrated baseline: it is rebuilt from `last_good` on
    /// the same basis as the next edit's estimate.
    baseline_recovered: bool,
    /// Mirrors `TailHeader::stale_meta` for every tail rewrite until a commit clears it.
    stale_meta: Option<String>,
    /// Raw items last adopted from disk, before snapshots were injected into `items`.
    /// Compared against the file until the next `save` so a reformat of an unsaved
    /// adoption is a no-op and never re-reads live image bytes.
    disk_baseline: Option<Vec<Value>>,
    crash_hook: Mutex<Option<CrashHook>>,
}

impl TranscriptStore {
    /// An empty store rooted at `session_dir` (`transcript.json` plus `.state/`).
    pub fn new(session_dir: &Path) -> Self {
        let state = session_dir.join(".state");
        Self {
            path: session_dir.join("transcript.json"),
            last_good_path: state.join("transcript.last_good.json"),
            pending_tail_path: state.join("pending_tail.json"),
            inflight_path: state.join("inflight.json"),
            images_dir: state.join("images"),
            items: Vec::new(),
            transcript_sha: String::new(),
            saved_len: 0,
            saved_bytes: 0,
            context_est: None,
            tail_recorded: 0,
            baseline_tokens: None,
            baseline_recovered: false,
            stale_meta: None,
            disk_baseline: None,
            crash_hook: Mutex::new(None),
        }
    }

    /// Installs a crash-injection callback. It runs after every atomic rename; returning
    /// `true` makes that operation fail with an injected-crash error, as if the process
    /// died right after the rename.
    #[cfg(any(test, feature = "crash-injection"))]
    pub fn set_crash_hook(&mut self, hook: impl FnMut(CrashPoint) -> bool + Send + 'static) {
        *self.crash_hook.get_mut().unwrap() = Some(Box::new(hook));
    }

    /// Removes the crash-injection callback.
    #[cfg(any(test, feature = "crash-injection"))]
    pub fn clear_crash_hook(&mut self) {
        *self.crash_hook.get_mut().unwrap() = None;
    }

    /// Reports that an atomic rename for `point` just completed. A no-op unless a test
    /// installed a crash hook. Callers invoke it with [`CrashPoint::Meta`] after persisting
    /// `meta.json`.
    pub fn checkpoint(&self, point: CrashPoint) -> Result<(), SessionError> {
        let mut guard = self.crash_hook.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(hook) = guard.as_mut()
            && hook(point)
        {
            return Err(SessionError::Io(std::io::Error::other(format!(
                "injected crash after {point:?}"
            ))));
        }
        Ok(())
    }

    /// Serializes `items` as `{"items": [...]}` with 1-space indentation and a trailing newline.
    pub fn serialize_items(items: &[Value]) -> Result<Vec<u8>, SessionError> {
        use serde::Serialize;
        let doc = json!({ "items": items });
        let mut out = Vec::new();
        let fmt = serde_json::ser::PrettyFormatter::with_indent(b" ");
        let mut ser = serde_json::Serializer::with_formatter(&mut out, fmt);
        doc.serialize(&mut ser)?;
        out.push(b'\n');
        Ok(out)
    }

    /// Writes `transcript.json` atomically and updates the saved-state bookkeeping.
    ///
    /// Promotes `last_good` through a second atomic write (never `fs::copy`) only when
    /// `good && !meta.transcript_edit_pending`.
    ///
    /// A crash between the `transcript.json` and `last_good` renames leaves the new
    /// transcript, the old `last_good`, and the old `meta.transcript_sha`. Recovery treats
    /// that as a pending edit even though the turn was good. This is lossy but safe, and
    /// `TranscriptLifecycle.tla` allows it (`CrashMidTurn` in `saving_good_lg`, then the
    /// `StartResume` branch for `d_tr # d_meta_sha` and `d_tr # d_lg`): a later rollback
    /// returns to the previous accepted transcript rather than promoting anything unaccepted.
    pub fn save(&mut self, good: bool, meta: &Meta) -> Result<(), SessionError> {
        let bytes = Self::serialize_items(&self.items)?;
        write_bytes_atomic(&self.path, &bytes)?;
        self.checkpoint(CrashPoint::Transcript)?;
        self.transcript_sha = sha256_hex(&bytes);
        self.saved_len = self.items.len();
        self.saved_bytes = bytes.len();
        self.tail_recorded = 0;
        self.disk_baseline = None;
        if good && !meta.transcript_edit_pending {
            write_bytes_atomic(&self.last_good_path, &bytes)?;
            self.checkpoint(CrashPoint::LastGood)?;
        }
        Ok(())
    }

    /// Atomically writes `meta` to `meta_path` and reports [`CrashPoint::Meta`].
    pub fn persist_meta(&self, meta: &Meta, meta_path: &Path) -> Result<(), SessionError> {
        write_json_atomic(meta_path, meta)?;
        self.checkpoint(CrashPoint::Meta)
    }

    /// Step 10 persistence in crash-safe order: `meta.json` first when an edit is pending,
    /// then `transcript.json` (and `last_good` when `good` and not pending), then `meta.json`
    /// with the new `transcript_sha`, then `inflight.json` is cleared.
    pub fn commit(
        &mut self,
        good: bool,
        meta: &mut Meta,
        meta_path: &Path,
    ) -> Result<(), SessionError> {
        if meta.transcript_edit_pending {
            self.persist_meta(meta, meta_path)?;
        } else if good && self.pending_tail_path.exists() {
            // Acceptance: record it durably before `last_good` is promoted.
            let candidate = canon_hash(&self.items)?;
            self.mark_tail_accepted(&candidate)?;
        }
        if meta.transcript_edit_pending {
            self.flush_unrecorded_into_tail()?;
        }
        self.save(good, meta)?;
        if meta.transcript_edit_pending {
            self.acknowledge_tail_saved(meta.rollback_tried_with_tail)?;
        }
        meta.transcript_sha = self.transcript_sha.clone();
        self.persist_meta(meta, meta_path)?;
        if !meta.transcript_edit_pending {
            // Only once the clean meta.json is durable is the tail safe to drop.
            remove_if_exists(&self.pending_tail_path)?;
            self.stale_meta = None;
        }
        self.clear_inflight()
    }

    /// Records items added since the tail was last written (turn output pushed after an
    /// adoption) as unsaved tail entries, before `save` advances `saved_len` past them, so
    /// Stage 1 keeps the pending turn's history.
    fn flush_unrecorded_into_tail(&mut self) -> Result<(), SessionError> {
        let start = (self.saved_len + self.tail_recorded).min(self.items.len());
        let Some(header) = self.read_tail_header()? else {
            return Ok(());
        };
        if start >= self.items.len() {
            return Ok(());
        }
        let mut tail = self.read_pending_tail()?;
        let mut unsaved = header.unsaved_idx;
        let first_new = tail.len();
        tail.extend(self.items[start..].iter().cloned());
        unsaved.extend(first_new..tail.len());
        self.write_pending_tail(
            &tail,
            &self.items,
            &self.disk_items(),
            &unsaved,
            None,
            false,
        )?;
        self.tail_recorded = self.items.len().saturating_sub(self.saved_len);
        Ok(())
    }

    /// Records in the tail header that `transcript.json` now holds every tail entry, so a
    /// later offline deletion of one of them is never undone by replay (the entry stays in
    /// the tail only for Stage 1 rollback), and whether the saved transcript is the Stage 1
    /// restoration `last_good + tail`.
    fn acknowledge_tail_saved(&mut self, tried_with_tail: bool) -> Result<(), SessionError> {
        if self.read_tail_header()?.is_none() {
            return Ok(());
        }
        let tail = self.read_pending_tail()?;
        let restored = tried_with_tail
            && read_item_file(&self.last_good_path)?
                .is_some_and(|good| self.items.starts_with(&[good, tail.clone()].concat()));
        // The new metadata is durable by now (`commit` writes it first).
        self.stale_meta = None;
        self.write_pending_tail(&tail, &self.items, &self.items, &[], None, restored)
    }

    /// Atomically writes `.state/inflight.json` before spawning `bash`.
    pub fn write_inflight(&self, items: &[Value]) -> Result<(), SessionError> {
        let mut bytes = serde_json::to_vec_pretty(items)?;
        bytes.push(b'\n');
        write_bytes_atomic(&self.inflight_path, &bytes)?;
        self.checkpoint(CrashPoint::Inflight)
    }

    /// Removes `.state/inflight.json` once the turn's results are saved.
    pub fn clear_inflight(&self) -> Result<(), SessionError> {
        remove_if_exists(&self.inflight_path)
    }

    /// Reads `.state/inflight.json`; `None` when absent.
    pub fn read_inflight(&self) -> Result<Option<Vec<Value>>, SessionError> {
        read_item_file(&self.inflight_path)
    }

    /// Reads the items of `.state/pending_tail.json`; empty when absent.
    pub fn read_pending_tail(&self) -> Result<Vec<Value>, SessionError> {
        Ok(read_item_file(&self.pending_tail_path)?.unwrap_or_default())
    }

    /// Identity of the accepted transcript a tail belongs to: the SHA-256 of
    /// `transcript.last_good.json` (empty when it does not exist). A read error other than
    /// not-found is returned rather than mapped to "different", so a transient failure never
    /// makes a live tail look stale.
    fn last_good_base(&self) -> Result<String, SessionError> {
        match std::fs::read(&self.last_good_path) {
            Ok(bytes) => Ok(sha256_hex(&bytes)),
            Err(e) if e.kind() == ErrorKind::NotFound => Ok(String::new()),
            Err(e) => Err(e.into()),
        }
    }

    /// Reads the bookkeeping header of `pending_tail.json`. `Ok(None)` when the file is
    /// missing, unparseable or in the legacy bare-array form (never replayed). Other I/O
    /// errors are returned: an unreadable tail is not a malformed one.
    fn read_tail_header(&self) -> Result<Option<TailHeader>, SessionError> {
        let raw = match std::fs::read(&self.pending_tail_path) {
            Ok(raw) => raw,
            Err(e) if e.kind() == ErrorKind::NotFound => return Ok(None),
            Err(e) => return Err(e.into()),
        };
        let Ok(v) = serde_json::from_slice::<Value>(&raw) else {
            return Ok(None);
        };
        let header = || {
            let text = |k: &str| v.get(k)?.as_str().map(str::to_owned);
            let keys = v
                .get("without_keys")?
                .as_array()?
                .iter()
                .map(|k| k.as_str().map(str::to_owned))
                .collect::<Option<Vec<_>>>()?;
            Some(TailHeader {
                base: text("base")?,
                with_sha: text("with_sha")?,
                without_sha: text("without_sha")?,
                without_keys: keys,
                unsaved_idx: v
                    .get("unsaved_idx")?
                    .as_array()?
                    .iter()
                    .map(|i| i.as_u64().and_then(|i| usize::try_from(i).ok()))
                    .collect::<Option<Vec<_>>>()?,
                stale_meta: text("stale_meta"),
                restored_saved: v.get("restored_saved")?.as_bool()?,
                accepted_sha: text("accepted_sha"),
            })
        };
        // The item list is part of the header: without it the tail cannot be replayed.
        let items_ok = v
            .get("items")
            .and_then(Value::as_array)
            .is_some_and(|items| items.iter().all(Value::is_object));
        Ok(header().filter(|_| items_ok))
    }

    /// Classifies `pending_tail.json`. `loaded_canon` is the canonical hash of the transcript
    /// being recovered, if any: an acceptance marker only counts for that exact transcript.
    fn tail_state(&self, loaded_canon: Option<&str>) -> Result<TailState, SessionError> {
        if !self.pending_tail_path.exists() {
            return Ok(TailState::None);
        }
        let Some(h) = self.read_tail_header()? else {
            return Ok(TailState::Invalid);
        };
        Ok(if h.base != self.last_good_base()? {
            TailState::Stale
        } else if h
            .accepted_sha
            .as_deref()
            .is_some_and(|a| Some(a) == loaded_canon)
        {
            TailState::Accepted
        } else if let Some(a) = h.accepted_sha.as_deref()
            && read_item_file(&self.last_good_path)?
                .map(|good| canon_hash(&good))
                .transpose()?
                .as_deref()
                == Some(a)
        {
            TailState::Promoted
        } else {
            TailState::Current
        })
    }

    /// Writes `pending_tail.json`, tagged with the `last_good` it belongs to and with the
    /// transcript versions that tie replay to the actual file: `with_sha` is the canonical
    /// hash of the transcript once `tail` is part of it, `without_sha` the hash of the
    /// transcript on disk before that, and `unsaved` which tail entries only
    /// exist in the tail file until `transcript.json` is rewritten.
    fn write_pending_tail(
        &self,
        tail: &[Value],
        with: &[Value],
        without: &[Value],
        unsaved: &[usize],
        accepted_sha: Option<&str>,
        restored_saved: bool,
    ) -> Result<(), SessionError> {
        let keys = without
            .iter()
            .map(item_key)
            .collect::<Result<Vec<_>, _>>()?;
        let doc = json!({
            "base": self.last_good_base()?,
            "with_sha": canon_hash(with)?,
            "without_sha": canon_hash(without)?,
            "without_keys": keys,
            "unsaved_idx": unsaved,
            "stale_meta": self.stale_meta,
            "restored_saved": restored_saved,
            "accepted_sha": accepted_sha,
            "items": tail,
        });
        let mut bytes = serde_json::to_vec_pretty(&doc)?;
        bytes.push(b'\n');
        write_bytes_atomic(&self.pending_tail_path, &bytes)?;
        self.checkpoint(CrashPoint::PendingTail)
    }

    /// Marks the tail as accepted before `last_good` is promoted, bound to the hash of the
    /// exact transcript about to be saved, so a later different transcript is never promoted. The `last_good` digest
    /// does not always change on acceptance, so this durable marker lets recovery finish an
    /// interrupted acceptance in every case.
    fn mark_tail_accepted(&self, accepted_sha: &str) -> Result<(), SessionError> {
        let raw = match std::fs::read(&self.pending_tail_path) {
            Ok(raw) => raw,
            Err(e) if e.kind() == ErrorKind::NotFound => return Ok(()),
            // Acceptance without its durable marker would be unsafe: fail before saving.
            Err(e) => return Err(e.into()),
        };
        let Ok(mut doc) = serde_json::from_slice::<Value>(&raw) else {
            return Ok(());
        };
        // Invalid bookkeeping (a bare array or scalar) cannot carry a marker.
        let Some(obj) = doc.as_object_mut() else {
            return Ok(());
        };
        if obj.get("accepted_sha").and_then(Value::as_str) == Some(accepted_sha) {
            return Ok(());
        }
        obj.insert(
            "accepted_sha".into(),
            Value::String(accepted_sha.to_owned()),
        );
        let mut bytes = serde_json::to_vec_pretty(&doc)?;
        bytes.push(b'\n');
        write_bytes_atomic(&self.pending_tail_path, &bytes)?;
        self.checkpoint(CrashPoint::PendingTail)
    }

    /// The transcript last written to disk, before any unsaved in-memory items.
    fn disk_items(&self) -> Vec<Value> {
        self.disk_baseline
            .clone()
            .unwrap_or_else(|| self.items[..self.saved_len.min(self.items.len())].to_vec())
    }

    /// Appends `item` to the transcript and to `pending_tail.json`, so a queued user
    /// message submitted while an edit is pending survives Stage 1 rollback. The caller
    /// still calls `commit` to persist `transcript.json`.
    pub fn append_pending_tail(&mut self, item: &Value) -> Result<(), SessionError> {
        let mut tail = self.read_pending_tail()?;
        let mut unsaved = self
            .read_tail_header()?
            .map(|h| h.unsaved_idx)
            .unwrap_or_default();
        // Flush turn output not yet recorded, so `item` never lands after a gap.
        let start = (self.saved_len + self.tail_recorded).min(self.items.len());
        let first_new = tail.len();
        tail.extend(self.items[start..].iter().cloned());
        tail.push(item.clone());
        unsaved.extend(first_new..tail.len());
        let mut with = self.items.clone();
        with.push(item.clone());
        self.write_pending_tail(&tail, &with, &self.disk_items(), &unsaved, None, false)?;
        self.items.push(item.clone());
        self.tail_recorded = self.items.len().saturating_sub(self.saved_len);
        Ok(())
    }

    /// Detects an external edit of `transcript.json` and adopts it when it matters.
    ///
    /// `when` labels the edit site (`"between turns"` skips the image-view classifier).
    /// On `Invalid`, `transcript_sha` is advanced so the same broken file warns once.
    pub fn load_if_edited(
        &mut self,
        meta: &mut Meta,
        workdir: &Path,
        max_image_bytes: usize,
        when: &str,
    ) -> Result<EditOutcome, SessionError> {
        let raw = match std::fs::read(&self.path) {
            Ok(raw) => raw,
            Err(e) if e.kind() == ErrorKind::NotFound => {
                let sha = sha256_hex(b"");
                if self.transcript_sha == sha {
                    return Ok(EditOutcome::Unchanged);
                }
                self.transcript_sha = sha;
                return Ok(EditOutcome::Invalid {
                    error: "transcript.json is missing".into(),
                });
            }
            Err(e) => return Err(e.into()),
        };
        let sha = sha256_hex(&raw);
        if sha == self.transcript_sha {
            return Ok(EditOutcome::Unchanged);
        }
        let saved_len = self.saved_len.min(self.items.len());
        let mut parsed = match parse_items(&raw) {
            Ok(items) => items,
            Err(error) => {
                self.transcript_sha = sha;
                return Ok(EditOutcome::Invalid { error });
            }
        };
        let baseline: Vec<Value> = self
            .disk_baseline
            .clone()
            .unwrap_or_else(|| self.items[..saved_len].to_vec());
        if parsed == baseline {
            self.transcript_sha = sha;
            return Ok(EditOutcome::NoOpReformat);
        }
        let raw_parsed = parsed.clone();
        // Unchanged items keep their pinned snapshots instead of re-reading live files,
        // even when an insertion or deletion shifted their index. Duplicates are matched
        // in order of occurrence.
        let mut pinned: BTreeMap<String, VecDeque<(usize, Value)>> = BTreeMap::new();
        // Image blocks are also pinned on their own, so an unchanged image keeps its snapshot
        // when sibling text in the same message was edited. A block whose `path` or
        // `snapshot` was edited has a different key and is pinned afresh. Both paths draw
        // from the same occurrences: an item matched as a whole uses up its blocks.
        let mut pinned_blocks: BTreeMap<String, VecDeque<(usize, Value)>> = BTreeMap::new();
        for (idx, (raw_old, enriched)) in baseline.iter().zip(&self.items).enumerate() {
            if let Ok(key) = canonical_key(raw_old) {
                pinned
                    .entry(key)
                    .or_default()
                    .push_back((idx, enriched.clone()));
            }
            for (raw_block, pinned_block) in image_blocks(raw_old)
                .into_iter()
                .zip(image_blocks(enriched))
            {
                if let Ok(key) = canonical_key(&Value::Object(raw_block.clone())) {
                    pinned_blocks
                        .entry(key)
                        .or_default()
                        .push_back((idx, Value::Object(pinned_block.clone())));
                }
            }
        }
        // Whole-item matches are reserved first, so a block-only match can never use up a pin
        // that a later unchanged copy of the same message is entitled to.
        let mut matched = vec![false; parsed.len()];
        for (slot, new) in matched.iter_mut().zip(parsed.iter_mut()) {
            if let Ok(key) = canonical_key(&*new)
                && let Some((idx, enriched)) = pinned.get_mut(&key).and_then(VecDeque::pop_front)
            {
                *new = enriched;
                *slot = true;
                for queue in pinned_blocks.values_mut() {
                    queue.retain(|(i, _)| *i != idx);
                }
            }
        }
        for (new, _) in parsed.iter_mut().zip(&matched).filter(|(_, m)| !**m) {
            for block in image_blocks_mut(new) {
                if let Ok(key) = canonical_key(&Value::Object(block.clone()))
                    && let Some((_, Value::Object(enriched))) =
                        pinned_blocks.get_mut(&key).and_then(VecDeque::pop_front)
                {
                    *block = enriched;
                }
            }
        }

        let tail = self.items[saved_len..].to_vec();
        let unrecorded = tail[self.tail_recorded.min(tail.len())..].to_vec();
        let old_items = self.items[..saved_len].to_vec();
        let first_changed_idx = first_difference(&baseline, &raw_parsed);

        let was_pending = meta.transcript_edit_pending;
        let prev_cache_anchors = if was_pending {
            meta.prev_cache_anchors.clone()
        } else {
            meta.cache_anchors.clone()
        };

        snapshot_path_images(&mut parsed, workdir, &self.images_dir, max_image_bytes);

        let with = [parsed.clone(), tail.clone()].concat();
        if was_pending {
            // A tail left by an already accepted edit is stale and must not be reused.
            let mut pending = if self.tail_state(None)? == TailState::Current {
                self.read_pending_tail()?
            } else {
                Vec::new()
            };
            pending.extend(unrecorded);
            let idx = last_n(pending.len(), tail.len());
            self.write_pending_tail(&pending, &with, &raw_parsed, &idx, None, false)?;
        } else {
            let idx = last_n(tail.len(), tail.len());
            self.write_pending_tail(&tail, &with, &raw_parsed, &idx, None, false)?;
        }

        let bytes_before = self.saved_bytes;
        let bytes_after = Self::serialize_items(&parsed)?.len();
        let tokens_before = self.context_est;
        let tokens_after_est = tokens_before.map(|prior| scale_tokens(prior, &old_items, &parsed));
        // While an earlier edit is unconfirmed, growth is judged against the accepted
        // `last_good`, so a shrink below it clears the flag and a grow-then-shrink above it
        // keeps it. Otherwise compare with the transcript before this edit.
        // Token estimates win when an accepted baseline exists; bytes are the fallback.
        let accepted_tokens = if was_pending {
            match self.baseline_tokens {
                Some(t) => Some(t),
                // After a restart the calibrated baseline is gone: express `last_good` on the
                // same basis as `tokens_after_est`, by scaling the caller-restored estimate.
                None if self.baseline_recovered => {
                    match (tokens_before, read_item_file(&self.last_good_path)?) {
                        (Some(prior), Some(good)) => Some(scale_tokens(prior, &old_items, &good)),
                        _ => None,
                    }
                }
                None => None,
            }
        } else {
            tokens_before
        };
        let grew_context = match (accepted_tokens, tokens_after_est) {
            (Some(before), Some(after)) => after > before,
            _ if was_pending => match read_item_file(&self.last_good_path)? {
                Some(good) => bytes_after > Self::serialize_items(&good)?.len(),
                None => bytes_after > bytes_before,
            },
            _ => bytes_after > bytes_before,
        };
        let images_before = count_images(&old_items);
        let images_after = count_images(&parsed);
        let viewed = (when != "between turns")
            .then(|| viewed_images(&old_items, &parsed, &self.images_dir, max_image_bytes))
            .flatten();

        let new_items = parsed.clone();
        self.saved_bytes = bytes_after;
        self.saved_len = parsed.len();
        self.disk_baseline = Some(raw_parsed);
        self.items = parsed;
        self.items.extend(tail.iter().cloned());
        self.tail_recorded = tail.len();
        self.transcript_sha = sha;
        self.context_est = tokens_after_est;
        self.baseline_tokens = accepted_tokens;
        self.baseline_recovered = false;

        meta.cache_anchors.retain(|&a| a <= first_changed_idx);
        meta.transcript_edits += 1;
        meta.set_edit_state(EditState::Pending {
            grew_context,
            tried_with_tail: false,
            prev_cache_anchors,
        });

        Ok(EditOutcome::Adopted {
            old_items,
            new_items,
            first_changed_idx,
            tail_kept: tail.len(),
            grew_context,
            tokens_before,
            tokens_after_est,
            images_before,
            images_after,
            viewed,
        })
    }

    /// Estimates the context tokens of `self.items`: image-stripped JSON length divided by
    /// four, plus [`IMAGE_TOKEN_ESTIMATE`] per image.
    pub fn estimate_tokens(&self) -> u64 {
        estimate_items_tokens(&self.items)
    }

    /// Two-stage rollback. Returns `kept_tail`.
    ///
    /// Stage 1 restores `last_good + pending_tail` and `prev_cache_anchors` and marks
    /// `rollback_tried_with_tail`. Stage 2 restores bare `last_good` and clears all pending
    /// state. Does nothing (returns `false`) when no edit is pending.
    ///
    /// Afterwards the transcript in memory is `last_good` (Stage 2) or `last_good` plus the
    /// tail (Stage 1); the edit stays pending after Stage 1 until it is accepted or rolled
    /// back again. Only in-memory state and `pending_tail.json` change here. Persist the result with
    /// `commit(false, ...)`, which orders the `meta.json` and `transcript.json` writes safely
    /// for both stages; persisting `meta.json` alone first would leave Stage 2 looking
    /// accepted while `transcript.json` still holds the rejected edit. A crash after Stage 2
    /// removes `pending_tail.json` but before the commit falls back to Stage 2 on restart.
    pub fn rollback_pending(&mut self, meta: &mut Meta) -> Result<bool, SessionError> {
        if !meta.transcript_edit_pending {
            return Ok(false);
        }
        let good = read_item_file(&self.last_good_path)?.ok_or_else(|| {
            SessionError::Io(std::io::Error::new(
                ErrorKind::NotFound,
                "transcript.last_good.json is missing",
            ))
        })?;
        meta.cache_anchors = meta.prev_cache_anchors.clone();
        self.context_est = None;
        let tail = self.read_pending_tail()?;
        if !meta.rollback_tried_with_tail && !tail.is_empty() {
            self.items = good;
            self.items.extend(tail);
            self.saved_len = self.items.len();
            self.tail_recorded = 0;
            self.disk_baseline = None;
            meta.set_edit_state(EditState::Pending {
                grew_context: meta.edit_grew_context,
                tried_with_tail: true,
                prev_cache_anchors: meta.prev_cache_anchors.clone(),
            });
            return Ok(true);
        }
        self.items = good;
        self.saved_len = self.items.len();
        self.tail_recorded = 0;
        self.disk_baseline = None;
        self.baseline_tokens = None;
        meta.set_edit_state(EditState::Clean);
        remove_if_exists(&self.pending_tail_path)?;
        Ok(false)
    }

    /// Clears pending state after an API call succeeds. `pending_tail.json` is removed by
    /// the next `commit`, after the clean `meta.json` is on disk: removing it here would
    /// leave a crash window with `meta.json` still pending, the tail gone, and a
    /// transcript matching `meta.transcript_sha`, so a later rollback would lose the tail.
    ///
    /// This only updates `meta` in memory; nothing is promoted until `commit(true, ...)`
    /// has run, and a crash before then leaves the edit pending on disk.
    ///
    /// Phase 4 ordering requirement: persist with `commit(true, ...)`, never with
    /// `persist_meta` plus `save` by hand, so the accepted transcript reaches `last_good`
    /// and the tail is removed last.
    pub fn confirm_accepted(&mut self, meta: &mut Meta) -> Result<(), SessionError> {
        self.baseline_tokens = None;
        meta.set_edit_state(EditState::Clean);
        Ok(())
    }

    /// `start()` recovery. If valid `transcript.json` differs from both
    /// `meta.transcript_sha` and `last_good`, it is an unconfirmed edit: mark `meta` pending
    /// (keeping the first `prev_cache_anchors`), prune all anchors, merge `inflight.json`
    /// into `pending_tail.json`, and never touch `last_good`.
    ///
    /// Postconditions: an edit may still be pending afterwards (`StartRecovery::PendingEdit`,
    /// or an adopted tail), tail entries missing from `transcript.json` may have been
    /// replayed into `self.items`, and an interrupted acceptance may have been finished on
    /// disk. The recovered in-memory state is not yet durable: the caller must `commit` it.
    ///
    /// Loads `self.items` from disk. The caller persists `meta.json` afterwards. A leftover
    /// `inflight.json` is left in place when `transcript.json` is consistent so Phase 4 can
    /// repair tool pairs from it.
    pub fn recover_on_start(
        &mut self,
        meta: &mut Meta,
        workdir: &Path,
        max_image_bytes: usize,
    ) -> Result<StartRecovery, SessionError> {
        let raw = match std::fs::read(&self.path) {
            Ok(raw) => Some(raw),
            Err(e) if e.kind() == ErrorKind::NotFound => None,
            Err(e) => return Err(e.into()),
        };
        let parsed = raw.as_deref().and_then(|r| parse_items(r).ok());
        let (Some(raw), Some(raw_items)) = (raw, parsed) else {
            return self.restore_last_good(meta);
        };
        let sha = sha256_hex(&raw);
        let raw_canon = canon_hash(&raw_items)?;
        // Pin any path image that was added just before the crash. The enriched items reach
        // disk with the caller's next `commit`; until then the raw items stay the baseline.
        let loaded = raw_items.clone();
        let mut items = raw_items.clone();
        snapshot_path_images(&mut items, workdir, &self.images_dir, max_image_bytes);
        self.saved_bytes = Self::serialize_items(&items)?.len();
        self.disk_baseline = (items != raw_items).then_some(raw_items);
        self.items = items;
        self.transcript_sha = sha.clone();
        self.saved_len = self.items.len();
        self.tail_recorded = 0;
        self.baseline_tokens = None;
        self.baseline_recovered = false;

        let mut last_good_items = read_item_file(&self.last_good_path).ok().flatten();

        // Which accepted transcript does the tail belong to? A tail recorded against an
        // older `last_good` was accepted (acceptance promotes `last_good`) and is only
        // leftover bookkeeping. A tail against the current one is outstanding even when the
        // metadata is still clean: its adoption was interrupted before `meta.json` was saved.
        let mut tail_state = self.tail_state(Some(&raw_canon))?;
        let mut replace_tail = false;
        match tail_state {
            TailState::Stale | TailState::Accepted | TailState::Promoted => {
                if tail_state == TailState::Accepted {
                    if std::fs::read(&self.last_good_path).ok().as_deref() != Some(&raw) {
                        // The accepted transcript never reached `last_good`; finish the
                        // promotion.
                        write_bytes_atomic(&self.last_good_path, &raw)?;
                        self.checkpoint(CrashPoint::LastGood)?;
                    }
                    last_good_items = Some(self.items.clone());
                }
                if meta.transcript_edit_pending {
                    // Interrupted acceptance: keep the pruned anchors. The tail (and its
                    // acceptance marker) stays until the caller's `commit` has made the
                    // clean `meta.json` durable, so a second crash recovers the same way.
                    self.stale_meta = Some(meta_fingerprint(meta)?);
                    meta.set_edit_state(EditState::Clean);
                    // From here on the promoted transcript is the accepted one: judge the
                    // loaded file against it, not against the old pending checksum, and
                    // never let a later rewrite inherit this tail's bookkeeping.
                    let base = self.last_good_base()?;
                    if !base.is_empty() {
                        meta.transcript_sha = base;
                    }
                    replace_tail = true;
                } else {
                    remove_if_exists(&self.pending_tail_path)?;
                }
                tail_state = TailState::None;
            }
            TailState::Invalid => {
                // Unreadable bookkeeping proves nothing about acceptance: pending state is
                // kept, and a fresh tagged tail is written below when still pending.
                remove_if_exists(&self.pending_tail_path)?;
                tail_state = TailState::None;
            }
            TailState::None | TailState::Current => {}
        }
        let header = if tail_state == TailState::Current {
            self.read_tail_header()?
        } else {
            None
        };
        if let Some(fp) = header.as_ref().and_then(|h| h.stale_meta.clone())
            && meta.transcript_edit_pending
            && meta_fingerprint(meta)? == fp
        {
            // An earlier recovery finished an interrupted acceptance but the new edit's
            // metadata never became durable: this exact pending `meta.json` predates the
            // tail. A different (newer) `meta.json` ignores the marker.
            self.stale_meta = Some(fp);
            meta.set_edit_state(EditState::Clean);
            let base = self.last_good_base()?;
            if !base.is_empty() {
                meta.transcript_sha = base;
            }
        }
        let tail = if tail_state == TailState::Current {
            self.read_pending_tail()?
        } else {
            Vec::new()
        };
        if !meta.transcript_edit_pending
            && tail_state == TailState::Current
            && tail.is_empty()
            && self.stale_meta.is_none()
        {
            remove_if_exists(&self.pending_tail_path)?;
        }
        let adopt_tail = !meta.transcript_edit_pending && !tail.is_empty();
        let pending = meta.transcript_edit_pending || adopt_tail;

        // The Stage 1 marker is only valid when `transcript.json` was saved with the
        // restoration: a transcript that merely starts with `last_good + tail` (a rejected
        // `[a, q, q]`) proves nothing, so the header records the saved restoration.
        let tried_valid = pending
            && meta.transcript_edit_pending
            && meta.rollback_tried_with_tail
            && header
                .as_ref()
                .is_some_and(|h| h.restored_saved && h.with_sha == raw_canon)
            && last_good_items.as_ref().is_some_and(|good| {
                self.items
                    .starts_with(&[good.clone(), tail.clone()].concat())
            });
        if meta.transcript_edit_pending && meta.rollback_tried_with_tail && !tried_valid {
            meta.rollback_tried_with_tail = false;
            meta.cache_anchors.clear();
        }

        if pending {
            // The accepted token baseline is not persisted; rebuild it from `last_good`.
            self.baseline_recovered = true;
        }
        let at_last_good = last_good_items.as_ref() == Some(&self.items);
        // Which tail entries the replay appended (they exist only in the tail file).
        let mut unsaved: Vec<usize> = Vec::new();
        if sha == meta.transcript_sha || at_last_good {
            if !pending {
                return Ok(settle_checksum(meta, sha));
            }
            if adopt_tail {
                self.enter_pending(meta, &last_good_items, false, false)?;
            }
            if !tried_valid {
                if at_last_good {
                    // The transcript was reverted to `last_good` while a tail is outstanding.
                    // It only already holds the tail when it is the version the header names
                    // (`last_good = [a, q]` with `q` queued, for instance).
                    let holds_tail = header.as_ref().is_some_and(|h| h.with_sha == raw_canon);
                    if !holds_tail {
                        self.append_tail_unconditionally(&tail);
                        unsaved = (0..tail.len()).collect();
                    }
                } else {
                    unsaved = self.replay_missing_tail(&tail, &loaded)?;
                }
            }
            if !self.pending_tail_path.exists() {
                self.write_pending_tail(&[], &self.items, &self.disk_items(), &[], None, false)?;
            }
            // Started calls belong in the rollback tail on this path too.
            self.merge_inflight(&last_good_items, &mut unsaved)?;
            return Ok(settle_checksum(meta, sha));
        }

        // An edit discovered with clean metadata has no persisted baseline either.
        self.baseline_recovered = true;
        // A whitespace- or key-order-only rewrite of the pending transcript is not a new
        // edit: the persisted growth flag stays.
        let structural_noop = meta.transcript_edit_pending
            && header
                .as_ref()
                .is_some_and(|h| h.with_sha == raw_canon || h.without_sha == raw_canon);
        self.enter_pending(meta, &last_good_items, tried_valid, structural_noop)?;
        meta.transcript_sha = sha;
        if replace_tail {
            self.write_pending_tail(&[], &self.items, &self.disk_items(), &[], None, false)?;
        }
        if !tried_valid {
            unsaved = self.replay_missing_tail(&tail, &loaded)?;
        }
        self.merge_inflight(&last_good_items, &mut unsaved)?;
        if !self.pending_tail_path.exists() {
            // An edit discovered at startup still needs a base-tagged tail so that a crash
            // while it is being accepted can be recognised afterwards.
            self.write_pending_tail(&[], &self.items, &self.disk_items(), &[], None, false)?;
        }
        Ok(StartRecovery::PendingEdit)
    }

    /// Merges `inflight.json` into the live items and the rollback tail. Call blocks are
    /// reconciled individually by provider call ID and kept in execution order, wherever an
    /// edit moved them. Calls already committed in `last_good` stay out of the tail (Stage 1
    /// would otherwise concatenate them twice). The recorded entries keep their order and
    /// `unsaved` tracks exactly which tail entries are missing from `transcript.json`.
    /// `inflight.json` stays until the caller's `commit` has saved the merged items.
    fn merge_inflight(
        &mut self,
        last_good: &Option<Vec<Value>>,
        unsaved: &mut Vec<usize>,
    ) -> Result<(), SessionError> {
        let Some(inflight) = self.read_inflight()? else {
            return Ok(());
        };
        let mut tail = if self.pending_tail_path.exists() {
            self.read_pending_tail()?
        } else {
            Vec::new()
        };
        let mut flags: Vec<bool> = (0..tail.len()).map(|i| unsaved.contains(&i)).collect();
        let disk_len = self.saved_len.min(self.items.len());
        let on_disk = self.items[..disk_len].to_vec();
        let committed: Vec<Value> = last_good.clone().unwrap_or_default();
        let covers = |haystack: &[Value], msg: &Value| {
            let ids: Vec<String> = call_blocks(msg).into_iter().map(|(id, _)| id).collect();
            if ids.is_empty() {
                haystack.contains(msg)
            } else {
                let have: Vec<String> = haystack
                    .iter()
                    .flat_map(|i| call_blocks(i).into_iter().map(|(id, _)| id))
                    .collect();
                ids.iter().all(|id| have.contains(id))
            }
        };
        // Committed calls are in `last_good` already; only the rest belongs in the tail.
        let for_tail: Vec<Value> = inflight
            .iter()
            .filter(|m| !covers(&committed, m))
            .cloned()
            .collect();
        let recorded = reconcile_all(&mut tail, Some(&mut flags), &for_tail, &mut |msg| {
            !covers(&on_disk, msg)
        });
        reconcile_all(&mut self.items, None, &inflight, &mut |_| true);
        dedupe_call_ids(&mut self.items);
        if recorded {
            *unsaved = flags
                .iter()
                .enumerate()
                .filter(|(_, f)| **f)
                .map(|(i, _)| i)
                .collect();
            self.write_pending_tail(&tail, &self.items, &self.disk_items(), unsaved, None, false)?;
        }
        self.tail_recorded = self.items.len().saturating_sub(self.saved_len);
        Ok(())
    }

    /// Marks `meta` pending for a recovered edit: growth is judged on one serialization
    /// basis against `last_good`, the first pre-edit anchors are kept, and the rest pruned.
    fn enter_pending(
        &mut self,
        meta: &mut Meta,
        last_good_items: &Option<Vec<Value>>,
        tried_with_tail: bool,
        structural_noop: bool,
    ) -> Result<(), SessionError> {
        let was_pending = meta.transcript_edit_pending;
        let grew_context = match last_good_items {
            _ if structural_noop => meta.edit_grew_context,
            Some(good) => self.saved_bytes > Self::serialize_items(good)?.len(),
            None => was_pending && meta.edit_grew_context,
        };
        let prev_cache_anchors = if was_pending {
            meta.prev_cache_anchors.clone()
        } else {
            meta.cache_anchors.clone()
        };
        if !tried_with_tail {
            meta.cache_anchors.clear();
        }
        meta.set_edit_state(EditState::Pending {
            grew_context,
            tried_with_tail,
            prev_cache_anchors,
        });
        Ok(())
    }

    /// Appends replayed tail entries after the loaded transcript. A call block whose ID the
    /// transcript already holds is replaced in place by the replayed copy instead of being
    /// appended again, so replay never duplicates a provider call ID (a message recorded as
    /// wholly unsaved may be partly on disk).
    fn append_tail_unconditionally(&mut self, tail: &[Value]) {
        let disk_len = self.items.len();
        for item in tail {
            let blocks = call_blocks(item);
            if blocks.is_empty() {
                self.items.push(item.clone());
                continue;
            }
            let mut missing = Vec::new();
            for (id, block) in &blocks {
                if replace_call_block(&mut self.items, id, block).is_none() {
                    missing.push(id.clone());
                }
            }
            if missing.len() == blocks.len() {
                self.items.push(item.clone());
            } else if !missing.is_empty() {
                self.items.push(only_calls(item, &missing));
            }
        }
        self.saved_len = disk_len;
        self.tail_recorded = self.items.len() - disk_len;
    }

    /// Appends the tail entries the loaded transcript lacks. The tail header ties replay to
    /// transcript versions rather than lengths: when the loaded file is the version with the
    /// tail nothing is missing, when it is the version without it the last `unsaved` entries
    /// are appended, and when it was changed by something else each of them is matched by
    /// occurrence against only the content the file gained since the recorded version: the
    /// baseline items still present are set aside first, so an older identical message never
    /// stands in for a newly queued one. Entries saved before the edit are not unsaved.
    fn replay_missing_tail(
        &mut self,
        tail: &[Value],
        loaded: &[Value],
    ) -> Result<Vec<usize>, SessionError> {
        let Some(h) = self.read_tail_header()? else {
            return Ok(Vec::new());
        };
        let loaded_canon = canon_hash(loaded)?;
        if loaded_canon == h.with_sha {
            return Ok(Vec::new());
        }
        let candidates: Vec<usize> = h
            .unsaved_idx
            .iter()
            .copied()
            .filter(|i| *i < tail.len())
            .collect();
        if loaded_canon == h.without_sha {
            let items: Vec<Value> = candidates.iter().map(|i| tail[*i].clone()).collect();
            self.append_tail_unconditionally(&items);
            return Ok(candidates);
        }
        let mut baseline: BTreeMap<String, usize> = BTreeMap::new();
        for key in &h.without_keys {
            *baseline.entry(key.clone()).or_default() += 1;
        }
        let mut pool = Vec::new();
        for item in loaded {
            match baseline.get_mut(&item_key(item)?) {
                Some(n) if *n > 0 => *n -= 1,
                _ => pool.push(item.clone()),
            }
        }
        let mut missing = Vec::new();
        for i in candidates {
            match pool.iter().position(|p| *p == tail[i]) {
                Some(at) => {
                    pool.remove(at);
                }
                None => missing.push(i),
            }
        }
        let items: Vec<Value> = missing.iter().map(|i| tail[*i].clone()).collect();
        self.append_tail_unconditionally(&items);
        Ok(missing)
    }

    fn restore_last_good(&mut self, meta: &mut Meta) -> Result<StartRecovery, SessionError> {
        let good = read_item_file(&self.last_good_path)?.ok_or_else(|| {
            SessionError::Io(std::io::Error::new(
                ErrorKind::NotFound,
                "transcript.json is unusable and transcript.last_good.json is missing",
            ))
        })?;
        self.items = good;
        // The pruned anchors stay: `last_good` may be an accepted edit, and pruned anchors
        // are valid for both it and the pre-edit transcript.
        meta.set_edit_state(EditState::Clean);
        // Durable record of the fallback, written before the transcript is replaced: a
        // crash before the caller's commit leaves `last_good` with a tail whose acceptance
        // marker names exactly it, so the next startup finishes the transition (clean
        // metadata, pruned anchors kept) instead of treating `last_good` as a new edit.
        let marker = canon_hash(&self.items)?;
        self.stale_meta = None;
        self.write_pending_tail(&[], &self.items, &self.items, &[], Some(&marker), false)?;
        // `inflight.json` is left for Phase 4 to repair tool pairs.
        self.save(false, meta)?;
        meta.transcript_sha = self.transcript_sha.clone();
        Ok(StartRecovery::RestoredLastGood)
    }
}

/// Parses `{"items": [...]}` or a bare array, requiring every element to be an object.
fn parse_items(raw: &[u8]) -> Result<Vec<Value>, String> {
    let value: Value = serde_json::from_slice(raw).map_err(|e| format!("invalid JSON: {e}"))?;
    let items = match value {
        Value::Array(items) => items,
        Value::Object(mut obj) => match obj.remove("items") {
            Some(Value::Array(items)) => items,
            _ => return Err("expected an \"items\" array".into()),
        },
        _ => return Err("expected an object with \"items\" or an array".into()),
    };
    if let Some(i) = items.iter().position(|item| !item.is_object()) {
        return Err(format!("item {i} is not a JSON object"));
    }
    Ok(items)
}

/// Recovery transition for a transcript that is already consistent: reports whether it
/// matched `meta.transcript_sha` or only `last_good`, then adopts its checksum.
fn settle_checksum(meta: &mut Meta, sha: String) -> StartRecovery {
    let outcome = if sha == meta.transcript_sha {
        StartRecovery::Consistent
    } else {
        StartRecovery::CommittedLastGood
    };
    meta.transcript_sha = sha;
    outcome
}

/// Fingerprint of a `meta.json` version, used to bind recovery markers to it.
fn meta_fingerprint(meta: &Meta) -> Result<String, SessionError> {
    Ok(sha256_hex(&serde_json::to_vec(meta)?))
}

/// Indices of the last `n` of `len` entries.
fn last_n(len: usize, n: usize) -> Vec<usize> {
    (len.saturating_sub(n)..len).collect()
}

/// Copy of `value` with every object's keys sorted, so key order never matters.
fn sort_keys(value: &Value) -> Value {
    match value {
        Value::Object(map) => {
            let mut keys: Vec<&String> = map.keys().collect();
            keys.sort();
            Value::Object(
                keys.into_iter()
                    .map(|k| (k.clone(), sort_keys(&map[k])))
                    .collect(),
            )
        }
        Value::Array(items) => Value::Array(items.iter().map(sort_keys).collect()),
        other => other.clone(),
    }
}

/// Hash of the transcript independent of object key order: tail-version and acceptance
/// markers use it so a key-order-only reformat is still the same transcript.
fn canon_hash(items: &[Value]) -> Result<String, SessionError> {
    let sorted: Vec<Value> = items.iter().map(sort_keys).collect();
    Ok(sha256_hex(&TranscriptStore::serialize_items(&sorted)?))
}

/// Hash of one item, independent of object key order.
fn item_key(item: &Value) -> Result<String, serde_json::Error> {
    Ok(sha256_hex(canonical_key(item)?.as_bytes()))
}

/// Lookup key for an item that does not depend on object key order (`preserve_order` keeps
/// the order of the file, so two spellings of one item serialize differently).
fn canonical_key(value: &Value) -> Result<String, serde_json::Error> {
    serde_json::to_string(&sort_keys(value))
}

/// A tool-call block found in an item: its provider ID and the block itself. Covers
/// Responses `function_call` (`call_id`), Anthropic `tool_use` (`id`, bare or inside message
/// `content`) and Chat Completions `assistant.tool_calls[*].id`.
fn call_blocks(item: &Value) -> Vec<(String, Value)> {
    fn one(v: &Value, out: &mut Vec<(String, Value)>) {
        let key = match v.get("type").and_then(Value::as_str) {
            Some("function_call") => "call_id",
            Some("tool_use") => "id",
            _ => return,
        };
        if let Some(id) = v.get(key).and_then(Value::as_str) {
            out.push((id.to_owned(), v.clone()));
        }
    }
    let mut out = Vec::new();
    one(item, &mut out);
    if let Some(blocks) = item.get("content").and_then(Value::as_array) {
        for block in blocks {
            one(block, &mut out);
        }
    }
    if let Some(calls) = item.get("tool_calls").and_then(Value::as_array) {
        for call in calls {
            if let Some(id) = call.get("id").and_then(Value::as_str) {
                out.push((id.to_owned(), call.clone()));
            }
        }
    }
    out
}

/// Replaces the call block with `id` wherever it sits in `items` with `block`. `None` when no
/// item carries the ID; otherwise whether anything changed.
fn replace_call_block(items: &mut [Value], id: &str, block: &Value) -> Option<bool> {
    let matches = |v: &Value, key: &str| v.get(key).and_then(Value::as_str) == Some(id);
    let is_call = |v: &Value| match v.get("type").and_then(Value::as_str) {
        Some("function_call") => matches(v, "call_id"),
        Some("tool_use") => matches(v, "id"),
        _ => false,
    };
    let mut found = None;
    for item in items.iter_mut() {
        if is_call(item) {
            found = Some(*item != *block);
            *item = block.clone();
            continue;
        }
        for key in ["content", "tool_calls"] {
            let Some(arr) = item.get_mut(key).and_then(Value::as_array_mut) else {
                continue;
            };
            for slot in arr.iter_mut() {
                let hit = if key == "content" {
                    is_call(slot)
                } else {
                    matches(slot, "id")
                };
                if hit {
                    found = Some(found.unwrap_or(false) || *slot != *block);
                    *slot = block.clone();
                }
            }
        }
    }
    found
}

/// Copy of `item` keeping only the call blocks whose IDs are in `ids`.
fn only_calls(item: &Value, ids: &[String]) -> Value {
    let wanted = |v: &Value, key: &str| {
        v.get(key)
            .and_then(Value::as_str)
            .is_some_and(|id| ids.iter().any(|i| i == id))
    };
    let mut out = item.clone();
    if let Some(arr) = out.get_mut("content").and_then(Value::as_array_mut) {
        arr.retain(|b| match b.get("type").and_then(Value::as_str) {
            Some("function_call") => wanted(b, "call_id"),
            Some("tool_use") => wanted(b, "id"),
            _ => false,
        });
    }
    if let Some(arr) = out.get_mut("tool_calls").and_then(Value::as_array_mut) {
        arr.retain(|c| wanted(c, "id"));
    }
    out
}

/// Removes every call block whose ID `drop` accepts from `items` (bare call items, message
/// `content` blocks and Chat `tool_calls`), dropping messages left without content. Returns
/// the index of the first item that held such a block and whether that item survived.
/// `flags` runs parallel to `items`.
fn strip_calls(
    items: &mut Vec<Value>,
    flags: Option<&mut Vec<bool>>,
    drop: &dyn Fn(&str) -> bool,
) -> Option<(usize, bool)> {
    let call_id = |v: &Value| -> Option<String> {
        let key = match v.get("type").and_then(Value::as_str) {
            Some("function_call") => "call_id",
            Some("tool_use") => "id",
            _ => return None,
        };
        v.get(key).and_then(Value::as_str).map(str::to_owned)
    };
    let mut first: Option<(usize, bool)> = None;
    let mut out: Vec<Value> = Vec::with_capacity(items.len());
    let mut out_flags: Vec<bool> = Vec::new();
    for (idx, mut item) in std::mem::take(items).into_iter().enumerate() {
        let flag = flags.as_deref().map(|f| f[idx]);
        let mut touched = false;
        let mut keep = true;
        if call_id(&item).is_some_and(|id| drop(&id)) {
            touched = true;
            keep = false;
        } else {
            if let Some(arr) = item.get_mut("content").and_then(Value::as_array_mut) {
                let before = arr.len();
                arr.retain(|b| !call_id(b).is_some_and(|id| drop(&id)));
                touched |= arr.len() != before;
            }
            if let Some(arr) = item.get_mut("tool_calls").and_then(Value::as_array_mut) {
                let before = arr.len();
                arr.retain(|c| !c.get("id").and_then(Value::as_str).is_some_and(drop));
                touched |= arr.len() != before;
            }
            if touched {
                let empty = |k: &str| match item.get(k) {
                    None | Some(Value::Null) => true,
                    Some(Value::Array(a)) => a.is_empty(),
                    Some(Value::String(t)) => t.is_empty(),
                    Some(_) => false,
                };
                keep = !(empty("content") && empty("tool_calls"));
            }
        }
        if touched && first.is_none() {
            first = Some((out.len(), keep));
        }
        if keep {
            out.push(item);
            if let Some(f) = flag {
                out_flags.push(f);
            }
        }
    }
    *items = out;
    if let Some(f) = flags {
        *f = out_flags;
    }
    first
}

/// Merges the executed in-flight items into `items`, rebuilding the executed call sequence at
/// call-block granularity. When the calls already sit in `items` in execution order, each
/// block is only replaced by its executed version. Otherwise every block of an in-flight ID
/// (edited, moved, reordered or duplicated) is lifted out of its message, which keeps its
/// other content, and the executed messages are re-inserted in order where the first one
/// was. Items without call blocks are appended unless present. `flags` runs parallel to
/// `items`; inserted messages get `flag_for(msg)`. Returns whether `items` changed.
fn reconcile_all(
    items: &mut Vec<Value>,
    mut flags: Option<&mut Vec<bool>>,
    inflight: &[Value],
    flag_for: &mut dyn FnMut(&Value) -> bool,
) -> bool {
    let before = items.clone();
    let mut wanted: Vec<String> = Vec::new();
    for item in inflight {
        let blocks = call_blocks(item);
        if blocks.is_empty() {
            if !items.contains(item) {
                let flag = flag_for(item);
                items.push(item.clone());
                if let Some(f) = flags.as_deref_mut() {
                    f.push(flag);
                }
            }
        } else {
            wanted.extend(blocks.into_iter().map(|(id, _)| id));
        }
    }
    if wanted.is_empty() {
        return *items != before;
    }
    let located: Vec<String> = items
        .iter()
        .flat_map(call_blocks)
        .map(|(id, _)| id)
        .filter(|id| wanted.contains(id))
        .collect();
    if located == wanted {
        for item in inflight {
            for (id, block) in call_blocks(item) {
                replace_call_block(items, &id, &block);
            }
        }
        return *items != before;
    }
    let first = strip_calls(items, flags.as_deref_mut(), &|id| {
        wanted.iter().any(|w| w == id)
    });
    // With no existing call to anchor on, a call that is already saved goes before the entries
    // that only exist in the tail, which were queued after it ran.
    let saved_first = flags
        .as_deref()
        .map(|f| f.iter().position(|u| *u).unwrap_or(items.len()));
    let mut pos = match first {
        Some((idx, survived)) => idx + usize::from(survived),
        None => items.len(),
    };
    let anchored = first.is_some();
    let mut first_insert = true;
    for item in inflight {
        let blocks = call_blocks(item);
        if blocks.is_empty() {
            continue;
        }
        let ids: Vec<String> = blocks.into_iter().map(|(id, _)| id).collect();
        let msg = only_calls(item, &ids);
        let flag = flag_for(&msg);
        if first_insert
            && !anchored
            && !flag
            && let Some(at) = saved_first
        {
            pos = pos.min(at);
        }
        first_insert = false;
        items.insert(pos, msg);
        if let Some(f) = flags.as_deref_mut() {
            f.insert(pos, flag);
        }
        pos += 1;
    }
    *items != before
}

/// Reduces `items` to one occurrence per provider call ID: the last copy (the executed one,
/// which replay appends after any edited copy) takes the place of the first, and later copies
/// are removed. Returns whether anything changed.
fn dedupe_call_ids(items: &mut Vec<Value>) -> bool {
    let mut count: BTreeMap<String, usize> = BTreeMap::new();
    let mut last: BTreeMap<String, Value> = BTreeMap::new();
    for item in items.iter() {
        for (id, block) in call_blocks(item) {
            *count.entry(id.clone()).or_default() += 1;
            last.insert(id, block);
        }
    }
    let dups: Vec<String> = count
        .into_iter()
        .filter(|(_, n)| *n > 1)
        .map(|(id, _)| id)
        .collect();
    if dups.is_empty() {
        return false;
    }
    for id in &dups {
        replace_call_block(items, id, &last[id]);
    }
    // Drop every occurrence after the first by lifting all and re-adding the first in place.
    for id in dups {
        let first = locate_call(items, &id).expect("duplicate id is located");
        let kept = items[first].clone();
        let original = std::mem::take(items);
        let mut rebuilt: Vec<Value> = Vec::new();
        for (idx, item) in original.into_iter().enumerate() {
            if idx == first {
                rebuilt.push(kept.clone());
                continue;
            }
            let mut single = vec![item];
            // Remove copies of `id` from every later message.
            strip_calls(&mut single, None, &|i| i == id);
            rebuilt.extend(single);
        }
        *items = rebuilt;
    }
    true
}

/// Index of the first item carrying a call block with `id`.
fn locate_call(items: &[Value], id: &str) -> Option<usize> {
    items
        .iter()
        .position(|it| call_blocks(it).iter().any(|(i, _)| i == id))
}

fn read_item_file(path: &Path) -> Result<Option<Vec<Value>>, SessionError> {
    match std::fs::read(path) {
        Ok(raw) => parse_items(&raw).map(Some).map_err(|e| {
            SessionError::Io(std::io::Error::new(
                ErrorKind::InvalidData,
                format!("{}: {e}", path.display()),
            ))
        }),
        Err(e) if e.kind() == ErrorKind::NotFound => Ok(None),
        Err(e) => Err(e.into()),
    }
}

fn remove_if_exists(path: &Path) -> Result<(), SessionError> {
    match std::fs::remove_file(path) {
        Ok(()) => Ok(()),
        Err(e) if e.kind() == ErrorKind::NotFound => Ok(()),
        Err(e) => Err(e.into()),
    }
}

/// First index where `old` and `new` differ (a pure append or truncation differs at the
/// shorter length).
fn first_difference(old: &[Value], new: &[Value]) -> usize {
    old.iter()
        .zip(new)
        .position(|(a, b)| a != b)
        .unwrap_or_else(|| old.len().min(new.len()))
}

fn is_image_block(obj: &Map<String, Value>) -> bool {
    matches!(
        obj.get("type").and_then(Value::as_str),
        Some("image" | "input_image" | "image_url")
    )
}

/// Image blocks in the locations the wire serializer reads: a bare image item, a message's
/// `content` array, `function_call_output.output`, and `tool_result.content`. Other objects
/// that merely carry `type: "image"` (for example a `tool_use.input`) are plain data.
fn image_blocks(item: &Value) -> Vec<&Map<String, Value>> {
    fn blocks<'a>(arr: &'a [Value], out: &mut Vec<&'a Map<String, Value>>) {
        for block in arr {
            let Some(obj) = block.as_object() else {
                continue;
            };
            if is_image_block(obj) {
                out.push(obj);
            } else if obj.get("type").and_then(Value::as_str) == Some("tool_result")
                && let Some(Value::Array(inner)) = obj.get("content")
            {
                blocks(inner, out);
            }
        }
    }
    let mut out = Vec::new();
    let Some(obj) = item.as_object() else {
        return out;
    };
    if is_image_block(obj) {
        out.push(obj);
        return out;
    }
    if let Some(Value::Array(arr)) = obj.get(content_key(obj)) {
        blocks(arr, &mut out);
    }
    out
}

/// The array that can hold image blocks for `obj`, or a key that never matches for Chat
/// `role: "tool"` messages (flattened to text on the wire).
fn content_key(obj: &Map<String, Value>) -> &'static str {
    if obj.get("role").and_then(Value::as_str) == Some("tool") {
        "\0"
    } else if obj.get("type").and_then(Value::as_str) == Some("function_call_output") {
        "output"
    } else {
        "content"
    }
}

/// Copy of `item` with each image block (as found by [`image_blocks`]) replaced by `stub(block)`.
fn strip_item(item: &Value, stub: &dyn Fn(&Map<String, Value>) -> Value) -> Value {
    fn blocks(arr: &mut [Value], stub: &dyn Fn(&Map<String, Value>) -> Value) {
        for block in arr {
            let replacement = match block.as_object() {
                Some(obj) if is_image_block(obj) => Some(stub(obj)),
                _ => None,
            };
            if let Some(r) = replacement {
                *block = r;
            } else if let Some(obj) = block.as_object_mut()
                && obj.get("type").and_then(Value::as_str) == Some("tool_result")
                && let Some(Value::Array(inner)) = obj.get_mut("content")
            {
                blocks(inner, stub);
            }
        }
    }
    if let Some(obj) = item.as_object()
        && is_image_block(obj)
    {
        return stub(obj);
    }
    let mut out = item.clone();
    if let Some(obj) = out.as_object_mut() {
        let key = content_key(obj);
        if let Some(Value::Array(arr)) = obj.get_mut(key) {
            blocks(arr, stub);
        }
    }
    out
}

/// Mutable counterpart of [`image_blocks`].
fn image_blocks_mut(item: &mut Value) -> Vec<&mut Map<String, Value>> {
    fn blocks<'a>(arr: &'a mut [Value], out: &mut Vec<&'a mut Map<String, Value>>) {
        for block in arr {
            let Some(obj) = block.as_object_mut() else {
                continue;
            };
            if is_image_block(obj) {
                out.push(obj);
            } else if obj.get("type").and_then(Value::as_str) == Some("tool_result")
                && let Some(Value::Array(inner)) = obj.get_mut("content")
            {
                blocks(inner, out);
            }
        }
    }
    let mut out = Vec::new();
    let Some(obj) = item.as_object_mut() else {
        return out;
    };
    if is_image_block(obj) {
        out.push(obj);
        return out;
    }
    let key = content_key(obj);
    if let Some(Value::Array(arr)) = obj.get_mut(key) {
        blocks(arr, &mut out);
    }
    out
}

fn count_images(items: &[Value]) -> usize {
    items.iter().map(|i| image_blocks(i).len()).sum()
}

/// Length in characters of the JSON with every image block reduced to its type and path.
fn stripped_chars(items: &[Value]) -> u64 {
    let keep_type_and_path = |o: &Map<String, Value>| {
        let mut stub = Map::new();
        for key in ["type", "path"] {
            if let Some(val) = o.get(key) {
                stub.insert(key.into(), val.clone());
            }
        }
        Value::Object(stub)
    };
    let stripped: Vec<Value> = items
        .iter()
        .map(|i| strip_item(i, &keep_type_and_path))
        .collect();
    serde_json::to_string(&stripped)
        .map(|s| s.chars().count() as u64)
        .unwrap_or(0)
}

fn estimate_items_tokens(items: &[Value]) -> u64 {
    stripped_chars(items) / CHARS_PER_TOKEN + IMAGE_TOKEN_ESTIMATE * count_images(items) as u64
}

/// Scales the prior context estimate by the ratio of image-stripped JSON lengths, then adds
/// the fixed per-image estimate.
fn scale_tokens(prior_total: u64, old: &[Value], new: &[Value]) -> u64 {
    let prior_images = IMAGE_TOKEN_ESTIMATE * count_images(old) as u64;
    let prior_text = prior_total.saturating_sub(prior_images);
    let (old_chars, new_chars) = (stripped_chars(old), stripped_chars(new));
    // No usable prior text estimate (for example the prior total was only image charge):
    // fall back to the character estimate instead of scaling zero.
    let scaled = if old_chars == 0 || prior_text == 0 {
        new_chars / CHARS_PER_TOKEN
    } else {
        (u128::from(prior_text) * u128::from(new_chars) / u128::from(old_chars)) as u64
    };
    scaled + IMAGE_TOKEN_ESTIMATE * count_images(new) as u64
}

/// Identity of an image block: its path and pinned snapshot (or recorded error).
fn image_key(obj: &Map<String, Value>) -> (String, String) {
    let path = obj
        .get("path")
        .and_then(Value::as_str)
        .unwrap_or_default()
        .to_owned();
    let pinned = obj
        .get("snapshot")
        .map(|s| {
            s.get("sha256")
                .or_else(|| s.get("error"))
                .and_then(Value::as_str)
                .unwrap_or_default()
                .to_owned()
        })
        .unwrap_or_default();
    // Inline (payload-carrying) images have no path: their content is the identity.
    let pinned = if path.is_empty() && pinned.is_empty() {
        sha256_hex(
            canonical_key(&Value::Object(obj.clone()))
                .unwrap_or_default()
                .as_bytes(),
        )
    } else {
        pinned
    };
    (path, pinned)
}

/// A string leaf and whether it is actual text content (not wrapper metadata).
type LabelledText = (String, bool);

/// Collects image blocks (as maps) and the string leaves of everything else, in document
/// order. Each string is tagged with whether it is actual text content (`text`, `content` or
/// `output` values) rather than structural metadata such as `role` or `type`.
fn flatten(items: &[Value]) -> (Vec<&Map<String, Value>>, Vec<LabelledText>) {
    fn strings(v: &Value, key: &str, out: &mut Vec<LabelledText>) {
        match v {
            Value::Object(o) => o.iter().for_each(|(k, v)| strings(v, k, out)),
            Value::Array(a) => a.iter().for_each(|v| strings(v, key, out)),
            Value::String(s) => out.push((s.clone(), matches!(key, "text" | "content" | "output"))),
            _ => {}
        }
    }
    let images = items.iter().flat_map(image_blocks).collect();
    let mut texts = Vec::new();
    for item in items {
        strings(&strip_item(item, &|_| Value::Null), "", &mut texts);
    }
    (images, texts)
}

/// Classifies an edit as an image view: new image blocks appeared, no old image or text
/// disappeared, and at most 400 characters of text were added. Returns the new images'
/// sizes, or `None` for any other edit.
pub fn viewed_images(
    old: &[Value],
    new: &[Value],
    images_dir: &Path,
    max_bytes: usize,
) -> Option<Vec<ImageInfo>> {
    fn counts<K: Ord>(keys: impl Iterator<Item = K>) -> BTreeMap<K, usize> {
        let mut map = BTreeMap::new();
        for k in keys {
            *map.entry(k).or_insert(0) += 1;
        }
        map
    }
    /// Removes one occurrence of `key`; false when none is left.
    fn take<K: Ord>(map: &mut BTreeMap<K, usize>, key: &K) -> bool {
        match map.get_mut(key) {
            Some(n) if *n > 1 => {
                *n -= 1;
                true
            }
            Some(_) => map.remove(key).is_some(),
            None => false,
        }
    }

    let (old_images, old_texts) = flatten(old);
    let (new_images, new_texts) = flatten(new);

    // Every old image must still be present; whatever is left over is new.
    let mut remaining = counts(new_images.iter().map(|o| image_key(o)));
    for o in &old_images {
        if !take(&mut remaining, &image_key(o)) {
            return None;
        }
    }
    if remaining.is_empty() {
        return None;
    }

    // Every old string must still be present; the rest is added label text.
    let mut unmatched = counts(new_texts.into_iter());
    for text in &old_texts {
        if !take(&mut unmatched, text) {
            return None;
        }
    }
    // Only actual text counts as label text; wrapper metadata (`role`, `type`) does not.
    let added: usize = unmatched
        .iter()
        .filter(|((_, label), _)| *label)
        .map(|((t, _), n)| t.chars().count() * n)
        .sum();
    if added > VIEW_LABEL_CHARS {
        return None;
    }

    let mut taken = counts(old_images.iter().map(|o| image_key(o)));
    let mut infos = Vec::new();
    for obj in &new_images {
        if take(&mut taken, &image_key(obj)) {
            continue;
        }
        infos.push(image_info(obj, images_dir, max_bytes));
    }
    Some(infos)
}

/// Decodes a native inline image payload: Responses `input_image.image_url` data URI, Chat
/// `image_url.url` data URI, or Anthropic `source.data` base64. `None` when it is absent, not
/// base64, or larger than `max_bytes`.
fn inline_image_bytes(obj: &Map<String, Value>, max_bytes: usize) -> Option<Vec<u8>> {
    use base64::Engine;
    let uri = obj
        .get("image_url")
        .and_then(|u| u.as_str().or_else(|| u.get("url").and_then(Value::as_str)));
    let b64 = match uri {
        Some(uri) => uri.strip_prefix("data:")?.split_once(";base64,")?.1,
        None => obj.get("source")?.get("data")?.as_str()?,
    };
    // Decoded size is at most 3/4 of the encoded length: refuse before allocating.
    if b64.len() / 4 * 3 > max_bytes.saturating_add(3) {
        return None;
    }
    let bytes = base64::engine::general_purpose::STANDARD.decode(b64).ok()?;
    (bytes.len() <= max_bytes).then_some(bytes)
}

fn image_info(obj: &Map<String, Value>, images_dir: &Path, max_bytes: usize) -> ImageInfo {
    let mut info = ImageInfo {
        path: obj
            .get("path")
            .and_then(Value::as_str)
            .unwrap_or_default()
            .to_owned(),
        mime: None,
        width: None,
        height: None,
        bytes: None,
        error: None,
    };
    let Some(snapshot) = obj.get("snapshot") else {
        if obj.get("path").is_none()
            && let Some(bytes) = inline_image_bytes(obj, max_bytes)
        {
            info.bytes = Some(bytes.len());
            info.mime = sniff_image_mime(&bytes).map(|m| m.mime().to_owned());
            if let Some((w, h)) = parse_image_dimensions(&bytes) {
                info.width = Some(w);
                info.height = Some(h);
            }
        } else {
            info.error = Some("not snapshotted".into());
        }
        return info;
    };
    if let Some(error) = snapshot.get("error").and_then(Value::as_str) {
        info.error = Some(error.to_owned());
        return info;
    }
    let Some((sha, file)) = snapshot_file(snapshot, images_dir) else {
        info.error = Some("malformed snapshot".into());
        return info;
    };
    match read_snapshot_capped(&file, max_bytes) {
        Ok(bytes) if sha256_hex(&bytes) != sha => {
            info.error = Some("snapshot digest mismatch".into());
        }
        Ok(bytes) => {
            info.bytes = Some(bytes.len());
            info.mime = sniff_image_mime(&bytes).map(|m| m.mime().to_owned());
            if let Some((w, h)) = parse_image_dimensions(&bytes) {
                info.width = Some(w);
                info.height = Some(h);
            }
        }
        Err(e) => info.error = Some(format!("cannot read snapshot: {e}")),
    }
    info
}

/// Reads a snapshot only if it is a regular file (not a symlink or FIFO) within `max_bytes`,
/// the same limit that applied when the image was pinned.
fn read_snapshot_capped(file: &Path, max_bytes: usize) -> std::io::Result<Vec<u8>> {
    use std::io::Read;
    let cap = u64::try_from(max_bytes).unwrap_or(u64::MAX);
    let meta = std::fs::symlink_metadata(file)?;
    if !meta.is_file() || meta.len() > cap {
        return Err(std::io::Error::other(
            "not a regular file within the size cap",
        ));
    }
    let mut bytes = Vec::new();
    std::fs::File::open(file)?
        .take(cap.saturating_add(1))
        .read_to_end(&mut bytes)?;
    if bytes.len() as u64 > cap {
        return Err(std::io::Error::other("file grew past the size cap"));
    }
    Ok(bytes)
}
