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
    /// No readable header (corrupt or legacy): proves nothing about acceptance.
    Invalid,
}

struct TailHeader {
    base: String,
    with_sha: String,
    without_sha: String,
    without_len: usize,
    unsaved: usize,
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
            let candidate = sha256_hex(&Self::serialize_items(&self.items)?);
            self.mark_tail_accepted(&candidate)?;
        }
        self.save(good, meta)?;
        meta.transcript_sha = self.transcript_sha.clone();
        self.persist_meta(meta, meta_path)?;
        if !meta.transcript_edit_pending {
            // Only once the clean meta.json is durable is the tail safe to drop.
            remove_if_exists(&self.pending_tail_path)?;
        }
        self.clear_inflight()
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

    /// Reads the bookkeeping header of `pending_tail.json`. `None` when the file is
    /// unparseable or in the legacy bare-array form, which is never replayed.
    fn read_tail_header(&self) -> Option<TailHeader> {
        let raw = std::fs::read(&self.pending_tail_path).ok()?;
        let v: Value = serde_json::from_slice(&raw).ok()?;
        let text = |k: &str| v.get(k)?.as_str().map(str::to_owned);
        Some(TailHeader {
            base: text("base")?,
            with_sha: text("with_sha")?,
            without_sha: text("without_sha")?,
            without_len: usize::try_from(v.get("without_len")?.as_u64()?).ok()?,
            unsaved: usize::try_from(v.get("unsaved")?.as_u64()?).ok()?,
            accepted_sha: text("accepted_sha"),
        })
    }

    /// Classifies `pending_tail.json`. `loaded_canon` is the canonical hash of the transcript
    /// being recovered, if any: an acceptance marker only counts for that exact transcript.
    fn tail_state(&self, loaded_canon: Option<&str>) -> Result<TailState, SessionError> {
        if !self.pending_tail_path.exists() {
            return Ok(TailState::None);
        }
        let Some(h) = self.read_tail_header() else {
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
        } else {
            TailState::Current
        })
    }

    /// Writes `pending_tail.json`, tagged with the `last_good` it belongs to and with the
    /// transcript versions that tie replay to the actual file: `with_sha` is the canonical
    /// hash of the transcript once `tail` is part of it, `without_sha` the hash of the
    /// transcript on disk before that, and `unsaved` how many trailing tail entries only
    /// exist in the tail file until `transcript.json` is rewritten.
    fn write_pending_tail(
        &self,
        tail: &[Value],
        with: &[Value],
        without: &[Value],
        unsaved: usize,
        accepted_sha: Option<&str>,
    ) -> Result<(), SessionError> {
        let doc = json!({
            "base": self.last_good_base()?,
            "with_sha": sha256_hex(&Self::serialize_items(with)?),
            "without_sha": sha256_hex(&Self::serialize_items(without)?),
            "without_len": without.len(),
            "unsaved": unsaved,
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
        let Ok(raw) = std::fs::read(&self.pending_tail_path) else {
            return Ok(());
        };
        let Ok(mut doc) = serde_json::from_slice::<Value>(&raw) else {
            return Ok(());
        };
        if doc.get("accepted_sha").and_then(Value::as_str) == Some(accepted_sha) {
            return Ok(());
        }
        doc["accepted_sha"] = Value::String(accepted_sha.to_owned());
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
        // Flush turn output not yet recorded, so `item` never lands after a gap.
        let start = (self.saved_len + self.tail_recorded).min(self.items.len());
        tail.extend(self.items[start..].iter().cloned());
        tail.push(item.clone());
        let mut with = self.items.clone();
        with.push(item.clone());
        let unsaved = with.len() - self.saved_len.min(with.len());
        self.write_pending_tail(&tail, &with, &self.disk_items(), unsaved, None)?;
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
        let mut pinned: BTreeMap<String, VecDeque<Value>> = BTreeMap::new();
        for (raw_old, enriched) in baseline.iter().zip(&self.items) {
            if let Ok(key) = canonical_key(raw_old) {
                pinned.entry(key).or_default().push_back(enriched.clone());
            }
        }
        for new in parsed.iter_mut() {
            if let Ok(key) = canonical_key(&*new)
                && let Some(enriched) = pinned.get_mut(&key).and_then(VecDeque::pop_front)
            {
                *new = enriched;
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
            self.write_pending_tail(&pending, &with, &raw_parsed, tail.len(), None)?;
        } else {
            self.write_pending_tail(&tail, &with, &raw_parsed, tail.len(), None)?;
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
            self.baseline_tokens
        } else {
            tokens_before
        };
        let grew_context = match (accepted_tokens, tokens_after_est) {
            (Some(before), Some(after)) => after > before,
            _ => match read_item_file(&self.last_good_path)? {
                Some(good) if was_pending => bytes_after > Self::serialize_items(&good)?.len(),
                _ => bytes_after > bytes_before,
            },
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
        let raw_canon = sha256_hex(&Self::serialize_items(&raw_items)?);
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

        let mut last_good_items = read_item_file(&self.last_good_path).ok().flatten();

        // Which accepted transcript does the tail belong to? A tail recorded against an
        // older `last_good` was accepted (acceptance promotes `last_good`) and is only
        // leftover bookkeeping. A tail against the current one is outstanding even when the
        // metadata is still clean: its adoption was interrupted before `meta.json` was saved.
        let mut tail_state = self.tail_state(Some(&raw_canon))?;
        match tail_state {
            TailState::Stale | TailState::Accepted => {
                if tail_state == TailState::Accepted
                    && std::fs::read(&self.last_good_path).ok().as_deref() != Some(&raw)
                {
                    // The accepted transcript never reached `last_good`; finish the promotion.
                    write_bytes_atomic(&self.last_good_path, &raw)?;
                }
                if tail_state == TailState::Accepted {
                    last_good_items = Some(self.items.clone());
                }
                if meta.transcript_edit_pending {
                    // Interrupted acceptance: keep the pruned anchors. The tail (and its
                    // acceptance marker) stays until the caller's `commit` has made the clean
                    // `meta.json` durable, so a second crash recovers the same way.
                    meta.set_edit_state(EditState::Clean);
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
        let tail = if tail_state == TailState::Current {
            self.read_pending_tail()?
        } else {
            Vec::new()
        };
        if !meta.transcript_edit_pending && tail_state == TailState::Current && tail.is_empty() {
            remove_if_exists(&self.pending_tail_path)?;
        }
        let adopt_tail = !meta.transcript_edit_pending && !tail.is_empty();
        let pending = meta.transcript_edit_pending || adopt_tail;

        // The Stage 1 marker is only valid when the loaded transcript holds the restoration.
        let tried_valid = pending
            && meta.transcript_edit_pending
            && meta.rollback_tried_with_tail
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
            self.baseline_tokens = last_good_items.as_deref().map(estimate_items_tokens);
        }
        let at_last_good = last_good_items.as_ref() == Some(&self.items);
        if sha == meta.transcript_sha || at_last_good {
            if !pending {
                let outcome = if sha == meta.transcript_sha {
                    StartRecovery::Consistent
                } else {
                    StartRecovery::CommittedLastGood
                };
                meta.transcript_sha = sha;
                return Ok(outcome);
            }
            if adopt_tail {
                self.enter_pending(meta, &last_good_items, false)?;
            }
            if !tried_valid {
                if at_last_good {
                    // The transcript was reverted to `last_good` while a tail is outstanding.
                    // It only already holds the tail when it is the version the header names
                    // (`last_good = [a, q]` with `q` queued, for instance).
                    let holds_tail = self
                        .read_tail_header()
                        .is_some_and(|h| h.with_sha == raw_canon);
                    if !holds_tail {
                        self.append_tail_unconditionally(&tail);
                    }
                } else {
                    self.replay_missing_tail(&tail, &loaded);
                }
            }
            if pending && !self.pending_tail_path.exists() {
                self.write_pending_tail(&[], &self.items, &self.disk_items(), 0, None)?;
            }
            let outcome = if sha == meta.transcript_sha {
                StartRecovery::Consistent
            } else {
                StartRecovery::CommittedLastGood
            };
            meta.transcript_sha = sha;
            return Ok(outcome);
        }

        self.enter_pending(meta, &last_good_items, tried_valid)?;
        meta.transcript_sha = sha;
        if !tried_valid {
            self.replay_missing_tail(&tail, &loaded);
        }
        if let Some(inflight) = self.read_inflight()? {
            let mut tail = if self.pending_tail_path.exists() {
                self.read_pending_tail()?
            } else {
                Vec::new()
            };
            let mut recorded = false;
            // A crash after `pending_tail.json` was written leaves the same call in both
            // files, and a crash after `transcript.json` leaves it in the transcript too.
            // Calls are matched by provider call ID, so an edited copy of the call is
            // reconciled with the executed one instead of duplicating the ID.
            for item in inflight {
                let ids = call_ids(&item);
                let same = |other: &Value| {
                    *other == item
                        || (!ids.is_empty() && call_ids(other).iter().any(|i| ids.contains(i)))
                };
                match tail.iter().position(&same) {
                    None => {
                        tail.push(item.clone());
                        recorded = true;
                    }
                    Some(i) if tail[i] != item => {
                        tail[i] = item.clone();
                        recorded = true;
                    }
                    Some(_) => {}
                }
                match self.items.iter().position(&same) {
                    None => self.items.push(item),
                    Some(i) => self.items[i] = item,
                }
            }
            if recorded {
                let unsaved = self.items.len() - self.saved_len.min(self.items.len());
                self.write_pending_tail(&tail, &self.items, &self.disk_items(), unsaved, None)?;
                self.tail_recorded = unsaved;
            }
            // `inflight.json` stays until the caller's `commit` has saved the merged items.
        }
        if !self.pending_tail_path.exists() {
            // An edit discovered at startup still needs a base-tagged tail so that a crash
            // while it is being accepted can be recognised afterwards.
            self.write_pending_tail(&[], &self.items, &self.disk_items(), 0, None)?;
        }
        Ok(StartRecovery::PendingEdit)
    }

    /// Marks `meta` pending for a recovered edit: growth is judged on one serialization
    /// basis against `last_good`, the first pre-edit anchors are kept, and the rest pruned.
    fn enter_pending(
        &mut self,
        meta: &mut Meta,
        last_good_items: &Option<Vec<Value>>,
        tried_with_tail: bool,
    ) -> Result<(), SessionError> {
        let was_pending = meta.transcript_edit_pending;
        let grew_context = match last_good_items {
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

    fn append_tail_unconditionally(&mut self, tail: &[Value]) {
        let disk_len = self.items.len();
        self.items.extend(tail.iter().cloned());
        self.saved_len = disk_len;
        self.tail_recorded = tail.len();
    }

    /// Appends the tail entries the loaded transcript lacks. The tail header ties replay to
    /// transcript versions rather than lengths: when the loaded file is the version with the
    /// tail nothing is missing, when it is the version without it the last `unsaved` entries
    /// are appended, and when it was changed by something else each of them is matched by
    /// occurrence against what the file gained after the recorded version (or, when that
    /// prefix is gone, against the whole file), so an older identical message never hides a
    /// newly queued one.
    fn replay_missing_tail(&mut self, tail: &[Value], loaded: &[Value]) {
        let Some(h) = self.read_tail_header() else {
            return;
        };
        let canon = |items: &[Value]| {
            Self::serialize_items(items)
                .ok()
                .map(|bytes| sha256_hex(&bytes))
        };
        let loaded_canon = canon(loaded);
        if loaded_canon.as_deref() == Some(h.with_sha.as_str()) {
            return;
        }
        let candidates = &tail[tail.len().saturating_sub(h.unsaved)..];
        if loaded_canon.as_deref() == Some(h.without_sha.as_str()) {
            self.append_tail_unconditionally(candidates);
            return;
        }
        let start = if h.without_len <= loaded.len()
            && canon(&loaded[..h.without_len]).as_deref() == Some(h.without_sha.as_str())
        {
            h.without_len
        } else {
            0
        };
        let mut pool = self.items[start.min(self.items.len())..].to_vec();
        let mut missing = Vec::new();
        for item in candidates {
            match pool.iter().position(|p| p == item) {
                Some(i) => {
                    pool.remove(i);
                }
                None => missing.push(item.clone()),
            }
        }
        self.append_tail_unconditionally(&missing);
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
        remove_if_exists(&self.pending_tail_path)?;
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

/// Lookup key for an item that does not depend on object key order (`preserve_order` keeps
/// the order of the file, so two spellings of one item serialize differently).
fn canonical_key(value: &Value) -> Result<String, serde_json::Error> {
    fn sorted(value: &Value) -> Value {
        match value {
            Value::Object(map) => {
                let mut keys: Vec<&String> = map.keys().collect();
                keys.sort();
                Value::Object(
                    keys.into_iter()
                        .map(|k| (k.clone(), sorted(&map[k])))
                        .collect(),
                )
            }
            Value::Array(items) => Value::Array(items.iter().map(sorted).collect()),
            other => other.clone(),
        }
    }
    serde_json::to_string(&sorted(value))
}

/// Provider tool-call IDs carried by an item: `function_call.call_id`, `tool_use.id`, and the
/// same inside message `content` blocks.
fn call_ids(item: &Value) -> Vec<String> {
    fn one(v: &Value, out: &mut Vec<String>) {
        let key = match v.get("type").and_then(Value::as_str) {
            Some("function_call") => "call_id",
            Some("tool_use") => "id",
            _ => return,
        };
        if let Some(id) = v.get(key).and_then(Value::as_str) {
            out.push(id.to_owned());
        }
    }
    let mut out = Vec::new();
    one(item, &mut out);
    if let Some(blocks) = item.get("content").and_then(Value::as_array) {
        for block in blocks {
            one(block, &mut out);
        }
    }
    out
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
    (path, pinned)
}

/// Collects image blocks (as maps) and the string leaves of everything else, in document order.
fn flatten(items: &[Value]) -> (Vec<&Map<String, Value>>, Vec<String>) {
    fn strings(v: &Value, out: &mut Vec<String>) {
        match v {
            Value::Object(o) => o.values().for_each(|v| strings(v, out)),
            Value::Array(a) => a.iter().for_each(|v| strings(v, out)),
            Value::String(s) => out.push(s.clone()),
            _ => {}
        }
    }
    let images = items.iter().flat_map(image_blocks).collect();
    let mut texts = Vec::new();
    for item in items {
        strings(&strip_item(item, &|_| Value::Null), &mut texts);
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
    let added: usize = unmatched.iter().map(|(t, n)| t.chars().count() * n).sum();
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
        info.error = Some("not snapshotted".into());
        return info;
    };
    if let Some(error) = snapshot.get("error").and_then(Value::as_str) {
        info.error = Some(error.to_owned());
        return info;
    }
    let Some((_, file)) = snapshot_file(snapshot, images_dir) else {
        info.error = Some("malformed snapshot".into());
        return info;
    };
    match read_snapshot_capped(&file, max_bytes) {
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
