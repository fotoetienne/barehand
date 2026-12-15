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
use std::collections::BTreeMap;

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

    /// Reads `.state/pending_tail.json`; empty when absent.
    pub fn read_pending_tail(&self) -> Result<Vec<Value>, SessionError> {
        Ok(read_item_file(&self.pending_tail_path)?.unwrap_or_default())
    }

    fn write_pending_tail(&self, tail: &[Value]) -> Result<(), SessionError> {
        let mut bytes = serde_json::to_vec_pretty(tail)?;
        bytes.push(b'\n');
        write_bytes_atomic(&self.pending_tail_path, &bytes)?;
        self.checkpoint(CrashPoint::PendingTail)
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
        self.write_pending_tail(&tail)?;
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
        // Unchanged items keep their pinned snapshots instead of re-reading live files.
        for (new, (raw_old, enriched)) in parsed.iter_mut().zip(baseline.iter().zip(&self.items)) {
            if *new == *raw_old {
                *new = enriched.clone();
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
        meta.cache_anchors.retain(|&a| a <= first_changed_idx);

        snapshot_path_images(&mut parsed, workdir, &self.images_dir, max_image_bytes);

        if was_pending {
            if !unrecorded.is_empty() {
                let mut pending = self.read_pending_tail()?;
                pending.extend(unrecorded);
                self.write_pending_tail(&pending)?;
            }
        } else {
            self.write_pending_tail(&tail)?;
        }

        let bytes_before = self.saved_bytes;
        let bytes_after = Self::serialize_items(&parsed)?.len();
        let tokens_before = self.context_est;
        let tokens_after_est = tokens_before.map(|prior| scale_tokens(prior, &old_items, &parsed));
        // While an earlier edit is unconfirmed, growth is judged against the accepted
        // `last_good`, so a shrink below it clears the flag and a grow-then-shrink above it
        // keeps it. Otherwise compare with the transcript before this edit.
        let grew_context = match read_item_file(&self.last_good_path)? {
            Some(good) if was_pending => bytes_after > Self::serialize_items(&good)?.len(),
            _ => match (tokens_before, tokens_after_est) {
                (Some(before), Some(after)) => after > before,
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
    /// Only in-memory state and `pending_tail.json` change here. Persist the result with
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
        meta.set_edit_state(EditState::Clean);
        remove_if_exists(&self.pending_tail_path)?;
        Ok(false)
    }

    /// Clears pending state after an API call succeeds. `pending_tail.json` is removed by
    /// the next `commit`, after the clean `meta.json` is on disk: removing it here would
    /// leave a crash window with `meta.json` still pending, the tail gone, and a
    /// transcript matching `meta.transcript_sha`, so a later rollback would lose the tail.
    ///
    /// Phase 4 ordering requirement: persist with `commit(true, ...)`, never with
    /// `persist_meta` plus `save` by hand, so the accepted transcript reaches `last_good`
    /// and the tail is removed last.
    pub fn confirm_accepted(&mut self, meta: &mut Meta) -> Result<(), SessionError> {
        meta.set_edit_state(EditState::Clean);
        Ok(())
    }

    /// `start()` recovery. If valid `transcript.json` differs from both
    /// `meta.transcript_sha` and `last_good`, it is an unconfirmed edit: mark `meta` pending
    /// (keeping the first `prev_cache_anchors`), prune all anchors, merge `inflight.json`
    /// into `pending_tail.json`, and never touch `last_good`.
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
        let (Some(raw), Some(mut items)) = (raw, parsed) else {
            return self.restore_last_good(meta);
        };
        let sha = sha256_hex(&raw);
        // Pin any path image that was added just before the crash. The enriched items reach
        // disk with the caller's next `commit`.
        snapshot_path_images(&mut items, workdir, &self.images_dir, max_image_bytes);
        self.saved_bytes = Self::serialize_items(&items)?.len();
        self.items = items;
        self.transcript_sha = sha.clone();
        self.saved_len = self.items.len();
        self.tail_recorded = 0;
        self.disk_baseline = None;

        let last_good_items = read_item_file(&self.last_good_path).ok().flatten();

        if sha == meta.transcript_sha {
            if !meta.transcript_edit_pending {
                // Nothing is pending, so a tail left by an interrupted acceptance is stale.
                remove_if_exists(&self.pending_tail_path)?;
                return Ok(StartRecovery::Consistent);
            }
            // An acceptance interrupted after `last_good` was promoted leaves the old pending
            // metadata beside a transcript that already contains the tail. Reconcile it:
            // keeping it pending would make Stage 1 append the tail a second time. Existing
            // (pruned) anchors are kept.
            if last_good_items.as_ref() == Some(&self.items) && self.tail_represented()? {
                meta.set_edit_state(EditState::Clean);
                remove_if_exists(&self.pending_tail_path)?;
                return Ok(StartRecovery::Consistent);
            }
            // A crash while committing Stage 1 can leave the marker without the restored
            // transcript. Without `last_good + tail` on disk the retry has not happened.
            if meta.rollback_tried_with_tail
                && let Some(good) = &last_good_items
            {
                let expected = [good.clone(), self.read_pending_tail()?].concat();
                if !self.items.starts_with(&expected) {
                    meta.rollback_tried_with_tail = false;
                    meta.cache_anchors.clear();
                }
            }
            self.replay_missing_tail()?;
            return Ok(StartRecovery::Consistent);
        }
        // Compare structurally: a whitespace-only rewrite of an accepted transcript is not an edit.
        if last_good_items.as_ref() == Some(&self.items) {
            meta.transcript_sha = sha;
            if !meta.transcript_edit_pending || self.tail_represented()? {
                // Either nothing is pending, or the tail is already part of the accepted
                // transcript (an interrupted acceptance): the tail is stale.
                meta.set_edit_state(EditState::Clean);
                remove_if_exists(&self.pending_tail_path)?;
            }
            // Otherwise a pending edit stays pending: the file may be an external reversion
            // and the tail still holds side effects missing from the transcript.
            return Ok(StartRecovery::CommittedLastGood);
        }

        let was_pending = meta.transcript_edit_pending;
        // Growth is judged on one serialization basis for both sides.
        let grew_context = match &last_good_items {
            Some(good) => self.saved_bytes > Self::serialize_items(good)?.len(),
            None => was_pending && meta.edit_grew_context,
        };
        let prev_cache_anchors = if was_pending {
            meta.prev_cache_anchors.clone()
        } else {
            meta.cache_anchors.clone()
        };
        let tried_with_tail = was_pending && meta.rollback_tried_with_tail;
        meta.cache_anchors.clear();
        meta.transcript_sha = sha;
        meta.set_edit_state(EditState::Pending {
            grew_context,
            tried_with_tail,
            prev_cache_anchors,
        });
        if let Some(inflight) = self.read_inflight()? {
            // An existing tail is kept even when `!was_pending`: a crash right after
            // `load_if_edited` wrote a fresh tail looks identical to a stale one.
            let mut tail = self.read_pending_tail()?;
            let before = tail.len();
            // A crash after `pending_tail.json` was written leaves the same call in both files.
            for item in inflight {
                if !tail.contains(&item) {
                    tail.push(item);
                }
            }
            if tail.len() != before {
                self.write_pending_tail(&tail)?;
            }
            // `inflight.json` stays until the caller's `commit` has saved the merged items.
        }
        self.replay_missing_tail()?;
        Ok(StartRecovery::PendingEdit)
    }

    /// Appends tail entries the loaded transcript does not contain yet (a crash after
    /// `pending_tail.json` was renamed but before `transcript.json` was). Entries are matched
    /// as the longest leading run of the tail found contiguously in the transcript.
    /// True when every tail entry already appears in the loaded transcript, in order.
    fn tail_represented(&self) -> Result<bool, SessionError> {
        let tail = self.read_pending_tail()?;
        Ok(tail.is_empty() || self.items.windows(tail.len()).any(|w| w == tail.as_slice()))
    }

    fn replay_missing_tail(&mut self) -> Result<(), SessionError> {
        let tail = self.read_pending_tail()?;
        let disk_len = self.items.len();
        let found = (1..=tail.len())
            .rev()
            .find(|&k| self.items.windows(k).any(|w| w == &tail[..k]))
            .unwrap_or(0);
        if found < tail.len() {
            self.items.extend(tail[found..].iter().cloned());
            self.saved_len = disk_len;
            self.tail_recorded = self.items.len() - disk_len;
        }
        Ok(())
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

fn count_images(items: &[Value]) -> usize {
    fn walk(v: &Value) -> usize {
        match v {
            Value::Object(o) if is_image_block(o) => 1,
            Value::Object(o) => o.values().map(walk).sum(),
            Value::Array(a) => a.iter().map(walk).sum(),
            _ => 0,
        }
    }
    items.iter().map(walk).sum()
}

/// Length in characters of the JSON with every image block reduced to its type and path.
fn stripped_chars(items: &[Value]) -> u64 {
    fn strip(v: &Value) -> Value {
        match v {
            Value::Object(o) if is_image_block(o) => {
                let mut stub = Map::new();
                for key in ["type", "path"] {
                    if let Some(val) = o.get(key) {
                        stub.insert(key.into(), val.clone());
                    }
                }
                Value::Object(stub)
            }
            Value::Object(o) => {
                Value::Object(o.iter().map(|(k, v)| (k.clone(), strip(v))).collect())
            }
            Value::Array(a) => Value::Array(a.iter().map(strip).collect()),
            other => other.clone(),
        }
    }
    let stripped: Vec<Value> = items.iter().map(strip).collect();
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
    let scaled = if old_chars == 0 {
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

/// Collects image blocks (as maps) and non-image string leaves in document order.
fn flatten(items: &[Value]) -> (Vec<&Map<String, Value>>, Vec<&str>) {
    fn walk<'a>(v: &'a Value, images: &mut Vec<&'a Map<String, Value>>, texts: &mut Vec<&'a str>) {
        match v {
            Value::Object(o) if is_image_block(o) => images.push(o),
            Value::Object(o) => o.values().for_each(|v| walk(v, images, texts)),
            Value::Array(a) => a.iter().for_each(|v| walk(v, images, texts)),
            Value::String(s) => texts.push(s),
            _ => {}
        }
    }
    let (mut images, mut texts) = (Vec::new(), Vec::new());
    items.iter().for_each(|i| walk(i, &mut images, &mut texts));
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
