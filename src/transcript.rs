//! Editable transcript store with two-stage rollback.
//!
//! `TranscriptStore` owns `transcript.json` plus the files that make external edits safe:
//! `.state/transcript.last_good.json`, `.state/pending_tail.json`, and `.state/inflight.json`.
//! The model can rewrite `transcript.json` mid-turn. The store detects that, decides whether
//! it matters, keeps the turn's tail, and can roll back in two stages. The lifecycle is
//! modelled by `verification/tla/TranscriptLifecycle.tla`.
//!
//! # Crash safety
//!
//! Recovery never guesses which write was interrupted. It relies on three rules that every
//! write sequence below keeps:
//!
//! 1. **`meta.json` describes `transcript.json` only when `meta.transcript_sha` matches it**
//!    (its raw bytes, or its items in the canonical form every save writes, so a
//!    whitespace-only reformat still matches). The per-transcript facts in `meta.json`
//!    (`rollback_tried_with_tail`, `cache_anchors`) are trusted only then. While an edit is
//!    pending, [`TranscriptStore::commit`] persists `meta.json` with a blank
//!    `transcript_sha` before it replaces `transcript.json`, so a crash in between never
//!    pairs a new marker with the old transcript.
//! 2. **`last_good` changes only while `meta.json` is clean.** Acceptance writes the clean
//!    `meta.json` before it promotes `last_good`, so `last_good` never already contains a
//!    tail that `meta.json` still calls pending.
//! 3. **`pending_tail.json` says which of its items `transcript.json` still lacks.** It holds
//!    the turn's tail (`items`, for Stage 1), the items not yet saved to `transcript.json`
//!    (`unsaved`), and the SHA of the transcript that contains them (`transcript_sha`, set
//!    by `commit` just before it writes that transcript). It is only discarded once
//!    `meta.json` is clean and matches `transcript.json`; acceptance removes it before
//!    promoting `last_good`, so a leftover tail never duplicates entries of `last_good`.
//!    The one exception is Stage 2, which removes it before its clean save: a crash in
//!    between leaves a pending session with no tail, which rolls back to Stage 2 again.
//!
//! Write orders (each arrow is one atomic rename, each a [`CrashPoint`]):
//!
//! - clean save, `commit`: `transcript.json` → `last_good` (when `good`) → `meta.json`, then
//!   remove `pending_tail.json` and `inflight.json`.
//! - edit adoption, `load_if_edited` and `append_pending_tail`: `pending_tail.json` (untagged).
//! - pending save, `commit`: `pending_tail.json` (tagged) → `meta.json` (pending, blank SHA)
//!   → `transcript.json` → `meta.json` (new SHA), then remove `inflight.json`. When
//!   `meta.json` already names the new SHA, the blank `meta.json` goes before the tail.
//! - acceptance, `confirm_accepted`: a save unless the files already describe the items →
//!   `meta.json` (clean) → remove `pending_tail.json` → `last_good` (the accepted items).
//! - Stage 2, `rollback_pending`: remove `pending_tail.json`, then the caller's clean save.
//!
//! [`TranscriptStore::recover_on_start`] classifies what is on disk into the
//! `StartResume` branches of the TLA+ model and takes that branch's one action.

use std::io::ErrorKind;
use std::path::{Path, PathBuf};
use std::sync::Mutex;

use barehand_core::images::{parse_image_dimensions, sniff_image_mime};
use barehand_core::types::EditState;
use serde::{Deserialize, Serialize as _};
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
    /// After `.state/meta.json` is renamed into place.
    Meta,
    /// After `transcript.json` is renamed into place.
    Transcript,
    /// After `.state/transcript.last_good.json` is renamed into place.
    LastGood,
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

/// Which `StartResume` branch [`TranscriptStore::recover_on_start`] took. In every case the
/// recovered state is already saved when it returns, `self.items` matches `transcript.json`,
/// and `meta.transcript_edit_pending` says whether an edit is still unaccepted.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StartRecovery {
    /// `transcript.json` matches `meta.transcript_sha`, so `meta.json` is kept as it was.
    /// Items recorded only in `pending_tail.json` or `inflight.json` were appended.
    Consistent,
    /// `transcript.json` differs from `meta.transcript_sha` but equals `last_good` and
    /// nothing is outstanding: a save or Stage 2 finished writing it. The session is clean.
    CommittedLastGood,
    /// `transcript.json` differs from `meta.transcript_sha` and is not plain `last_good`: it
    /// is an unaccepted edit. The session is pending with `rollback_tried_with_tail` cleared
    /// and anchors pruned; `last_good` is untouched.
    PendingEdit,
    /// `transcript.json` was missing or unparsable; `last_good` was restored and the session
    /// is clean.
    RestoredLastGood,
}

/// On-disk form of `.state/pending_tail.json`.
#[derive(Debug, Deserialize)]
struct TailFile {
    /// The current edit's tail: what Stage 1 appends to `last_good`.
    items: Vec<Value>,
    /// Items not yet saved to `transcript.json` when this file was written.
    #[serde(default)]
    unsaved: Vec<Value>,
    /// SHA-256 of the `transcript.json` that contains `unsaved`, once `commit` writes it.
    #[serde(default)]
    transcript_sha: Option<String>,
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
    /// The pending edit's tail, mirrored in `pending_tail.json`.
    tail: Vec<Value>,
    /// How many of the unsaved items (`items[saved_len..]`) are already in `tail`.
    tail_recorded: usize,
    /// An adoption pinned snapshots that `transcript.json` does not hold yet, so its disk copy
    /// lacks `snapshot` fields that memory has.
    pins_unsaved: bool,
    /// Token estimate of the accepted transcript while an edit is pending.
    baseline_tokens: Option<u64>,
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
            tail: Vec::new(),
            tail_recorded: 0,
            pins_unsaved: false,
            baseline_tokens: None,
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
    /// installed a crash hook.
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
        let doc = json!({ "items": items });
        let mut out = Vec::new();
        let fmt = serde_json::ser::PrettyFormatter::with_indent(b" ");
        let mut ser = serde_json::Serializer::with_formatter(&mut out, fmt);
        doc.serialize(&mut ser)?;
        out.push(b'\n');
        Ok(out)
    }

    /// Writes `transcript.json` atomically and updates the saved-state bookkeeping, then
    /// promotes `last_good` through a second atomic write (never `fs::copy`) only when
    /// `good && !meta.transcript_edit_pending`. Use [`Self::commit`], which orders this
    /// against `meta.json`.
    pub fn save(&mut self, good: bool, meta: &Meta) -> Result<(), SessionError> {
        let bytes = Self::serialize_items(&self.items)?;
        self.write_transcript(&bytes)?;
        if good && !meta.transcript_edit_pending {
            write_bytes_atomic(&self.last_good_path, &bytes)?;
            self.checkpoint(CrashPoint::LastGood)?;
        }
        Ok(())
    }

    fn write_transcript(&mut self, bytes: &[u8]) -> Result<(), SessionError> {
        write_bytes_atomic(&self.path, bytes)?;
        self.checkpoint(CrashPoint::Transcript)?;
        self.transcript_sha = sha256_hex(bytes);
        self.saved_len = self.items.len();
        self.saved_bytes = bytes.len();
        self.tail_recorded = 0;
        self.pins_unsaved = false;
        Ok(())
    }

    /// Atomically writes `meta` to `meta_path` and reports [`CrashPoint::Meta`].
    pub fn persist_meta(&self, meta: &Meta, meta_path: &Path) -> Result<(), SessionError> {
        write_json_atomic(meta_path, meta)?;
        self.checkpoint(CrashPoint::Meta)
    }

    /// Saves `self.items` and `meta` in crash-safe order and clears `inflight.json`.
    ///
    /// While an edit is pending: `pending_tail.json` (with any turn output not yet in it, and
    /// the items `transcript.json` lacks) tagged with the SHA of the transcript about to be
    /// written, then `meta.json` marked pending with a blank `transcript_sha`, then
    /// `transcript.json`, then `meta.json` with the new SHA. The tail is replaced first, so
    /// the evidence the previous tail carried never outlives the `meta.json` it relied on;
    /// the blank SHA keeps the new markers untrusted until the transcript they describe lands.
    /// Otherwise: `transcript.json`, `last_good` when `good`, `meta.json`, and only then is
    /// `pending_tail.json` removed.
    pub fn commit(
        &mut self,
        good: bool,
        meta: &mut Meta,
        meta_path: &Path,
    ) -> Result<(), SessionError> {
        self.commit_with(good, meta, meta_path, None)
    }

    /// [`Self::commit`], with the tail's `unsaved` list given explicitly (recovery passes the
    /// entries it replayed onto the disk copy) instead of the items past `saved_len`.
    fn commit_with(
        &mut self,
        good: bool,
        meta: &mut Meta,
        meta_path: &Path,
        unsaved: Option<Vec<Value>>,
    ) -> Result<(), SessionError> {
        if meta.transcript_edit_pending {
            let bytes = Self::serialize_items(&self.items)?;
            let sha = sha256_hex(&bytes);
            // Turn output added since the tail was last written joins it, so Stage 1 keeps it.
            let saved = self.saved_len.min(self.items.len());
            let recorded = (saved + self.tail_recorded).min(self.items.len());
            let mut tail = self.tail.clone();
            tail.extend_from_slice(&self.items[recorded..]);
            let unsaved = unsaved.unwrap_or_else(|| self.items[saved..].to_vec());
            // When `meta.json` already names the target (an older save of the same content),
            // it is blanked before the tail, so it never vouches for the new tag before
            // `transcript.json` holds it. Otherwise the tail goes first.
            let blank_first = meta.transcript_sha == sha;
            if blank_first {
                meta.transcript_sha.clear();
                self.persist_meta(meta, meta_path)?;
            }
            self.write_tail(&tail, &unsaved, Some(&sha))?;
            self.tail = tail;
            self.tail_recorded = self.items.len() - saved;
            if !blank_first {
                meta.transcript_sha.clear();
                self.persist_meta(meta, meta_path)?;
            }
            self.write_transcript(&bytes)?;
            meta.transcript_sha = sha;
            self.persist_meta(meta, meta_path)?;
        } else {
            self.save(good, meta)?;
            meta.transcript_sha = self.transcript_sha.clone();
            self.persist_meta(meta, meta_path)?;
            remove_if_exists(&self.pending_tail_path)?;
            self.tail.clear();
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
        Ok(self.read_tail_file()?.map(|t| t.items).unwrap_or_default())
    }

    /// Reads `pending_tail.json`; `None` when absent or unparsable (corrupt, an older layout,
    /// or items that are not objects), which recovery treats as an empty tail. Other I/O
    /// errors are returned.
    fn read_tail_file(&self) -> Result<Option<TailFile>, SessionError> {
        match std::fs::read(&self.pending_tail_path) {
            Ok(raw) => Ok(serde_json::from_slice(&raw)
                .ok()
                .filter(|t: &TailFile| t.items.iter().chain(&t.unsaved).all(Value::is_object))),
            Err(e) if e.kind() == ErrorKind::NotFound => Ok(None),
            Err(e) => Err(e.into()),
        }
    }

    fn write_tail(
        &self,
        items: &[Value],
        unsaved: &[Value],
        transcript_sha: Option<&str>,
    ) -> Result<(), SessionError> {
        let doc = json!({
            "items": items,
            "unsaved": unsaved,
            "transcript_sha": transcript_sha,
        });
        let mut bytes = serde_json::to_vec_pretty(&doc)?;
        bytes.push(b'\n');
        write_bytes_atomic(&self.pending_tail_path, &bytes)?;
        self.checkpoint(CrashPoint::PendingTail)
    }

    /// Appends `item` to the transcript and to `pending_tail.json`, so a queued user
    /// message submitted while an edit is pending survives Stage 1 rollback. The caller
    /// still calls `commit` to persist `transcript.json`.
    pub fn append_pending_tail(&mut self, item: &Value) -> Result<(), SessionError> {
        // Record turn output not yet in the tail first, so `item` never lands after a gap.
        let start = (self.saved_len + self.tail_recorded).min(self.items.len());
        let mut tail = self.tail.clone();
        tail.extend(self.items[start..].iter().cloned());
        tail.push(item.clone());
        let mut unsaved = self.items[self.saved_len.min(self.items.len())..].to_vec();
        unsaved.push(item.clone());
        self.write_tail(&tail, &unsaved, None)?;
        self.tail = tail;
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
        let mut parsed = match parse_items(&raw) {
            Ok(items) => items,
            Err(error) => {
                self.transcript_sha = sha;
                return Ok(EditOutcome::Invalid { error });
            }
        };
        let saved_len = self.saved_len.min(self.items.len());
        let old_items = self.items[..saved_len].to_vec();
        // Until an adoption is saved its disk copy lacks the pinned `snapshot` fields, so they
        // are ignored then. Once saved, removing a `snapshot` is a deliberate retry.
        let (prefix, suffix) = common_ends(&old_items, &parsed, self.pins_unsaved);
        if prefix == old_items.len() && prefix == parsed.len() {
            self.transcript_sha = sha;
            return Ok(EditOutcome::NoOpReformat);
        }
        // Unchanged items at either end keep their in-memory form and pinned snapshots; only
        // the changed middle is snapshotted from live files.
        let (old_len, new_len) = (old_items.len(), parsed.len());
        parsed[..prefix].clone_from_slice(&old_items[..prefix]);
        parsed[new_len - suffix..].clone_from_slice(&old_items[old_len - suffix..]);
        snapshot_path_images(&mut parsed, workdir, &self.images_dir, max_image_bytes);
        let first_changed_idx = prefix;

        let was_pending = meta.transcript_edit_pending;
        let unsaved = self.items[saved_len..].to_vec();
        let tail = if was_pending {
            let mut tail = self.tail.clone();
            tail.extend_from_slice(&unsaved[self.tail_recorded.min(unsaved.len())..]);
            tail
        } else {
            unsaved.clone()
        };
        let prev_cache_anchors = if was_pending {
            meta.prev_cache_anchors.clone()
        } else {
            meta.cache_anchors.clone()
        };

        let bytes_after = Self::serialize_items(&parsed)?.len();
        let tokens_before = self.context_est;
        let tokens_after_est = tokens_before.map(|prior| scale_tokens(prior, &old_items, &parsed));
        // While an earlier edit is unconfirmed, growth is judged against the accepted
        // transcript, so a shrink below it clears the flag. Token estimates win when an
        // accepted baseline exists; serialized bytes are the fallback.
        let accepted_tokens = if was_pending {
            self.baseline_tokens
        } else {
            tokens_before
        };
        let grew_context = match (accepted_tokens, tokens_after_est) {
            (Some(before), Some(after)) => after > before,
            _ if was_pending => match read_item_file(&self.last_good_path)? {
                Some(good) => bytes_after > Self::serialize_items(&good)?.len(),
                None => bytes_after > self.saved_bytes,
            },
            _ => bytes_after > self.saved_bytes,
        };
        let images_before = count_images(&old_items);
        let images_after = count_images(&parsed);
        let viewed = (when != "between turns")
            .then(|| viewed_images(&old_items, &parsed, &self.images_dir, max_image_bytes))
            .flatten();

        // Last fallible step; nothing in memory or `meta` has changed yet.
        self.write_tail(&tail, &unsaved, None)?;

        let new_items = parsed.clone();
        self.tail = tail;
        self.saved_bytes = bytes_after;
        self.saved_len = parsed.len();
        self.items = parsed;
        self.items.extend_from_slice(&unsaved);
        self.tail_recorded = unsaved.len();
        self.pins_unsaved = true;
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
            tail_kept: unsaved.len(),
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
    /// `rollback_tried_with_tail`. Stage 2 restores bare `last_good`, clears all pending
    /// state, and removes `pending_tail.json`. Does nothing (returns `false`) when no edit is
    /// pending. Persist the result with `commit(false, ...)`.
    ///
    /// Stage 2 removes the tail before the commit: a crash in between leaves a pending
    /// session with no tail, which rolls back to Stage 2 again.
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
        let stage1 = !meta.rollback_tried_with_tail && !self.tail.is_empty();
        // Recorded entries `transcript.json` still lacks (a queued message) end the tail.
        let recorded_unsaved = self
            .tail_recorded
            .min(self.items.len().saturating_sub(self.saved_len))
            .min(self.tail.len());
        let unsaved = if stage1 {
            meta.rollback_tried_with_tail = true;
            self.items = [good, self.tail.clone()].concat();
            recorded_unsaved
        } else {
            remove_if_exists(&self.pending_tail_path)?;
            self.tail.clear();
            self.baseline_tokens = None;
            self.items = good;
            meta.set_edit_state(EditState::Clean);
            0
        };
        // They stay unsaved until the restoration is written, so a crash before that still
        // replays them onto the old file.
        self.saved_len = self.items.len() - unsaved;
        self.tail_recorded = unsaved;
        Ok(stage1)
    }

    /// Records that the API accepted `self.items` (call it before appending the response).
    /// The items are first saved with `commit` (pending while an edit is pending) unless
    /// `transcript.json` and `meta.json` already describe them; then the clean `meta.json`
    /// is persisted, `pending_tail.json` removed, and the accepted items promoted to
    /// `last_good`. `transcript.json` is not rewritten once `meta.json` is clean, so every
    /// crash point leaves either the pending edit or the accepted, consistent transcript.
    pub fn confirm_accepted(
        &mut self,
        meta: &mut Meta,
        meta_path: &Path,
    ) -> Result<(), SessionError> {
        let described = sha256_hex(&Self::serialize_items(&self.items)?) == meta.transcript_sha;
        if meta.transcript_edit_pending || !described {
            self.commit(false, meta, meta_path)?;
        }
        self.baseline_tokens = None;
        meta.set_edit_state(EditState::Clean);
        self.persist_meta(meta, meta_path)?;
        remove_if_exists(&self.pending_tail_path)?;
        self.tail.clear();
        write_bytes_atomic(&self.last_good_path, &Self::serialize_items(&self.items)?)?;
        self.checkpoint(CrashPoint::LastGood)
    }

    /// `start()` recovery: classifies the files on disk into one of the `StartResume`
    /// branches of `TranscriptLifecycle.tla`, takes that branch's action, merges
    /// `inflight.json`, snapshots path images, and saves the result with `commit(false)`.
    ///
    /// - `transcript.json` missing or unparsable: restore `last_good`, clean.
    /// - `transcript.json` matches `meta.transcript_sha`: keep `meta.json`.
    /// - otherwise, if it equals `last_good`: clean, unless a pending tail is outstanding, in
    ///   which case the tail is appended after it (as Stage 1 would) and the edit stays
    ///   pending.
    /// - otherwise it is an unaccepted edit: pending, with the first `prev_cache_anchors`
    ///   kept, all anchors pruned, and `rollback_tried_with_tail` cleared.
    ///
    /// `pending_tail.json` is outstanding unless `meta.json` is clean and matches the
    /// transcript. Its `unsaved` items are appended unless `transcript.json` or `meta.json`
    /// already carries the SHA it was tagged with. The `inflight.json` items replace every
    /// copy carrying their provider call IDs, in execution order, in the live transcript
    /// and, while pending, in the tail (except calls `last_good` already holds). `last_good` is never written here;
    /// Phase 4 promotes it after repairing tool pairs.
    pub fn recover_on_start(
        &mut self,
        meta: &mut Meta,
        meta_path: &Path,
        workdir: &Path,
        max_image_bytes: usize,
    ) -> Result<StartRecovery, SessionError> {
        let last_good = read_item_file(&self.last_good_path)?;
        let tail_file = self.read_tail_file()?;
        let inflight = self.read_inflight()?.unwrap_or_default();
        let disk = match std::fs::read(&self.path) {
            Ok(raw) => parse_items(&raw)
                .ok()
                .map(|items| (sha256_hex(&raw), items)),
            Err(e) if e.kind() == ErrorKind::NotFound => None,
            Err(e) => return Err(e.into()),
        };

        let mut tail = Vec::new();
        let mut replayed = Vec::new();
        let (outcome, mut live, disk_len) = match disk {
            None => {
                let good = last_good.clone().ok_or_else(|| {
                    SessionError::Io(std::io::Error::new(
                        ErrorKind::NotFound,
                        "transcript.json is unusable and transcript.last_good.json is missing",
                    ))
                })?;
                // The pruned anchors stay: they are valid for `last_good` too.
                meta.set_edit_state(EditState::Clean);
                (StartRecovery::RestoredLastGood, good, 0)
            }
            Some((sha, mut live)) => {
                let disk_len = live.len();
                // Commits hash the canonical serialization, so a whitespace-only reformat of
                // a committed file still matches what `meta.json` or the tail recorded.
                let canon = sha256_hex(&Self::serialize_items(&live)?);
                let trusted = sha == meta.transcript_sha || canon == meta.transcript_sha;
                let at_last_good = last_good.as_ref() == Some(&live);
                let current = tail_file.filter(|_| meta.transcript_edit_pending || !trusted);
                if let Some(t) = current {
                    let tag = t.transcript_sha.as_deref();
                    // The commit that tagged the tail wrote this very file.
                    let wrote_this = tag == Some(sha.as_str()) || tag == Some(canon.as_str());
                    let saved = wrote_this || tag == Some(meta.transcript_sha.as_str());
                    if !trusted && at_last_good && !wrote_this {
                        // A revert to `last_good`: the tail comes back, as Stage 1 would.
                        replayed = t.items.clone();
                    } else if !saved {
                        replayed = t.unsaved;
                    }
                    live.extend_from_slice(&replayed);
                    tail = t.items;
                }
                let outcome = if trusted {
                    StartRecovery::Consistent
                } else if last_good.as_ref() == Some(&live) {
                    meta.set_edit_state(EditState::Clean);
                    StartRecovery::CommittedLastGood
                } else {
                    let was_pending = meta.transcript_edit_pending;
                    let grew_context = match &last_good {
                        Some(good) => {
                            Self::serialize_items(&live)?.len() > Self::serialize_items(good)?.len()
                        }
                        None => was_pending && meta.edit_grew_context,
                    };
                    let prev_cache_anchors = if was_pending {
                        meta.prev_cache_anchors.clone()
                    } else {
                        meta.cache_anchors.clone()
                    };
                    meta.cache_anchors.clear();
                    meta.set_edit_state(EditState::Pending {
                        grew_context,
                        tried_with_tail: false,
                        prev_cache_anchors,
                    });
                    StartRecovery::PendingEdit
                };
                (outcome, live, disk_len)
            }
        };

        let pending = meta.transcript_edit_pending;
        if !pending {
            tail.clear();
        }
        merge_inflight(&mut live, &inflight);
        if pending {
            // Calls `last_good` already holds stay out of the tail, or Stage 1 repeats them.
            let good = last_good.as_deref().unwrap_or_default();
            let fresh: Vec<Value> = inflight
                .iter()
                .filter(|call| !good.iter().any(|i| same_call(i, call)))
                .cloned()
                .collect();
            merge_inflight(&mut tail, &fresh);
        }
        snapshot_path_images(&mut live, workdir, &self.images_dir, max_image_bytes);

        self.items = live;
        self.saved_len = disk_len.min(self.items.len());
        self.tail = tail;
        // Everything past the disk copy is already in the tail (or not part of the edit).
        self.tail_recorded = self.items.len() - self.saved_len;
        self.context_est = None;
        // Growth of a later edit is judged against the accepted transcript.
        self.baseline_tokens = pending
            .then(|| last_good.as_deref().map(estimate_items_tokens))
            .flatten();
        // Until the transcript is rewritten, only the replayed entries are missing from it; a
        // crash before then replays them again and redoes the merge from `inflight.json`.
        self.commit_with(false, meta, meta_path, Some(replayed))?;
        Ok(outcome)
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

/// Provider tool-call IDs carried by an item: Responses `function_call.call_id`, Anthropic
/// `tool_use.id` in message content, and Chat `tool_calls[].id`.
fn call_ids(item: &Value) -> Vec<&str> {
    fn one<'a>(v: &'a Value, out: &mut Vec<&'a str>) {
        let key = match v.get("type").and_then(Value::as_str) {
            Some("function_call") => "call_id",
            Some("tool_use" | "function") => "id",
            _ => return,
        };
        out.extend(v.get(key).and_then(Value::as_str));
    }
    let mut out = Vec::new();
    one(item, &mut out);
    for key in ["content", "tool_calls"] {
        for block in item
            .get(key)
            .and_then(Value::as_array)
            .into_iter()
            .flatten()
        {
            one(block, &mut out);
        }
    }
    out
}

/// Whether `item` is `call` or carries one of its provider call IDs.
fn same_call(item: &Value, call: &Value) -> bool {
    let ids = call_ids(call);
    item == call || call_ids(item).iter().any(|id| ids.contains(id))
}

/// Puts the executed in-flight items into `items`, in execution order and once each: every
/// copy (one carrying any of their call IDs, or an equal item next to such a copy) is removed, and the executed
/// items go where the first copy was, else at the end. A copy that also carries other calls
/// keeps them and loses only the in-flight blocks.
fn merge_inflight(items: &mut Vec<Value>, inflight: &[Value]) {
    if inflight.is_empty() {
        return;
    }
    let ids: Vec<&str> = inflight.iter().flat_map(call_ids).collect();
    let carries = |item: &Value| call_ids(item).iter().any(|id| ids.contains(id));
    // An equal item counts as a copy only from just before the first call copy on (a
    // replayed run), never an older message that happens to match.
    let lead = inflight
        .iter()
        .position(|i| !call_ids(i).is_empty())
        .unwrap_or(inflight.len());
    let from = match items.iter().position(carries) {
        Some(p) => p.saturating_sub(lead),
        // With no call IDs to go by, equality is the only identity.
        None if ids.is_empty() => 0,
        None => usize::MAX,
    };
    let mut at = None;
    let mut kept = Vec::with_capacity(items.len() + inflight.len());
    for (idx, mut item) in std::mem::take(items).into_iter().enumerate() {
        let own = call_ids(&item);
        let copy =
            (idx >= from && inflight.contains(&item)) || own.iter().any(|id| ids.contains(id));
        let other_calls = own.iter().any(|id| !ids.contains(id));
        if !copy {
            kept.push(item);
            continue;
        }
        at.get_or_insert(kept.len());
        if other_calls {
            for key in ["content", "tool_calls"] {
                if let Some(Value::Array(blocks)) = item.get_mut(key) {
                    blocks.retain(|b| !call_ids(b).iter().any(|id| ids.contains(id)));
                }
            }
            kept.push(item);
        }
    }
    let at = at.unwrap_or(kept.len());
    kept.splice(at..at, inflight.iter().cloned());
    *items = kept;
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

/// Removes `path` if present and makes the removal durable, as `write_bytes_atomic` does for
/// a rename (Stage 2 relies on the tail staying gone).
fn remove_if_exists(path: &Path) -> Result<(), SessionError> {
    match std::fs::remove_file(path) {
        Ok(()) => {
            #[cfg(unix)]
            if let Some(parent) = path.parent().filter(|p| !p.as_os_str().is_empty()) {
                std::fs::File::open(parent)?.sync_all()?;
            }
            Ok(())
        }
        Err(e) if e.kind() == ErrorKind::NotFound => Ok(()),
        Err(e) => Err(e.into()),
    }
}

/// Lengths of the common prefix and common suffix of `old` and `new`, where two items match
/// when they are equal (optionally ignoring harness-owned `snapshot` fields). The prefix length is
/// the first changed index (a pure append or truncation differs at the shorter length).
fn common_ends(old: &[Value], new: &[Value], ignore_snapshots: bool) -> (usize, usize) {
    let same = |a: &Value, b: &Value| {
        a == b || (ignore_snapshots && without_snapshots(a) == without_snapshots(b))
    };
    let max = old.len().min(new.len());
    let prefix = (0..max).find(|&i| !same(&old[i], &new[i])).unwrap_or(max);
    let suffix = (0..max - prefix)
        .find(|&j| !same(&old[old.len() - 1 - j], &new[new.len() - 1 - j]))
        .unwrap_or(max - prefix);
    (prefix, suffix)
}

/// Copy of `item` with the `snapshot` field removed from every image block.
fn without_snapshots(item: &Value) -> Value {
    strip_item(item, &|block| {
        let mut block = block.clone();
        block.remove("snapshot");
        Value::Object(block)
    })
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

/// A string leaf, flagged `true` when it is wrapper metadata (`role` or `type`).
type Leaf = (bool, String);

/// Collects image blocks (as maps) and the string leaves of everything else, in document order.
fn flatten(items: &[Value]) -> (Vec<&Map<String, Value>>, Vec<Leaf>) {
    fn strings(v: &Value, wrapper: bool, out: &mut Vec<Leaf>) {
        match v {
            Value::Object(o) => o
                .iter()
                .for_each(|(k, v)| strings(v, matches!(k.as_str(), "role" | "type"), out)),
            Value::Array(a) => a.iter().for_each(|v| strings(v, wrapper, out)),
            Value::String(s) => out.push((wrapper, s.clone())),
            _ => {}
        }
    }
    let images = items.iter().flat_map(image_blocks).collect();
    let mut texts = Vec::new();
    for item in items {
        strings(&strip_item(item, &|_| Value::Null), false, &mut texts);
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

    // Every old string must still be present; the rest is new wrappers and label text.
    let mut unmatched = counts(new_texts.into_iter());
    for text in &old_texts {
        if !take(&mut unmatched, text) {
            return None;
        }
    }
    let added: usize = unmatched
        .iter()
        .filter(|((wrapper, _), _)| !wrapper)
        .map(|((_, t), n)| t.chars().count() * n)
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
    let Some((digest, file)) = snapshot_file(snapshot, images_dir) else {
        info.error = Some("malformed snapshot".into());
        return info;
    };
    match read_snapshot_capped(&file, max_bytes) {
        Ok(bytes) if sha256_hex(&bytes) != digest => {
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
    let mut options = std::fs::OpenOptions::new();
    options.read(true);
    // Never follow a symlink or block on a FIFO swapped in after any earlier check; the
    // opened handle itself is then validated.
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        options.custom_flags(libc::O_NOFOLLOW | libc::O_NONBLOCK);
    }
    #[cfg(not(unix))]
    if std::fs::symlink_metadata(file)?.is_symlink() {
        return Err(std::io::Error::other(
            "not a regular file within the size cap",
        ));
    }
    let handle = options.open(file)?;
    let meta = handle.metadata()?;
    if !meta.is_file() || meta.len() > cap {
        return Err(std::io::Error::other(
            "not a regular file within the size cap",
        ));
    }
    let mut bytes = Vec::new();
    handle.take(cap.saturating_add(1)).read_to_end(&mut bytes)?;
    if bytes.len() as u64 > cap {
        return Err(std::io::Error::other("file grew past the size cap"));
    }
    Ok(bytes)
}
