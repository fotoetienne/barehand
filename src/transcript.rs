//! Editable transcript store with two-stage rollback.
//!
//! `TranscriptStore` owns `transcript.json` plus `.state/transcript.last_good.json` (the last
//! transcript the model API accepted) and `.state/inflight.json` (the tool calls of a batch
//! in progress). The model can rewrite `transcript.json` mid-turn. The store detects that,
//! decides whether it matters, keeps the turn's tail in memory, and can roll back in two
//! stages. The lifecycle is modelled by `verification/tla/TranscriptLifecycle.tla`.
//!
//! # Crash safety
//!
//! Recovery never guesses which write was interrupted. Two rules hold across every write:
//!
//! 1. **`meta.json` describes `transcript.json` only when `meta.transcript_sha` matches it**
//!    (its raw bytes, or its items in the canonical form every save writes, so a
//!    whitespace-only reformat still matches). The per-transcript facts in `meta.json`
//!    (`rollback_tried_with_tail`, `cache_anchors`) are trusted only then. While an edit is
//!    pending, [`TranscriptStore::commit`] persists `meta.json` with a blank
//!    `transcript_sha` before it replaces `transcript.json`, so a crash in between never
//!    pairs a new marker with the old transcript.
//! 2. **`last_good` only ever holds a transcript the API accepted**, and it is replaced by
//!    atomic rename, never rewritten in place.
//!
//! Write orders (each arrow is one atomic rename, each a [`CrashPoint`]):
//!
//! - clean save, `commit`: `transcript.json` → `last_good` (when `good`) → `meta.json`, then
//!   remove `inflight.json`.
//! - pending save, `commit`: `meta.json` (pending, blank SHA) → `transcript.json` →
//!   `meta.json` (new SHA), then remove `inflight.json`.
//! - acceptance, `confirm_accepted`: a clean save that promotes `last_good`. If an edit was
//!   pending, a clean `meta.json` with a blank SHA goes between `transcript.json` and
//!   `last_good`, so `last_good` does not change while `meta.json` on disk is pending (a
//!   pending `meta.json` would otherwise carry `prev_cache_anchors` for the old `last_good`).
//!   After a rollback or an undone compaction that could not be saved, it can: the new
//!   `last_good` then begins with the restored history, which these anchors fit.
//!
//!   In all of these, `transcript.json` is compared right before it is replaced with what this
//!   store last read or wrote. An edit found then is copied to `replaced_edit.<hash>.json`, and
//!   the save goes on. Only one made between that comparison and the rename is lost.
//!   If a write fails and the process goes on, `Meta` describes the file that is there: the new one
//!   from the rename on, else [`TranscriptStore::persist_meta`] saves what was known about the old
//!   one. So neither the next start nor `Session::sync` takes this store's own files for those of
//!   someone else.
//! - provider switch, `switch_api`: `switch_undo.json` → `prompt.md` (when switched by the
//!   agent) → `transcript.json` → `last_good` → `meta.json`, then remove `switch_undo.json`.
//!   While that record exists the switch did not happen, and recovery restores the original
//!   files from it, after saving an edit of `transcript.json` as `switch_edit.<hash>.json`.
//!   After a switch, an edit in the old provider's format is saved as `stale_edit.<hash>.json`
//!   and replaced by the history of the session.
//!   `transcript.json` is compared right before it is replaced: an edit made since the original
//!   was read for the record fails the switch, and is set aside like that.
//!   The record and `prompt.md` have no [`CrashPoint`], and nor has the undo.
//!
//! The pending edit's tail (the turn's output and queued input that Stage 1 restores after
//! `last_good`) lives only in memory. Before any edit it already collects every item this
//! process saved since the last accepted transcript, so an edit adopted later rolls back to
//! those items too. Adopting another process's turn ([`TranscriptStore::adopt_disk_transcript`])
//! empties it, and so does a restart, so a rejected edit after a restart rolls back to
//! `last_good` plus only what that restart's own recovery added (through
//! [`TranscriptStore::append_pending_tail`]). The store itself does not merge `inflight.json`:
//! recovery returns the calls it records, and `Agent::start` then merges those the transcript
//! lacks into the transcript and the tail, with their synthetic results and a harness note
//! telling the model they may have run. The tail keeps them until a request is accepted, also
//! when no edit is pending, so a rejected edit rolls back to `last_good` plus them (Stage 1),
//! not to bare `last_good`. A batch that `last_good` already ends with, results included, is
//! neither merged nor reported as lost; if an edit removed some of its results, the note says
//! instead that those calls finished. The file stays until the caller's next commit, which
//! saves any note.
//!
//! [`TranscriptStore::recover_on_start`] classifies what is on disk into the
//! `StartResume` branches of the TLA+ model and takes that branch's one action.

use std::io::ErrorKind;
use std::path::{Path, PathBuf};
use std::sync::Mutex;

use barehand_core::cache_points::prune_cache_anchors;
use barehand_core::images::{parse_image_dimensions, sniff_image_mime};
use barehand_core::types::{EditState, TranscriptIdx};
use serde::Serialize;
use std::collections::BTreeMap;

use serde_json::{Map, Value};

use crate::config::{Meta, PendingPrompt, ProviderKind, ProviderSettings};
use crate::images::{snapshot_file, snapshot_path_images};
use crate::providers::convert::{convert, foreign_item, unconvertible};
use crate::session::{
    MetaSave, SessionError, replace_file_if, sha256_hex, sync_replaced, write_bytes_atomic,
    write_meta_as,
};
use crate::switch_undo::{self, EditKind, FileUndo, SwitchUndo, set_edit_aside};

/// Fixed token estimate for one image block.
pub const IMAGE_TOKEN_ESTIMATE: u64 = 1500;
/// Rough characters per token for image-stripped JSON.
pub(crate) const CHARS_PER_TOKEN: u64 = 4;
/// How many edits one save copies before it gives up, see [`TranscriptStore::write_transcript`].
const MAX_REPLACED_EDITS: usize = 5;
/// Maximum text added alongside a new image for the edit to still count as a view.
const VIEW_LABEL_CHARS: usize = 400;

/// Atomic renames a crash can fall between, in the order a turn performs them.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum CrashPoint {
    /// After `.state/inflight.json` is renamed into place.
    Inflight,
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
    /// The file was in the format of the provider used before a switch. It was saved as
    /// `saved_as`, and `transcript.json` holds the history of the session again.
    SetAside {
        error: String,
        saved_as: PathBuf,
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
    /// `transcript.json` matches `meta.transcript_sha`, or this store wrote it itself before an
    /// earlier start failed, so the metadata is kept as it was.
    Consistent,
    /// `transcript.json` differs from `meta.transcript_sha` but equals `last_good`: a save
    /// or Stage 2 finished writing it. The session is clean.
    CommittedLastGood,
    /// `transcript.json` differs from `meta.transcript_sha` and from `last_good`: it is an
    /// unaccepted edit. The session is pending with `rollback_tried_with_tail` cleared and
    /// anchors pruned; `last_good` is untouched.
    PendingEdit,
    /// `transcript.json` was missing, unparsable, or in the format of the provider used before
    /// a switch, and then saved in a file of its own; `last_good` was restored and the session
    /// is clean.
    RestoredLastGood,
}

/// What [`TranscriptStore::recover_on_start`] found.
#[derive(Debug, Clone, PartialEq)]
pub struct Recovered {
    pub branch: StartRecovery,
    /// The items of `inflight.json`: tool calls of a batch the previous process started and
    /// may not have finished. The store does not merge them into the transcript;
    /// `Agent::start` merges the items the transcript lacks into the transcript and the
    /// pending tail and adds a harness note telling the model these commands may have run.
    pub interrupted: Vec<Value>,
}

/// The history of this process, as far as it matters for `transcript.json`.
#[derive(Debug, Clone, PartialEq)]
pub struct OwnHistory {
    /// The part that is in the file.
    pub saved: Vec<Value>,
    /// The items after that, which could not be saved.
    pub unsaved: Vec<Value>,
}

type CrashHook = Box<dyn FnMut(CrashPoint) -> bool + Send>;

/// What [`TranscriptStore::undo_compaction`] brings back.
#[derive(Clone)]
struct BeforeCompaction {
    items: Vec<Value>,
    /// How much of the tail these items include.
    tail_len: usize,
    pending: bool,
    grew_context: bool,
    tried_with_tail: bool,
    cache_anchors: Vec<usize>,
    prev_cache_anchors: Vec<usize>,
    baseline_tokens: Option<u64>,
}

/// What [`TranscriptStore::replace_items`] changed.
struct Replaced {
    items: Vec<Value>,
    meta: Meta,
    saved_len: usize,
    origin: UnsavedOrigin,
    baseline_tokens: Option<u64>,
    context_est: Option<u64>,
    earlier: Option<BeforeCompaction>,
}

/// Where the items that `transcript.json` lacks have been before. An equal item says nothing about
/// that, since a message can be repeated.
#[derive(Debug, Clone, Default)]
struct UnsavedOrigin {
    /// The history from before a compaction that is not saved yet. The file is still about this
    /// one, so it lacks these unsaved items and, after them, those added since.
    before_compaction: Option<OwnHistory>,
    /// How many were accepted while someone edited the file: the first ones.
    accepted: usize,
    /// How many of those `last_good` ends with. It has none from before a compaction, and a repair
    /// of the history does not change it.
    in_last_good: usize,
    /// The number of items and the hash of that `last_good`.
    last_good: Option<(usize, String)>,
}

impl UnsavedOrigin {
    /// The number of unsaved items that a compaction replaced.
    fn compacted(&self) -> usize {
        let before = self.before_compaction.as_ref();
        before.map_or(0, |history| history.unsaved.len())
    }

    /// Whether `items` begin with that `last_good`, as they do after a rollback.
    fn is_restored_in(&self, items: &[Value]) -> Result<bool, SessionError> {
        let Some((len, sha)) = &self.last_good else {
            return Ok(false);
        };
        let Some(first) = items.get(..*len) else {
            return Ok(false);
        };
        Ok(sha256_hex(&TranscriptStore::serialize_items(first)?) == *sha)
    }
}

/// A write of `transcript.json` whose rename failed, which does not prove that it did not take
/// place: a network file system can lose the reply.
struct UnclearWrite {
    /// The hash and the length of what was written.
    sha: String,
    len: usize,
    /// The items that `transcript.json` lacks if it did not take place.
    unsaved: Vec<Value>,
    /// What `meta.json` has to say about the file if it did.
    facts: Option<FileFacts>,
}

/// The part of [`Meta`] that is about one version of `transcript.json`.
struct FileFacts {
    sha: String,
    edit: EditState,
    cache_anchors: Vec<usize>,
}

impl FileFacts {
    fn of(meta: &Meta, sha: String) -> Self {
        Self {
            sha,
            edit: meta.edit_state(),
            cache_anchors: meta.cache_anchors.clone(),
        }
    }

    fn put_into(&self, meta: &mut Meta) {
        meta.transcript_sha.clone_from(&self.sha);
        meta.set_edit_state(self.edit.clone());
        meta.cache_anchors.clone_from(&self.cache_anchors);
    }
}

pub struct TranscriptStore {
    pub path: PathBuf,
    pub last_good_path: PathBuf,
    /// `.state/inflight.json`, written atomically before spawning bash.
    pub inflight_path: PathBuf,
    /// `.state/images/` for immutable `<sha256>.<ext>` snapshots.
    pub images_dir: PathBuf,
    pub items: Vec<Value>,
    pub transcript_sha: String,
    pub saved_len: usize,
    pub saved_bytes: usize,
    pub context_est: Option<u64>,
    /// The pending edit's tail: what Stage 1 appends to `last_good`. Memory only. Without a
    /// pending edit it holds what this process saved (or added by crash recovery) since the
    /// last accepted transcript, for an edit adopted before the next acceptance.
    tail: Vec<Value>,
    /// How many of the unsaved items (`items[saved_len..]`) are already in `tail`, or in
    /// `last_good` when an acceptance left an edit made during the request on disk.
    tail_recorded: usize,
    /// Of the unsaved items, and of those a compaction replaced.
    origin: UnsavedOrigin,
    /// Until a request with the compacted history is accepted. Memory only, like the tail.
    before_compaction: Option<BeforeCompaction>,
    /// An adoption pinned snapshots that `transcript.json` does not hold yet, so its disk copy
    /// lacks `snapshot` fields that memory has.
    pins_unsaved: bool,
    /// Token estimate of the accepted transcript while an edit is pending.
    baseline_tokens: Option<u64>,
    /// A provider switch still to be undone, and the path of `meta.json`. The history files
    /// are not used until that is done. Also on disk, as `.state/switch_undo.json`.
    unfinished_switch: Option<(SwitchUndo, PathBuf)>,
    /// Hashes of what `transcript.json` may hold without that being an edit that a save has to
    /// keep: what this store last read, copied or wrote there. There are two while it is not known
    /// whether a write took place, and none once something else was seen there that was not
    /// loaded. Not always `transcript_sha`, which stays as it was when an edit is copied or set
    /// aside.
    on_disk: Vec<String>,
    /// Until the file shows whether it took place.
    unclear_write: Option<UnclearWrite>,
    /// What `meta.json` has to say about the last `transcript.json` that was saved. Only used while
    /// `Meta` is ahead of that file, and so has a blank `transcript_sha`.
    saved_facts: Option<FileFacts>,
    /// The saves that `meta.json` may be from, unless another process has saved it. There are
    /// several after a failed write, since that may have taken place.
    meta_saves: Vec<MetaSave>,
    /// The branch of a recovery that replaced `transcript.json`, but could not be saved completely.
    /// The caller only got the error, so the next attempt has to report that branch.
    unreported_recovery: Option<StartRecovery>,
    crash_hook: Mutex<Option<CrashHook>>,
}

impl TranscriptStore {
    /// An empty store rooted at `session_dir` (`transcript.json` plus `.state/`).
    pub fn new(session_dir: &Path) -> Self {
        let state = session_dir.join(".state");
        Self {
            path: session_dir.join("transcript.json"),
            last_good_path: state.join("transcript.last_good.json"),
            inflight_path: state.join("inflight.json"),
            images_dir: state.join("images"),
            items: Vec::new(),
            transcript_sha: String::new(),
            saved_len: 0,
            saved_bytes: 0,
            context_est: None,
            tail: Vec::new(),
            tail_recorded: 0,
            origin: UnsavedOrigin::default(),
            before_compaction: None,
            pins_unsaved: false,
            baseline_tokens: None,
            unfinished_switch: None,
            on_disk: Vec::new(),
            unclear_write: None,
            saved_facts: None,
            meta_saves: Vec::new(),
            unreported_recovery: None,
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
        // Borrowed, so the transcript is not deep-copied into a new `Value` first.
        #[derive(Serialize)]
        struct Doc<'a> {
            items: &'a [Value],
        }
        let doc = Doc { items };
        let mut out = Vec::new();
        let fmt = serde_json::ser::PrettyFormatter::with_indent(b" ");
        let mut ser = serde_json::Serializer::with_formatter(&mut out, fmt);
        doc.serialize(&mut ser)?;
        out.push(b'\n');
        Ok(out)
    }

    /// Replaces `transcript.json` with `bytes`, which have the hash `sha`. An edit that was not
    /// loaded is copied first, see [`EditKind::Replaced`]: a save can happen where it cannot be
    /// adopted. Fails, and leaves the file as it is, if another program keeps changing it.
    fn write_transcript(&mut self, bytes: &[u8], sha: &str) -> Result<(), SessionError> {
        // Neither the copy of an edit nor what is about to be written has to be kept.
        let mut kept = vec![sha.to_string()];
        let mut copies = 0;
        loop {
            let mut edit = None;
            let written = self.replace_transcript(bytes, sha, |store| {
                edit = store.edit_to_keep(&kept)?;
                Ok(edit.is_none())
            })?;
            if written {
                return Ok(());
            }
            // Compared again after the copy, which takes a while.
            if let Some(raw) = edit {
                if copies == MAX_REPLACED_EDITS {
                    return Err(SessionError::Io(std::io::Error::other(
                        "another program keeps changing transcript.json, so it was not saved",
                    )));
                }
                copies += 1;
                self.set_edit_aside(EditKind::Replaced, &raw)?;
                kept.push(sha256_hex(&raw));
            }
        }
    }

    /// Replaces `transcript.json` with `bytes`, the serialized `self.items` with the hash `sha`, if
    /// `unedited` says right before that it may. Returns whether it did.
    ///
    /// From the rename on, `self.items` count as saved, also if this fails after it: the file is
    /// this store's own then, and whatever someone else puts there is an edit of `bytes`.
    fn replace_transcript(
        &mut self,
        bytes: &[u8],
        sha: &str,
        unedited: impl FnOnce(&mut Self) -> Result<bool, SessionError>,
    ) -> Result<bool, SessionError> {
        let (path, sha) = (self.path.clone(), sha.to_string());
        let mut renaming = false;
        let replaced = replace_file_if(&path, bytes, || {
            renaming = unedited(self)?;
            if renaming {
                self.on_disk.push(sha.clone());
            }
            Ok(renaming)
        });
        match replaced {
            Ok(false) => return Ok(false),
            Ok(true) => self.transcript_written(bytes.len(), sha),
            Err(e) => {
                // Without a rename, the file says nothing about this write, whatever it holds.
                if renaming {
                    let unsaved = &self.items[self.saved_len.min(self.items.len())..];
                    self.unclear_write = Some(UnclearWrite {
                        sha,
                        len: bytes.len(),
                        unsaved: unsaved.to_vec(),
                        facts: None,
                    });
                    // Settles it, if the file can be read.
                    let _ = self.look();
                }
                return Err(e);
            }
        }
        sync_replaced(&path)?;
        self.checkpoint(CrashPoint::Transcript)?;
        Ok(true)
    }

    /// The content of `transcript.json` if this store neither read nor wrote it, and its hash is
    /// not in `kept`. The saved history in another format holds nothing new. As when an edit is
    /// loaded, only the items count.
    ///
    /// The file is always read: its size and times do not show an edit made through a memory
    /// mapping that was written to before.
    fn edit_to_keep(&mut self, kept: &[String]) -> Result<Option<Vec<u8>>, SessionError> {
        let known = self.on_disk.clone();
        let Some((raw, sha)) = self.look()? else {
            return Ok(None);
        };
        let harmless = |sha: &String| known.contains(sha) || kept.contains(sha);
        if !harmless(&sha) {
            let Ok(items) = parse_items(&raw) else {
                return Ok(Some(raw));
            };
            let saved = &self.items[..self.saved_len.min(self.items.len())];
            // As in `load_if_edited`.
            let (prefix, _) = common_ends(saved, &items, self.pins_unsaved);
            let is_saved = prefix == saved.len() && prefix == items.len();
            if !is_saved && !harmless(&sha256_hex(&Self::serialize_items(&items)?)) {
                return Ok(Some(raw));
            }
        }
        self.on_disk = vec![sha];
        Ok(None)
    }

    /// [`Self::read_live`]. `None` if there is no file. Anything else than a file holds no edit
    /// either, and reading a pipe could wait forever.
    fn look(&mut self) -> Result<Option<(Vec<u8>, String)>, SessionError> {
        if std::fs::metadata(&self.path).is_ok_and(|meta| !meta.is_file()) {
            self.on_disk.clear();
            self.unclear_write = None;
            return Ok(None);
        }
        match self.read_live() {
            Ok(read) => Ok(Some(read)),
            Err(e) if e.kind() == ErrorKind::NotFound => Ok(None),
            Err(e) => Err(e.into()),
        }
    }

    /// Reads `transcript.json` and returns its hash, too. What it does not hold any more leaves
    /// `on_disk`: if that is there again later, someone else put it there.
    fn read_live(&mut self) -> std::io::Result<(Vec<u8>, String)> {
        let read = std::fs::read(&self.path).map(|raw| {
            let sha = sha256_hex(&raw);
            (raw, sha)
        });
        match &read {
            Ok((raw, sha)) => {
                self.on_disk.retain(|known| known == sha);
                self.settle_unclear_write(raw, sha);
            }
            Err(e) if e.kind() == ErrorKind::NotFound => {
                self.on_disk.clear();
                self.unclear_write = None;
            }
            Err(_) => {}
        }
        read
    }

    /// Finds out whether [`Self::unclear_write`] took place, from what `transcript.json` holds now.
    ///
    /// If someone has edited the file since, it did if the file holds an item that only this write
    /// can have put there. An edit that left none of them cannot be told from one of the file
    /// before the write. It counts as the latter, so they are kept rather than lost. As long as the
    /// file is no transcript, for example because it is being written, this stays open.
    fn settle_unclear_write(&mut self, raw: &[u8], sha: &str) {
        let Some(write) = self.unclear_write.take() else {
            return;
        };
        let from = self.saved_len.min(self.items.len());
        let (saved, unsaved) = self.items.split_at(from);
        // Not if the history was changed since, for example by a repair.
        let known = unsaved.starts_with(&write.unsaved);
        if sha != write.sha {
            let Ok(found) = parse_items(raw) else {
                self.unclear_write = Some(write);
                return;
            };
            // An equal message may have been there before.
            let copies = |items: &[Value], of| items.iter().filter(|item| *item == of).count();
            let added = |item| copies(&found, item) > copies(saved, item);
            if !known || !write.unsaved.iter().any(added) {
                return;
            }
        }
        self.transcript_sha = write.sha;
        if write.facts.is_some() {
            self.saved_facts = write.facts;
        }
        if known {
            self.saved_len = from + write.unsaved.len();
            self.saved_bytes = write.len;
            // They are in the tail since the save began.
            self.tail_recorded = self.tail_recorded.saturating_sub(write.unsaved.len());
            let origin = &mut self.origin;
            let saved = origin.compacted() + write.unsaved.len();
            origin.before_compaction = None;
            origin.accepted = origin.accepted.saturating_sub(saved);
            origin.in_last_good = origin.in_last_good.saturating_sub(write.unsaved.len());
            self.pins_unsaved = false;
        }
    }

    /// Records that `transcript.json` holds what has the hash `sha`, and that it was loaded.
    fn loaded(&mut self, sha: String) {
        self.on_disk = vec![sha.clone()];
        self.transcript_sha = sha;
    }

    /// Records that `transcript.json` now holds the serialized `self.items`, which are `len` bytes
    /// with the hash `sha`.
    fn transcript_written(&mut self, len: usize, sha: String) {
        self.loaded(sha);
        self.unclear_write = None;
        self.saved_len = self.items.len();
        self.saved_bytes = len;
        self.tail_recorded = 0;
        self.origin = UnsavedOrigin::default();
        self.pins_unsaved = false;
    }

    /// What `transcript.json` has of the history, and what it lacks.
    fn own_history(&self) -> OwnHistory {
        let (saved, unsaved) = self.items.split_at(self.saved_len.min(self.items.len()));
        match self.origin.before_compaction.clone() {
            Some(mut before) => {
                before.unsaved.extend_from_slice(unsaved);
                before
            }
            None => OwnHistory {
                saved: saved.to_vec(),
                unsaved: unsaved.to_vec(),
            },
        }
    }

    /// The number of items in [`OwnHistory::unsaved`].
    fn unsaved_len(&self) -> usize {
        self.origin.compacted() + self.items.len().saturating_sub(self.saved_len)
    }

    /// `meta` is about to get ahead of `transcript.json`: it will describe a history that is not
    /// saved yet. Blanks its `transcript_sha` until that is, and remembers what it says about the
    /// file.
    fn leave_file(&mut self, meta: &mut Meta) {
        if !meta.transcript_sha.is_empty() {
            let sha = std::mem::take(&mut meta.transcript_sha);
            self.saved_facts = Some(FileFacts::of(meta, sha));
        }
    }

    /// Makes `meta` describe `transcript.json`, if that now holds the history it is about, which has
    /// the hash `sha`. Call it after every attempt to write that, also a failed one: what the caller
    /// saves next has to fit the file.
    fn describe_file(&mut self, meta: &mut Meta, sha: String) {
        let unclear = self.unclear_write.as_ref().is_some_and(|w| w.sha == sha);
        if unclear {
            let facts = FileFacts::of(meta, sha);
            self.leave_file(meta);
            if let Some(write) = &mut self.unclear_write {
                write.facts = Some(facts);
            }
        } else if self.transcript_sha == sha {
            meta.transcript_sha = sha;
        }
    }

    /// Atomically writes `meta` to `meta_path` and reports [`CrashPoint::Meta`]. A provider
    /// switch that is still to be undone is undone first.
    ///
    /// If the history that `meta` describes could not be saved, `meta.json` still describes the one
    /// in `transcript.json`: otherwise the next start would take that for an edit.
    pub fn persist_meta(&mut self, meta: &Meta, meta_path: &Path) -> Result<(), SessionError> {
        self.undo_unfinished_switch()?;
        if self.unclear_write.is_some() {
            // Settles it, if the file can be read.
            let _ = self.look();
        }
        if let Some(facts) = &self.saved_facts
            && meta.transcript_sha.is_empty()
        {
            let mut meta = meta.clone();
            facts.put_into(&mut meta);
            return self.save_meta(&meta, meta_path);
        }
        self.save_meta(meta, meta_path)
    }

    fn save_meta(&mut self, meta: &Meta, meta_path: &Path) -> Result<(), SessionError> {
        let save = MetaSave::new(meta);
        self.meta_saves.push(save.clone());
        write_meta_as(meta_path, meta, &save)?;
        self.meta_saves = vec![save];
        self.checkpoint(CrashPoint::Meta)
    }

    /// Whether a `meta.json` from `save` is one that this process saved or has loaded. Otherwise
    /// another process saved it, even if it describes a transcript that this one has saved, too:
    /// the other one can have rolled an edit back.
    pub(crate) fn is_own_save(&self, save: &MetaSave) -> bool {
        self.meta_saves.contains(save)
    }

    /// Whether the files hold the whole history, and `meta.json` describes `transcript.json`.
    pub(crate) fn is_saved(&self, meta: &Meta) -> bool {
        let described = |save: &MetaSave| save.transcript_sha == meta.transcript_sha;
        self.saved_len >= self.items.len()
            && !meta.transcript_sha.is_empty()
            && matches!(&self.meta_saves[..], [save] if described(save))
    }

    /// Saves `self.items` and `meta` in crash-safe order and clears `inflight.json`.
    ///
    /// An edit of `transcript.json` that was not loaded yet is replaced, but copied to
    /// `.state/replaced_edit.<hash>.json` before.
    ///
    /// Items added since the tail was last extended join it first, so Stage 1 of a rollback
    /// keeps them; with `good`, writing `last_good` empties the tail again.
    ///
    /// While an edit is pending: `meta.json` marked pending with a blank `transcript_sha`,
    /// then `transcript.json`, then `meta.json` with the new SHA. Otherwise:
    /// `transcript.json`, `last_good` when `good`, then `meta.json`.
    ///
    /// If this fails after it replaced `transcript.json`, `meta` describes the new file. If it fails
    /// before, `meta` may have a blank `transcript_sha`. In both cases [`Self::persist_meta`] saves
    /// what fits the file.
    pub fn commit(
        &mut self,
        good: bool,
        meta: &mut Meta,
        meta_path: &Path,
    ) -> Result<(), SessionError> {
        self.save_files(good, meta, meta_path)?;
        self.clear_inflight()
    }

    /// [`Self::commit`] without removing `inflight.json`.
    fn save_files(
        &mut self,
        good: bool,
        meta: &mut Meta,
        meta_path: &Path,
    ) -> Result<(), SessionError> {
        self.undo_unfinished_switch()?;
        // Until a request is accepted, every saved item joins the tail, so a rollback of an
        // edit made before then keeps it. An acceptance below writes it to `last_good` instead.
        self.record_tail();
        if meta.transcript_edit_pending {
            let bytes = Self::serialize_items(&self.items)?;
            let sha = sha256_hex(&bytes);
            self.leave_file(meta);
            self.save_meta(meta, meta_path)?;
            let written = self.write_transcript(&bytes, &sha);
            self.describe_file(meta, sha);
            written?;
            self.save_meta(meta, meta_path)?;
        } else {
            self.commit_clean(good, true, meta, meta_path)?;
        }
        Ok(())
    }

    /// Clean save. If an edit is pending, which `good` accepts, a clean `meta.json` with a blank
    /// SHA goes between `transcript.json` and `last_good`, so `last_good` does not change while
    /// `meta.json` on disk is pending. The edit stays pending in `meta` until `last_good` holds
    /// it, so a retry after an error does the same again. Without `write_live`,
    /// `transcript.json` is left as it is and `meta.json` records the SHA of `self.items`,
    /// which then no longer describes the file. Without `good`, the tail keeps what was saved
    /// since the last accepted transcript, since `last_good` still lacks it.
    fn commit_clean(
        &mut self,
        good: bool,
        write_live: bool,
        meta: &mut Meta,
        meta_path: &Path,
    ) -> Result<(), SessionError> {
        let bytes = Self::serialize_items(&self.items)?;
        let sha = sha256_hex(&bytes);
        if write_live {
            let written = self.write_transcript(&bytes, &sha);
            self.describe_file(meta, sha.clone());
            written?;
        } else {
            // Items accepted but not yet on disk are in `last_good` now, so a later
            // adoption keeps them in the live transcript but not in the tail.
            self.tail_recorded = self.items.len().saturating_sub(self.saved_len);
        }
        if good {
            if meta.transcript_edit_pending {
                let mut clean = meta.clone();
                clean.set_edit_state(EditState::Clean);
                clean.transcript_sha.clear();
                self.save_meta(&clean, meta_path)?;
            }
            let written = write_bytes_atomic(&self.last_good_path, &bytes);
            // Once `last_good` holds the tail's items, a later Stage 1 must not add them
            // again, also if this save fails: here after the rename, or further on.
            if written.is_ok() || std::fs::read(&self.last_good_path).is_ok_and(|b| b == bytes) {
                self.clear_tail();
                if !write_live {
                    self.origin.accepted = self.unsaved_len();
                    self.origin.in_last_good = self.origin.accepted - self.origin.compacted();
                    self.origin.last_good = Some((self.items.len(), sha.clone()));
                }
                meta.set_edit_state(EditState::Clean);
                meta.transcript_sha = sha;
                self.baseline_tokens = None;
            }
            written?;
            self.checkpoint(CrashPoint::LastGood)?;
        }
        self.save_meta(meta, meta_path)
    }

    /// Replaces the in-memory history with `transcript.json` after another process saved a
    /// turn there. The caller has verified that `meta.json` describes these bytes.
    ///
    /// The tail is emptied, as on a restart: what the other process saved and no request
    /// accepted is in neither `last_good` nor the tail, so a later rollback drops it.
    ///
    /// Returns the history of this process. What it could not save would be lost now, so the caller
    /// adds those items again that the other process does not have. Those that it took from
    /// `last_good` in a rollback are left out here.
    ///
    /// Fails while a provider switch is still to be undone, since `meta.json` then describes
    /// files that are about to be restored.
    pub fn adopt_disk_transcript(&mut self) -> Result<OwnHistory, SessionError> {
        if self.unfinished_switch.is_some()
            || SwitchUndo::path(&self.session_dir().join(".state")).try_exists()?
        {
            return Err(SessionError::Io(std::io::Error::other(
                "transcript.json is part of an unfinished provider switch",
            )));
        }
        let save = MetaSave::read(&self.session_dir().join(".state").join("meta.json"))?;
        // This also finds out which items a save that seemed to fail has saved.
        let (raw, sha) = self.read_live()?;
        let items = parse_items(&raw)
            .map_err(|e| SessionError::Io(std::io::Error::new(ErrorKind::InvalidData, e)))?;
        let mut old = self.own_history();
        if self.origin.is_restored_in(&items)? {
            old.unsaved
                .drain(..self.origin.accepted.min(old.unsaved.len()));
        }
        self.saved_len = items.len();
        self.items = items;
        self.origin = UnsavedOrigin::default();
        self.meta_saves = vec![save];
        self.loaded(sha);
        self.unclear_write = None;
        self.saved_bytes = raw.len();
        self.clear_tail();
        self.tail_recorded = 0;
        self.pins_unsaved = false;
        self.baseline_tokens = None;
        self.context_est = None;
        Ok(old)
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

    /// Reads `last_good`; `None` when it is absent, may not be read, or holds no transcript,
    /// since none of these can be rolled back to. The next acceptance replaces it.
    pub(crate) fn read_last_good(&self) -> Result<Option<Vec<Value>>, SessionError> {
        match read_item_file(&self.last_good_path) {
            Err(SessionError::Io(e))
                if matches!(
                    e.kind(),
                    ErrorKind::InvalidData | ErrorKind::PermissionDenied
                ) =>
            {
                Ok(None)
            }
            other => other,
        }
    }

    /// Reads `.state/inflight.json`; `None` when absent.
    pub fn read_inflight(&self) -> Result<Option<Vec<Value>>, SessionError> {
        read_item_file(&self.inflight_path)
    }

    /// The pending edit's tail. A restart or [`Self::adopt_disk_transcript`] empties it.
    /// Without a pending edit it holds what this process saved, or added by
    /// [`Self::append_pending_tail`], since the last accepted transcript.
    pub fn pending_tail(&self) -> &[Value] {
        &self.tail
    }

    /// Extends the tail with turn output (`items` past `saved_len`) it does not hold yet.
    fn record_tail(&mut self) {
        let start = (self.saved_len + self.tail_recorded).min(self.items.len());
        self.tail.extend_from_slice(&self.items[start..]);
        self.tail_recorded = self.items.len().saturating_sub(self.saved_len);
    }

    /// Replaces the history with `items`, for a rollback, and records that `transcript.json` lacks
    /// the last `unsaved` of them. They replace the file rather than extending it, but if they
    /// cannot be saved, an edit of the file has to be followed by these.
    fn restore_history(&mut self, items: Vec<Value>, unsaved: usize) {
        self.saved_len = items.len().saturating_sub(unsaved);
        self.tail_recorded = items.len() - self.saved_len;
        self.items = items;
        self.origin.before_compaction = None;
    }

    /// Appends `item` to the transcript and to the pending tail, so a queued user message
    /// submitted while an edit is pending survives Stage 1 rollback. Without a pending edit,
    /// the item stays in the tail until a request is accepted, so it also survives the
    /// rollback of an edit adopted before then. The caller still calls `commit` to persist
    /// `transcript.json`.
    pub fn append_pending_tail(&mut self, item: &Value) {
        self.items.push(item.clone());
        self.record_tail();
    }

    /// Applies a harness repair (pairing tool calls, stripping rejected images or reasoning)
    /// to the in-memory history, and returns whether it changed anything. Unlike a direct
    /// change to `items`, it may touch items that are already saved, also while an edit is
    /// pending: the saved boundary follows items that were inserted or removed before it, and
    /// anchors past the first changed item are pruned.
    ///
    /// `rewrite` also runs on the tail (while an edit is pending, extended with the unsaved
    /// turn output first), so Stage 1 restores the repaired items. `last_good` and
    /// `prev_cache_anchors` are untouched, so after a rollback the caller repeats the repairs
    /// that the restored items still need. A pending edit stays pending. The caller still
    /// calls `commit`.
    ///
    /// The tail and the boundary come from running `rewrite` on the turn output alone, so it
    /// must repair items one by one, or pair calls with results. If the saved part ends in an
    /// open call and the turn output starts with another call, the result added for the first
    /// may land after the second: the boundary is then off until `commit` resets it, so commit
    /// before anything else reads the file.
    pub fn rewrite_items(&mut self, meta: &mut Meta, rewrite: impl Fn(&mut Vec<Value>)) -> bool {
        let mut rewritten = self.items.clone();
        rewrite(&mut rewritten);
        if rewritten == self.items {
            return false;
        }
        if meta.transcript_edit_pending {
            self.record_tail();
        }
        let len_after = |items: &[Value]| {
            let mut items = items.to_vec();
            rewrite(&mut items);
            items.len()
        };
        if let Some(before) = &mut self.before_compaction {
            before.tail_len = len_after(&self.tail[..before.tail_len.min(self.tail.len())]);
            let old = before.items.clone();
            rewrite(&mut before.items);
            let (first_changed_idx, _) = common_ends(&old, &before.items, false);
            prune_cache_anchors(&mut before.cache_anchors, TranscriptIdx(first_changed_idx));
        }
        rewrite(&mut self.tail);
        let all_unsaved = self.own_history().unsaved;
        let not_accepted = &all_unsaved[self.origin.accepted.min(all_unsaved.len())..];
        self.origin.accepted = len_after(&all_unsaved).saturating_sub(len_after(not_accepted));
        if let Some(before) = &mut self.origin.before_compaction {
            rewrite(&mut before.unsaved);
        }
        let unsaved = &self.items[self.saved_len.min(self.items.len())..];
        let unsaved_len = len_after(unsaved);
        let unrecorded_len = len_after(&unsaved[self.tail_recorded.min(unsaved.len())..]);
        self.saved_len = rewritten.len().saturating_sub(unsaved_len);
        self.tail_recorded = unsaved_len.saturating_sub(unrecorded_len);

        let (first_changed_idx, _) = common_ends(&self.items, &rewritten, false);
        prune_cache_anchors(&mut meta.cache_anchors, TranscriptIdx(first_changed_idx));
        self.items = rewritten;
        true
    }

    /// Replaces the history with `items`, a shorter version of it made by the harness, and saves
    /// that as a pending edit. Its context is `tokens_before` large, `fixed_tokens` of them for the
    /// prompt and the tools. Returns the estimated size of the new context.
    ///
    /// `transcript.json` is compared with what this store last read or wrote right before it is
    /// replaced. If it was edited, nothing changes, the file stays, and this returns `None`: load
    /// the edit then.
    pub(crate) fn compact(
        &mut self,
        meta: &mut Meta,
        meta_path: &Path,
        items: Vec<Value>,
        tokens_before: u64,
        fixed_tokens: u64,
    ) -> Result<Option<u64>, SessionError> {
        self.undo_unfinished_switch()?;
        let bytes = Self::serialize_items(&items)?;
        let sha = sha256_hex(&bytes);
        if self.unclear_write.is_some() {
            // Settles it while `self.items` is still the history it belongs to.
            self.look()?;
        }
        self.record_tail();
        let before = self.replace_items(meta, items, tokens_before, fixed_tokens);
        // The order of a pending save, see `save_files`.
        self.save_meta(meta, meta_path)?;
        let written = self.replace_transcript(&bytes, &sha, |store| {
            let now = store.look()?;
            Ok(now.is_none_or(|(_, sha)| sha == store.transcript_sha))
        });
        self.describe_file(meta, sha);
        if !written? {
            self.items = before.items;
            self.saved_len = before.saved_len;
            self.origin = before.origin;
            self.tail_recorded = self.items.len().saturating_sub(self.saved_len);
            self.baseline_tokens = before.baseline_tokens;
            self.context_est = before.context_est;
            self.before_compaction = before.earlier;
            *meta = before.meta;
            self.persist_meta(meta, meta_path)?;
            return Ok(None);
        }
        self.save_meta(meta, meta_path)?;
        self.clear_inflight()?;
        Ok(self.context_est)
    }

    /// The part of [`Self::compact`] in memory. Returns what was there before.
    ///
    /// Of an edit that was pending already, the Stage 1 marker stays, and so does the fact that it
    /// grew the context, unless the context is now smaller than the accepted one.
    fn replace_items(
        &mut self,
        meta: &mut Meta,
        items: Vec<Value>,
        tokens_before: u64,
        fixed_tokens: u64,
    ) -> Replaced {
        let earlier = self.before_compaction.take();
        let replaced = Replaced {
            items: self.items.clone(),
            meta: meta.clone(),
            saved_len: self.saved_len,
            origin: self.origin.clone(),
            baseline_tokens: self.baseline_tokens,
            context_est: self.context_est,
            earlier: earlier.clone(),
        };
        self.leave_file(meta);
        // Of several compactions in a row, a rejection takes all back.
        self.before_compaction = Some(earlier.unwrap_or_else(|| BeforeCompaction {
            items: self.items.clone(),
            tail_len: self.tail.len(),
            pending: meta.transcript_edit_pending,
            grew_context: meta.edit_grew_context,
            tried_with_tail: meta.rollback_tried_with_tail,
            cache_anchors: meta.cache_anchors.clone(),
            prev_cache_anchors: meta.prev_cache_anchors.clone(),
            baseline_tokens: self.baseline_tokens,
        }));
        let was_pending = meta.transcript_edit_pending;
        let prev_cache_anchors = if was_pending {
            meta.prev_cache_anchors.clone()
        } else {
            self.baseline_tokens = self.context_est;
            meta.cache_anchors.clone()
        };
        // The prompt and the tools do not shrink with the history.
        let fixed = fixed_part(fixed_tokens, tokens_before);
        let tokens = fixed + scale_tokens(tokens_before - fixed, &self.items, &items);
        let grew_context = was_pending
            && meta.edit_grew_context
            && self.baseline_tokens.is_none_or(|before| tokens > before);
        let (first_changed_idx, _) = common_ends(&self.items, &items, false);
        prune_cache_anchors(&mut meta.cache_anchors, TranscriptIdx(first_changed_idx));
        meta.set_edit_state(EditState::Pending {
            grew_context,
            tried_with_tail: was_pending && meta.rollback_tried_with_tail,
            prev_cache_anchors,
        });
        self.origin.before_compaction = Some(self.own_history());
        self.items = items;
        // It replaces the file rather than extending it.
        self.saved_len = self.items.len();
        self.tail_recorded = 0;
        self.context_est = Some(tokens);
        replaced
    }

    /// Takes back the compactions since the last accepted request, for one that the API rejected:
    /// the history from before is there again, followed by what was added since, and so is an edit
    /// that was pending then. Returns `false`, without a change, if there were none, or if the
    /// transcript was edited after them. Like the tail, this does not survive a restart. Persist the
    /// result with `commit(false, ...)`.
    pub(crate) fn undo_compaction(&mut self, meta: &mut Meta) -> bool {
        self.record_tail();
        let Some(before) = self.before_compaction.take() else {
            return false;
        };
        self.leave_file(meta);
        let since = &self.tail[before.tail_len.min(self.tail.len())..];
        self.restore_history([&before.items, since].concat(), self.unsaved_len());
        meta.cache_anchors = before.cache_anchors;
        meta.set_edit_state(if before.pending {
            EditState::Pending {
                grew_context: before.grew_context,
                tried_with_tail: before.tried_with_tail,
                prev_cache_anchors: before.prev_cache_anchors,
            }
        } else {
            EditState::Clean
        });
        self.baseline_tokens = before.baseline_tokens;
        self.context_est = None;
        true
    }

    /// Empties the tail, which `last_good` has now or nothing can use any more.
    fn clear_tail(&mut self) {
        self.tail.clear();
        self.before_compaction = None;
    }

    /// Why `transcript.json` cannot be used as it is on disk now; `None` if it can, or if it
    /// is missing, since then there is no edit to lose. [`Self::load_if_edited`] says so only
    /// the first time it reads such a file.
    pub(crate) fn parse_error_on_disk(&self, meta: &Meta) -> Result<Option<String>, SessionError> {
        match std::fs::read(&self.path) {
            Ok(raw) => self.check_edit(&raw, meta),
            Err(e) if e.kind() == ErrorKind::NotFound => Ok(None),
            Err(e) => Err(e.into()),
        }
    }

    /// Why `raw`, the content of `transcript.json`, cannot be used. What this store wrote is not
    /// questioned.
    fn check_edit(&self, raw: &[u8], meta: &Meta) -> Result<Option<String>, SessionError> {
        if raw == Self::serialize_items(&self.items)? {
            return Ok(None);
        }
        Ok(parse_edit(raw, meta).err().map(|e| e.message))
    }

    /// Saves `raw`, a `transcript.json` that is about to be replaced, in a file of its own.
    fn set_edit_aside(&self, kind: EditKind, raw: &[u8]) -> Result<PathBuf, SessionError> {
        set_edit_aside(&self.session_dir().join(".state"), kind, raw)
    }

    /// Detects an external edit of `transcript.json` and adopts it when it matters.
    ///
    /// `when` labels the edit site (`"between turns"` skips the image-view classifier).
    /// On `Invalid`, `transcript_sha` is advanced so the same broken file warns once. A file in
    /// the format of the provider used before a switch is replaced, so that the history can still
    /// be saved: see [`EditOutcome::SetAside`].
    pub fn load_if_edited(
        &mut self,
        meta: &mut Meta,
        workdir: &Path,
        max_image_bytes: usize,
        when: &str,
    ) -> Result<EditOutcome, SessionError> {
        self.undo_unfinished_switch()?;
        let (raw, sha) = match self.read_live() {
            Ok(read) => read,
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
        if sha == self.transcript_sha {
            self.loaded(sha);
            return Ok(EditOutcome::Unchanged);
        }
        // Someone else wrote exactly this history. Then the file lacks nothing of it.
        if raw == Self::serialize_items(&self.items)? {
            self.record_tail();
            self.transcript_written(raw.len(), sha.clone());
            meta.transcript_sha = sha;
            return Ok(EditOutcome::NoOpReformat);
        }
        let mut parsed = match parse_edit(&raw, meta) {
            Ok(items) => items,
            Err(e) if e.stale => {
                let saved_as = self.set_edit_aside(EditKind::Stale, &raw)?;
                self.on_disk = vec![sha];
                // `inflight.json` stays: the results of a running batch are not among the items.
                let meta_path = self.session_dir().join(".state").join("meta.json");
                self.save_files(false, meta, &meta_path)?;
                return Ok(EditOutcome::SetAside {
                    error: e.message,
                    saved_as,
                });
            }
            Err(e) => {
                self.loaded(sha);
                return Ok(EditOutcome::Invalid { error: e.message });
            }
        };
        let saved_len = self.saved_len.min(self.items.len());
        let old_items = self.items[..saved_len].to_vec();
        // Until an adoption is saved its disk copy lacks the pinned `snapshot` fields, so they
        // are ignored then. Once saved, removing a `snapshot` is a deliberate retry.
        let (prefix, suffix) = common_ends(&old_items, &parsed, self.pins_unsaved);
        if prefix == old_items.len() && prefix == parsed.len() {
            self.loaded(sha);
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
        let unsaved = self.own_history().unsaved;
        // Unsaved items already in the tail (while pending) or already accepted into
        // `last_good` (an edit made during a request) do not join it again.
        let mut tail = self.tail.clone();
        let recorded = self.origin.compacted() + self.tail_recorded;
        tail.extend_from_slice(&unsaved[recorded.min(unsaved.len())..]);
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
            _ if was_pending => match self.read_last_good()? {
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

        let new_items = parsed.clone();
        self.tail = tail;
        // The user has seen the compacted history and decided what to make of it.
        self.before_compaction = None;
        self.saved_bytes = bytes_after;
        self.saved_len = parsed.len();
        self.items = parsed;
        self.items.extend_from_slice(&unsaved);
        self.tail_recorded = unsaved.len();
        self.origin.before_compaction = None;
        self.pins_unsaved = true;
        self.loaded(sha);
        self.context_est = tokens_after_est;
        self.baseline_tokens = accepted_tokens;

        self.leave_file(meta);
        prune_cache_anchors(&mut meta.cache_anchors, TranscriptIdx(first_changed_idx));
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
    /// Stage 1 restores `last_good + tail` and `prev_cache_anchors` and marks
    /// `rollback_tried_with_tail`. Stage 2 restores bare `last_good` and clears all pending
    /// state. Stage 1 is skipped when the tail is empty (as after a restart). Does nothing
    /// (returns `false`) when no edit is pending. Persist the result with `commit(false, ...)`.
    pub fn rollback_pending(&mut self, meta: &mut Meta) -> Result<bool, SessionError> {
        if !meta.transcript_edit_pending {
            return Ok(false);
        }
        self.undo_unfinished_switch()?;
        let good = self.read_last_good()?.ok_or_else(|| {
            SessionError::Io(std::io::Error::new(
                ErrorKind::NotFound,
                "transcript.last_good.json is missing or unreadable",
            ))
        })?;
        self.record_tail();
        self.leave_file(meta);
        meta.cache_anchors = meta.prev_cache_anchors.clone();
        self.context_est = None;
        let stage1 = !meta.rollback_tried_with_tail && !self.tail.is_empty();
        // What is unsaved is at the end of `last_good` if it was accepted, else of the tail.
        let in_good = self.origin.in_last_good;
        if stage1 {
            meta.rollback_tried_with_tail = true;
            let in_tail = self.unsaved_len().saturating_sub(self.origin.accepted);
            self.restore_history([good, self.tail.clone()].concat(), in_good + in_tail);
        } else {
            self.clear_tail();
            self.baseline_tokens = None;
            self.restore_history(good, in_good);
            meta.set_edit_state(EditState::Clean);
        }
        self.origin.accepted = in_good;
        self.before_compaction = None;
        Ok(stage1)
    }

    /// Switches the transcript from `src`'s schema to `dst`'s and persists it at once.
    ///
    /// Converts `self.items` (see [`crate::providers::convert::convert`]), clears the edit
    /// state, both cache-anchor lists and the in-memory pending tail, removes any stale
    /// `pending_tail.json`, and saves clean with `last_good` overwritten by the converted
    /// transcript, so a later rollback never restores the old provider's schema. `dst` is
    /// recorded in [`Meta::transcript_format`].
    ///
    /// For a session that is already on disk, call [`Self::recover_on_start`] first. A new
    /// store holds no items until then, and this would save that empty list over the history.
    ///
    /// The write order is `switch_undo.json` (the original files and their metadata),
    /// `transcript.json`, `last_good`, `meta.json`. Then `switch_undo.json` is removed, which
    /// completes the switch. Until that, the files on disk count as not switched, wherever
    /// the process stops: the next open undoes the switch, and so does a fork in its copy.
    ///
    /// If a step fails, `self` and `meta` are put back and the files are restored from the
    /// record. An edit of `transcript.json` made meanwhile is saved in a file of its own, as
    /// `.state/switch_edit.<hash>.json`. If restoring fails too, the error is
    /// [`SessionError::SwitchNotUndone`], and every later operation on the history finishes
    /// the undo first or fails.
    ///
    /// An edit that is found before the converted transcript is written makes the switch fail
    /// with [`SessionError::EditedDuringSwitch`]. If it was there when the switch began, but
    /// not loaded, it stays in place. A file that cannot be parsed fails the switch, too, and
    /// stays as it is, even if [`Self::load_if_edited`] has already reported it.
    ///
    /// An edit made after that write does not stop the switch. It counts as an edit of the
    /// converted transcript. If the other program read the file before the switch, its items are
    /// in `src`'s schema, and loading the edit sets it aside.
    ///
    /// Fails without any change if the history has content that only `src` can use, such as an
    /// image it knows by an id.
    pub fn switch_api(
        &mut self,
        src: ProviderKind,
        dst: ProviderKind,
        meta: &mut Meta,
        meta_path: &Path,
    ) -> Result<(), SessionError> {
        let mut settings = meta.provider_settings.clone();
        // Of an earlier switch to `dst`. Whoever calls this may use others now.
        settings.remove(&dst);
        self.switch_api_and_prompt(src, dst, None, settings, meta, meta_path)
    }

    /// [`Self::switch_api`] that also replaces `prompt.md`, after the undo record was saved, and
    /// records `settings`.
    pub(crate) fn switch_api_and_prompt(
        &mut self,
        src: ProviderKind,
        dst: ProviderKind,
        prompt: Option<(&str, PendingPrompt)>,
        settings: BTreeMap<ProviderKind, ProviderSettings>,
        meta: &mut Meta,
        meta_path: &Path,
    ) -> Result<(), SessionError> {
        self.undo_unfinished_switch()?;
        let refuse = |why: String| {
            SessionError::Io(std::io::Error::new(
                ErrorKind::InvalidData,
                format!("cannot switch the provider: {why}"),
            ))
        };
        if src != dst
            && let Some(why) = unconvertible(&self.items)
        {
            return Err(refuse(why));
        }
        let state_dir = self.session_dir().join(".state");
        let prompt_path = self.session_dir().join("prompt.md");
        // Removed first: it is idempotent, and a failure here leaves everything untouched.
        remove_if_exists(&state_dir.join("pending_tail.json"))?;
        let converted = convert(&self.items, src, dst);
        let bytes = Self::serialize_items(&converted)?;
        let mut original: Meta = serde_json::from_slice(&std::fs::read(meta_path)?)?;
        // Undoing the switch records the old provider instead of none. Someone who read `dst`
        // before that, without the lock, then finds a conflict when opening the session.
        original.transcript_format.get_or_insert(src);
        let transcript = FileUndo::new(&self.path, &bytes)?;
        // The switch converts `self.items`. An edit that is not among them stays where it is, to
        // be loaded before the next attempt.
        if let Some(raw) = transcript.original()
            && sha256_hex(raw) != self.transcript_sha
            && raw != Self::serialize_items(&self.items)?
        {
            return Err(SessionError::EditedDuringSwitch { saved_as: None });
        }
        // `transcript_sha` matches this one as well once it was reported. It is not in
        // `self.items` either.
        if let Some(raw) = transcript.original()
            && let Some(error) = self.check_edit(raw, meta)?
        {
            return Err(refuse(format!("transcript.json cannot be used ({error})")));
        }
        let undo = SwitchUndo::new(
            transcript,
            FileUndo::new(&self.last_good_path, &bytes)?,
            prompt
                .as_ref()
                .map(|(text, _)| FileUndo::new(&prompt_path, text.as_bytes()))
                .transpose()?,
            original,
        );
        let old_items = std::mem::replace(&mut self.items, converted);
        let old_meta = meta.clone();
        let old_tail = std::mem::take(&mut self.tail);
        let old_before = self.before_compaction.take();
        let old_sha = self.transcript_sha.clone();
        let old_on_disk = self.on_disk.clone();
        let old_unclear = self.unclear_write.take();
        let old_origin = std::mem::take(&mut self.origin);
        let old_saved = (self.saved_len, self.saved_bytes);
        let (old_recorded, old_pins) = (self.tail_recorded, self.pins_unsaved);
        let old_tokens = (self.baseline_tokens, self.context_est);
        meta.set_edit_state(EditState::Clean);
        meta.cache_anchors.clear();
        meta.prev_cache_anchors.clear();
        meta.transcript_format = Some(dst);
        meta.provider_settings = settings;
        self.tail_recorded = 0;
        self.baseline_tokens = None;
        self.context_est = None;
        let mut recorded = false;
        let switched = (|| {
            undo.save(&state_dir)?;
            recorded = true;
            if let Some((text, settled)) = prompt {
                write_bytes_atomic(&prompt_path, text.as_bytes())?;
                meta.prompt_pending = Some(settled);
                meta.settle_prompt(text.as_bytes());
            }
            // Compared again right before the rename, as other programs take no lock. A missing
            // file has no edit to lose.
            let written = self.replace_transcript(&bytes, &sha256_hex(&bytes), |store| {
                let now = switch_undo::read_if_exists(&store.path)?;
                Ok(now.is_none_or(|raw| !undo.is_transcript_edit(&raw)))
            })?;
            if !written {
                return Err(SessionError::EditedDuringSwitch { saved_as: None });
            }
            self.commit_clean(true, false, meta, meta_path)?;
            switch_undo::remove_record(&state_dir)
        })();
        if let Err(cause) = switched {
            self.items = old_items;
            self.tail = old_tail;
            self.before_compaction = old_before;
            self.transcript_sha = old_sha;
            self.on_disk = old_on_disk;
            self.unclear_write = old_unclear;
            self.origin = old_origin;
            (self.saved_len, self.saved_bytes) = old_saved;
            (self.tail_recorded, self.pins_unsaved) = (old_recorded, old_pins);
            (self.baseline_tokens, self.context_est) = old_tokens;
            *meta = old_meta;
            // Without its record the switch did not start, so no file was changed.
            if !recorded && matches!(SwitchUndo::path(&state_dir).try_exists(), Ok(false)) {
                return Err(cause);
            }
            // As in the record: the next save must not take it back.
            meta.transcript_format.get_or_insert(src);
            self.unfinished_switch = Some((undo, meta_path.to_path_buf()));
            return Err(match self.undo_unfinished_switch() {
                Ok(saved_as) => match cause {
                    SessionError::EditedDuringSwitch { .. } => {
                        SessionError::EditedDuringSwitch { saved_as }
                    }
                    cause => cause,
                },
                Err(undo) => SessionError::SwitchNotUndone {
                    cause: Box::new(cause),
                    undo: Box::new(undo),
                },
            });
        }
        Ok(())
    }

    /// Restores the files of a failed provider switch, if that is still to be done. Fails when
    /// another store or process left one behind: [`Self::recover_on_start`] comes first then.
    /// Returns the file that an edit of `transcript.json` was moved to.
    pub(crate) fn undo_unfinished_switch(&mut self) -> Result<Option<PathBuf>, SessionError> {
        if let Some((undo, meta_path)) = &self.unfinished_switch {
            let saved_as = undo.undo(self.session_dir(), meta_path)?;
            // It has saved the old metadata again.
            self.meta_saves = vec![MetaSave::read(meta_path)?];
            self.unfinished_switch = None;
            return Ok(saved_as);
        }
        if SwitchUndo::path(&self.session_dir().join(".state")).try_exists()? {
            return Err(SessionError::Io(std::io::Error::other(
                "a provider switch was left unfinished; recover_on_start has to undo it first",
            )));
        }
        Ok(None)
    }

    /// Whether [`Self::undo_unfinished_switch`] still has something to do, or that is unknown.
    pub(crate) fn switch_is_unfinished(&self) -> bool {
        self.unfinished_switch.is_some()
            || SwitchUndo::path(&self.session_dir().join(".state"))
                .try_exists()
                .unwrap_or(true)
    }

    fn session_dir(&self) -> &Path {
        self.path.parent().unwrap_or(Path::new(""))
    }

    /// Records that the API accepted `self.items` (call it before appending the response, and
    /// push the request's cache anchor afterwards, so the interim `meta.json` holds only
    /// anchors that fit both the old and the new `last_good`):
    /// clears the edit state and the tail, then saves clean and promotes `last_good`. If an
    /// edit was pending, the order is `transcript.json` → `meta.json` (clean, blank SHA) →
    /// `last_good` → `meta.json` (SHA): a crash before the clean `meta.json` leaves the
    /// edit pending against the old `last_good`, and a crash after it is read as a pending
    /// edit (anchors snapshotted afresh) or, once `last_good` is written, as committed.
    ///
    /// If `transcript.json` changed while the request was in flight (a detached job edited
    /// it), the file is not rewritten: only `last_good` and `meta.json` are, and the next
    /// [`Self::load_if_edited`] adopts the edit as pending against the new `last_good`, with
    /// the accepted items the file lacks kept after it. A restart reads it as pending too,
    /// but loads only the file: like the tail, the accepted items it lacks are then gone
    /// from the live transcript, and the next acceptance drops them from `last_good`.
    pub fn confirm_accepted(
        &mut self,
        meta: &mut Meta,
        meta_path: &Path,
    ) -> Result<(), SessionError> {
        self.undo_unfinished_switch()?;
        // The request held the unsaved items too. Until `last_good` holds them they belong in
        // the tail, also if this save fails after it rewrote `transcript.json`.
        self.record_tail();
        // A file holding exactly `self.items` is not an edit; rewriting it refreshes the
        // bookkeeping.
        let own = sha256_hex(&Self::serialize_items(&self.items)?);
        let edited_in_flight = self.edit_to_keep(&[own])?.is_some();
        self.commit_clean(true, !edited_in_flight, meta, meta_path)?;
        self.clear_inflight()
    }

    /// `start()` recovery: classifies the files on disk into one of the `StartResume`
    /// branches of `TranscriptLifecycle.tla`, takes that branch's action, snapshots path
    /// images, and saves the result like `commit(false)`, except that `inflight.json` stays.
    ///
    /// A provider switch that did not finish is undone first.
    ///
    /// - `transcript.json` missing, unparsable, or in the format of the provider used before a
    ///   switch: restore `last_good`, clean. In the last case the file is saved first, as
    ///   `.state/stale_edit.<hash>.json`.
    /// - `transcript.json` matches `meta.transcript_sha`: keep `meta`. Also if this store wrote the
    ///   file itself, before an earlier start failed. In both cases a reformatted file matches,
    ///   too, and its items are not questioned.
    /// - otherwise, if it equals `last_good`: clean, with cache anchors cleared.
    /// - otherwise it is an unaccepted edit: pending, with the first `prev_cache_anchors`
    ///   kept, all anchors pruned, and `rollback_tried_with_tail` cleared.
    ///
    /// `inflight.json` is returned in [`Recovered::interrupted`], not merged here (the caller,
    /// `Agent::start`, merges the batch items the transcript lacks into the items and the tail,
    /// unless `last_good` already holds the batch with its results). It is left in
    /// place for the caller's next [`Self::commit`] to remove, once that commit has saved the
    /// caller's note about those calls. `last_good` is never written here.
    ///
    /// If this fails before it replaces `transcript.json`, the store and `meta` are as before,
    /// except for a provider switch that was undone: they still belong to the file that was read or
    /// saved last, not to the one found now. If it fails later, the next attempt of this store
    /// returns the branch that this one took, provided that `transcript.json` still holds what this
    /// one saved. Pass the same `meta` in both cases.
    ///
    /// The tail starts empty, except when this store recovers again after a failed save and
    /// `transcript.json` holds exactly its items: what it added before is then already in the
    /// file, so the caller does not add it again, and the tail is kept.
    pub fn recover_on_start(
        &mut self,
        meta: &mut Meta,
        meta_path: &Path,
        workdir: &Path,
        max_image_bytes: usize,
    ) -> Result<Recovered, SessionError> {
        // This store's own failed switch comes first: its record may be in memory only.
        if let Some((undo, _)) = self.unfinished_switch.clone() {
            self.undo_unfinished_switch()?;
            undo.restore_meta(meta);
        }
        if let Some(undo) = switch_undo::recover(self.session_dir())? {
            undo.restore_meta(meta);
        }
        let last_good = self.read_last_good()?;
        let interrupted = self.read_inflight()?.unwrap_or_default();
        let mut stale = None;
        let mut on_disk = Vec::new();
        let disk = match self.read_live() {
            Ok((raw, sha)) => {
                on_disk.push(sha.clone());
                match parse_items(&raw) {
                    Ok(items) => {
                        // Saves hash the canonical serialization, so a whitespace-only reformat of
                        // a saved file still matches.
                        let canon = sha256_hex(&Self::serialize_items(&items)?);
                        let is = |saved: &String| *saved == sha || *saved == canon;
                        // What was saved is not questioned.
                        let kept = if is(&self.transcript_sha) {
                            // The caller was not told yet what an earlier attempt found.
                            let found = self.unreported_recovery;
                            Some(found.unwrap_or(StartRecovery::Consistent))
                        } else {
                            is(&meta.transcript_sha).then_some(StartRecovery::Consistent)
                        };
                        if kept.is_none() && foreign_edit(&items, meta).is_some() {
                            stale = Some(raw);
                            None
                        } else {
                            Some((kept, items))
                        }
                    }
                    Err(_) => None,
                }
            }
            Err(e) if e.kind() == ErrorKind::NotFound => None,
            Err(e) => return Err(e.into()),
        };
        let old_meta = meta.clone();

        let (branch, mut live) = match disk {
            None => {
                let good = last_good.clone().ok_or_else(|| {
                    SessionError::Io(std::io::Error::new(
                        ErrorKind::NotFound,
                        "transcript.json is unusable and transcript.last_good.json is missing or unreadable",
                    ))
                })?;
                if let Some(raw) = stale {
                    self.set_edit_aside(EditKind::Stale, &raw)?;
                }
                // Anchors that fit inside `last_good` stay; a crashed save that shortened
                // the history can leave longer ones behind.
                meta.set_edit_state(EditState::Clean);
                meta.cache_anchors.retain(|&a| a <= good.len());
                (StartRecovery::RestoredLastGood, good)
            }
            Some((kept, live)) => {
                let branch = if let Some(branch) = kept {
                    branch
                } else if last_good.as_ref() == Some(&live) {
                    // `meta.json` describes another transcript, so its anchors may not fit.
                    meta.set_edit_state(EditState::Clean);
                    meta.cache_anchors.clear();
                    StartRecovery::CommittedLastGood
                } else {
                    let was_pending = meta.transcript_edit_pending;
                    let grew_context = match &last_good {
                        Some(good) => {
                            Self::serialize_items(&live)?.len() > Self::serialize_items(good)?.len()
                        }
                        None => was_pending && meta.edit_grew_context,
                    };
                    let mut prev_cache_anchors = if was_pending {
                        meta.prev_cache_anchors.clone()
                    } else {
                        meta.cache_anchors.clone()
                    };
                    // Rollback restores these onto `last_good`; drop any that cannot fit it.
                    if let Some(good) = &last_good {
                        prev_cache_anchors.retain(|&a| a <= good.len());
                    }
                    meta.cache_anchors.clear();
                    meta.set_edit_state(EditState::Pending {
                        grew_context,
                        tried_with_tail: false,
                        prev_cache_anchors,
                    });
                    StartRecovery::PendingEdit
                };
                (branch, live)
            }
        };
        let old_tail = (self.tail.clone(), self.before_compaction.clone());
        if live != self.items || last_good.as_ref() == Some(&live) {
            self.clear_tail();
        }
        snapshot_path_images(&mut live, workdir, &self.images_dir, max_image_bytes);

        // Whatever the file held, the branch decided what becomes of it.
        let old_on_disk = std::mem::replace(&mut self.on_disk, on_disk);
        let old_lens = (self.saved_len, self.tail_recorded);
        let old_origin = std::mem::take(&mut self.origin);
        let old_tokens = (self.baseline_tokens, self.context_est);
        // Empty until `transcript.json` is replaced.
        let old_sha = std::mem::take(&mut self.transcript_sha);
        self.saved_len = live.len();
        let old_items = std::mem::replace(&mut self.items, live);
        self.tail_recorded = 0;
        self.context_est = None;
        // Growth of a later edit is judged against the accepted transcript.
        self.baseline_tokens = meta
            .transcript_edit_pending
            .then(|| last_good.as_deref().map(estimate_items_tokens))
            .flatten();
        // `inflight.json` stays until the caller's next commit, which carries the note about
        // the interrupted calls, so a second crash before that note is saved reports them again.
        if let Err(e) = self.save_files(false, meta, meta_path) {
            if self.transcript_sha.is_empty() {
                // The file is still what it was, so what is known about the last one stays, too.
                *meta = old_meta;
                self.transcript_sha = old_sha;
                self.on_disk = old_on_disk;
                self.items = old_items;
                (self.tail, self.before_compaction) = old_tail;
                (self.saved_len, self.tail_recorded) = old_lens;
                self.origin = old_origin;
                (self.baseline_tokens, self.context_est) = old_tokens;
                // If the write took place after all, the next attempt finds a file like any other.
                self.unclear_write = None;
            } else {
                self.unreported_recovery = Some(branch);
                if branch != StartRecovery::Consistent {
                    // If this process ends now, the next one has to find and report it again.
                    meta.transcript_sha.clear();
                    self.saved_facts = None;
                }
            }
            return Err(e);
        }
        self.unreported_recovery = None;
        Ok(Recovered {
            branch,
            interrupted,
        })
    }
}

/// Parses `{"items": [...]}` or a bare array, requiring every element to be an object.
pub(crate) fn parse_items(raw: &[u8]) -> Result<Vec<Value>, String> {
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

/// [`parse_items`] for a `transcript.json` that another program may have written. After a
/// provider switch it also fails for items in another provider's format, which come from a
/// program that read the file before the switch.
fn parse_edit(raw: &[u8], meta: &Meta) -> Result<Vec<Value>, UnusableEdit> {
    let items = parse_items(raw).map_err(|message| UnusableEdit {
        message,
        stale: false,
    })?;
    match foreign_edit(&items, meta) {
        None => Ok(items),
        Some(message) => Err(UnusableEdit {
            message,
            stale: true,
        }),
    }
}

/// Why `items` are not in the format that the session uses since a provider switch, if so.
fn foreign_edit(items: &[Value], meta: &Meta) -> Option<String> {
    foreign_item(items, meta.transcript_format?)
}

/// Why [`parse_edit`] failed.
struct UnusableEdit {
    message: String,
    /// It is a transcript, but for another provider.
    stale: bool,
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
/// a rename (and, like it, not in this crate's unit tests).
fn remove_if_exists(path: &Path) -> Result<(), SessionError> {
    match std::fs::remove_file(path) {
        Ok(()) => {
            #[cfg(all(unix, not(test)))]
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

/// The path of every image in `item`. `None` for one without a path.
pub(crate) fn image_paths(item: &Value) -> Vec<Option<&str>> {
    image_blocks(item)
        .into_iter()
        .map(|block| block.get("path").and_then(Value::as_str))
        .collect()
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

pub(crate) fn estimate_items_tokens(items: &[Value]) -> u64 {
    stripped_chars(items) / CHARS_PER_TOKEN + IMAGE_TOKEN_ESTIMATE * count_images(items) as u64
}

/// `estimate` for the prompt and the tools, as a part of a context of `total` tokens. 0 if it cannot
/// be right, since the API counted less.
pub(crate) fn fixed_part(estimate: u64, total: u64) -> u64 {
    if estimate < total { estimate } else { 0 }
}

/// Scales the prior context estimate by the ratio of image-stripped JSON lengths, then adds
/// the fixed per-image estimate.
pub(crate) fn scale_tokens(prior_total: u64, old: &[Value], new: &[Value]) -> u64 {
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
/// Identifies an image occurrence: the block without its `snapshot` field (the path, or a
/// native block's payload), plus the pinned digest or error.
fn image_key(obj: &Map<String, Value>) -> (String, String) {
    let mut block = obj.clone();
    block.remove("snapshot");
    let source = serde_json::to_string(&block).unwrap_or_default();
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
    (source, pinned)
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

/// Classifies an edit as an image view: at least one image block is new (added, or an
/// existing block's path or payload replaced), the old non-image text appears in the new
/// transcript in the same order, and at most 400 characters of non-wrapper text were added.
/// Returns the new images' sizes, or `None` for any other edit.
pub fn viewed_images(
    old: &[Value],
    new: &[Value],
    images_dir: &Path,
    max_bytes: usize,
) -> Option<Vec<ImageInfo>> {
    let (old_images, old_texts) = flatten(old);
    let (new_images, new_texts) = flatten(new);

    // Old text must survive in order; anything else in the new text was inserted.
    let mut old_iter = old_texts.iter().peekable();
    let mut added = 0usize;
    for leaf in &new_texts {
        if old_iter.peek() == Some(&leaf) {
            old_iter.next();
        } else if !leaf.0 {
            added += leaf.1.chars().count();
        }
    }
    if old_iter.next().is_some() || added > VIEW_LABEL_CHARS {
        return None;
    }

    // Images whose key the old transcript did not have, counting repeats.
    let mut old_keys: BTreeMap<(String, String), usize> = BTreeMap::new();
    for o in &old_images {
        *old_keys.entry(image_key(o)).or_insert(0) += 1;
    }
    let mut infos = Vec::new();
    for obj in &new_images {
        match old_keys.get_mut(&image_key(obj)) {
            Some(n) if *n > 0 => *n -= 1,
            _ => infos.push(image_info(obj, images_dir, max_bytes)),
        }
    }
    (!infos.is_empty()).then_some(infos)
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

#[cfg(test)]
mod compaction_tests {
    use super::*;

    fn user(text: &str) -> Value {
        serde_json::json!({"type": "message", "role": "user", "content": text})
    }

    fn texts(items: &[Value]) -> Vec<&str> {
        items
            .iter()
            .map(|i| i["content"].as_str().unwrap())
            .collect()
    }

    /// A session whose accepted history has 1,000 tokens in the context, with a longer or shorter
    /// edit that is still to be accepted.
    struct Pending {
        dir: tempfile::TempDir,
        store: TranscriptStore,
        meta: Meta,
    }

    impl Pending {
        fn new(edit: &str) -> Self {
            let dir = tempfile::tempdir().unwrap();
            let mut store = TranscriptStore::new(dir.path());
            let mut meta = Meta::new("s".into(), "k".into(), 0.0, None);
            store.items = vec![user("task"), user(&"b".repeat(400)), user("c")];
            meta.cache_anchors = vec![1, 2, 3];
            let mut this = Self { dir, store, meta };
            this.save(true);
            this.store.context_est = Some(1_000);
            this.edit(&[user("task"), user(edit), user("c")]);
            this
        }

        fn meta_path(&self) -> PathBuf {
            self.dir.path().join(".state/meta.json")
        }

        fn save(&mut self, good: bool) {
            let path = self.meta_path();
            self.store.commit(good, &mut self.meta, &path).unwrap();
        }

        /// The user changes the file to `items`, and that is adopted and saved.
        fn edit(&mut self, items: &[Value]) {
            let raw = TranscriptStore::serialize_items(items).unwrap();
            std::fs::write(&self.store.path, raw).unwrap();
            let dir = self.dir.path().to_path_buf();
            let seen = self
                .store
                .load_if_edited(&mut self.meta, &dir, 1_000, "between turns");
            assert!(matches!(seen.unwrap(), EditOutcome::Adopted { .. }));
            self.save(false);
        }

        fn compact(&mut self, items: &[Value], tokens_before: u64) -> Option<u64> {
            let path = self.meta_path();
            self.store
                .compact(&mut self.meta, &path, items.to_vec(), tokens_before, 0)
                .unwrap()
        }

        fn on_disk(&self) -> (Vec<Value>, Meta) {
            let items = parse_items(&std::fs::read(&self.store.path).unwrap()).unwrap();
            let meta = serde_json::from_slice(&std::fs::read(self.meta_path()).unwrap()).unwrap();
            (items, meta)
        }
    }

    /// Above the accepted size, an overflow still reverts the edit. Below it, it does not.
    #[test]
    fn a_compacted_edit_grew_the_context_only_above_the_accepted_size() {
        for (summary, grew) in [("s".repeat(3_000), true), ("s".to_string(), false)] {
            let mut t = Pending::new(&"e".repeat(4_000));
            assert!(t.meta.edit_grew_context);
            t.meta.rollback_tried_with_tail = true;
            let before = t.store.context_est.unwrap();
            let after = t.compact(&[user("task"), user(&summary)], before).unwrap();
            assert_eq!(after > 1_000, grew, "{after}");

            let (items, meta) = t.on_disk();
            assert_eq!(items, t.store.items);
            for meta in [&t.meta, &meta] {
                assert!(meta.transcript_edit_pending);
                assert_eq!(meta.edit_grew_context, grew);
                assert!(meta.rollback_tried_with_tail);
                assert_eq!(meta.prev_cache_anchors, [1, 2, 3]);
                assert_eq!(meta.cache_anchors, [1]);
            }

            // Stage 1 was tried, so a rollback of everything takes Stage 2.
            assert!(!t.store.rollback_pending(&mut t.meta).unwrap());
            assert_eq!(t.store.items[1], user(&"b".repeat(400)));
            assert_eq!(t.meta.cache_anchors, [1, 2, 3]);
            assert!(!t.meta.transcript_edit_pending && !t.meta.edit_grew_context);
            assert!(!t.store.undo_compaction(&mut t.meta), "it is gone too");
        }
    }

    #[test]
    fn undoing_a_compaction_brings_back_the_pending_edit() {
        for tried in [false, true] {
            let mut t = Pending::new("EDIT");
            t.store.append_pending_tail(&user("queued"));
            t.save(false);
            t.meta.rollback_tried_with_tail = tried;
            let old = t.meta.clone();
            t.compact(&[user("task"), user("s1")], 1_000).unwrap();
            t.store.append_pending_tail(&user("said later"));
            t.save(false);
            // Of two compactions in a row, both are taken back.
            t.compact(&[user("task"), user("s2")], 1_000).unwrap();
            t.store.append_pending_tail(&user("note"));

            assert!(t.store.undo_compaction(&mut t.meta));
            t.save(false);
            let (items, meta) = t.on_disk();
            let expected = ["task", "EDIT", "c", "queued", "said later", "note"];
            assert_eq!(texts(&items), expected);
            assert_eq!(items, t.store.items);
            assert!(meta.transcript_edit_pending);
            assert_eq!(meta.edit_grew_context, old.edit_grew_context);
            assert_eq!(meta.rollback_tried_with_tail, tried);
            assert_eq!(meta.cache_anchors, old.cache_anchors);
            assert_eq!(meta.prev_cache_anchors, [1, 2, 3]);

            // If the API rejects the edit as well, it is rolled back as before.
            let kept = t.store.rollback_pending(&mut t.meta).unwrap();
            assert_eq!(kept, !tried);
            let long = "b".repeat(400);
            let mut expected = vec!["task", long.as_str(), "c"];
            if !tried {
                expected.extend(["queued", "said later", "note"]);
            }
            assert_eq!(texts(&t.store.items), expected);
        }
    }

    #[test]
    fn a_repair_also_reaches_what_an_undo_brings_back() {
        let mut t = Pending::new("EDIT");
        t.store.append_pending_tail(&user("bad"));
        t.save(false);
        t.compact(&[user("task"), user("s"), user("bad")], 1_000)
            .unwrap();
        t.store.append_pending_tail(&user("later"));
        t.save(false);
        let changed = t
            .store
            .rewrite_items(&mut t.meta, |items| items.retain(|i| i["content"] != "bad"));
        assert!(changed && t.store.undo_compaction(&mut t.meta));
        assert_eq!(texts(&t.store.items), ["task", "EDIT", "c", "later"]);
    }

    #[test]
    fn a_later_edit_or_an_acceptance_ends_the_undo() {
        let mut t = Pending::new("EDIT");
        t.compact(&[user("task"), user("s")], 1_000).unwrap();
        t.edit(&[user("task"), user("another")]);
        assert!(!t.store.undo_compaction(&mut t.meta));

        let mut t = Pending::new("EDIT");
        t.compact(&[user("task"), user("s")], 1_000).unwrap();
        let path = t.meta_path();
        t.store.confirm_accepted(&mut t.meta, &path).unwrap();
        assert!(!t.store.undo_compaction(&mut t.meta));
        assert_eq!(texts(&t.store.items), ["task", "s"]);
    }

    /// The file changes after `meta.json` was written for the compacted history.
    #[test]
    fn an_edit_right_before_the_compacted_history_is_written_wins() {
        let mut t = Pending::new("EDIT");
        t.store.append_pending_tail(&user("queued"));
        t.save(false);
        let old = (t.store.items.clone(), t.meta.clone(), t.store.tail.clone());
        let edited = [user("task"), user("LAST MOMENT")];
        let raw = TranscriptStore::serialize_items(&edited).unwrap();
        let (path, bytes) = (t.store.path.clone(), raw.clone());
        let mut first = true;
        t.store.set_crash_hook(move |point| {
            if point == CrashPoint::Meta && std::mem::take(&mut first) {
                std::fs::write(&path, &bytes).unwrap();
            }
            false
        });
        assert_eq!(t.compact(&[user("task"), user("s")], 1_000), None);
        t.store.clear_crash_hook();
        assert_eq!(std::fs::read(&t.store.path).unwrap(), raw);
        assert_eq!(t.store.items, old.0);
        assert_eq!(t.store.tail, old.2);
        let (_, meta) = t.on_disk();
        for meta in [&t.meta, &meta] {
            assert_eq!(
                serde_json::to_value(meta).unwrap(),
                serde_json::to_value(&old.1).unwrap()
            );
        }
        let dir = t.dir.path().to_path_buf();
        let seen = t.store.load_if_edited(&mut t.meta, &dir, 1_000, "mid-turn");
        assert!(matches!(seen.unwrap(), EditOutcome::Adopted { .. }));
        assert_eq!(t.store.items, edited);
    }

    /// After a failed write the process lives on, and what is said then has to join the tail.
    #[test]
    fn a_compaction_that_cannot_be_saved_keeps_the_boundary_of_the_tail() {
        let mut t = Pending::new("EDIT");
        t.store.set_crash_hook(|point| point == CrashPoint::Meta);
        let path = t.meta_path();
        let items = vec![user("task"), user("s")];
        let failed = t.store.compact(&mut t.meta, &path, items, 1_000, 0);
        assert!(failed.is_err());
        t.store.clear_crash_hook();
        t.store.items.push(user("later"));
        t.save(false);
        assert_eq!(texts(t.store.pending_tail()), ["later"]);
        assert!(t.store.undo_compaction(&mut t.meta));
        assert_eq!(texts(&t.store.items), ["task", "EDIT", "c", "later"]);
    }

    /// Whatever write is the last, a restart finds the compacted history or the one from before,
    /// as an edit that is still to be accepted.
    #[test]
    fn a_crash_while_an_undo_is_saved_loses_nothing() {
        for crash in 0..3 {
            let mut t = Pending::new("EDIT");
            t.compact(&[user("task"), user("s")], 1_000).unwrap();
            assert!(t.store.undo_compaction(&mut t.meta));
            let mut left = crash;
            t.store.set_crash_hook(move |_| {
                left -= 1;
                left < 0
            });
            let path = t.meta_path();
            assert!(t.store.commit(false, &mut t.meta, &path).is_err());

            let (_, mut meta) = t.on_disk();
            let mut store = TranscriptStore::new(t.dir.path());
            store
                .recover_on_start(&mut meta, &path, t.dir.path(), 1_000)
                .unwrap();
            let found = texts(&store.items);
            assert!(
                found == ["task", "s"] || found == ["task", "EDIT", "c"],
                "{found:?}"
            );
            assert!(meta.transcript_edit_pending, "{crash}");
            assert_eq!(meta.prev_cache_anchors, [1, 2, 3]);
        }
    }
}

#[cfg(test)]
mod late_edit_tests {
    use super::*;
    use crate::session::failpoint;

    fn user(text: &str) -> Value {
        serde_json::json!({"role": "user", "content": text})
    }

    fn texts(items: &[Value]) -> Vec<&str> {
        items
            .iter()
            .map(|item| item["content"].as_str().unwrap())
            .collect()
    }

    struct Saved {
        dir: tempfile::TempDir,
        store: TranscriptStore,
        meta: Meta,
    }

    impl Saved {
        fn new() -> Self {
            let dir = tempfile::tempdir().unwrap();
            let mut store = TranscriptStore::new(dir.path());
            store.items = vec![user("a"), user("b")];
            let meta = Meta::new("s".into(), "k".into(), 0.0, None);
            let mut this = Self { dir, store, meta };
            this.commit().unwrap();
            this
        }

        fn commit(&mut self) -> Result<(), SessionError> {
            let path = self.dir.path().join(".state/meta.json");
            self.store.commit(false, &mut self.meta, &path)
        }

        /// Every write fails before its rename.
        fn commit_fails(&mut self) {
            failpoint::arm(None, 0);
            self.commit().unwrap_err();
            failpoint::disarm();
        }

        fn meta_path(&self) -> PathBuf {
            self.dir.path().join(".state/meta.json")
        }

        fn saved_meta(&self) -> Meta {
            serde_json::from_slice(&std::fs::read(self.meta_path()).unwrap()).unwrap()
        }

        fn load(&mut self) -> EditOutcome {
            let dir = self.dir.path();
            self.store
                .load_if_edited(&mut self.meta, dir, 1_000, "between turns")
                .unwrap()
        }

        /// As a new process does, with what is on disk.
        fn restart(&mut self) {
            self.store = TranscriptStore::new(self.dir.path());
            self.meta = self.saved_meta();
        }

        fn recover(&mut self) -> Result<StartRecovery, SessionError> {
            let dir = self.dir.path();
            let path = dir.join(".state/meta.json");
            self.store
                .recover_on_start(&mut self.meta, &path, dir, 1_000)
                .map(|recovered| recovered.branch)
        }

        fn write(&self, raw: impl AsRef<[u8]>) {
            std::fs::write(&self.store.path, raw).unwrap();
        }

        fn write_items(&self, items: &[Value]) {
            self.write(TranscriptStore::serialize_items(items).unwrap());
        }

        fn copies(&self) -> Vec<Vec<u8>> {
            switch_undo::unreported_edits(&self.dir.path().join(".state"))
                .unwrap()
                .iter()
                .map(|path| std::fs::read(path).unwrap())
                .collect()
        }

        fn assert_saved(&self) {
            let raw = std::fs::read(&self.store.path).unwrap();
            assert_eq!(parse_items(&raw).unwrap(), self.store.items);
        }
    }

    #[test]
    fn a_save_copies_nothing_that_is_not_an_edit() {
        type Change = fn(&mut Saved);
        let cases: [(&str, Change); 7] = [
            ("untouched", |_| {}),
            ("missing", |t| std::fs::remove_file(&t.store.path).unwrap()),
            ("reformatted", |t| {
                t.write(serde_json::to_vec(&t.store.items).unwrap());
            }),
            ("known to be unusable", |t| {
                t.write("{broken");
                assert!(matches!(t.load(), EditOutcome::Invalid { .. }));
            }),
            ("broken, then restored", |t| {
                let saved = std::fs::read(&t.store.path).unwrap();
                t.write("{broken");
                assert!(matches!(t.load(), EditOutcome::Invalid { .. }));
                t.write(saved);
            }),
            ("reformatted twice", |t| {
                t.write(serde_json::to_vec(&t.store.items).unwrap());
                assert!(matches!(t.load(), EditOutcome::NoOpReformat));
                t.write(serde_json::to_vec_pretty(&t.store.items).unwrap());
            }),
            ("adopted", |t| {
                t.write(TranscriptStore::serialize_items(&[user("edited")]).unwrap());
                assert!(matches!(t.load(), EditOutcome::Adopted { .. }));
            }),
        ];
        for (case, change) in cases {
            let mut t = Saved::new();
            change(&mut t);
            t.store.items.push(user("later"));
            t.commit().unwrap();
            t.assert_saved();
            assert!(t.copies().is_empty(), "{case}");
        }
    }

    /// The history has grown when the save is tried again.
    #[test]
    fn what_a_failed_save_left_is_not_an_edit() {
        let mut t = Saved::new();
        t.store.items.push(user("c"));
        failpoint::arm_after_rename(0, usize::MAX);
        t.commit().unwrap_err();
        failpoint::disarm();
        // This one fails before the rename, so the file is still from the one before.
        t.store.items.push(user("d"));
        failpoint::arm(Some(0), usize::MAX);
        t.commit().unwrap_err();
        failpoint::disarm();
        t.store.items.push(user("e"));
        t.commit().unwrap();
        t.assert_saved();
        assert!(t.copies().is_empty());
    }

    /// The file has `c` already, but the save said that it failed. With a pending edit, `meta.json`
    /// is written first.
    #[test]
    fn what_a_failed_save_wrote_is_not_loaded_as_an_edit() {
        for (pending, more) in [(false, false), (false, true), (true, false), (true, true)] {
            let mut t = Saved::new();
            if pending {
                t.write_items(&[user("A"), user("b")]);
                assert!(matches!(t.load(), EditOutcome::Adopted { .. }));
                t.commit().unwrap();
            }
            let edits = t.meta.transcript_edits;
            t.store.items.push(user("c"));
            failpoint::arm_after_rename(usize::from(pending), usize::MAX);
            t.commit().unwrap_err();
            failpoint::disarm();
            t.assert_saved();
            if more {
                t.store.items.push(user("d"));
            }
            let history = t.store.items.clone();

            assert_eq!(t.load(), EditOutcome::Unchanged);
            assert_eq!(t.store.items, history);
            assert_eq!(t.meta.transcript_edits, edits);
            assert_eq!(t.meta.transcript_edit_pending, pending);
            t.commit().unwrap();
            t.assert_saved();
            assert_eq!(t.store.items, history);
            assert_eq!(t.store.pending_tail()[2..], history[2..]);
            assert!(t.copies().is_empty());
        }
    }

    /// `c` is in the file that was edited, so the edit decides whether it stays. The second edit
    /// is the history from before the failed save.
    #[test]
    fn an_edit_after_a_failed_save_is_adopted_with_each_message_once() {
        for edit in [
            vec![user("A"), user("b"), user("c")],
            vec![user("a"), user("b")],
        ] {
            for at_once in [false, true] {
                let mut t = Saved::new();
                t.store.items.push(user("c"));
                let raw = TranscriptStore::serialize_items(&edit).unwrap();
                if at_once {
                    // Before the store can look at the file again.
                    let path = t.store.path.clone();
                    t.store.set_crash_hook(move |point| {
                        assert_eq!(point, CrashPoint::Transcript);
                        std::fs::write(&path, &raw).unwrap();
                        true
                    });
                    t.commit().unwrap_err();
                    t.store.clear_crash_hook();
                } else {
                    failpoint::arm_after_rename(0, usize::MAX);
                    t.commit().unwrap_err();
                    failpoint::disarm();
                    t.write(raw);
                }
                t.store.items.push(user("d"));
                assert!(matches!(
                    t.load(),
                    EditOutcome::Adopted { tail_kept: 1, .. }
                ));
                assert!(t.meta.transcript_edit_pending);
                let expected = [edit.as_slice(), &[user("d")]].concat();
                assert_eq!(t.store.items, expected);
                t.commit().unwrap();
                t.assert_saved();
                assert_eq!(texts(t.store.pending_tail()), ["a", "b", "c", "d"]);
            }
        }
    }

    #[test]
    fn a_save_that_failed_before_its_rename_leaves_nothing_to_adopt() {
        let mut t = Saved::new();
        let before = std::fs::read(&t.store.path).unwrap();
        t.store.items.push(user("c"));
        failpoint::arm(Some(0), usize::MAX);
        t.commit().unwrap_err();
        failpoint::disarm();
        assert_eq!(std::fs::read(&t.store.path).unwrap(), before);
        assert_eq!(t.load(), EditOutcome::Unchanged);
        assert_eq!(texts(&t.store.items), ["a", "b", "c"]);
        assert!(!t.meta.transcript_edit_pending);

        // The file lacks `c`, so it follows the edit.
        t.write_items(&[user("A"), user("b")]);
        assert!(matches!(
            t.load(),
            EditOutcome::Adopted { tail_kept: 1, .. }
        ));
        assert_eq!(texts(&t.store.items), ["A", "b", "c"]);
    }

    /// As on a network file system that loses the reply to the rename. `c` and `e` are in the file
    /// then, so what someone else makes of it before the store looks at it is the history.
    #[test]
    fn a_rename_that_took_place_although_it_failed_is_noticed() {
        let edits: [&[&str]; 7] = [
            &["a", "b", "c", "e"],
            &["a", "b", "c", "e", "X"],
            &["A", "b", "c", "e"],
            &["X", "a", "b", "c", "e"],
            &["c", "e"],
            &["a", "b", "c"],
            &["a", "b", "C", "e"],
        ];
        for edit in edits {
            for (half_written, pending) in [(false, false), (true, false), (false, true)] {
                let case = format!("{edit:?}, half written: {half_written}, pending: {pending}");
                let mut t = Saved::new();
                if pending {
                    t.write_items(&[user("a"), user("b"), user("x")]);
                    assert!(matches!(t.load(), EditOutcome::Adopted { .. }));
                    t.write_items(&[user("a"), user("b")]);
                    assert!(matches!(t.load(), EditOutcome::Adopted { .. }));
                    t.commit().unwrap();
                }
                t.store.items.extend([user("c"), user("e")]);
                let edited: Vec<_> = edit.iter().map(|text| user(text)).collect();
                let raw = TranscriptStore::serialize_items(&edited).unwrap();
                let (path, first) = (t.store.path.clone(), raw.clone());
                failpoint::arm_rename(usize::from(pending), true, move || {
                    let now = if half_written { &first[..9] } else { &first };
                    std::fs::write(&path, now).unwrap();
                });
                t.commit().unwrap_err();
                failpoint::disarm();
                t.store.items.push(user("d"));
                if half_written {
                    assert!(matches!(t.load(), EditOutcome::Invalid { .. }));
                    t.write(raw);
                }
                let seen = t.load();
                let own = edit == ["a", "b", "c", "e"];
                assert_eq!(matches!(seen, EditOutcome::Adopted { .. }), !own, "{case}");
                assert_eq!(texts(&t.store.items), [edit, &["d"]].concat(), "{case}");
                t.commit().unwrap();
                t.assert_saved();
                assert!(t.copies().is_empty(), "{case}");
                let tail = texts(t.store.pending_tail());
                assert_eq!(
                    tail.iter().filter(|text| **text == "c").count(),
                    1,
                    "{case}"
                );
            }
        }
    }

    /// The other way round: the rename failed, so an edit made right after it lacks `ok`. An equal
    /// message from before does not hide that.
    #[test]
    fn a_message_follows_an_edit_made_right_after_a_rename_that_failed() {
        let edits: [&[&str]; 4] = [&["ok", "b"], &["ok", "B"], &["x", "ok", "b"], &["x"]];
        for edit in edits {
            let mut t = Saved::new();
            t.store.items = vec![user("ok"), user("b")];
            t.commit().unwrap();
            t.store.items.push(user("ok"));
            let edited: Vec<_> = edit.iter().map(|text| user(text)).collect();
            let raw = TranscriptStore::serialize_items(&edited).unwrap();
            let path = t.store.path.clone();
            failpoint::arm_rename(0, false, move || std::fs::write(path, raw).unwrap());
            t.commit().unwrap_err();
            failpoint::disarm();
            t.load();
            assert_eq!(texts(&t.store.items), [edit, &["ok"]].concat());
        }
    }

    /// Neither the reply to the rename nor the file can be read at first.
    #[cfg(unix)]
    #[test]
    fn a_write_with_an_unknown_result_is_settled_once_the_file_can_be_read() {
        use std::os::unix::fs::PermissionsExt;
        fn mode(path: &Path, bits: u32) {
            std::fs::set_permissions(path, std::fs::Permissions::from_mode(bits)).unwrap();
        }
        type Next = fn(&mut Saved);
        let cases: [(&str, Next); 4] = [
            ("load", |t| assert_eq!(t.load(), EditOutcome::Unchanged)),
            ("save", |t| t.commit().unwrap()),
            ("accept", |t| {
                let path = t.dir.path().join(".state/meta.json");
                t.store.confirm_accepted(&mut t.meta, &path).unwrap();
            }),
            ("repair", |t| {
                let mut repaired = t.store.items.clone();
                repaired[0] = user("A");
                assert!(t.store.rewrite_items(&mut t.meta, |items| {
                    for item in items.iter_mut().filter(|item| **item == user("a")) {
                        *item = user("A");
                    }
                }));
                assert_eq!(t.load(), EditOutcome::Unchanged);
                t.commit().unwrap();
                assert_eq!(t.store.items, repaired);
                t.store.items[0] = user("a");
                t.commit().unwrap();
            }),
        ];
        for (case, next) in cases {
            for took_place in [false, true] {
                let mut t = Saved::new();
                t.store.items.push(user("c"));
                let path = t.store.path.clone();
                let locked = path.clone();
                failpoint::arm_rename(0, took_place, move || mode(&locked, 0o200));
                t.commit().unwrap_err();
                failpoint::disarm();
                if std::fs::read(&path).is_ok() {
                    return; // running as root: permissions do not apply
                }
                mode(&path, 0o600);
                t.store.items.push(user("d"));
                next(&mut t);
                assert_eq!(t.load(), EditOutcome::Unchanged, "{case}, {took_place}");
                assert_eq!(texts(&t.store.items), ["a", "b", "c", "d"], "{case}");
                assert_eq!(t.meta.transcript_edits, 0, "{case}");
                assert!(t.copies().is_empty(), "{case}");
            }
        }
    }

    /// The process ends after such a write, and can only save `meta.json` before. That then fits the
    /// file, whichever of the two it is.
    #[cfg(unix)]
    #[test]
    fn a_write_with_an_unknown_result_is_no_edit_for_the_next_process() {
        use std::os::unix::fs::PermissionsExt;
        fn mode(path: &Path, bits: u32) {
            std::fs::set_permissions(path, std::fs::Permissions::from_mode(bits)).unwrap();
        }
        for (took_place, pending) in [(false, false), (false, true), (true, false), (true, true)] {
            let case = format!("took place: {took_place}, pending: {pending}");
            let mut t = Saved::new();
            let meta_path = t.dir.path().join(".state/meta.json");
            t.store.commit(true, &mut t.meta, &meta_path).unwrap();
            if pending {
                t.write_items(&[user("A"), user("b")]);
                assert!(matches!(t.load(), EditOutcome::Adopted { .. }));
                t.commit().unwrap();
            }
            t.store.items.push(user("c"));
            let path = t.store.path.clone();
            let locked = path.clone();
            failpoint::arm_rename(usize::from(pending), took_place, move || {
                mode(&locked, 0o200);
            });
            t.commit().unwrap_err();
            failpoint::disarm();
            if std::fs::read(&path).is_ok() {
                return; // running as root: permissions do not apply
            }
            mode(&path, 0o600);

            t.store.persist_meta(&t.meta, &meta_path).unwrap();
            t.restart();
            assert_eq!(t.recover().unwrap(), StartRecovery::Consistent, "{case}");
            assert_eq!(t.meta.transcript_edit_pending, pending, "{case}");
            assert_eq!(t.store.items.len(), 2 + usize::from(took_place), "{case}");
        }
    }

    /// `m` was sent while someone edited `transcript.json`, so it is in `last_good`, but not in the
    /// file. Then no save works.
    fn accepted_during_an_edit() -> Saved {
        let mut t = Saved::new();
        let meta_path = t.meta_path();
        t.store.commit(true, &mut t.meta, &meta_path).unwrap();
        t.store.items.push(user("m"));
        t.write_items(&[user("A"), user("b")]);
        t.store.confirm_accepted(&mut t.meta, &meta_path).unwrap();
        assert!(matches!(t.load(), EditOutcome::Adopted { .. }));
        assert_eq!(texts(&t.store.items), ["A", "b", "m"]);
        t.commit_fails();
        t
    }

    #[test]
    fn an_accepted_message_outlives_a_rollback_that_could_not_be_saved() {
        for stage1 in [false, true] {
            let mut t = accepted_during_an_edit();
            let mut kept = vec!["m"];
            if stage1 {
                t.store.append_pending_tail(&user("n"));
                kept.push("n");
            }
            assert_eq!(t.store.rollback_pending(&mut t.meta).unwrap(), stage1);
            assert_eq!(texts(&t.store.items), [&["a", "b"], &kept[..]].concat());
            t.commit_fails();
            t.write_items(&[user("A"), user("B")]);
            assert!(matches!(t.load(), EditOutcome::Adopted { .. }));
            assert_eq!(texts(&t.store.items), [&["A", "B"], &kept[..]].concat());
        }
    }

    /// The history no longer has what was accepted, but `last_good` does, and a rollback brings that
    /// back.
    #[test]
    fn a_rollback_restores_what_was_accepted_and_not_what_a_repair_left_of_it() {
        let mut t = Saved::new();
        let meta_path = t.meta_path();
        t.store.commit(true, &mut t.meta, &meta_path).unwrap();
        t.store.items.extend([user("r"), user("m")]);
        t.write_items(&[user("A"), user("b")]);
        t.store.confirm_accepted(&mut t.meta, &meta_path).unwrap();
        assert!(matches!(t.load(), EditOutcome::Adopted { .. }));
        t.store.append_pending_tail(&user("n"));
        let strip = |items: &mut Vec<Value>| items.retain(|item| *item != user("r"));
        assert!(t.store.rewrite_items(&mut t.meta, strip));
        assert_eq!(texts(&t.store.items), ["A", "b", "m", "n"]);
        assert!(t.store.rollback_pending(&mut t.meta).unwrap());
        assert_eq!(texts(&t.store.items), ["a", "b", "r", "m", "n"]);
        t.commit_fails();
        t.write_items(&[user("A"), user("B")]);
        assert!(matches!(t.load(), EditOutcome::Adopted { .. }));
        assert_eq!(texts(&t.store.items), ["A", "B", "r", "m", "n"]);
        assert_eq!(texts(t.store.pending_tail()), ["n"]);
    }

    /// The API accepts a compacted history that could not be saved, while someone edits the old one.
    /// `last_good` then has a summary in place of `m`.
    #[test]
    fn a_message_from_before_an_accepted_compaction_follows_an_edit_of_the_old_file() {
        let mut t = Saved::new();
        let meta_path = t.meta_path();
        t.store.commit(true, &mut t.meta, &meta_path).unwrap();
        t.store.items.push(user("m"));
        t.commit_fails();
        failpoint::arm(Some(1), usize::MAX);
        let short = vec![user("s")];
        let compacted = (t.store).compact(&mut t.meta, &meta_path, short, 1_000, 0);
        failpoint::disarm();
        compacted.unwrap_err();
        t.store.items.push(user("n"));
        t.write_items(&[user("A"), user("b")]);
        t.store.confirm_accepted(&mut t.meta, &meta_path).unwrap();
        assert!(matches!(t.load(), EditOutcome::Adopted { .. }));
        assert_eq!(texts(&t.store.items), ["A", "b", "m", "n"]);
        assert!(!t.store.rollback_pending(&mut t.meta).unwrap());
        assert_eq!(texts(&t.store.items), ["s", "n"]);
        t.commit_fails();
        t.write_items(&[user("A"), user("B")]);
        assert!(matches!(t.load(), EditOutcome::Adopted { .. }));
        assert_eq!(texts(&t.store.items), ["A", "B", "n"]);
    }

    /// The user sends `m` again while an edit is pending. A rollback drops only that one, and the
    /// first one is in the file.
    #[test]
    fn a_repeated_message_is_not_added_to_an_edit_after_rollbacks_that_could_not_be_saved() {
        let mut t = Saved::new();
        let meta_path = t.meta_path();
        t.store.items.push(user("m"));
        t.store.commit(true, &mut t.meta, &meta_path).unwrap();
        t.write_items(&[user("A"), user("b"), user("m")]);
        assert!(matches!(t.load(), EditOutcome::Adopted { .. }));
        t.store.append_pending_tail(&user("m"));
        t.commit_fails();
        for (stage1, restored) in [(true, &["a", "b", "m", "m"][..]), (false, &["a", "b", "m"])] {
            assert_eq!(t.store.rollback_pending(&mut t.meta).unwrap(), stage1);
            assert_eq!(texts(&t.store.items), restored);
            t.commit_fails();
        }
        t.write_items(&[user("A"), user("B"), user("m")]);
        assert!(matches!(t.load(), EditOutcome::Adopted { .. }));
        assert_eq!(texts(&t.store.items), ["A", "B", "m"]);
    }

    /// The compaction could not be saved either, so the file still lacks the message.
    #[test]
    fn an_unsaved_message_outlives_a_compaction_that_could_not_be_saved() {
        for undone in [false, true] {
            let mut t = Saved::new();
            let meta_path = t.meta_path();
            t.store.commit(true, &mut t.meta, &meta_path).unwrap();
            t.store.items.push(user("m"));
            t.commit_fails();
            failpoint::arm(Some(1), usize::MAX);
            let short = vec![user("s")];
            let compacted = (t.store).compact(&mut t.meta, &meta_path, short, 1_000, 0);
            failpoint::disarm();
            compacted.unwrap_err();
            t.store.items.push(user("n"));
            t.commit_fails();
            if undone {
                assert!(t.store.undo_compaction(&mut t.meta));
                assert_eq!(texts(&t.store.items), ["a", "b", "m", "n"]);
                t.commit_fails();
            }
            t.write_items(&[user("A"), user("b")]);
            assert!(matches!(t.load(), EditOutcome::Adopted { .. }));
            assert_eq!(
                texts(&t.store.items),
                ["A", "b", "m", "n"],
                "undone: {undone}"
            );
            assert_eq!(
                texts(t.store.pending_tail()),
                ["m", "n"],
                "undone: {undone}"
            );
        }
    }

    #[test]
    fn an_accepted_message_outlives_a_turn_of_another_process() {
        let mut t = accepted_during_an_edit();
        let ours = MetaSave::read(&t.meta_path()).unwrap();
        assert!(t.store.is_own_save(&ours));
        t.write_items(&[user("A"), user("b"), user("o")]);
        crate::session::write_meta(&t.meta_path(), &t.meta).unwrap();
        let unsaved = t.store.adopt_disk_transcript().unwrap().unsaved;
        assert_eq!(texts(&t.store.items), ["A", "b", "o"]);
        assert_eq!(texts(&unsaved), ["m"]);
        // If the other process takes its turn back, that is a change of its own.
        assert!(!t.store.is_own_save(&ours));
    }

    /// Only the items count, as for an edit at any other time.
    #[test]
    fn a_file_that_was_reformatted_during_a_request_is_saved_again() {
        let mut t = Saved::new();
        t.write(serde_json::to_vec(&t.store.items).unwrap());
        t.store.items.push(user("m"));
        let meta_path = t.meta_path();
        t.store.confirm_accepted(&mut t.meta, &meta_path).unwrap();
        t.assert_saved();
        assert!(t.copies().is_empty());
        assert_eq!(t.load(), EditOutcome::Unchanged);
        t.restart();
        assert_eq!(t.recover().unwrap(), StartRecovery::Consistent);
        assert_eq!(texts(&t.store.items), ["a", "b", "m"]);
    }

    /// Someone else writes the very history that could not be saved.
    #[test]
    fn a_file_with_the_unsaved_history_is_no_edit_for_the_next_process() {
        let mut t = Saved::new();
        t.store.items.push(user("c"));
        t.commit_fails();
        t.write_items(&t.store.items);
        assert_eq!(t.load(), EditOutcome::NoOpReformat);
        let meta_path = t.meta_path();
        t.store.persist_meta(&t.meta, &meta_path).unwrap();
        t.restart();
        assert_eq!(t.recover().unwrap(), StartRecovery::Consistent);
        assert_eq!(texts(&t.store.items), ["a", "b", "c"]);
    }

    /// None of these saves the edit, so `meta.json` goes on to describe the file from before it,
    /// which the user then puts back.
    #[test]
    fn an_edit_that_was_never_saved_leaves_no_trace_in_meta_json() {
        type Step = fn(&mut Saved);
        use StartRecovery::{CommittedLastGood, Consistent};
        let cases: [(&str, StartRecovery, Step); 3] = [
            ("a compaction that finds another edit", Consistent, |t| {
                t.write_items(&[user("a"), user("B")]);
                assert!(matches!(t.load(), EditOutcome::Adopted { .. }));
                t.commit_fails();
                t.write_items(&[user("a"), user("C")]);
                let path = t.meta_path();
                let short = vec![user("s")];
                let compacted = t.store.compact(&mut t.meta, &path, short, 1_000, 0);
                assert_eq!(compacted.unwrap(), None);
            }),
            ("a provider switch that is undone", Consistent, |t| {
                t.write_items(&[user("a"), user("B")]);
                assert!(matches!(t.load(), EditOutcome::Adopted { .. }));
                t.commit_fails();
                let path = t.meta_path();
                // `meta.json` of the converted history is saved, but the switch is not completed.
                t.store.set_crash_hook(|point| point == CrashPoint::Meta);
                let kind = ProviderKind::OpenaiChat;
                t.store
                    .switch_api(kind, kind, &mut t.meta, &path)
                    .unwrap_err();
                t.store.clear_crash_hook();
                assert!(t.store.is_own_save(&MetaSave::read(&path).unwrap()));
            }),
            // It had found an edit, which the next one has to report if it is still there.
            (
                "a start that fails after it replaced the file",
                CommittedLastGood,
                |t| {
                    t.restart();
                    t.write_items(&[user("a"), user("B")]);
                    // `meta.json` comes first.
                    failpoint::arm_after_rename(1, usize::MAX);
                    t.recover().unwrap_err();
                    failpoint::disarm();
                    let path = t.meta_path();
                    t.store.persist_meta(&t.meta, &path).unwrap();
                },
            ),
        ];
        for (case, found, step) in cases {
            let mut t = Saved::new();
            let meta_path = t.meta_path();
            t.store.commit(true, &mut t.meta, &meta_path).unwrap();
            let old = std::fs::read(&t.store.path).unwrap();
            step(&mut t);
            t.write(old);
            t.restart();
            assert_eq!(t.recover().unwrap(), found, "{case}");
            assert!(!t.meta.transcript_edit_pending, "{case}");
            assert_eq!(texts(&t.store.items), ["a", "b"], "{case}");
        }
    }

    /// An adopted edit has pruned the cache anchors in memory, but `transcript.json` was replaced by
    /// nobody but the user, who then puts the old one back.
    #[test]
    fn after_a_failed_save_meta_json_has_the_anchors_of_the_file() {
        let mut t = Saved::new();
        let meta_path = t.meta_path();
        t.meta.cache_anchors = vec![1, 2];
        t.store.commit(true, &mut t.meta, &meta_path).unwrap();
        let old = std::fs::read(&t.store.path).unwrap();
        t.write_items(&[user("a"), user("B")]);
        assert!(matches!(t.load(), EditOutcome::Adopted { .. }));
        assert_eq!(t.meta.cache_anchors, [1]);
        t.commit_fails();
        t.store.persist_meta(&t.meta, &meta_path).unwrap();
        t.write(old);
        t.restart();
        assert_eq!(t.recover().unwrap(), StartRecovery::Consistent);
        assert_eq!(t.meta.cache_anchors, [1, 2]);
        assert!(!t.meta.transcript_edit_pending);
    }

    /// The history is replaced before the store can look at the file again.
    #[cfg(unix)]
    #[test]
    fn a_write_with_an_unknown_result_is_no_edit_of_another_history() {
        use std::os::unix::fs::PermissionsExt;
        fn mode(path: &Path, bits: u32) {
            std::fs::set_permissions(path, std::fs::Permissions::from_mode(bits)).unwrap();
        }
        for (took_place, compact, edited) in [
            (false, false, false),
            (true, false, false),
            (false, true, false),
            (true, true, false),
            (true, true, true),
        ] {
            let case = format!("{took_place} {compact} {edited}");
            let mut t = Saved::new();
            let meta_path = t.dir.path().join(".state/meta.json");
            t.store.commit(true, &mut t.meta, &meta_path).unwrap();
            t.write_items(&[user("bad"), user("b")]);
            assert!(matches!(t.load(), EditOutcome::Adopted { .. }));
            t.commit().unwrap();
            t.store.items.push(user("c"));
            let path = t.store.path.clone();
            let locked = path.clone();
            failpoint::arm_rename(1, took_place, move || mode(&locked, 0o200));
            t.commit().unwrap_err();
            failpoint::disarm();
            if std::fs::read(&path).is_ok() {
                return; // running as root: permissions do not apply
            }
            mode(&path, 0o600);

            if !compact {
                assert!(t.store.rollback_pending(&mut t.meta).unwrap());
                assert_eq!(t.load(), EditOutcome::Unchanged, "{case}");
                assert_eq!(texts(&t.store.items), ["a", "b", "c"], "{case}");
                // What the file does not have follows the next edit of it.
                t.store.items.push(user("d"));
                let mut edit = vec![user("A"), user("b")];
                edit.extend(took_place.then(|| user("c")));
                t.write_items(&edit);
                assert!(matches!(t.load(), EditOutcome::Adopted { .. }));
                assert_eq!(texts(&t.store.items), ["A", "b", "c", "d"], "{case}");
            } else if !edited {
                let done = t
                    .store
                    .compact(&mut t.meta, &meta_path, vec![user("s")], 100, 0);
                assert!(done.unwrap().is_some(), "{case}");
                assert_eq!(texts(&t.store.items), ["s"], "{case}");
            } else {
                t.write_items(&[user("A"), user("b"), user("c")]);
                let done = t
                    .store
                    .compact(&mut t.meta, &meta_path, vec![user("s")], 100, 0);
                assert_eq!(done.unwrap(), None);
                assert!(matches!(t.load(), EditOutcome::Adopted { .. }));
                assert_eq!(texts(&t.store.items), ["A", "b", "c"], "{case}");
            }
            t.commit().unwrap();
            t.assert_saved();
            let edits = 1 + u64::from(edited || !compact);
            assert_eq!(t.meta.transcript_edits, edits, "{case}");
            assert!(t.copies().is_empty(), "{case}");
        }
    }

    /// Someone else has written exactly the bytes of a save that never came to its rename. That
    /// says nothing about this store's save: only loading the file counts `c` as saved.
    #[test]
    fn a_save_that_never_replaced_the_file_does_not_claim_an_equal_one() {
        for loaded in [false, true] {
            let mut t = Saved::new();
            t.store.items.push(user("c"));
            let items = t.store.items.clone();
            t.write_items(&items);
            failpoint::arm(Some(0), usize::MAX);
            t.commit().unwrap_err();
            failpoint::disarm();
            assert_eq!(t.store.saved_len, 2);
            if loaded {
                assert_eq!(t.load(), EditOutcome::NoOpReformat);
                assert_eq!(t.store.items, items);
                assert_eq!(t.store.saved_len, 3);
                assert_eq!(texts(t.store.pending_tail()), ["a", "b", "c"]);
            }
            t.write_items(&[user("a"), user("X")]);
            assert!(matches!(t.load(), EditOutcome::Adopted { .. }));
            let expected: &[&str] = if loaded {
                &["a", "X"]
            } else {
                &["a", "X", "c"]
            };
            assert_eq!(texts(&t.store.items), expected);
        }
    }

    /// Of a message that no save has recorded yet, loading an equal file keeps a copy in the tail.
    #[test]
    fn a_message_someone_else_saved_survives_the_rollback_of_a_later_edit() {
        let mut t = Saved::new();
        let path = t.dir.path().join(".state/meta.json");
        t.store.commit(true, &mut t.meta, &path).unwrap();
        t.store.items.push(user("c"));
        t.write_items(&t.store.items.clone());
        assert_eq!(t.load(), EditOutcome::NoOpReformat);
        t.write_items(&[user("bad")]);
        assert!(matches!(t.load(), EditOutcome::Adopted { .. }));
        assert!(t.store.rollback_pending(&mut t.meta).unwrap());
        assert_eq!(texts(&t.store.items), ["a", "b", "c"]);
    }

    fn unsnapshotted() -> Value {
        serde_json::json!({"role": "user", "content": [{"type": "image", "path": "/none.png"}]})
    }

    /// An edit is pending and Stage 1 was tried. None of that changes if a start fails at any of
    /// its writes and is repeated, also if the file is reformatted in between, or if the recovery
    /// adds a snapshot, so that it saves something else than it read.
    #[test]
    fn a_repeated_recovery_keeps_the_pending_edit_as_it_was() {
        for snapshot in [false, true] {
            for (renamed, reformatted) in
                [(false, false), (false, true), (true, false), (true, true)]
            {
                for fail_at in 0..3 {
                    let case = format!("{snapshot} {renamed} {reformatted} {fail_at}");
                    let mut t = Saved::new();
                    let path = t.dir.path().join(".state/meta.json");
                    t.store.commit(true, &mut t.meta, &path).unwrap();
                    t.store.items = vec![user("A"), user("b")];
                    if snapshot {
                        t.store.items.push(unsnapshotted());
                    }
                    t.meta.cache_anchors = vec![1];
                    t.meta.set_edit_state(EditState::Pending {
                        grew_context: true,
                        tried_with_tail: true,
                        prev_cache_anchors: vec![1, 2],
                    });
                    t.commit().unwrap();
                    t.restart();
                    let before = t.meta.clone();
                    match renamed {
                        true => failpoint::arm_after_rename(fail_at, usize::MAX),
                        false => failpoint::arm(Some(fail_at), usize::MAX),
                    }
                    t.recover().unwrap_err();
                    failpoint::disarm();
                    if reformatted {
                        let items: Value =
                            serde_json::from_slice(&std::fs::read(&t.store.path).unwrap()).unwrap();
                        t.write(items.to_string());
                    }
                    assert_eq!(t.recover().unwrap(), StartRecovery::Consistent, "{case}");
                    let sha = t.meta.transcript_sha.clone();
                    let expected = Meta {
                        transcript_sha: sha.clone(),
                        ..before
                    };
                    let json = |meta: &Meta| serde_json::to_value(meta).unwrap();
                    assert_eq!(json(&t.meta), json(&expected), "{case}");
                    let raw = std::fs::read(&t.store.path).unwrap();
                    assert_eq!(sha, sha256_hex(&raw), "{case}");
                    t.assert_saved();
                }
            }
        }
    }

    /// A start finds something else in the file than the one before it, and fails, too, before it
    /// replaces that. If the first file is there again then, its metadata has to belong to it: an
    /// edit that no request accepted stays pending, and history that was clean stays clean.
    #[test]
    fn a_failed_recovery_of_another_file_does_not_change_what_belongs_to_this_one() {
        for pending in [false, true] {
            for first_fails in [false, true] {
                for other in [
                    "{broken",
                    r#"{"items": [{"role": "user", "content": "other"}]}"#,
                ] {
                    let case = format!("{pending} {first_fails} {other}");
                    let mut t = Saved::new();
                    let path = t.dir.path().join(".state/meta.json");
                    t.store.commit(true, &mut t.meta, &path).unwrap();
                    t.store.items.push(unsnapshotted());
                    t.meta.cache_anchors = vec![1, 3];
                    if pending {
                        t.meta.cache_anchors = vec![1];
                        t.meta.set_edit_state(EditState::Pending {
                            grew_context: true,
                            tried_with_tail: true,
                            prev_cache_anchors: vec![1, 2],
                        });
                    }
                    t.commit().unwrap();
                    t.restart();
                    let before = t.meta.clone();
                    if first_fails {
                        failpoint::arm_after_rename(usize::from(pending), usize::MAX);
                        t.recover().unwrap_err();
                        failpoint::disarm();
                    }
                    let raw = std::fs::read(&t.store.path).unwrap();

                    t.write(other);
                    failpoint::arm(Some(0), usize::MAX);
                    t.recover().unwrap_err();
                    failpoint::disarm();
                    assert_eq!(std::fs::read(&t.store.path).unwrap(), other.as_bytes());
                    // It is not known to the store either, so a save would keep a copy.
                    assert!(t.store.on_disk.is_empty(), "{case}");

                    t.write(raw);
                    assert_eq!(t.recover().unwrap(), StartRecovery::Consistent, "{case}");
                    let meta = &t.meta;
                    assert_eq!(meta.transcript_edit_pending, pending, "{case}");
                    assert_eq!(meta.rollback_tried_with_tail, pending, "{case}");
                    assert_eq!(meta.cache_anchors, before.cache_anchors, "{case}");
                    assert_eq!(meta.prev_cache_anchors, before.prev_cache_anchors, "{case}");
                    assert_eq!(t.store.items.len(), 3, "{case}");
                    t.assert_saved();
                }
            }
        }
    }

    /// Someone edits the file after a start that failed once it had replaced it.
    #[test]
    fn an_edit_between_two_starts_is_still_an_edit() {
        let mut t = Saved::new();
        let path = t.dir.path().join(".state/meta.json");
        t.store.commit(true, &mut t.meta, &path).unwrap();
        t.restart();
        failpoint::arm_after_rename(0, usize::MAX);
        t.recover().unwrap_err();
        failpoint::disarm();
        t.write_items(&[user("A"), user("b")]);
        assert_eq!(t.recover().unwrap(), StartRecovery::PendingEdit);
        assert!(t.meta.transcript_edit_pending);
        assert_eq!(texts(&t.store.items), ["A", "b"]);
    }

    /// Of a provider switch, `transcript.json` has items that would be refused as an edit. They
    /// are not if the store saved them itself, also when that save failed after its rename.
    #[test]
    fn a_repeated_recovery_does_not_question_what_the_first_one_saved() {
        for (renamed, reformatted) in [(false, false), (false, true), (true, false), (true, true)] {
            let case = format!("renamed: {renamed}, reformatted: {reformatted}");
            let mut t = Saved::new();
            t.meta.transcript_format = Some(ProviderKind::Anthropic);
            let path = t.dir.path().join(".state/meta.json");
            t.store.commit(true, &mut t.meta, &path).unwrap();
            t.store.items.extend([
                serde_json::json!({"role": "tool", "tool_call_id": "x", "content": "o"}),
                unsnapshotted(),
            ]);
            assert!(foreign_item(&t.store.items, ProviderKind::Anthropic).is_some());
            t.commit().unwrap();
            t.restart();
            match renamed {
                true => failpoint::arm_after_rename(0, usize::MAX),
                false => failpoint::arm(Some(0), usize::MAX),
            }
            t.recover().unwrap_err();
            failpoint::disarm();
            if reformatted {
                let items: Value =
                    serde_json::from_slice(&std::fs::read(&t.store.path).unwrap()).unwrap();
                t.write(items.to_string());
            }
            assert_eq!(t.recover().unwrap(), StartRecovery::Consistent, "{case}");
            assert_eq!(t.store.items.len(), 4, "{case}");
            t.assert_saved();
            assert!(t.copies().is_empty(), "{case}");
        }
    }

    /// `meta.json` is written first, then `transcript.json`.
    #[test]
    fn a_compaction_that_failed_is_not_an_edit() {
        for renamed in [false, true] {
            let mut t = Saved::new();
            let old = std::fs::read(&t.store.path).unwrap();
            match renamed {
                true => failpoint::arm_after_rename(1, usize::MAX),
                false => failpoint::arm(Some(1), usize::MAX),
            }
            let path = t.dir.path().join(".state/meta.json");
            let done = t.store.compact(&mut t.meta, &path, vec![user("s")], 100, 0);
            failpoint::disarm();
            done.unwrap_err();
            assert_eq!(std::fs::read(&t.store.path).unwrap() == old, !renamed);
            t.store.items.push(user("d"));
            assert_eq!(t.load(), EditOutcome::Unchanged, "{renamed}");
            assert_eq!(texts(&t.store.items), ["s", "d"]);
            assert_eq!(t.meta.transcript_edits, 0);

            // Someone puts the longer history back, or edits it where it still is.
            let edit = if renamed { "a" } else { "A" };
            t.write_items(&[user(edit), user("b")]);
            assert!(matches!(t.load(), EditOutcome::Adopted { .. }), "{renamed}");
            assert_eq!(texts(&t.store.items), [edit, "b", "d"]);
        }
    }

    /// The copy cannot be written: the edit stays, and is found again.
    #[test]
    fn an_edit_that_cannot_be_copied_is_not_replaced() {
        for fail_at in [1, 2] {
            let mut t = Saved::new();
            let edit = TranscriptStore::serialize_items(&[user("edited")]).unwrap();
            t.write(&edit);
            failpoint::arm(Some(fail_at), usize::MAX);
            t.commit().unwrap_err();
            failpoint::disarm();
            assert_eq!(std::fs::read(&t.store.path).unwrap(), edit);
            assert!(t.copies().is_empty());
            t.commit().unwrap();
            t.assert_saved();
            assert_eq!(t.copies(), [edit]);
        }
    }

    /// Another program changes the file before each attempt of a save to replace it.
    #[test]
    fn a_save_gives_up_on_a_file_that_keeps_changing() {
        for changes in [MAX_REPLACED_EDITS, MAX_REPLACED_EDITS + 1] {
            let mut t = Saved::new();
            let history = t.store.items.clone();
            let edit = |n: usize| TranscriptStore::serialize_items(&[user(&n.to_string())]);
            let (path, mut writes) = (t.store.path.clone(), 0);
            failpoint::watch(Some(Box::new(move || {
                // An attempt, the list and the copy make one round.
                if writes % 3 == 0 && writes / 3 < changes {
                    std::fs::write(&path, edit(writes / 3).unwrap()).unwrap();
                }
                writes += 1;
            })));
            let saved = t.commit();
            failpoint::watch(None);
            let copied: Vec<_> = (0..MAX_REPLACED_EDITS).map(|n| edit(n).unwrap()).collect();
            assert_eq!(t.copies(), copied);
            assert_eq!(t.store.items, history);
            if changes == MAX_REPLACED_EDITS {
                saved.unwrap();
                t.assert_saved();
            } else {
                let error = saved.unwrap_err().to_string();
                assert!(error.contains("keeps changing"), "{error}");
                let last = edit(MAX_REPLACED_EDITS).unwrap();
                assert_eq!(std::fs::read(&t.store.path).unwrap(), last);
                assert!(matches!(t.load(), EditOutcome::Adopted { .. }));
            }
        }
    }

    /// The file loses its read permission after the last look. An edit in it could not be copied,
    /// so the save fails, whether there is one or not.
    #[cfg(unix)]
    #[test]
    fn a_file_that_may_not_be_read_is_not_replaced() {
        use std::os::unix::fs::PermissionsExt;
        let mode = |path: &Path, bits| {
            std::fs::set_permissions(path, std::fs::Permissions::from_mode(bits)).unwrap();
        };
        for edited in [false, true] {
            let mut t = Saved::new();
            assert_eq!(t.load(), EditOutcome::Unchanged);
            if edited {
                t.write(TranscriptStore::serialize_items(&[user("edited")]).unwrap());
            }
            let before = std::fs::read(&t.store.path).unwrap();
            mode(&t.store.path, 0o200);
            if std::fs::read(&t.store.path).is_ok() {
                return; // running as root: permissions do not apply
            }
            t.store.items.push(user("later"));
            let error = t.commit().unwrap_err();
            assert!(
                matches!(&error, SessionError::Io(e) if e.kind() == ErrorKind::PermissionDenied),
                "{error}"
            );
            mode(&t.store.path, 0o600);
            assert_eq!(std::fs::read(&t.store.path).unwrap(), before);
            assert!(t.copies().is_empty());

            t.commit().unwrap();
            t.assert_saved();
            let expected: &[Vec<u8>] = if edited { &[before] } else { &[] };
            assert_eq!(t.copies(), expected);
        }
    }

    /// The save fails after the copy, so the edit is still there to be adopted.
    #[test]
    fn an_edit_that_was_copied_but_not_replaced_is_adopted_later() {
        let mut t = Saved::new();
        let edit = TranscriptStore::serialize_items(&[user("edited")]).unwrap();
        t.write(&edit);
        // The first attempt, the list, the copy, the second attempt.
        failpoint::arm(Some(3), usize::MAX);
        t.commit().unwrap_err();
        failpoint::disarm();
        assert_eq!(std::fs::read(&t.store.path).unwrap(), edit);
        assert_eq!(t.copies(), [edit]);
        assert!(matches!(t.load(), EditOutcome::Adopted { .. }));
        assert_eq!(t.store.items, [user("edited")]);
    }

    /// Recovery reads the file and then saves it: `meta.json` first for a pending edit.
    #[test]
    fn an_edit_right_before_recovery_saves_is_copied() {
        let t = Saved::new();
        t.write(TranscriptStore::serialize_items(&[user("pending")]).unwrap());
        let mut store = TranscriptStore::new(t.dir.path());
        let (path, mut first) = (store.path.clone(), true);
        store.set_crash_hook(move |point| {
            if point == CrashPoint::Meta && std::mem::take(&mut first) {
                std::fs::write(&path, "{late").unwrap();
            }
            false
        });
        let mut meta = t.meta.clone();
        let meta_path = t.dir.path().join(".state/meta.json");
        store
            .recover_on_start(&mut meta, &meta_path, t.dir.path(), 1_000)
            .unwrap();
        assert_eq!(store.items, [user("pending")]);
        assert_eq!(t.copies(), [b"{late"]);
    }

    /// What the store wrote or tried to write once is an edit if someone puts it back later.
    #[test]
    fn an_older_version_that_is_put_back_is_an_edit() {
        type Attempt = fn(&mut Saved);
        let cases: [(&str, Attempt); 5] = [
            ("never written", |t| {
                failpoint::arm(Some(0), usize::MAX);
                t.commit().unwrap_err();
                failpoint::disarm();
            }),
            ("not renamed", |t| {
                // A directory cannot be replaced by a file.
                let saved = std::fs::read(&t.store.path).unwrap();
                std::fs::remove_file(&t.store.path).unwrap();
                std::fs::create_dir(&t.store.path).unwrap();
                t.commit().unwrap_err();
                std::fs::remove_dir(&t.store.path).unwrap();
                t.write(saved);
            }),
            ("written, then replaced by an edit", |t| {
                failpoint::arm_after_rename(0, usize::MAX);
                t.commit().unwrap_err();
                failpoint::disarm();
                t.write(TranscriptStore::serialize_items(&[user("edited")]).unwrap());
                assert!(matches!(t.load(), EditOutcome::Adopted { .. }));
            }),
            ("written, then an edit was seen there", |t| {
                t.commit().unwrap();
                t.write("{other");
                // The edit cannot be copied, so it stays, and is not loaded.
                failpoint::arm(Some(1), usize::MAX);
                t.commit().unwrap_err();
                failpoint::disarm();
            }),
            ("a compaction that an edit stopped", |t| {
                let compacted = t.store.items.clone();
                t.write(TranscriptStore::serialize_items(&[user("edited")]).unwrap());
                let path = t.dir.path().join(".state/meta.json");
                let done = t.store.compact(&mut t.meta, &path, compacted, 100, 0);
                assert_eq!(done.unwrap(), None);
                assert!(matches!(t.load(), EditOutcome::Adopted { .. }));
            }),
        ];
        for (case, attempt) in cases {
            let mut t = Saved::new();
            t.store.items.push(user("old"));
            let old = TranscriptStore::serialize_items(&t.store.items).unwrap();
            attempt(&mut t);
            t.store.items = vec![user("a"), user("new")];
            t.store.saved_len = 1;
            t.write(&old);
            t.commit().unwrap();
            t.assert_saved();
            assert_eq!(t.copies(), [old], "{case}");
        }
    }

    /// The first write through a mapping updates the times of the file. Later ones do not, until
    /// the page was written back.
    #[cfg(unix)]
    #[test]
    fn an_edit_through_a_memory_mapping_is_found() {
        use std::os::fd::AsRawFd;
        let mut t = Saved::new();
        let old = std::fs::read(&t.store.path).unwrap();
        let at = old.iter().rposition(|byte| *byte == b'b').unwrap();
        let file = std::fs::File::options()
            .read(true)
            .write(true)
            .open(&t.store.path)
            .unwrap();
        // SAFETY: a new mapping of an open file, which stays as long as it is until the mapping is
        // gone, since a save replaces it by a rename.
        let map = unsafe {
            libc::mmap(
                std::ptr::null_mut(),
                old.len(),
                libc::PROT_READ | libc::PROT_WRITE,
                libc::MAP_SHARED,
                file.as_raw_fd(),
                0,
            )
        };
        assert_ne!(map, libc::MAP_FAILED);
        // SAFETY: `at` is inside of the mapping.
        let put = |byte: u8| unsafe { map.cast::<u8>().add(at).write_volatile(byte) };
        put(b'b');
        // Longer than the steps in which file systems count time.
        std::thread::sleep(std::time::Duration::from_millis(3_100));
        assert_eq!(t.load(), EditOutcome::Unchanged);
        put(b'X');
        t.commit().unwrap();
        // SAFETY: nothing uses the mapping any more.
        assert_eq!(unsafe { libc::munmap(map, old.len()) }, 0);
        t.assert_saved();
        let mut edit = old;
        edit[at] = b'X';
        assert_eq!(t.copies(), [edit]);
    }
}
