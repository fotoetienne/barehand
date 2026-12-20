//! The undo record of a provider switch.
//!
//! A switch saves the original files here before it changes any of them, and removes the
//! record as its last step. While the record is there, the switch has not happened: whoever
//! finds it (the store, the next open, a fork) takes a file that holds what the switch wrote
//! for the original. A file with any other content was not written by the switch and is left
//! as it is.

use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};

use crate::config::{Meta, PendingPrompt, PromptOverride};
use crate::session::{
    SessionError, sha256_hex, sync_dir, write_bytes_atomic_if, write_json_atomic, write_meta,
};

/// The part of `meta.json` that a switch changes.
#[derive(Debug, Clone, Serialize, Deserialize)]
struct SwitchedMeta {
    transcript_sha: String,
    transcript_edit_pending: bool,
    edit_grew_context: bool,
    rollback_tried_with_tail: bool,
    cache_anchors: Vec<usize>,
    prev_cache_anchors: Vec<usize>,
    prompt_transcript_path: Option<String>,
    prompt_override: Option<PromptOverride>,
    prompt_sha: Option<String>,
    prompt_no_tools: Option<bool>,
    prompt_pending: Option<PendingPrompt>,
}

/// One file a switch replaces.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub(crate) struct FileUndo {
    /// `None` when the file did not exist.
    original: Option<String>,
    /// Hash of what the switch writes.
    switched_sha: String,
}

impl FileUndo {
    /// Fails for a file that is not UTF-8, which the switch then leaves alone.
    pub(crate) fn new(path: &Path, switched: &[u8]) -> Result<Self, SessionError> {
        let original = read_if_exists(path)?
            .map(String::from_utf8)
            .transpose()
            .map_err(|e| std::io::Error::new(std::io::ErrorKind::InvalidData, e))?;
        Ok(Self {
            original,
            switched_sha: sha256_hex(switched),
        })
    }

    fn is_switched(&self, now: Option<&[u8]>) -> bool {
        now.is_some_and(|raw| sha256_hex(raw) == self.switched_sha)
    }

    /// The content `now` of the file, or the original if the switch wrote that.
    pub(crate) fn undone(&self, now: Option<Vec<u8>>) -> Option<Vec<u8>> {
        if self.is_switched(now.as_deref()) {
            self.original.clone().map(String::into_bytes)
        } else {
            now
        }
    }

    /// Restores the file at `path` if it holds what the switch wrote. That is checked again
    /// right before the file is replaced: other programs edit `transcript.json` without any
    /// lock, so an edit can only be lost in the instant between that check and the rename.
    fn restore(&self, path: &Path) -> Result<(), SessionError> {
        if !self.is_switched(read_if_exists(path)?.as_deref()) {
            return Ok(());
        }
        match &self.original {
            Some(text) => write_bytes_atomic_if(path, text.as_bytes(), || {
                Ok(self.is_switched(read_if_exists(path)?.as_deref()))
            }),
            None => Ok(std::fs::remove_file(path)?),
        }
    }
}

/// `.state/switch_undo.json`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub(crate) struct SwitchUndo {
    pub(crate) transcript: FileUndo,
    pub(crate) last_good: FileUndo,
    /// `None` when the switch does not change `prompt.md`.
    pub(crate) prompt: Option<FileUndo>,
    meta: SwitchedMeta,
}

impl SwitchUndo {
    pub(crate) fn path(state_dir: &Path) -> PathBuf {
        state_dir.join("switch_undo.json")
    }

    /// `meta` is what `meta.json` holds: the metadata in memory can be ahead of the files.
    pub(crate) fn new(
        transcript: FileUndo,
        last_good: FileUndo,
        prompt: Option<FileUndo>,
        meta: Meta,
    ) -> Self {
        Self {
            transcript,
            last_good,
            prompt,
            meta: SwitchedMeta {
                transcript_sha: meta.transcript_sha,
                transcript_edit_pending: meta.transcript_edit_pending,
                edit_grew_context: meta.edit_grew_context,
                rollback_tried_with_tail: meta.rollback_tried_with_tail,
                cache_anchors: meta.cache_anchors,
                prev_cache_anchors: meta.prev_cache_anchors,
                prompt_transcript_path: meta.prompt_transcript_path,
                prompt_override: meta.prompt_override,
                prompt_sha: meta.prompt_sha,
                prompt_no_tools: meta.prompt_no_tools,
                prompt_pending: meta.prompt_pending,
            },
        }
    }

    pub(crate) fn parse(raw: &[u8]) -> Result<Self, SessionError> {
        Ok(serde_json::from_slice(raw)?)
    }

    pub(crate) fn save(&self, state_dir: &Path) -> Result<(), SessionError> {
        write_json_atomic(&Self::path(state_dir), self).map(drop)
    }

    /// Makes `meta` describe the original files again.
    pub(crate) fn restore_meta(&self, meta: &mut Meta) {
        let old = self.meta.clone();
        meta.transcript_sha = old.transcript_sha;
        meta.transcript_edit_pending = old.transcript_edit_pending;
        meta.edit_grew_context = old.edit_grew_context;
        meta.rollback_tried_with_tail = old.rollback_tried_with_tail;
        meta.cache_anchors = old.cache_anchors;
        meta.prev_cache_anchors = old.prev_cache_anchors;
        meta.prompt_transcript_path = old.prompt_transcript_path;
        meta.prompt_override = old.prompt_override;
        meta.prompt_sha = old.prompt_sha;
        meta.prompt_no_tools = old.prompt_no_tools;
        meta.prompt_pending = old.prompt_pending;
    }

    /// Restores the files of the session in `dir` and then removes the record. Can be
    /// repeated after an error.
    pub(crate) fn undo(&self, dir: &Path, meta_path: &Path) -> Result<(), SessionError> {
        let state_dir = dir.join(".state");
        let mut files = vec![
            (&self.last_good, state_dir.join("transcript.last_good.json")),
            (&self.transcript, dir.join("transcript.json")),
        ];
        files.extend(self.prompt.as_ref().map(|p| (p, dir.join("prompt.md"))));

        if !Self::path(&state_dir).try_exists()? {
            let mut switched = false;
            for (file, path) in &files {
                switched |= file.is_switched(read_if_exists(path)?.as_deref());
            }
            if !switched {
                // Nothing was changed yet, or an earlier attempt got this far.
                return Ok(());
            }
            // The switch removed the record and then failed, as the removal may not last. It
            // has to be back before a file is restored.
            self.save(&state_dir)?;
        }
        for (file, path) in &files {
            file.restore(path)?;
        }
        // An earlier attempt may have restored a file and failed to sync its directory. The
        // save of `meta.json` does this for `.state`.
        sync_dir(dir)?;
        // Saved before the record goes, so that a fork which read a switched file either sees
        // the record or reads again. Only the switched part changes: the rest may be newer.
        let mut meta: Meta = serde_json::from_slice(&std::fs::read(meta_path)?)?;
        self.restore_meta(&mut meta);
        write_meta(meta_path, &meta)?;
        match remove_record(&state_dir) {
            // Gone, but a power loss may bring it back. That does no harm: the files are the
            // original ones, and the next save of `meta.json` syncs the directory.
            Err(_) if matches!(Self::path(&state_dir).try_exists(), Ok(false)) => Ok(()),
            result => result,
        }
    }
}

/// Removes the record. After an error it may be gone, or come back after a power loss.
pub(crate) fn remove_record(state_dir: &Path) -> Result<(), SessionError> {
    #[cfg(test)]
    crate::session::failpoint::before_write()?;
    match std::fs::remove_file(SwitchUndo::path(state_dir)) {
        Ok(()) => sync_dir(state_dir),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(()),
        Err(e) => Err(e.into()),
    }
}

/// Undoes a switch that a previous process did not finish in the session directory `dir`,
/// whose lock the caller holds. To be called before any of its files is used.
pub(crate) fn recover(dir: &Path) -> Result<Option<SwitchUndo>, SessionError> {
    let state_dir = dir.join(".state");
    let Some(raw) = read_if_exists(&SwitchUndo::path(&state_dir))? else {
        return Ok(None);
    };
    let undo = SwitchUndo::parse(&raw)?;
    undo.undo(dir, &state_dir.join("meta.json"))?;
    Ok(Some(undo))
}

/// The bytes of `path`; `None` when absent.
fn read_if_exists(path: &Path) -> Result<Option<Vec<u8>>, SessionError> {
    match std::fs::read(path) {
        Ok(raw) => Ok(Some(raw)),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(None),
        Err(e) => Err(e.into()),
    }
}
