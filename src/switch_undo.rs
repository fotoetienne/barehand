//! The undo record of a provider switch.
//!
//! [`crate::transcript::TranscriptStore::switch_api`] saves the original history here before
//! it converts the files, and removes the record as its last step. While the record is there,
//! the switch has not happened: whoever finds it (the store, the next start, a fork) takes a
//! file with the converted bytes for the original. A file with any other content was not
//! written by the switch and is left as it is.

use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};

use crate::config::Meta;
use crate::session::{SessionError, sha256_hex, write_json_atomic};

/// The part of `meta.json` that describes the history.
#[derive(Debug, Clone, Serialize, Deserialize)]
struct HistoryMeta {
    transcript_sha: String,
    transcript_edit_pending: bool,
    edit_grew_context: bool,
    rollback_tried_with_tail: bool,
    cache_anchors: Vec<usize>,
    prev_cache_anchors: Vec<usize>,
}

/// `.state/switch_undo.json`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub(crate) struct SwitchUndo {
    /// Hash of the converted transcript, which the switch writes to both files.
    converted_sha: String,
    /// The original files; `None` for one that did not exist.
    transcript: Option<String>,
    last_good: Option<String>,
    meta: HistoryMeta,
}

impl SwitchUndo {
    pub(crate) fn path(state_dir: &Path) -> PathBuf {
        state_dir.join("switch_undo.json")
    }

    /// Fails for a file that is not UTF-8, which the switch then leaves alone.
    pub(crate) fn new(
        converted: &[u8],
        transcript: Option<Vec<u8>>,
        last_good: Option<Vec<u8>>,
        meta: &Meta,
    ) -> Result<Self, SessionError> {
        let text = |bytes: Option<Vec<u8>>| {
            bytes
                .map(String::from_utf8)
                .transpose()
                .map_err(|e| std::io::Error::new(std::io::ErrorKind::InvalidData, e))
        };
        Ok(Self {
            converted_sha: sha256_hex(converted),
            transcript: text(transcript)?,
            last_good: text(last_good)?,
            meta: HistoryMeta {
                transcript_sha: meta.transcript_sha.clone(),
                transcript_edit_pending: meta.transcript_edit_pending,
                edit_grew_context: meta.edit_grew_context,
                rollback_tried_with_tail: meta.rollback_tried_with_tail,
                cache_anchors: meta.cache_anchors.clone(),
                prev_cache_anchors: meta.prev_cache_anchors.clone(),
            },
        })
    }

    pub(crate) fn parse(raw: &[u8]) -> Result<Self, SessionError> {
        Ok(serde_json::from_slice(raw)?)
    }

    pub(crate) fn save(&self, state_dir: &Path) -> Result<(), SessionError> {
        write_json_atomic(&Self::path(state_dir), self).map(drop)
    }

    /// Makes `meta` describe the original history again.
    pub(crate) fn restore_meta(&self, meta: &mut Meta) {
        let old = self.meta.clone();
        meta.transcript_sha = old.transcript_sha;
        meta.transcript_edit_pending = old.transcript_edit_pending;
        meta.edit_grew_context = old.edit_grew_context;
        meta.rollback_tried_with_tail = old.rollback_tried_with_tail;
        meta.cache_anchors = old.cache_anchors;
        meta.prev_cache_anchors = old.prev_cache_anchors;
    }

    fn is_converted(&self, now: Option<&[u8]>) -> bool {
        now.is_some_and(|raw| sha256_hex(raw) == self.converted_sha)
    }

    /// What `transcript.json` has to be replaced with (`Some(None)`: removed), given its
    /// content `now`; `None` when the switch did not write that.
    pub(crate) fn transcript(&self, now: Option<&[u8]>) -> Option<Option<&[u8]>> {
        self.is_converted(now)
            .then(|| self.transcript.as_deref().map(str::as_bytes))
    }

    /// [`Self::transcript`] for `last_good`.
    pub(crate) fn last_good(&self, now: Option<&[u8]>) -> Option<Option<&[u8]>> {
        self.is_converted(now)
            .then(|| self.last_good.as_deref().map(str::as_bytes))
    }
}
