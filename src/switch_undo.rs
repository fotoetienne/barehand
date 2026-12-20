//! The undo record of a provider switch.
//!
//! A switch saves the original files here before it changes any of them, and removes the
//! record as its last step. While the record is there, the switch has not happened: whoever
//! finds it (the store, the next open, a fork) takes a file that holds what the switch wrote
//! for the original. A file with any other content was edited by someone else and is kept. The
//! one exception is an edit of the switched transcript, which the old provider cannot read:
//! it is set aside in a file of its own, and the original is restored.

use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::config::{Meta, PendingPrompt, PromptOverride, ProviderKind};
use crate::session::{
    SessionError, sha256_hex, sync_dir, write_bytes_atomic, write_bytes_atomic_if,
    write_json_atomic, write_meta,
};
use crate::transcript::{TranscriptStore, parse_items};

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

/// What `transcript.json` has to hold, and whether it held an edit that this replaces.
#[derive(Debug, PartialEq)]
pub(crate) struct UndoneTranscript {
    pub(crate) content: Option<Vec<u8>>,
    edit_replaced: bool,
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
}

/// Whether a request to `provider` can hold `item`, as far as its structure says. Text alone
/// fits every format, so an item without a sign of another one does.
fn readable_by(provider: ProviderKind, item: &Value) -> bool {
    use ProviderKind::{Anthropic, OpenaiChat, OpenaiResponses};
    let chat_item = item["role"] == "tool" || item["tool_calls"].is_array();
    // `{"type": "image", "path": ..}` works everywhere, as an item and as a block.
    let typed_item = item["type"].as_str().is_some_and(|t| t != "image");
    if (chat_item && provider != OpenaiChat) || (typed_item && provider != OpenaiResponses) {
        return false;
    }
    let blocks = item["content"].as_array().map_or(&[][..], Vec::as_slice);
    blocks.iter().all(|block| {
        let formats: &[ProviderKind] = match block["type"].as_str().unwrap_or("") {
            "input_text" | "output_text" | "input_image" | "input_file" => &[OpenaiResponses],
            "text" => &[Anthropic, OpenaiChat],
            "image_url" => &[OpenaiChat],
            "tool_use" | "tool_result" | "thinking" | "redacted_thinking" => &[Anthropic],
            "image" if block["source"].is_object() => &[Anthropic],
            _ => return true,
        };
        formats.contains(&provider)
    })
}

/// Replaces the content of `path` by what `undone` makes of it. The content is compared again
/// right before that: other programs edit `transcript.json` without any lock, so an edit can
/// only be lost in the instant between the comparison and the rename.
fn restore(
    path: &Path,
    mut undone: impl FnMut(Option<Vec<u8>>) -> Result<Option<Vec<u8>>, SessionError>,
) -> Result<(), SessionError> {
    loop {
        let now = read_if_exists(path)?;
        let original = undone(now.clone())?;
        if original == now {
            return Ok(());
        }
        let Some(bytes) = original else {
            return Ok(std::fs::remove_file(path)?);
        };
        if write_bytes_atomic_if(path, &bytes, || Ok(read_if_exists(path)? == now))? {
            return Ok(());
        }
        // Edited meanwhile.
    }
}

/// `.state/switch_undo.json`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub(crate) struct SwitchUndo {
    transcript: FileUndo,
    /// The provider that was switched from.
    src: ProviderKind,
    pub(crate) last_good: FileUndo,
    /// `None` when the switch does not change `prompt.md`.
    pub(crate) prompt: Option<FileUndo>,
    meta: SwitchedMeta,
    /// The converted transcript is in `transcript.json`, or someone edited it there. Only
    /// the process that switched knows.
    #[serde(skip)]
    pub(crate) transcript_written: bool,
    /// Where an edit of the converted transcript was saved.
    #[serde(skip)]
    edit_set_aside: Option<PathBuf>,
}

impl SwitchUndo {
    pub(crate) fn path(state_dir: &Path) -> PathBuf {
        state_dir.join("switch_undo.json")
    }

    /// `meta` is what `meta.json` holds: the metadata in memory can be ahead of the files.
    pub(crate) fn new(
        src: ProviderKind,
        transcript: FileUndo,
        last_good: FileUndo,
        prompt: Option<FileUndo>,
        meta: Meta,
    ) -> Self {
        Self {
            transcript,
            src,
            transcript_written: false,
            edit_set_aside: None,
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

    /// Whether `now` is what the switch writes to `transcript.json`.
    pub(crate) fn is_switched_transcript(&self, now: Option<&[u8]>) -> bool {
        self.transcript.is_switched(now)
    }

    /// [`FileUndo::undone`] for `transcript.json`, which may have been edited since. An edit
    /// of the original is kept. An edit of the converted transcript is replaced: the old
    /// provider may not be able to read it, and converting it back would lose what the first
    /// conversion dropped.
    pub(crate) fn undone_transcript(&self, now: Option<Vec<u8>>) -> UndoneTranscript {
        let original = self.transcript.original.as_deref().map(str::as_bytes);
        let keep = |content| UndoneTranscript {
            content,
            edit_replaced: false,
        };
        let Some(raw) = now else {
            return keep(None);
        };
        let items = parse_items(&raw).ok();
        if original.is_some_and(|o| o == raw || (items.is_some() && parse_items(o).ok() == items)) {
            return keep(Some(raw));
        }
        // Compared as the switch writes it, so that a mere reformat is not an edit.
        let canonical = items
            .as_deref()
            .and_then(|items| TranscriptStore::serialize_items(items).ok());
        if self.is_switched_transcript(canonical.as_deref()) {
            return keep(original.map(<[u8]>::to_vec));
        }
        let unreadable = items
            .iter()
            .flatten()
            .any(|item| !readable_by(self.src, item));
        if self.transcript_written || unreadable {
            return UndoneTranscript {
                content: original.map(<[u8]>::to_vec),
                edit_replaced: true,
            };
        }
        keep(Some(raw))
    }

    /// Restores the files of the session in `dir` and then removes the record. Can be
    /// repeated after an error. Returns where an edit of the converted transcript was saved.
    pub(crate) fn undo(
        &mut self,
        dir: &Path,
        meta_path: &Path,
    ) -> Result<Option<PathBuf>, SessionError> {
        let state_dir = dir.join(".state");
        let last_good_path = state_dir.join("transcript.last_good.json");
        let transcript_path = dir.join("transcript.json");
        let prompt_path = dir.join("prompt.md");

        if Self::path(&state_dir).try_exists()? {
            // Written again by an earlier attempt, perhaps, that could not sync it. It has to
            // last before a file is restored.
            sync_dir(&state_dir)?;
        } else {
            let transcript = read_if_exists(&transcript_path)?;
            let last_good = read_if_exists(&last_good_path)?;
            let prompt = read_if_exists(&prompt_path)?;
            let switched = self.last_good.is_switched(last_good.as_deref())
                || self
                    .prompt
                    .as_ref()
                    .is_some_and(|p| p.is_switched(prompt.as_deref()))
                || self.undone_transcript(transcript.clone()).content != transcript;
            if !switched {
                // Nothing was changed yet, or an earlier attempt got this far.
                return Ok(self.edit_set_aside.clone());
            }
            // The switch removed the record and then failed, as the removal may not last. It
            // has to be back before a file is restored.
            self.save(&state_dir)?;
        }
        restore(&last_good_path, |now| Ok(self.last_good.undone(now)))?;
        let mut set_aside = None;
        restore(&transcript_path, |now| {
            let undone = self.undone_transcript(now.clone());
            if let (true, Some(edit)) = (undone.edit_replaced, now) {
                // Named by its content, so that trying again does not save it twice.
                let path = state_dir.join(format!("switch_edit.{}.json", &sha256_hex(&edit)[..12]));
                write_bytes_atomic(&path, &edit)?;
                set_aside = Some(path);
            }
            Ok(undone.content)
        })?;
        self.edit_set_aside = set_aside.or(self.edit_set_aside.take());
        // From here on, an edit is one of the original.
        self.transcript_written = false;
        if let Some(prompt) = &self.prompt {
            restore(&prompt_path, |now| Ok(prompt.undone(now)))?;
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
            Err(_) if matches!(Self::path(&state_dir).try_exists(), Ok(false)) => {}
            result => result?,
        }
        Ok(self.edit_set_aside.clone())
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
/// whose lock the caller holds. To be called before any of its files is used. Also returns
/// where an edit of the converted transcript was saved.
pub(crate) fn recover(dir: &Path) -> Result<Option<(SwitchUndo, Option<PathBuf>)>, SessionError> {
    let state_dir = dir.join(".state");
    let Some(raw) = read_if_exists(&SwitchUndo::path(&state_dir))? else {
        return Ok(None);
    };
    let mut undo = SwitchUndo::parse(&raw)?;
    let edit = undo.undo(dir, &state_dir.join("meta.json"))?;
    Ok(Some((undo, edit)))
}

/// The bytes of `path`; `None` when absent.
pub(crate) fn read_if_exists(path: &Path) -> Result<Option<Vec<u8>>, SessionError> {
    match std::fs::read(path) {
        Ok(raw) => Ok(Some(raw)),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(None),
        Err(e) => Err(e.into()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::providers::convert::convert;
    use ProviderKind::{Anthropic, OpenaiChat, OpenaiResponses};
    use serde_json::json;

    /// A history with text, a tool call and its result, in the format of `kind`.
    fn history(kind: ProviderKind) -> Vec<Value> {
        let items = [
            json!({"type": "message", "role": "user", "content": [{"type": "input_text", "text": "question"}]}),
            json!({"type": "function_call", "call_id": "c1", "name": "bash", "arguments": "{}"}),
            json!({"type": "function_call_output", "call_id": "c1", "output": "listing"}),
            json!({"type": "message", "role": "assistant", "content": [{"type": "output_text", "text": "answer"}]}),
        ];
        convert(&items, OpenaiResponses, kind)
    }

    fn bytes(items: &[Value]) -> Vec<u8> {
        TranscriptStore::serialize_items(items).unwrap()
    }

    fn undo(src: ProviderKind, original: &[Value], switched: &[Value]) -> SwitchUndo {
        let file = || FileUndo {
            original: Some(String::from_utf8(bytes(original)).unwrap()),
            switched_sha: sha256_hex(&bytes(switched)),
        };
        let meta = Meta::new("id".into(), "key".into(), 0.0, None);
        SwitchUndo::new(src, file(), file(), None, meta)
    }

    #[test]
    fn an_edit_is_kept_only_if_the_old_provider_can_read_it() {
        for src in [OpenaiResponses, Anthropic, OpenaiChat] {
            for dst in [OpenaiResponses, Anthropic, OpenaiChat] {
                if src == dst {
                    continue;
                }
                let case = format!("{src:?} to {dst:?}");
                // Nothing of the new format is in the original or what it was converted to.
                for original in [history(src), Vec::new()] {
                    let undo = undo(src, &original, &convert(&original, src, dst));
                    let edit = Some(bytes(&history(dst)[1..]));
                    let undone = undo.undone_transcript(edit);
                    assert!(undone.edit_replaced, "{case}");
                    assert_eq!(undone.content, Some(bytes(&original)), "{case}");

                    let edit = Some(bytes(&history(src)[1..]));
                    let undone = undo.undone_transcript(edit.clone());
                    assert!(!undone.edit_replaced, "{case}");
                    assert_eq!(undone.content, edit, "{case}");
                }
            }
        }
        // An image that every provider takes does not hide one that only Anthropic does.
        let path = json!({"role": "user", "content": [{"type": "image", "path": "a.png"}]});
        let native = json!({"role": "user", "content": [
            {"type": "image", "path": "a.png"},
            {"type": "image", "source": {"type": "url", "url": "https://example.com/a.png"}},
        ]});
        for kind in [OpenaiResponses, OpenaiChat] {
            assert!(readable_by(kind, &path));
            assert!(!readable_by(kind, &native));
        }
        assert!(readable_by(Anthropic, &native));
    }

    #[test]
    fn a_reformat_of_the_converted_transcript_restores_the_original() {
        let reasoning = json!({"type": "reasoning", "id": "r1", "encrypted_content": "x"});
        let original = [vec![reasoning], history(OpenaiResponses)].concat();
        let switched = convert(&original, OpenaiResponses, Anthropic);
        let undo = undo(OpenaiResponses, &original, &switched);
        let compact = serde_json::to_vec(&json!({"items": switched})).unwrap();
        let undone = undo.undone_transcript(Some(compact));
        assert!(!undone.edit_replaced);
        assert_eq!(undone.content, Some(bytes(&original)));
    }

    #[test]
    fn an_edit_of_the_original_is_not_changed() {
        let original = history(OpenaiResponses);
        let mut undo = undo(OpenaiResponses, &original, &history(Anthropic));
        // Untyped, with a role and a block that a conversion would not keep.
        let edit = bytes(&[
            json!({"role": "developer", "content": "be brief"}),
            json!({"role": "user", "content": [{"type": "input_file", "file_id": "f1"}]}),
        ]);
        let undone = undo.undone_transcript(Some(edit.clone()));
        assert_eq!(undone.content, Some(edit.clone()));

        // Once the converted transcript was written, any edit is one of that.
        undo.transcript_written = true;
        let undone = undo.undone_transcript(Some(edit));
        assert!(undone.edit_replaced);
        assert_eq!(undone.content, Some(bytes(&original)));
        let undone = undo.undone_transcript(Some(bytes(&original)));
        assert!(!undone.edit_replaced);
    }
}
