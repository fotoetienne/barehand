//! The undo record of a provider switch.
//!
//! A switch saves the original files here before it changes any of them, and removes the
//! record as its last step. While the record is there, the switch has not happened: whoever
//! finds it (the store, the next open, a fork) restores the originals. `last_good` and
//! `prompt.md` are restored if they hold what the switch wrote. `transcript.json` is restored
//! whatever it holds, since anyone may edit it: content that is neither the original nor the
//! converted transcript is first saved in a file of its own, and reported.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};

use crate::config::{
    ConfigError, Meta, PendingPrompt, PromptOverride, ProviderKind, ProviderSettings,
    read_optional_file,
};
use crate::session::{
    SessionError, sha256_hex, sync_dir, write_bytes_atomic, write_bytes_atomic_if,
    write_json_atomic, write_meta,
};
use crate::transcript::{TranscriptStore, parse_items};

/// The part of `meta.json` that a switch changes.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
struct SwitchedMeta {
    transcript_sha: String,
    transcript_edit_pending: bool,
    edit_grew_context: bool,
    rollback_tried_with_tail: bool,
    cache_anchors: Vec<usize>,
    prev_cache_anchors: Vec<usize>,
    #[serde(default)]
    prefix_changed: bool,
    prompt_transcript_path: Option<String>,
    prompt_override: Option<PromptOverride>,
    prompt_sha: Option<String>,
    prompt_no_tools: Option<bool>,
    prompt_pending: Option<PendingPrompt>,
    /// Missing in a record of a version that did not save it, as in the `meta.json` of one.
    #[serde(default)]
    transcript_format: Option<ProviderKind>,
    #[serde(default)]
    provider_settings: BTreeMap<ProviderKind, ProviderSettings>,
}

impl SwitchedMeta {
    fn of(meta: Meta) -> Self {
        Self {
            transcript_sha: meta.transcript_sha,
            transcript_edit_pending: meta.transcript_edit_pending,
            edit_grew_context: meta.edit_grew_context,
            rollback_tried_with_tail: meta.rollback_tried_with_tail,
            cache_anchors: meta.cache_anchors,
            prev_cache_anchors: meta.prev_cache_anchors,
            prefix_changed: meta.prefix_changed,
            prompt_transcript_path: meta.prompt_transcript_path,
            prompt_override: meta.prompt_override,
            prompt_sha: meta.prompt_sha,
            prompt_no_tools: meta.prompt_no_tools,
            prompt_pending: meta.prompt_pending,
            transcript_format: meta.transcript_format,
            provider_settings: meta.provider_settings,
        }
    }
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

    pub(crate) fn original(&self) -> Option<&[u8]> {
        self.original.as_deref().map(str::as_bytes)
    }

    fn is_switched(&self, now: Option<&[u8]>) -> bool {
        now.is_some_and(|raw| sha256_hex(raw) == self.switched_sha)
    }

    /// Whether the switch replaced the original by something else, and `now` is that.
    fn is_changed(&self, now: Option<&[u8]>) -> bool {
        self.is_switched(now) && self.original() != now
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

/// Replaces the content of `path` by what `undone` makes of it. The content is compared again
/// right before that: other programs edit `transcript.json` without any lock, so an edit can
/// only be lost in the instant between the comparison and the rename or removal.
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
        let unchanged = || Ok(read_if_exists(path)? == now);
        let restored = match original {
            Some(bytes) => write_bytes_atomic_if(path, &bytes, unchanged)?,
            None => {
                #[cfg(test)]
                crate::session::failpoint::before_write()?;
                let unchanged = unchanged()?;
                if unchanged {
                    std::fs::remove_file(path)?;
                }
                unchanged
            }
        };
        if restored {
            return Ok(());
        }
        // Edited meanwhile.
    }
}

/// `.state/switch_undo.json`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub(crate) struct SwitchUndo {
    transcript: FileUndo,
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
            meta: SwitchedMeta::of(meta),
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
        meta.prefix_changed = old.prefix_changed;
        meta.prompt_transcript_path = old.prompt_transcript_path;
        meta.prompt_override = old.prompt_override;
        meta.prompt_sha = old.prompt_sha;
        meta.prompt_no_tools = old.prompt_no_tools;
        meta.prompt_pending = old.prompt_pending;
        meta.transcript_format = old.transcript_format;
        meta.provider_settings = old.provider_settings;
    }

    /// The original `transcript.json`.
    pub(crate) fn original_transcript(&self) -> Option<Vec<u8>> {
        self.transcript.original.clone().map(String::into_bytes)
    }

    /// Whether the content `raw` of `transcript.json` is neither the original nor the converted
    /// transcript, so that it has to be saved before the original replaces it. A mere reformat
    /// of either holds nothing new. A field next to `items` does.
    pub(crate) fn is_transcript_edit(&self, raw: &[u8]) -> bool {
        let original = self.transcript.original();
        if original == Some(raw) || self.transcript.is_switched(Some(raw)) {
            return false;
        }
        let Some(document) = normalized(raw) else {
            return true;
        };
        // The switch writes the canonical form, which has no other field.
        let canonical = match (document["items"].as_array(), document.len()) {
            (Some(items), 1) => TranscriptStore::serialize_items(items).ok(),
            _ => None,
        };
        !self.transcript.is_switched(canonical.as_deref())
            && original.and_then(normalized) != Some(document)
    }

    /// Whether everything a switch changes is as it was before it. An edit of `last_good` or
    /// `prompt.md` stays, and does not count.
    fn is_undone(&self, dir: &Path, meta_path: &Path) -> Result<bool, SessionError> {
        let last_good = read_if_exists(&dir.join(".state").join("transcript.last_good.json"))?;
        let prompt = read_if_exists(&dir.join("prompt.md"))?;
        let meta: Meta = serde_json::from_slice(&std::fs::read(meta_path)?)?;
        Ok(!self.last_good.is_changed(last_good.as_deref())
            && !self
                .prompt
                .as_ref()
                .is_some_and(|p| p.is_changed(prompt.as_deref()))
            && read_if_exists(&dir.join("transcript.json"))? == self.original_transcript()
            && SwitchedMeta::of(meta) == self.meta)
    }

    /// Restores the files of the session in `dir` and then removes the record. Can be
    /// repeated after an error. An edit of `transcript.json` is saved, see [`set_edit_aside`];
    /// returns the file it is in.
    pub(crate) fn undo(
        &self,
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
            if self.is_undone(dir, meta_path)? {
                // Someone else, or an earlier attempt, got this far.
                return Ok(None);
            }
            // The switch removed the record and then failed, as the removal may not last. It
            // has to be back before a file is restored.
            self.save(&state_dir)?;
        }
        restore(&last_good_path, |now| Ok(self.last_good.undone(now)))?;
        let mut saved_as = None;
        restore(&transcript_path, |now| {
            if let Some(edit) = now.filter(|raw| self.is_transcript_edit(raw)) {
                saved_as = Some(set_edit_aside(&state_dir, EditKind::Undone, &edit)?);
            }
            Ok(self.original_transcript())
        })?;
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
            // Gone, but a power loss may bring it back until the next save of `meta.json` syncs
            // the directory. The files are the original ones, so undoing it again changes
            // nothing, unless a new transcript was saved just before: that is then set aside.
            Err(_) if matches!(Self::path(&state_dir).try_exists(), Ok(false)) => {}
            result => result?,
        }
        Ok(saved_as)
    }
}

/// `.state/switch_edits.unreported`: the names of the files that [`set_edit_aside`] saved and
/// that nobody was told about yet, one per line.
pub(crate) fn unreported_path(state_dir: &Path) -> PathBuf {
    state_dir.join("switch_edits.unreported")
}

/// Why an edit of `transcript.json` was set aside. The name of its file says so.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum EditKind {
    /// Undoing a switch replaced it: `switch_edit.<hash>.json`.
    Undone,
    /// It is in the format of the provider used before a switch: `stale_edit.<hash>.json`.
    Stale,
    /// It was found right before a save replaced it, when it could not be loaded any more:
    /// `replaced_edit.<hash>.json`.
    Replaced,
}

impl EditKind {
    fn prefix(self) -> &'static str {
        match self {
            Self::Undone => "switch_edit",
            Self::Stale => "stale_edit",
            Self::Replaced => "replaced_edit",
        }
    }

    /// Of the edit saved as `path`.
    pub(crate) fn of(path: &Path) -> Self {
        let name = path.file_name().unwrap_or_default().to_string_lossy();
        [Self::Stale, Self::Replaced]
            .into_iter()
            .find(|kind| name.starts_with(kind.prefix()))
            .unwrap_or(Self::Undone)
    }
}

/// Saves an edit of `transcript.json` that is about to be replaced as
/// `.state/<prefix>.<hash>.json`. It is listed as unreported first, so that a process which
/// stops at any point after the save leaves it to the next one to report. Returns its path.
pub(crate) fn set_edit_aside(
    state_dir: &Path,
    kind: EditKind,
    edit: &[u8],
) -> Result<PathBuf, SessionError> {
    // Named by its content, so that trying again does not save it twice.
    let name = format!("{}.{}.json", kind.prefix(), &sha256_hex(edit)[..12]);
    let list_path = unreported_path(state_dir);
    let list = read_if_exists(&list_path)?.unwrap_or_default();
    let mut list = String::from_utf8_lossy(&list).into_owned();
    if !list.lines().any(|line| line == name) {
        list.push_str(&name);
        list.push('\n');
    }
    write_bytes_atomic(&list_path, list.as_bytes())?;
    let path = state_dir.join(name);
    write_bytes_atomic(&path, edit)?;
    Ok(path)
}

/// The edits that were set aside and not reported yet. A listed file that does not exist was
/// never saved, so its content was still in `transcript.json` for the next attempt.
pub(crate) fn unreported_edits(state_dir: &Path) -> Result<Vec<PathBuf>, SessionError> {
    let list = read_if_exists(&unreported_path(state_dir))?.unwrap_or_default();
    Ok(listed_edits(state_dir, &list)
        .into_iter()
        .filter(|path| path.is_file())
        .collect())
}

/// The files that `list`, the content of [`unreported_path`], names.
pub(crate) fn listed_edits(state_dir: &Path, list: &[u8]) -> Vec<PathBuf> {
    String::from_utf8_lossy(list)
        .lines()
        .map(|name| state_dir.join(name))
        .collect()
}

/// Records that all of [`unreported_edits`] were reported.
pub(crate) fn mark_edits_reported(state_dir: &Path) -> Result<(), SessionError> {
    match std::fs::remove_file(unreported_path(state_dir)) {
        Err(e) if e.kind() != std::io::ErrorKind::NotFound => Err(e.into()),
        _ => Ok(()),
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

/// What a switch recorded in [`Meta`] about the provider: the only fields needed here, of
/// `meta.json` and of the metadata in the undo record.
#[derive(Default, Deserialize)]
pub(crate) struct Recorded {
    #[serde(default)]
    pub(crate) transcript_format: Option<ProviderKind>,
    #[serde(default)]
    pub(crate) provider_settings: BTreeMap<ProviderKind, ProviderSettings>,
}

/// [`Meta::transcript_format`] of the session in `dir`. See [`recorded`].
pub(crate) fn recorded_format(dir: &Path) -> Result<Option<ProviderKind>, ConfigError> {
    Ok(recorded(dir)?.transcript_format)
}

/// What the session in `dir` recorded, as it is once an unfinished switch is undone. Takes no
/// lock and changes nothing, so a caller without the lock has to check again.
pub(crate) fn recorded(dir: &Path) -> Result<Recorded, ConfigError> {
    recorded_with(dir, read_optional_file)
}

fn recorded_with(
    dir: &Path,
    mut read: impl FnMut(&Path) -> Result<Option<String>, ConfigError>,
) -> Result<Recorded, ConfigError> {
    #[derive(Deserialize)]
    struct Record {
        meta: Recorded,
    }
    fn parse<T: serde::de::DeserializeOwned>(path: &Path, raw: &str) -> Result<T, ConfigError> {
        serde_json::from_str(raw).map_err(|e| {
            let message = format!("{}: {e}", path.display());
            std::io::Error::new(std::io::ErrorKind::InvalidData, message).into()
        })
    }
    let state_dir = dir.join(".state");
    let meta_path = state_dir.join("meta.json");
    let record_path = SwitchUndo::path(&state_dir);
    let mut meta = read(&meta_path)?;
    loop {
        // A switch saves the record before `meta.json`, and an undo removes it after that. So
        // without a record, `meta.json` counts if it did not change meanwhile.
        if let Some(raw) = read(&record_path)? {
            return Ok(parse::<Record>(&record_path, &raw)?.meta);
        }
        let now = read(&meta_path)?;
        if now == meta {
            return match now {
                Some(raw) => parse(&meta_path, &raw),
                None => Ok(Recorded::default()),
            };
        }
        meta = now;
    }
}

/// The whole document of a transcript, with a bare array in the form `{"items": [..]}`. `None`
/// when it holds no transcript.
fn normalized(raw: &[u8]) -> Option<Map<String, Value>> {
    parse_items(raw).ok()?;
    match serde_json::from_slice(raw).ok()? {
        Value::Object(document) => Some(document),
        items => Some(Map::from_iter([("items".to_string(), items)])),
    }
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
    use crate::config::ProviderKind::{Anthropic, OpenaiResponses};
    use crate::providers::convert::convert;
    use crate::session::failpoint;
    use serde_json::json;

    fn bytes(items: &[Value]) -> Vec<u8> {
        TranscriptStore::serialize_items(items).unwrap()
    }

    /// A Responses history. The conversion drops its reasoning.
    fn history() -> Vec<Value> {
        vec![
            json!({"type": "reasoning", "id": "r1", "encrypted_content": "x"}),
            json!({"type": "message", "role": "user", "content": [{"type": "input_text", "text": "question"}]}),
        ]
    }

    /// The files of a session whose switch to `switched` stopped before its last step.
    struct Stopped {
        root: tempfile::TempDir,
        undo: SwitchUndo,
    }

    impl Stopped {
        fn new(original: Option<&[u8]>, switched: &[u8]) -> Self {
            let root = tempfile::tempdir().unwrap();
            let state = root.path().join(".state");
            std::fs::create_dir(&state).unwrap();
            let live = root.path().join("transcript.json");
            let last_good = state.join("transcript.last_good.json");
            if let Some(original) = original {
                std::fs::write(&live, original).unwrap();
                std::fs::write(&last_good, original).unwrap();
            }
            let meta = Meta::new("id".into(), "key".into(), 0.0, None);
            write_meta(&state.join("meta.json"), &meta).unwrap();
            let undo = SwitchUndo::new(
                FileUndo::new(&live, switched).unwrap(),
                FileUndo::new(&last_good, switched).unwrap(),
                None,
                meta,
            );
            undo.save(&state).unwrap();
            std::fs::write(&live, switched).unwrap();
            std::fs::write(&last_good, switched).unwrap();
            Self { root, undo }
        }

        fn state(&self) -> PathBuf {
            self.root.path().join(".state")
        }

        fn live(&self) -> PathBuf {
            self.root.path().join("transcript.json")
        }

        fn undo(&self) -> Result<Option<PathBuf>, SessionError> {
            self.undo
                .undo(self.root.path(), &self.state().join("meta.json"))
        }

        /// The edits that are still to be reported.
        fn saved(&self) -> Vec<Vec<u8>> {
            unreported_edits(&self.state())
                .unwrap()
                .iter()
                .map(|path| std::fs::read(path).unwrap())
                .collect()
        }
    }

    #[test]
    fn the_format_of_an_unfinished_switch_is_the_original_one() {
        let session = Stopped::new(Some(&bytes(&history())), b"switched");
        let (dir, meta_path) = (session.root.path(), session.state().join("meta.json"));
        let mut meta: Meta = serde_json::from_slice(&std::fs::read(&meta_path).unwrap()).unwrap();
        meta.transcript_format = Some(Anthropic);
        let settings = ProviderSettings::of(&crate::Config::default());
        meta.provider_settings.insert(Anthropic, settings);
        write_meta(&meta_path, &meta).unwrap();
        // The last save of the switch is done, but its record is still there.
        assert_eq!(recorded_format(dir).unwrap(), None);
        assert!(recorded(dir).unwrap().provider_settings.is_empty());
        session.undo().unwrap();
        assert_eq!(recorded_format(dir).unwrap(), None);
        assert!(recorded(dir).unwrap().provider_settings.is_empty());

        write_meta(&meta_path, &meta).unwrap();
        assert_eq!(recorded_format(dir).unwrap(), Some(Anthropic));
        // A session that was not opened yet has no state.
        assert_eq!(recorded_format(&dir.join("new")).unwrap(), None);
        std::fs::write(&meta_path, "{").unwrap();
        let error = recorded_format(dir).unwrap_err().to_string();
        assert!(error.contains("meta.json"), "{error}");
    }

    #[test]
    fn a_format_read_while_the_switch_is_undone_is_the_original_one() {
        let session = Stopped::new(Some(&bytes(&history())), b"switched");
        let (dir, meta_path) = (session.root.path(), session.state().join("meta.json"));
        let mut meta: Meta = serde_json::from_slice(&std::fs::read(&meta_path).unwrap()).unwrap();
        meta.transcript_format = Some(Anthropic);
        write_meta(&meta_path, &meta).unwrap();
        let mut undone = false;
        let recorded = recorded_with(dir, |path| {
            // Between the first read of `meta.json` and the one of the record.
            if path.ends_with("switch_undo.json") && !std::mem::replace(&mut undone, true) {
                session.undo().unwrap();
            }
            read_optional_file(path)
        });
        assert!(undone);
        assert_eq!(recorded.unwrap().transcript_format, None);
    }

    #[test]
    fn whatever_is_neither_the_original_nor_the_converted_transcript_is_saved() {
        let original = history();
        let switched = convert(&original, OpenaiResponses, Anthropic);
        let compact = |items: &[Value]| serde_json::to_vec(&json!({"items": items})).unwrap();
        let with_notes =
            |items: &[Value]| serde_json::to_vec(&json!({"items": items, "notes": "x"})).unwrap();
        // The old provider can read this edit of the converted transcript, too.
        let plain = bytes(&[json!({"role": "user", "content": "question"})]);
        for (now, is_edit) in [
            (Some(bytes(&original)), false),
            (Some(compact(&original)), false),
            (Some(bytes(&switched)), false),
            (Some(compact(&switched)), false),
            (None, false),
            (Some(plain), true),
            (Some(bytes(&original[1..])), true),
            (Some(with_notes(&original)), true),
            (Some(with_notes(&switched)), true),
            (Some(serde_json::to_vec(&original).unwrap()), false),
            (Some(serde_json::to_vec(&switched).unwrap()), false),
            (Some(b"{\"items\": [".to_vec()), true),
            (Some(Vec::new()), true),
        ] {
            let case = format!("{:?}", now.as_deref().map(String::from_utf8_lossy));
            let stopped = Stopped::new(Some(&bytes(&original)), &bytes(&switched));
            match &now {
                Some(now) => std::fs::write(stopped.live(), now).unwrap(),
                None => std::fs::remove_file(stopped.live()).unwrap(),
            }
            assert!(recover(stopped.root.path()).unwrap().is_some());
            let live = std::fs::read(stopped.live()).unwrap();
            assert_eq!(live, bytes(&original), "{case}");
            let expected: Vec<_> = now.filter(|_| is_edit).into_iter().collect();
            assert_eq!(stopped.saved(), expected, "{case}");
            assert!(recover(stopped.root.path()).unwrap().is_none());
        }
    }

    /// The conversion of an empty transcript has the same bytes.
    #[test]
    fn an_edit_of_an_empty_transcript_is_saved() {
        let stopped = Stopped::new(Some(&bytes(&[])), &bytes(&[]));
        let edit = bytes(&history());
        std::fs::write(stopped.live(), &edit).unwrap();
        stopped.undo().unwrap();
        assert_eq!(std::fs::read(stopped.live()).unwrap(), bytes(&[]));
        assert_eq!(stopped.saved(), [edit]);
    }

    /// The record could not be saved, so the switch changed nothing, although the files hold
    /// what it would have written.
    #[test]
    fn a_switch_that_did_not_start_is_not_undone() {
        let stopped = Stopped::new(Some(&bytes(&[])), &bytes(&[]));
        remove_record(&stopped.state()).unwrap();
        failpoint::arm(None, 0);
        let undone = stopped.undo();
        assert_eq!(failpoint::disarm(), 0);
        undone.unwrap();
    }

    #[test]
    fn a_malformed_original_is_restored() {
        let stopped = Stopped::new(Some(b"{broken"), &bytes(&history()));
        std::fs::write(stopped.live(), b"{broken too").unwrap();
        stopped.undo().unwrap();
        assert_eq!(std::fs::read(stopped.live()).unwrap(), b"{broken");
        assert_eq!(stopped.saved(), [b"{broken too"]);
    }

    /// There is nothing to rename over the file then: it is removed, after another look at it.
    #[test]
    fn an_edit_right_before_a_new_file_is_removed_is_saved() {
        let stopped = Stopped::new(None, &bytes(&history()));
        let (live, edit) = (stopped.live(), bytes(&history()[1..]));
        // Write 0 syncs the undo record, 1 removes `last_good`, and 2 `transcript.json`.
        let mut writes = 0;
        let written = edit.clone();
        failpoint::watch(Some(Box::new(move || {
            if writes == 2 {
                std::fs::write(&live, &written).unwrap();
            }
            writes += 1;
        })));
        let undone = stopped.undo();
        failpoint::watch(None);
        undone.unwrap();
        assert!(!stopped.live().exists());
        assert!(!stopped.state().join("transcript.last_good.json").exists());
        assert_eq!(stopped.saved(), [edit]);
    }

    /// The restore of the transcript fails to sync, and the file is edited before the undo is
    /// tried again. Both that edit and an earlier one are saved and reported.
    #[test]
    fn edits_between_attempts_to_undo_are_all_saved() {
        let original = bytes(&history());
        let stopped = Stopped::new(Some(&original), &bytes(&[]));
        let edits = [bytes(&history()[1..]), bytes(&history()[..1])];
        std::fs::write(stopped.live(), &edits[0]).unwrap();
        // Write 0 syncs the undo record, 1 restores `last_good`, 2 and 3 set the edit aside.
        failpoint::arm_after_rename(4, usize::MAX);
        let undone = stopped.undo();
        failpoint::disarm();
        assert!(undone.is_err());
        assert_eq!(std::fs::read(stopped.live()).unwrap(), original);
        std::fs::write(stopped.live(), &edits[1]).unwrap();
        stopped.undo().unwrap();
        assert_eq!(std::fs::read(stopped.live()).unwrap(), original);
        assert_eq!(stopped.saved(), edits);
        mark_edits_reported(&stopped.state()).unwrap();
        assert!(stopped.saved().is_empty());
    }

    /// A process can stop at any write of an undo without losing the edit or its report.
    #[test]
    fn an_edit_survives_a_crash_at_any_write_of_the_undo() {
        let (original, edit) = (bytes(&history()), bytes(&history()[1..]));
        for crash_at in 0.. {
            let stopped = Stopped::new(Some(&original), &bytes(&[]));
            std::fs::write(stopped.live(), &edit).unwrap();
            failpoint::arm(None, crash_at);
            let _ = stopped.undo();
            let writes = failpoint::disarm();
            recover(stopped.root.path()).unwrap();
            let live = std::fs::read(stopped.live()).unwrap();
            assert_eq!(live, original, "crash at {crash_at}");
            assert_eq!(
                stopped.saved(),
                std::slice::from_ref(&edit),
                "crash at {crash_at}"
            );
            if writes <= crash_at {
                break;
            }
        }
    }

    /// A field next to `items` in the original is not one that someone added.
    #[test]
    fn a_reformat_of_an_original_with_other_fields_is_not_saved() {
        let original = json!({"notes": "x", "items": history()});
        let raw = serde_json::to_vec_pretty(&original).unwrap();
        let stopped = Stopped::new(Some(&raw), &bytes(&[]));
        std::fs::write(stopped.live(), serde_json::to_vec(&original).unwrap()).unwrap();
        stopped.undo().unwrap();
        assert_eq!(std::fs::read(stopped.live()).unwrap(), raw);
        assert!(stopped.saved().is_empty());
    }

    /// An empty transcript, whose conversion has the same bytes, with an edit state that the
    /// switch clears.
    fn empty_session() -> (tempfile::TempDir, TranscriptStore, Meta) {
        let root = tempfile::tempdir().unwrap();
        std::fs::create_dir(root.path().join(".state")).unwrap();
        let mut store = TranscriptStore::new(root.path());
        let mut meta = Meta::new("id".into(), "key".into(), 0.0, None);
        let meta_path = root.path().join(".state/meta.json");
        store.commit(true, &mut meta, &meta_path).unwrap();
        meta.transcript_edit_pending = true;
        meta.prev_cache_anchors = vec![0];
        write_meta(&meta_path, &meta).unwrap();
        (root, store, meta)
    }

    /// Only `meta.json` tells that the switch ran, once the undo record is gone.
    #[test]
    fn a_switch_that_changed_only_the_metadata_is_undone() {
        for edit in [None, Some(b"{broken")] {
            let (root, mut store, mut meta) = empty_session();
            let state = root.path().join(".state");
            let meta_path = state.join("meta.json");
            let read_meta =
                || serde_json::from_slice::<Meta>(&std::fs::read(&meta_path).unwrap()).unwrap();
            // Write 5 syncs the removal of the record, and 6 would write it again.
            failpoint::arm(Some(5), 6);
            let switched = store.switch_api(OpenaiResponses, Anthropic, &mut meta, &meta_path);
            failpoint::disarm();
            assert!(matches!(
                switched,
                Err(SessionError::SwitchNotUndone { .. })
            ));
            assert!(!SwitchUndo::path(&state).exists());
            assert!(!read_meta().transcript_edit_pending);
            if let Some(edit) = edit {
                std::fs::write(&store.path, edit).unwrap();
            }
            store.undo_unfinished_switch().unwrap();
            assert!(read_meta().transcript_edit_pending);
            assert_eq!(read_meta().prev_cache_anchors, [0]);
            assert_eq!(std::fs::read(&store.path).unwrap(), bytes(&[]));
            let saved: Vec<_> = unreported_edits(&state)
                .unwrap()
                .iter()
                .map(|path| std::fs::read(path).unwrap())
                .collect();
            assert_eq!(
                saved,
                edit.map(|e| e.to_vec()).into_iter().collect::<Vec<_>>()
            );
        }
    }

    /// The undo record cannot be saved, so there is no switch to undo, and an edit made at that
    /// moment is an ordinary one.
    #[test]
    fn an_edit_stays_when_the_switch_did_not_start() {
        let (root, mut store, mut meta) = empty_session();
        let state = root.path().join(".state");
        let (path, edit) = (store.path.clone(), bytes(&history()));
        let written = edit.clone();
        failpoint::watch(Some(Box::new(move || {
            std::fs::write(&path, &written).unwrap();
        })));
        failpoint::arm(None, 0);
        let meta_path = state.join("meta.json");
        let switched = store.switch_api(OpenaiResponses, Anthropic, &mut meta, &meta_path);
        failpoint::disarm();
        failpoint::watch(None);
        assert!(matches!(switched, Err(SessionError::Io(_))));
        assert_eq!(std::fs::read(&store.path).unwrap(), edit);
        store.undo_unfinished_switch().unwrap();
        assert_eq!(std::fs::read(&store.path).unwrap(), edit);
        assert!(unreported_edits(&state).unwrap().is_empty());
    }

    #[test]
    fn recovering_an_unfinished_switch_restores_prefix_changed() {
        let original = history();
        let switched = bytes(&convert(&original, OpenaiResponses, Anthropic));
        for before in [false, true] {
            let mut stopped = Stopped::new(Some(&bytes(&original)), &switched);
            stopped.undo.meta.prefix_changed = before;
            stopped.undo.save(&stopped.state()).unwrap();
            // The switch got as far as saving `meta.json`.
            let meta_path = stopped.state().join("meta.json");
            let mut meta = Meta::new("id".into(), "key".into(), 0.0, None);
            meta.prefix_changed = true;
            write_meta(&meta_path, &meta).unwrap();

            assert!(recover(stopped.root.path()).unwrap().is_some());
            let raw = std::fs::read(&meta_path).unwrap();
            let meta: Meta = serde_json::from_slice(&raw).unwrap();
            assert_eq!(meta.prefix_changed, before);
        }
        // A record from before the field existed is still readable.
        let stopped = Stopped::new(Some(&bytes(&original)), &switched);
        let mut old = serde_json::to_value(&stopped.undo).unwrap();
        old["meta"]
            .as_object_mut()
            .unwrap()
            .remove("prefix_changed");
        assert!(SwitchUndo::parse(old.to_string().as_bytes()).is_ok());
    }
}
