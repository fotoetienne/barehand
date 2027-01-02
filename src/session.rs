//! Session directory layout, crash-safe atomic JSON writes, `SessionLock`,
//! cross-process sync, `/fork`, and first-message `<context>` assembly.

use std::collections::BTreeMap;
use std::fs::{File, OpenOptions, TryLockError};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::{Command, Output};
#[cfg(feature = "cli")]
use std::sync::{Arc, OnceLock};

use barehand_core::types::{CacheKey, SessionId};
use rand::Rng;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use thiserror::Error;
use uuid::Uuid;

use crate::config::{
    CONFIG_VERSION, CONFIG_VERSION_KEY, Config, ConfigError, Meta, PromptOverride,
    append_to_prompt, parse_config_slice, render_session_prompt, retarget_replacement,
    strip_appended, strip_user_level_keys,
};
#[cfg(feature = "cli")]
use crate::lookup::Lookup;
use crate::resume::{
    PriorSession, RESUMED_FROM, SAVED_SETTINGS, TITLE, dir_name, title_of, update_session_json,
};
use crate::switch_undo::{EditKind, SwitchUndo, listed_edits, set_edit_aside, unreported_path};
use crate::transcript::CHARS_PER_TOKEN;

const MAX_USER_INSTRUCTIONS_CHARS: usize = 40_000;
/// The longest description in `<skills>`, with the mark of a cut.
const MAX_SKILL_DESCRIPTION_CHARS: usize = 250;
/// The longest `<skills>` section, about 2,000 tokens.
const MAX_SKILLS_CHARS: usize = 2_000 * CHARS_PER_TOKEN as usize;
const MAX_SESSION_ID_ATTEMPTS: usize = 8;
/// In `.state/`, see [`Session::prior_session_path`].
const PRIOR_SESSION_FILE: &str = "prior_session.txt";

#[derive(Debug, Error)]
pub enum SessionError {
    #[error("session is currently locked by another barehand process")]
    SessionBusy,
    #[error("I/O error in session storage: {0}")]
    Io(#[from] std::io::Error),
    #[error("JSON serialization error: {0}")]
    Json(#[from] serde_json::Error),
    #[error("configuration error: {0}")]
    Config(#[from] ConfigError),
    /// A provider switch failed and so did undoing it. The original files are kept, as a rule
    /// in `.state/switch_undo.json`; the next use of the session tries again.
    #[error(
        "{cause}; the provider switch could not be undone yet ({undo}), which is tried again \
         when the session is next used"
    )]
    SwitchNotUndone {
        #[source]
        cause: Box<SessionError>,
        /// Why undoing it failed.
        undo: Box<SessionError>,
    },
    /// Another program edited `transcript.json` while a provider switch was about to replace it,
    /// so the switch was not made.
    #[error(
        "transcript.json was edited while the provider was switched; the switch was not made{}",
        saved_as.as_ref().map_or_else(String::new, |path| {
            format!(", and the edit was saved as {}", path.display())
        })
    )]
    EditedDuringSwitch {
        /// The file that undoing the switch moved the edit to. `None` when it did not move it, so
        /// that it is still in `transcript.json`. As the cause of a [`Self::SwitchNotUndone`]
        /// this is always `None`, and the edit may be in either place.
        saved_as: Option<PathBuf>,
    },
}

/// The name of a temporary file of [`write_bytes_atomic`] starts and ends with these.
const TEMP_PREFIX: &str = ".barehand.";
const TEMP_SUFFIX: &str = ".tmp";

/// Writes `bytes` to a sibling temporary file in the same directory, calls `sync_all()`,
/// and atomically replaces `target` via rename.
///
/// This crate's unit tests skip the syncs: they simulate crashes with `failpoint`, which acts
/// before a write, and syncing is most of the time they would take.
pub fn write_bytes_atomic(target: &Path, bytes: &[u8]) -> Result<(), SessionError> {
    write_bytes_atomic_if(target, bytes, || Ok(true)).map(drop)
}

/// [`write_bytes_atomic`], unless `replace` says otherwise right before the rename. Returns
/// whether the file was replaced.
pub(crate) fn write_bytes_atomic_if(
    target: &Path,
    bytes: &[u8],
    replace: impl FnOnce() -> Result<bool, SessionError>,
) -> Result<bool, SessionError> {
    let replaced = replace_file_if(target, bytes, replace)?;
    if replaced {
        sync_replaced(target)?;
    }
    Ok(replaced)
}

/// The part of [`write_bytes_atomic_if`] up to the rename, for a caller that has to know whether
/// that took place when the rest fails. [`sync_replaced`] is the rest.
pub(crate) fn replace_file_if(
    target: &Path,
    bytes: &[u8],
    replace: impl FnOnce() -> Result<bool, SessionError>,
) -> Result<bool, SessionError> {
    #[cfg(test)]
    failpoint::before_write()?;
    let parent = parent_dir(target);
    std::fs::create_dir_all(parent)?;
    let mut tmp = tempfile::Builder::new()
        .prefix(TEMP_PREFIX)
        .suffix(TEMP_SUFFIX)
        .tempfile_in(parent)?;
    tmp.write_all(bytes)?;
    #[cfg(not(test))]
    tmp.as_file().sync_all()?;
    if !replace()? {
        return Ok(false);
    }
    #[cfg(test)]
    failpoint::before_rename()?;
    tmp.persist(target).map_err(|e| e.error)?;
    #[cfg(test)]
    failpoint::after_rename()?;
    Ok(true)
}

/// Makes the rename of [`replace_file_if`] durable. Not on Windows, where directories cannot be
/// opened for sync.
pub(crate) fn sync_replaced(target: &Path) -> Result<(), SessionError> {
    #[cfg(all(unix, not(test)))]
    std::fs::File::open(parent_dir(target))?.sync_all()?;
    #[cfg(test)]
    failpoint::after_write()?;
    let _ = target;
    Ok(())
}

/// The directory of `target`. A bare relative one has an empty parent, which is the current
/// directory.
fn parent_dir(target: &Path) -> &Path {
    match target.parent() {
        Some(p) if !p.as_os_str().is_empty() => p,
        _ => Path::new("."),
    }
}

/// Makes the renames and removals in `dir` durable. Unit tests count it as a write that can
/// fail.
pub(crate) fn sync_dir(dir: &Path) -> Result<(), SessionError> {
    #[cfg(test)]
    failpoint::before_write()?;
    #[cfg(all(unix, not(test)))]
    std::fs::File::open(if dir.as_os_str().is_empty() {
        Path::new(".")
    } else {
        dir
    })?
    .sync_all()?;
    let _ = dir;
    Ok(())
}

/// Makes atomic writes of the current thread fail, for crash tests: a rename happens wholly or
/// not at all, so a process that dies is one whose writes all fail from some point on.
#[cfg(test)]
pub(crate) mod failpoint {
    use std::cell::{Cell, RefCell};

    #[derive(Clone, Copy)]
    struct Plan {
        seen: usize,
        fail_at: Option<usize>,
        crash_at: usize,
        /// Where `fail_at` fails.
        place: Place,
    }

    #[derive(Clone, Copy, PartialEq)]
    enum Place {
        Start,
        /// The rename itself. Nothing took place.
        Rename,
        /// The rename took place, but its reply was lost, as a network file system can do.
        Reply,
        /// After the rename, as when the directory cannot be synced.
        Sync,
    }

    thread_local! {
        static PLAN: Cell<Option<Plan>> = const { Cell::new(None) };
        static WATCH: RefCell<Option<Box<dyn FnMut()>>> = const { RefCell::new(None) };
        static AT_RENAME: RefCell<Option<Box<dyn FnOnce()>>> = const { RefCell::new(None) };
    }

    /// Calls `f` before every atomic write of the current thread, until `None` is passed.
    pub(crate) fn watch(f: Option<Box<dyn FnMut()>>) {
        WATCH.set(f);
    }

    /// Counts writes from 0. Write `fail_at` fails alone; `crash_at` and all later ones fail.
    pub(crate) fn arm(fail_at: Option<usize>, crash_at: usize) {
        PLAN.set(Some(Plan {
            seen: 0,
            fail_at,
            crash_at,
            place: Place::Start,
        }));
    }

    /// [`arm`], but write `fail_at` replaces its file before it fails.
    pub(crate) fn arm_after_rename(fail_at: usize, crash_at: usize) {
        arm(Some(fail_at), crash_at);
        fail_in(Place::Sync);
    }

    /// [`arm`], but the rename of write `fail_at` fails. It `took_place` nevertheless, or not.
    /// Someone does `then` right after it.
    pub(crate) fn arm_rename(fail_at: usize, took_place: bool, then: impl FnOnce() + 'static) {
        arm(Some(fail_at), usize::MAX);
        fail_in(if took_place {
            Place::Reply
        } else {
            Place::Rename
        });
        AT_RENAME.set(Some(Box::new(then)));
    }

    fn fail_in(place: Place) {
        PLAN.set(PLAN.get().map(|p| Plan { place, ..p }));
    }

    /// Lets writes through again and returns how many were attempted.
    pub(crate) fn disarm() -> usize {
        PLAN.take().map_or(0, |p| p.seen)
    }

    pub(crate) fn before_write() -> std::io::Result<()> {
        WATCH.with_borrow_mut(|w| {
            if let Some(f) = w {
                f();
            }
        });
        let Some(mut plan) = PLAN.get() else {
            return Ok(());
        };
        let n = plan.seen;
        plan.seen += 1;
        PLAN.set(Some(plan));
        if n >= plan.crash_at || (plan.fail_at == Some(n) && plan.place == Place::Start) {
            return Err(std::io::Error::other("failpoint"));
        }
        Ok(())
    }

    pub(super) fn before_rename() -> std::io::Result<()> {
        fail_at_rename(Place::Rename)
    }

    pub(super) fn after_rename() -> std::io::Result<()> {
        fail_at_rename(Place::Reply)
    }

    fn fail_at_rename(place: Place) -> std::io::Result<()> {
        let failed = fail(place);
        if failed.is_err()
            && let Some(then) = AT_RENAME.take()
        {
            then();
        }
        failed
    }

    pub(super) fn after_write() -> std::io::Result<()> {
        fail(Place::Sync)
    }

    fn fail(place: Place) -> std::io::Result<()> {
        match PLAN.get() {
            Some(p) if p.place == place && p.fail_at == Some(p.seen - 1) => {
                Err(std::io::Error::other("failpoint at or after the rename"))
            }
            _ => Ok(()),
        }
    }
}

/// Serializes `value` as pretty JSON with trailing newline and writes it atomically.
pub fn write_json_atomic<T: Serialize>(target: &Path, value: &T) -> Result<Vec<u8>, SessionError> {
    let mut bytes = serde_json::to_vec_pretty(value)?;
    bytes.push(b'\n');
    write_bytes_atomic(target, &bytes)?;
    Ok(bytes)
}

/// One save of `meta.json`. Only the `save_id` tells it from another one, since that can describe
/// the same transcript.
#[derive(Debug, Clone, PartialEq, Eq, Deserialize)]
pub(crate) struct MetaSave {
    /// `None` if a version of barehand wrote the file that has no such ids.
    #[serde(default)]
    save_id: Option<String>,
    pub(crate) transcript_sha: String,
}

impl MetaSave {
    /// A new save of `meta`, which [`write_meta_as`] can then do.
    pub(crate) fn new(meta: &Meta) -> Self {
        Self {
            save_id: Some(Uuid::new_v4().simple().to_string()),
            transcript_sha: meta.transcript_sha.clone(),
        }
    }

    /// The save that left the `meta.json` at `path`.
    pub(crate) fn read(path: &Path) -> Result<Self, SessionError> {
        Ok(serde_json::from_slice(&std::fs::read(path)?)?)
    }
}

/// Writes `meta.json` with a `save_id` that no other save has. A rollback saves metadata it had
/// saved before, and the id still tells the two files apart (see [`ParentSnapshot::take`]).
/// Every write of `meta.json` goes through here or [`write_meta_as`]. The id is not part of
/// [`Meta`], so restoring an old `Meta` cannot bring an old id back.
pub fn write_meta(target: &Path, meta: &Meta) -> Result<(), SessionError> {
    write_meta_as(target, meta, &MetaSave::new(meta))
}

/// [`write_meta`] as the save `save`, a new one of `meta`.
pub(crate) fn write_meta_as(
    target: &Path,
    meta: &Meta,
    save: &MetaSave,
) -> Result<(), SessionError> {
    #[derive(Serialize)]
    struct Saved<'a> {
        #[serde(flatten)]
        meta: &'a Meta,
        save_id: &'a Option<String>,
    }
    let save_id = &save.save_id;
    write_json_atomic(target, &Saved { meta, save_id })?;
    Ok(())
}

/// Computes lowercase hex SHA-256 of `bytes`.
pub fn sha256_hex(bytes: &[u8]) -> String {
    let mut hasher = Sha256::new();
    hasher.update(bytes);
    hex::encode(hasher.finalize())
}

/// A locked file that is unlocked when this is dropped.
#[derive(Debug)]
pub(crate) struct LockedFile {
    file: File,
    /// The process that took the lock.
    pid: u32,
}

impl LockedFile {
    /// Locks `file` if nobody else has it locked. Does not wait.
    pub(crate) fn try_lock(file: File) -> Result<Self, TryLockError> {
        file.try_lock()?;
        let pid = std::process::id();
        Ok(Self { file, pid })
    }

    /// A copy of the descriptor, like the one in a child that was forked and has not called exec.
    #[cfg(test)]
    pub(crate) fn copy(&self) -> File {
        self.file.try_clone().unwrap()
    }
}

impl Drop for LockedFile {
    /// Unlocks before the file is closed. Closing alone is not enough: a child that another thread
    /// forks has a copy of the descriptor until it calls exec, and the lock is held until every
    /// copy is closed.
    ///
    /// Unlocking works for all copies at once, so a forked child that drops its copy of this must
    /// not do it: the lock is still its parent's.
    fn drop(&mut self) {
        if self.pid == std::process::id() {
            // If this fails, closing the file still releases the lock.
            let _ = self.file.unlock();
        }
    }
}

/// Whether `dir` is the directory of a session, also of one that another process just creates.
pub(crate) fn is_session_dir(dir: &Path) -> bool {
    let state = dir.join(".state");
    state.join("session.lock").is_file() || state.join("meta.json").is_file()
}

/// Non-blocking exclusive advisory file lock on `.state/session.lock` backed by
/// `std::fs::File::try_lock()` (stable in Rust 1.89).
///
/// Never unlinks `.state/session.lock` on `Drop`, preserving POSIX inode locking semantics
/// across concurrent processes.
#[derive(Debug)]
pub struct SessionLock {
    _file: LockedFile,
    pub path: PathBuf,
}

impl SessionLock {
    pub fn acquire(session_dir: &Path) -> Result<Self, SessionError> {
        let state_dir = session_dir.join(".state");
        std::fs::create_dir_all(&state_dir)?;
        let lock_path = state_dir.join("session.lock");
        let file = OpenOptions::new()
            .create(true)
            .read(true)
            .write(true)
            .truncate(false)
            .open(&lock_path)?;
        Self::lock(file, lock_path)
    }

    /// Locks `file`, which was opened at `path`.
    fn lock(file: File, path: PathBuf) -> Result<Self, SessionError> {
        use std::os::unix::fs::MetadataExt;
        let opened = file.metadata()?;
        let file = match LockedFile::try_lock(file) {
            Ok(file) => file,
            Err(TryLockError::WouldBlock) => return Err(SessionError::SessionBusy),
            Err(TryLockError::Error(err)) => return Err(SessionError::Io(err)),
        };
        // Whoever held the lock may have removed the directory, because it could not write a new
        // session there. This file then protects nothing, and there can be another one at `path`.
        let same = |now: std::fs::Metadata| (now.dev(), now.ino()) == (opened.dev(), opened.ino());
        if !std::fs::metadata(&path).is_ok_and(same) {
            return Err(SessionError::SessionBusy);
        }
        Ok(Self { _file: file, path })
    }
}

/// Generates a directory slug `YYYYMMDD-HHMMSS-<6hex>`.
pub fn generate_session_id() -> SessionId {
    let (y, mo, d, h, mi, sec) = utc_civil(unix_now_secs());
    let ts = format!("{y:04}{mo:02}{d:02}-{h:02}{mi:02}{sec:02}");
    let mut rng = rand::rng();
    let suffix: u32 = rng.random_range(0..=0xFF_FFFF);
    SessionId(format!("{ts}-{suffix:06x}"))
}

/// Seconds since the Unix epoch, or `0` if the clock is before 1970.
fn unix_now_secs() -> u64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0, |d| d.as_secs())
}

/// Converts Unix seconds to a UTC `(year, month, day, hour, minute, second)`, using the
/// `civil_from_days` algorithm from Howard Hinnant's "chrono-Compatible Low-Level Date Algorithms".
fn utc_civil(secs: u64) -> (u64, u64, u64, u64, u64, u64) {
    let days = secs / 86_400;
    let rem = secs % 86_400;
    let (hour, minute, second) = (rem / 3_600, (rem % 3_600) / 60, rem % 60);

    let z = days + 719_468;
    let era = z / 146_097;
    let doe = z % 146_097;
    let yoe = (doe - doe / 1_460 + doe / 36_524 - doe / 146_096) / 365;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let day = doy - (153 * mp + 2) / 5 + 1;
    let month = if mp < 10 { mp + 3 } else { mp - 9 };
    let year = yoe + era * 400 + u64::from(month <= 2);
    (year, month, day, hour, minute, second)
}

/// Unix seconds as `YYYY-MM-DDTHH:MM:SSZ`.
pub(crate) fn utc_timestamp(secs: u64) -> String {
    let (y, mo, d, h, mi, s) = utc_civil(secs);
    format!("{y:04}-{mo:02}-{d:02}T{h:02}:{mi:02}:{s:02}Z")
}

/// Generates a 32-hex UUID v4 cache routing key.
pub fn generate_cache_key() -> CacheKey {
    CacheKey(Uuid::new_v4().simple().to_string())
}

/// The `transcript.json` of a session without messages.
const INITIAL_TRANSCRIPT: &[u8] = b"{\n \"items\": []\n}\n";

/// What the files of a new session will have, besides its [`Meta`].
#[derive(Debug, Clone)]
pub(crate) struct NewFiles {
    /// `prompt.md`.
    pub(crate) prompt: String,
    /// `config.json`.
    pub(crate) config: serde_json::Value,
}

#[derive(Debug, Clone)]
pub struct Session {
    pub dir: PathBuf,
    pub session_id: SessionId,
    pub cache_key: CacheKey,
    pub meta: Meta,
}

impl Session {
    pub fn state_dir(&self) -> PathBuf {
        self.dir.join(".state")
    }

    pub fn config_path(&self) -> PathBuf {
        self.dir.join("config.json")
    }

    pub fn transcript_path(&self) -> PathBuf {
        self.dir.join("transcript.json")
    }

    pub fn last_good_path(&self) -> PathBuf {
        self.state_dir().join("transcript.last_good.json")
    }

    pub fn inflight_path(&self) -> PathBuf {
        self.state_dir().join("inflight.json")
    }

    pub fn images_dir(&self) -> PathBuf {
        self.state_dir().join("images")
    }

    pub fn meta_path(&self) -> PathBuf {
        self.state_dir().join("meta.json")
    }

    /// The `<prior_session>` section for the first message, in a session that continues another.
    pub(crate) fn prior_session_path(&self) -> PathBuf {
        self.state_dir().join(PRIOR_SESSION_FILE)
    }

    /// Creates a new session directory with distinct `session_id` and `cache_key`,
    /// writing `config.json`, `prompt.md`, initial `transcript.json`, atomic
    /// `.state/transcript.last_good.json`, and `.state/meta.json`.
    pub fn create(
        sessions_root: &Path,
        cfg: &Config,
        interactive: bool,
    ) -> Result<Self, SessionError> {
        Self::create_with_id_source(sessions_root, cfg, interactive, generate_session_id)
    }

    /// [`Self::create`], returning the `SessionLock` taken before any session file is
    /// written, so a concurrent `open` of the new directory finds it busy.
    pub fn create_locked(
        sessions_root: &Path,
        cfg: &Config,
        interactive: bool,
    ) -> Result<(Self, SessionLock), SessionError> {
        Self::create_locked_with_id_source(
            sessions_root,
            cfg,
            interactive,
            None,
            generate_session_id,
        )
    }

    /// [`Self::create_locked`] for a session that continues `prior`. What it takes over is saved
    /// before `meta.json`, so a session that can be found has all of it.
    pub(crate) fn create_locked_continuing(
        sessions_root: &Path,
        cfg: &Config,
        interactive: bool,
        prior: Option<&PriorSession>,
    ) -> Result<(Self, SessionLock), SessionError> {
        Self::create_locked_with_id_source(
            sessions_root,
            cfg,
            interactive,
            prior,
            generate_session_id,
        )
    }

    fn create_with_id_source(
        sessions_root: &Path,
        cfg: &Config,
        interactive: bool,
        next_id: impl FnMut() -> SessionId,
    ) -> Result<Self, SessionError> {
        Self::create_locked_with_id_source(sessions_root, cfg, interactive, None, next_id)
            .map(|(session, _lock)| session)
    }

    fn create_locked_with_id_source(
        sessions_root: &Path,
        cfg: &Config,
        interactive: bool,
        prior: Option<&PriorSession>,
        next_id: impl FnMut() -> SessionId,
    ) -> Result<(Self, SessionLock), SessionError> {
        let (session_id, dir) = create_unique_session_dir(sessions_root, next_id)?;
        let lock = lock_new_dir(&dir)?;
        let (session, files) = Self::prepare(session_id, dir, cfg, interactive, prior)?;
        session.write_files(&files, prior)?;
        Ok((session, lock))
    }

    /// A new session that is not on disk yet, and what its files will have.
    /// [`Self::save_draft`] writes them. The id is one that no session has now.
    pub(crate) fn draft(
        sessions_root: &Path,
        cfg: &Config,
        interactive: bool,
    ) -> Result<(Self, NewFiles), SessionError> {
        let mut session_id = generate_session_id();
        for _ in 1..MAX_SESSION_ID_ATTEMPTS {
            if !sessions_root.join(session_id.as_str()).exists() {
                break;
            }
            session_id = generate_session_id();
        }
        let dir = sessions_root.join(session_id.as_str());
        Self::prepare(session_id, dir, cfg, interactive, None)
    }

    /// Creates the directory of a [`Self::draft`] and writes `files` to it. If something has taken
    /// the directory meanwhile, the session gets another id, and `self` and `files` change to it.
    /// After an error they are unchanged, nothing stays on disk, and this can be called again.
    pub(crate) fn save_draft(&mut self, files: &mut NewFiles) -> Result<SessionLock, SessionError> {
        let mut chosen = Some(self.session_id.clone());
        let (session_id, dir) = create_unique_session_dir(parent_dir(&self.dir), || {
            chosen.take().unwrap_or_else(generate_session_id)
        })?;
        let lock = lock_new_dir(&dir).inspect_err(|e| remove_unlocked_dir(&dir, e))?;
        let (mut session, mut new_files) = (self.clone(), files.clone());
        if session_id != self.session_id {
            let transcript = dir.join("transcript.json").to_string_lossy().into_owned();
            new_files.prompt =
                move_prompt(&mut session.meta, &files.prompt, &self.dir, &transcript);
            session.meta.prompt_transcript_path = Some(transcript);
            session.meta.session_id = session_id.as_str().to_string();
            session.session_id = session_id;
            session.dir = dir;
        }
        if let Err(e) = session.write_files(&new_files, None) {
            // Ours alone, as long as the lock is held, and nothing of the user is in it.
            let _ = std::fs::remove_dir_all(&session.dir);
            return Err(e);
        }
        *self = session;
        *files = new_files;
        Ok(lock)
    }

    /// A new session in `dir`, and what its files will have. Writes nothing.
    fn prepare(
        session_id: SessionId,
        dir: PathBuf,
        cfg: &Config,
        interactive: bool,
        prior: Option<&PriorSession>,
    ) -> Result<(Self, NewFiles), SessionError> {
        let cache_key = generate_cache_key();
        let now_ts = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map_or(0.0, |d| d.as_millis() as f64 / 1000.0);
        let mut meta = Meta::new(
            session_id.as_str().to_string(),
            cache_key.as_str().to_string(),
            now_ts,
            Some(cfg.auth.clone()),
        );

        let transcript_path_str = dir.join("transcript.json").to_string_lossy().into_owned();
        let prompt = match prior {
            Some(prior) => {
                let mut old = prior.meta.clone();
                let prompt = move_prompt(&mut old, &prior.prompt, &prior.dir, &transcript_path_str);
                meta.prompt_override = old.prompt_override;
                meta.prompt_sha = old.prompt_sha;
                meta.prompt_no_tools = old.prompt_no_tools;
                prompt
            }
            None => render_session_prompt(cfg, cfg.provider, &transcript_path_str, interactive),
        };
        meta.prompt_transcript_path = Some(transcript_path_str);
        meta.transcript_sha = sha256_hex(INITIAL_TRANSCRIPT);
        let mut saved = cfg.clone();
        saved.record_default_model();
        let mut config = saved.to_session_json()?;
        if let Some(prior) = prior {
            if let Some(config) = config.as_object_mut() {
                for key in SAVED_SETTINGS {
                    config.shift_remove(*key);
                }
                config.extend(prior.saved_settings.clone());
            }
            // So that switching back restores the old provider's address, key, and confirmed
            // headers. `config.json` names the provider in use, so nothing else is recorded.
            meta.provider_settings = prior.meta.provider_settings.clone();
            meta.prior_cost_usd = prior.meta.chain_cost_usd();
            meta.prior_cost_known = prior.meta.chain_cost_known();
        }
        let session = Self {
            dir,
            session_id,
            cache_key,
            meta,
        };
        Ok((session, NewFiles { prompt, config }))
    }

    /// Writes the files of a new session. `meta.json`, which makes it one that can be found, comes
    /// last. The caller holds the lock of the directory.
    fn write_files(
        &self,
        files: &NewFiles,
        prior: Option<&PriorSession>,
    ) -> Result<(), SessionError> {
        std::fs::create_dir_all(self.dir.join("log").join("outputs"))?;
        std::fs::create_dir_all(self.images_dir())?;
        write_bytes_atomic(&self.dir.join("prompt.md"), files.prompt.as_bytes())?;
        if let Some(prior) = prior {
            write_bytes_atomic(&self.prior_session_path(), prior.section.as_bytes())?;
            update_session_json(&self.dir, |map| {
                map.insert(RESUMED_FROM.into(), dir_name(&prior.dir).into());
                if let Some(title) = title_of(&prior.dir) {
                    map.insert(TITLE.into(), title.into());
                }
            })?;
        }
        write_json_atomic(&self.config_path(), &files.config)?;
        write_bytes_atomic(&self.transcript_path(), INITIAL_TRANSCRIPT)?;
        write_bytes_atomic(&self.last_good_path(), INITIAL_TRANSCRIPT)?;
        write_meta(&self.meta_path(), &self.meta)
    }

    /// Forks an existing session into a fresh `session_id` directory while inheriting
    /// the parent's `cache_key` and copying `.state/images/`. The fork can read the parent's
    /// prompt cache only if `prompt.md` does not contain the path of `transcript.json`,
    /// which is rewritten for the fork (see [`Meta::cache_state`]).
    ///
    /// Takes no lock, so a session that is open, here or in another process, can be forked.
    pub fn fork(parent_dir: &Path, sessions_root: &Path) -> Result<Self, SessionError> {
        Self::fork_with_id_source(parent_dir, sessions_root, generate_session_id)
    }

    /// [`Self::fork`], with the configuration that `load` returns for the new directory. It is
    /// not to be loaded from the parent, whose provider can be switched before it is copied.
    /// If `load` fails, the fork is removed.
    pub fn fork_and_load<T>(
        parent_dir: &Path,
        sessions_root: &Path,
        load: impl FnOnce(&Path) -> Result<T, String>,
    ) -> Result<(Self, T), String> {
        let child =
            Self::fork(parent_dir, sessions_root).map_err(|e| format!("cannot fork: {e}"))?;
        match load(&child.dir) {
            Ok(cfg) => Ok((child, cfg)),
            Err(e) => {
                Self::discard_fork(&child.dir);
                Err(e)
            }
        }
    }

    /// Removes a fork that could not be opened, so that no unused copy stays behind. One that
    /// another process has already opened is kept.
    pub fn discard_fork(dir: &Path) {
        if let Ok(_lock) = SessionLock::acquire(dir) {
            let _ = std::fs::remove_dir_all(dir);
        }
    }

    fn fork_with_id_source(
        parent_dir: &Path,
        sessions_root: &Path,
        next_id: impl FnMut() -> SessionId,
    ) -> Result<Self, SessionError> {
        Self::fork_with_reader(parent_dir, sessions_root, next_id, |path| {
            std::fs::read(path)
        })
    }

    /// [`Self::fork`], reading the parent's state through `read`.
    pub(crate) fn fork_with_reader(
        parent_dir: &Path,
        sessions_root: &Path,
        next_id: impl FnMut() -> SessionId,
        read: impl FnMut(&Path) -> std::io::Result<Vec<u8>>,
    ) -> Result<Self, SessionError> {
        let parent = ParentSnapshot::take(parent_dir, read)?;
        let mut meta: Meta = serde_json::from_slice(&parent.meta)?;

        // Sessions created before user-level keys were excluded from session `config.json`
        // may still carry `hooks`, `mcp_servers`, or `projects`. Parse and strip before
        // creating the child directory so a corrupt parent config does not leave an orphan.
        enum CopiedConfig {
            Verbatim(Vec<u8>),
            Sanitized(serde_json::Value),
        }
        let parent_config = match std::fs::read(parent_dir.join("config.json")) {
            Ok(bytes) => {
                let mut value = parse_config_slice(&bytes)?;
                let mut changed = !strip_user_level_keys(&mut value).is_empty();
                // The fork is one that barehand creates, but what is set here, the user has set.
                if !meta.created_by_barehand() && value.get(CONFIG_VERSION_KEY).is_none() {
                    value[CONFIG_VERSION_KEY] = CONFIG_VERSION.into();
                    changed = true;
                }
                if changed {
                    Some(CopiedConfig::Sanitized(value))
                } else {
                    Some(CopiedConfig::Verbatim(bytes))
                }
            }
            Err(err) if err.kind() == std::io::ErrorKind::NotFound => None,
            Err(err) => return Err(SessionError::Io(err)),
        };

        let (new_session_id, new_dir) = create_unique_session_dir(sessions_root, next_id)?;
        std::fs::create_dir_all(new_dir.join("log").join("outputs"))?;
        std::fs::create_dir_all(new_dir.join(".state").join("images"))?;

        match parent_config {
            Some(CopiedConfig::Verbatim(bytes)) => {
                write_bytes_atomic(&new_dir.join("config.json"), &bytes)?;
            }
            Some(CopiedConfig::Sanitized(value)) => {
                write_json_atomic(&new_dir.join("config.json"), &value)?;
            }
            None => {}
        }

        if let Some(bytes) = parent.transcript {
            write_bytes_atomic(&new_dir.join("transcript.json"), &bytes)?;
        }
        // Not in the transcript yet if the parent has no message.
        match std::fs::read(parent_dir.join(".state").join(PRIOR_SESSION_FILE)) {
            Ok(bytes) => {
                write_bytes_atomic(&new_dir.join(".state").join(PRIOR_SESSION_FILE), &bytes)?;
            }
            Err(err) if err.kind() == std::io::ErrorKind::NotFound => {}
            Err(err) => return Err(SessionError::Io(err)),
        }
        // Reported when the fork is opened. The parent keeps its own copies and reports them too.
        for (kind, edit) in parent.edits_set_aside {
            set_edit_aside(&new_dir.join(".state"), kind, &edit)?;
        }

        // `prompt.md` is rendered at creation with the `transcript.json` path baked in.
        // Copying it verbatim would point the child's model at the parent's transcript,
        // so rewrite the parent path to the child's path.
        let child_transcript = new_dir
            .join("transcript.json")
            .to_string_lossy()
            .into_owned();
        let parent_prompt = parent
            .prompt
            .map(String::from_utf8)
            .transpose()
            .map_err(|e| std::io::Error::new(std::io::ErrorKind::InvalidData, e))?;
        if let Some(prompt) = parent_prompt {
            meta.settle_prompt(prompt.as_bytes());
            let prompt = move_prompt(&mut meta, &prompt, parent_dir, &child_transcript);
            write_bytes_atomic(&new_dir.join("prompt.md"), prompt.as_bytes())?;
        }
        meta.prompt_transcript_path = Some(child_transcript);

        // The child inherits the parent's `meta.json`, including `transcript_edit_pending`,
        // so it needs the rollback target those flags refer to. (A pending edit's tail lives
        // only in the parent's memory; the child rolls back to bare `last_good`.)
        if let Some(bytes) = parent.last_good {
            write_bytes_atomic(
                &new_dir.join(".state").join("transcript.last_good.json"),
                &bytes,
            )?;
        }

        let parent_images = parent_dir.join(".state").join("images");
        if parent_images.is_dir() {
            for entry in std::fs::read_dir(&parent_images)? {
                let entry = entry?;
                // The parent may be storing an image: the file can be incomplete, and can vanish.
                let name = entry.file_name();
                let name = name.to_string_lossy();
                if name.starts_with(TEMP_PREFIX) && name.ends_with(TEMP_SUFFIX) {
                    continue;
                }
                if entry.file_type()?.is_file() {
                    let bytes = std::fs::read(entry.path())?;
                    write_bytes_atomic(
                        &new_dir
                            .join(".state")
                            .join("images")
                            .join(entry.file_name()),
                        &bytes,
                    )?;
                }
            }
        }

        if let Some(title) = title_of(parent_dir) {
            update_session_json(&new_dir, |map| {
                map.insert(TITLE.into(), title.into());
            })?;
        }

        meta.session_id = new_session_id.as_str().to_string();
        // The index is into the parent's call trace.
        meta.last_call_request = None;
        // The parent logged it in its own journal; the fork's is empty.
        meta.cache_expiry_logged = None;
        // If the parent has a title, the fork has it too. If not, the fork may ask for one.
        meta.title_attempted = false;
        write_meta(&new_dir.join(".state").join("meta.json"), &meta)?;

        Ok(Self {
            dir: new_dir,
            session_id: new_session_id,
            // Read last: settling an interrupted prompt change may have renewed it.
            cache_key: CacheKey(meta.cache_key.clone()),
            meta,
        })
    }

    /// Synchronizes state written by another process while holding `SessionLock`.
    ///
    /// Returns `Ok(true)` if another process committed a newer turn and `self.meta`
    /// was reloaded cleanly without counting as a manual edit.
    pub fn sync(&mut self, lock: &SessionLock) -> Result<bool, SessionError> {
        self.sync_unless(lock, |_| false)
    }

    /// [`Self::sync`] for a process that has saved the session itself. After a save that failed,
    /// `self.meta` need not have the `transcript_sha` that `meta.json` has, so `is_own` says whether
    /// `meta.json` is from this process.
    pub(crate) fn sync_unless(
        &mut self,
        _lock: &SessionLock,
        is_own: impl Fn(&MetaSave) -> bool,
    ) -> Result<bool, SessionError> {
        crate::switch_undo::recover(&self.dir)?;
        let meta_path = self.meta_path();
        let transcript_path = self.transcript_path();
        if !meta_path.exists() || !transcript_path.exists() {
            return Ok(false);
        }
        let raw_meta = std::fs::read(&meta_path)?;
        let disk_meta: Meta = serde_json::from_slice(&raw_meta)?;
        let disk_transcript_bytes = std::fs::read(&transcript_path)?;
        let disk_sha = sha256_hex(&disk_transcript_bytes);

        if disk_meta.transcript_sha != self.meta.transcript_sha
            && disk_meta.transcript_sha == disk_sha
            && !is_own(&serde_json::from_slice(&raw_meta)?)
        {
            self.meta = disk_meta;
            return Ok(true);
        }
        Ok(false)
    }
}

/// The files of a fork's parent that have to fit together.
pub(crate) struct ParentSnapshot {
    pub(crate) meta: Vec<u8>,
    pub(crate) prompt: Option<Vec<u8>>,
    pub(crate) transcript: Option<Vec<u8>>,
    pub(crate) last_good: Option<Vec<u8>>,
    /// Edits of `transcript.json` that were set aside and that nobody was told about: those the
    /// parent saved, and one that an unfinished provider switch left in its file.
    pub(crate) edits_set_aside: Vec<(EditKind, Vec<u8>)>,
}

impl ParentSnapshot {
    /// Reads them without the parent's lock, which a running agent holds all its life. Writers
    /// save `meta.json` before and after they replace `prompt.md`, and after a transcript. So
    /// when `meta.json` is the same before and after the other reads, the files are what a
    /// crash could have left, and opening the fork recovers from that. The same bytes mean
    /// that nothing was saved in between, not even a change and its rollback: [`write_meta`]
    /// never writes the same file twice.
    ///
    /// An unfinished provider switch is undone in the snapshot. Its undo record is read after
    /// the files it is about, so it is seen if one of them was already converted: the record
    /// is removed only after another save of `meta.json`.
    pub(crate) fn take(
        dir: &Path,
        mut read: impl FnMut(&Path) -> std::io::Result<Vec<u8>>,
    ) -> Result<Self, SessionError> {
        const ATTEMPTS: usize = 20;
        let meta_path = dir.join(".state").join("meta.json");
        let mut meta = read(&meta_path)?;
        for _ in 0..ATTEMPTS {
            let mut optional = |path: PathBuf| match read(&path) {
                Ok(bytes) => Ok(Some(bytes)),
                Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(None),
                Err(e) => Err(e),
            };
            // The reverse of the order they are written in: `last_good` is never the newer one.
            let last_good = optional(dir.join(".state").join("transcript.last_good.json"))?;
            let transcript = optional(dir.join("transcript.json"))?;
            let prompt = optional(dir.join("prompt.md"))?;
            let undo = optional(SwitchUndo::path(&dir.join(".state")))?;
            // After the transcript: an edit is saved and listed before the original replaces it.
            let state_dir = dir.join(".state");
            let list = optional(unreported_path(&state_dir))?.unwrap_or_default();
            let mut edits_set_aside = Vec::new();
            for path in listed_edits(&state_dir, &list) {
                // One that is missing was never saved.
                let kind = EditKind::of(&path);
                edits_set_aside.extend(optional(path)?.map(|edit| (kind, edit)));
            }
            let meta_after = read(&meta_path)?;
            if meta_after == meta {
                let mut this = Self {
                    meta,
                    prompt,
                    transcript,
                    last_good,
                    edits_set_aside,
                };
                if let Some(undo) = undo {
                    this.undo_switch(&SwitchUndo::parse(&undo)?)?;
                }
                // Checked here, before the caller creates anything.
                if let Some(prompt) = &this.prompt {
                    std::str::from_utf8(prompt)
                        .map_err(|e| std::io::Error::new(std::io::ErrorKind::InvalidData, e))?;
                }
                return Ok(this);
            }
            meta = meta_after;
        }
        Err(SessionError::Io(std::io::Error::other(format!(
            "session {} keeps changing; try again",
            dir.display()
        ))))
    }

    /// Puts the original files in place of the switched ones, and keeps an edit of the transcript
    /// apart.
    pub(crate) fn undo_switch(&mut self, undo: &SwitchUndo) -> Result<(), SessionError> {
        let mut meta: Meta = serde_json::from_slice(&self.meta)?;
        undo.restore_meta(&mut meta);
        self.meta = serde_json::to_vec(&meta)?;
        let live = self.transcript.take();
        self.edits_set_aside.extend(
            live.filter(|raw| undo.is_transcript_edit(raw))
                .map(|raw| (EditKind::Undone, raw)),
        );
        self.transcript = undo.original_transcript();
        self.last_good = undo.last_good.undone(self.last_good.take());
        if let Some(prompt) = &undo.prompt {
            self.prompt = prompt.undone(self.prompt.take());
        }
        Ok(())
    }
}

/// Creates a fresh session directory under `sessions_root` with `std::fs::create_dir`
/// so an ID collision never reuses or overwrites an existing session directory.
/// Retries on `ErrorKind::AlreadyExists` up to `MAX_SESSION_ID_ATTEMPTS` times.
fn create_unique_session_dir(
    sessions_root: &Path,
    mut next_id: impl FnMut() -> SessionId,
) -> Result<(SessionId, PathBuf), SessionError> {
    if !sessions_root.as_os_str().is_empty() {
        std::fs::create_dir_all(sessions_root)?;
    }
    for _ in 0..MAX_SESSION_ID_ATTEMPTS {
        let session_id = next_id();
        let dir = sessions_root.join(session_id.as_str());
        match std::fs::create_dir(&dir) {
            Ok(()) => return Ok((session_id, dir)),
            Err(err) if err.kind() == std::io::ErrorKind::AlreadyExists => continue,
            Err(err) => return Err(SessionError::Io(err)),
        }
    }
    Err(SessionError::Io(std::io::Error::new(
        std::io::ErrorKind::AlreadyExists,
        format!(
            "failed to create unique session directory in {} after {MAX_SESSION_ID_ATTEMPTS} attempts",
            sessions_root.display()
        ),
    )))
}

/// Locks the session directory `dir`, which this process has just created.
fn lock_new_dir(dir: &Path) -> Result<SessionLock, SessionError> {
    let lock = SessionLock::acquire(dir)?;
    // Another process can find the directory before the lock is ours, initialize it,
    // and release the lock. Never overwrite a session someone else set up.
    if dir.join(".state").join("meta.json").exists() {
        return Err(SessionError::Io(std::io::Error::new(
            std::io::ErrorKind::AlreadyExists,
            format!(
                "session {} was initialized by another process",
                dir.display()
            ),
        )));
    }
    Ok(lock)
}

/// Removes the directory `dir`, which this process has just created but could not lock because of
/// `error`. Leaves it alone if another process uses it.
fn remove_unlocked_dir(dir: &Path, error: &SessionError) {
    let state = dir.join(".state");
    if matches!(error, SessionError::SessionBusy) || state.join("meta.json").exists() {
        return;
    }
    // Without the lock, anything in there can be another process's, also a lock file. So this only
    // removes directories that are empty.
    let _ = std::fs::remove_dir(&state);
    let _ = std::fs::remove_dir(dir);
}

/// The system prompt `prompt` of the session in `parent_dir`, for one whose transcript is
/// `child_transcript`. `meta` is the parent's, and its `prompt_sha` is changed to match.
fn move_prompt(meta: &mut Meta, prompt: &str, parent_dir: &Path, child_transcript: &str) -> String {
    // A prompt changed behind the parent's back stays recognizable in the child.
    let ours = meta.prompt_sha.as_deref() == Some(sha256_hex(prompt.as_bytes()).as_str());
    let retarget = |text: &str| {
        retarget_transcript_path(
            text,
            meta.prompt_transcript_path.as_deref(),
            parent_dir,
            child_transcript,
        )
    };
    // The caller's text is recorded, so it is not searched for paths: appended text is
    // literal, and a template says itself where the path goes (`file://{...}` too).
    let retargeted = match &meta.prompt_override {
        Some(PromptOverride::Append(text)) => {
            strip_appended(prompt, text).map(|base| append_to_prompt(retarget(base), text))
        }
        Some(PromptOverride::Replace(template)) => meta
            .prompt_transcript_path
            .as_deref()
            .and_then(|old| retarget_replacement(prompt, template, old, child_transcript))
            .map(|(text, notes)| text + &retarget(notes)),
        None => None,
    };
    let prompt = retargeted.unwrap_or_else(|| retarget(prompt));
    if ours {
        meta.prompt_sha = Some(sha256_hex(prompt.as_bytes()));
    }
    prompt
}

/// Rewrites the parent's `transcript.json` path in `prompt` to `child_transcript`.
///
/// `rendered` is the exact path `Session::create` rendered into the prompt, taken from
/// `meta.prompt_transcript_path`. Sessions created before that field existed fall back
/// to the absolute and canonical spellings of `parent_dir/transcript.json`, longest
/// first. Matches must start and end on a path boundary, so a shorter spelling never
/// rewrites only the tail of a longer path.
fn retarget_transcript_path(
    prompt: &str,
    rendered: Option<&str>,
    parent_dir: &Path,
    child_transcript: &str,
) -> String {
    let mut candidates: Vec<String> = match rendered {
        Some(path) => vec![path.to_string()],
        None => {
            let mut dirs = vec![parent_dir.to_path_buf()];
            if let Ok(abs) = std::path::absolute(parent_dir) {
                dirs.push(abs);
            }
            if let Ok(canonical) = std::fs::canonicalize(parent_dir) {
                dirs.push(canonical);
            }
            dirs.iter()
                .map(|d| d.join("transcript.json").to_string_lossy().into_owned())
                .collect()
        }
    };
    candidates.sort_by_key(|c| std::cmp::Reverse(c.len()));
    candidates.dedup();

    let mut out = prompt.to_string();
    for candidate in candidates {
        if candidate != child_transcript {
            out = replace_whole_path(&out, &candidate, child_transcript);
        }
    }
    out
}

/// Replaces occurrences of the path `needle` in `haystack` that are not part of a longer
/// path: the character before a match cannot be a path character or `/`, and the
/// character after cannot continue a file name (a trailing `.` ending a sentence is fine).
fn replace_whole_path(haystack: &str, needle: &str, replacement: &str) -> String {
    let continues_before =
        |c: char| c.is_alphanumeric() || matches!(c, '/' | '.' | '_' | '-' | '~');
    let continues_after = |c: char| c.is_alphanumeric() || matches!(c, '/' | '_' | '-');

    let mut out = String::with_capacity(haystack.len());
    let mut last = 0;
    for (start, _) in haystack.match_indices(needle) {
        if start < last {
            continue;
        }
        let end = start + needle.len();
        let before_ok = haystack[..start]
            .chars()
            .next_back()
            .is_none_or(|c| !continues_before(c));
        let after_ok = haystack[end..]
            .chars()
            .next()
            .is_none_or(|c| !continues_after(c));
        if before_ok && after_ok {
            out.push_str(&haystack[last..start]);
            out.push_str(replacement);
            last = end;
        }
    }
    out.push_str(&haystack[last..]);
    out
}

#[derive(Debug, Clone)]
struct SkillSummary {
    name: String,
    description: String,
    path: PathBuf,
    /// `disable-model-invocation`: only the user starts it, so the model is not told about it.
    user_only: bool,
    /// Whether it is one of the project, not of the user.
    project: bool,
}

impl SkillSummary {
    /// The line that describes the skill to the model, with the description cut to `max` characters.
    fn line(&self, name: &str, max: usize) -> String {
        let description = cut(&collapse_newlines(&self.description), max);
        format!("- {name} ({}): {description}", self.path.display())
    }
}

/// `text` in at most `max` characters. If it is longer, it ends with `...`.
pub(crate) fn cut(text: &str, max: usize) -> String {
    const MARK: &str = "...";
    if text.chars().count() <= max {
        return text.to_string();
    }
    let kept: String = text.chars().take(max - MARK.len()).collect();
    format!("{}{MARK}", kept.trim_end())
}

/// Saves `no_tools: true` in the `config.json` of an existing session, leaving its other keys
/// alone. What the session read without tools stays in its history, so a later resume must
/// not bring the shell back just because the flag was left out.
pub(crate) fn record_no_tools(session_dir: &Path) -> Result<(), SessionError> {
    let path = session_dir.join("config.json");
    let mut value = match std::fs::read(&path) {
        Ok(bytes) => parse_config_slice(&bytes)?,
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => serde_json::json!({}),
        Err(err) => return Err(SessionError::Io(err)),
    };
    if value["no_tools"] != true {
        value["no_tools"] = serde_json::Value::Bool(true);
        write_json_atomic(&path, &value)?;
    }
    Ok(())
}

/// A request copy of `items` for a `no_tools` session whose first message was saved with
/// tools on: its generated `<context>` block loses what [`build_context_block_in`] leaves
/// out under `no_tools`. `None` when there is nothing to remove.
pub(crate) fn without_tool_hints(items: &[serde_json::Value]) -> Option<Vec<serde_json::Value>> {
    let text = items
        .first()?
        .get("content")?
        .get(0)?
        .get("text")?
        .as_str()?;
    let stripped = strip_tool_hints(text)?;
    let mut copy = items.to_vec();
    copy[0]["content"][0]["text"] = serde_json::Value::String(stripped);
    Some(copy)
}

/// Removes the generated `shell` line, `<skills>`, and `<mcp_servers>` from a `<context>`
/// block. Only their exact generated positions are matched (the first section, and the last
/// ones), so lookalikes inside user or project instructions stay.
fn strip_tool_hints(context: &str) -> Option<String> {
    let body = context
        .strip_prefix("<context>\n<environment>\n")?
        .strip_suffix("\n</context>")?;
    let (env, rest) = body.split_once("\n</environment>")?;
    let env: Vec<&str> = env
        .lines()
        .filter(|l| !(l.starts_with("shell: ") && l.ends_with(" (commands run in bash -lc)")))
        .collect();
    let mut rest = rest;
    for tag in ["mcp_servers", "skills"] {
        if rest.ends_with(&format!("\n</{tag}>"))
            && let Some(at) = rest.rfind(&format!("\n\n<{tag}>\n"))
        {
            rest = &rest[..at];
        }
    }
    let out = format!(
        "<context>\n<environment>\n{}\n</environment>{rest}\n</context>",
        env.join("\n")
    );
    (out != context).then_some(out)
}

/// Builds the first-message `<context>` block once at session creation.
///
/// Project instructions (`AGENTS.md` / `CLAUDE.md`) and project skills load only when
/// `trusted` is true. Skills of the user come from `.agents/skills` in `user_home` (`~`) and from
/// `barehand_home`. Git is always invoked with `-c core.fsmonitor=false`.
pub fn build_context_block(
    workdir: &Path,
    user_home: Option<&Path>,
    barehand_home: &Path,
    trusted: bool,
    cfg: &Config,
) -> String {
    // Plain "trusted" covers the whole repository, as it always has.
    let root = trusted.then(|| detect_git_root(workdir).unwrap_or_else(|| workdir.to_path_buf()));
    build_context_block_in(workdir, user_home, barehand_home, root.as_deref(), cfg)
}

/// [`build_context_block`] with trust limited to `trust_root`: project instructions and
/// skills come only from `trust_root` and the directories below it, never from a Git root
/// above it. `None` means untrusted.
///
/// With `cfg.no_tools` the block leaves out what only a shell can use: the `shell` line,
/// `<skills>` (the model cannot open skill files), and `<mcp_servers>`.
pub fn build_context_block_in(
    workdir: &Path,
    user_home: Option<&Path>,
    barehand_home: &Path,
    trust_root: Option<&Path>,
    cfg: &Config,
) -> String {
    let mut sections = Vec::new();

    // <environment>
    let os = std::env::consts::OS;
    let arch = std::env::consts::ARCH;
    let shell = std::env::var("SHELL").unwrap_or_else(|_| "/bin/sh".to_string());
    let (y, mo, d, ..) = utc_civil(unix_now_secs());
    let today = format!("{y:04}-{mo:02}-{d:02}");
    let git_root = detect_git_root(workdir);
    let walk_root = project_root(workdir, trust_root, git_root.as_deref());

    let mut env_lines = vec![
        format!("cwd: {}", workdir.display()),
        format!("os: {os} ({arch})"),
    ];
    // With `no_tools` nothing here may suggest that commands can be run.
    if !cfg.no_tools {
        env_lines.push(format!("shell: {shell} (commands run in bash -lc)"));
    }
    env_lines.push(format!("date: {today}"));
    if let Some(root) = &git_root {
        env_lines.push(format!("git_root: {}", root.display()));
    }
    sections.push(format!(
        "<environment>\n{}\n</environment>",
        env_lines.join("\n")
    ));

    // <user_instructions>
    let user_agents = barehand_home.join("AGENTS.md");
    if let Ok(content) = std::fs::read_to_string(&user_agents)
        && !content.trim().is_empty()
    {
        let body = truncate_instruction(&content, &user_agents);
        sections.push(format!(
            "<user_instructions path=\"{}\">\n{}\n</user_instructions>",
            user_agents.display(),
            body.trim_end()
        ));
    }

    // <project_instructions> (only if trusted, outermost first from git root to cwd)
    if let Some(root) = &walk_root {
        for (path, content) in project_instructions(workdir, Some(root)) {
            let body = truncate_instruction(&content, &path);
            sections.push(format!(
                "<project_instructions path=\"{}\">\n{}\n</project_instructions>",
                path.display(),
                body.trim_end()
            ));
        }
    }

    // <skills> (user skills always; project skills only if trusted, project overrides user)
    let skills = find_skills(user_home, barehand_home, walk_root.as_deref());
    if !cfg.no_tools {
        sections.extend(skills_section(&for_model(skills)));
        sections.extend(mcp_section(cfg));
    }

    format!("<context>\n{}\n</context>", sections.join("\n\n"))
}

/// The `<mcp_servers>` section: the names of the servers in the user-level configuration, and how
/// to use them. Their settings can hold credentials.
fn mcp_section(cfg: &Config) -> Option<String> {
    let names: Vec<&str> = cfg.mcp_servers.keys().map(String::as_str).collect();
    (!names.is_empty()).then(|| {
        let barehand = crate::bash::own_name(cfg);
        format!(
            "<mcp_servers>\nConfigured servers: {}\nInvoke via: `{barehand} mcp tools <server>`, \
             `{barehand} mcp tools <server> <tool>`, `{barehand} mcp call <server> <tool> '<json>'` \
             (`-` instead of the JSON reads it from stdin)\n</mcp_servers>",
            names.join(", ")
        )
    })
}

/// Where agents look for skills, below the home directory or a project. The same as in `skill.rs`.
const AGENTS_SKILLS_DIR: &str = ".agents/skills";

/// Where a project keeps its skills, in ascending priority.
const PROJECT_SKILL_DIRS: [&str; 2] = [AGENTS_SKILLS_DIR, ".barehand/skills"];

/// Where discovery of project files starts: the Git root when it lies inside `trust_root`, else
/// `trust_root` itself. `None` if `workdir` is not trusted: trust covers `trust_root` and what is
/// below it.
fn project_root(
    workdir: &Path,
    trust_root: Option<&Path>,
    git_root: Option<&Path>,
) -> Option<PathBuf> {
    let canonical = |p: &Path| std::fs::canonicalize(p).unwrap_or_else(|_| p.to_path_buf());
    let trust_root = trust_root?;
    let trusted = canonical(trust_root);
    if !canonical(workdir).starts_with(&trusted) {
        return None;
    }
    let root = git_root.filter(|g| canonical(g).starts_with(&trusted));
    Some(root.unwrap_or(trust_root).to_path_buf())
}

/// The directories of the user's own skills, in ascending priority.
fn user_skill_dirs(
    user_home: Option<&Path>,
    barehand_home: &Path,
) -> impl Iterator<Item = PathBuf> {
    user_home
        .map(|home| home.join(AGENTS_SKILLS_DIR))
        .into_iter()
        .chain([barehand_home.join("skills")])
}

/// The skills by name, both for the model and for the user. Of several with the same name, the
/// one in the directory with the highest priority counts: those of the project go before those of
/// the user. `project_root` is [`project_root`]'s.
fn find_skills(
    user_home: Option<&Path>,
    barehand_home: &Path,
    project_root: Option<&Path>,
) -> BTreeMap<String, SkillSummary> {
    let project = project_root
        .into_iter()
        .flat_map(|root| PROJECT_SKILL_DIRS.map(|rel| root.join(rel)));
    user_skill_dirs(user_home, barehand_home)
        .map(|dir| (dir, false))
        .chain(project.map(|dir| (dir, true)))
        .flat_map(|(dir, project)| scan_skills_dir(&dir, project))
        .map(|s| (collapse_newlines(&s.name), s))
        .collect()
}

/// The skills the model may start, with their names: those of the project first, then by name.
fn for_model(skills: BTreeMap<String, SkillSummary>) -> Vec<(String, SkillSummary)> {
    let mut skills: Vec<_> = skills.into_iter().filter(|(_, s)| !s.user_only).collect();
    skills.sort_by_key(|(_, s)| !s.project);
    skills
}

/// The `<skills>` section for the skills from [`for_model`], in at most [`MAX_SKILLS_CHARS`]
/// characters. `None` without skills.
///
/// If they do not all fit with a description, the first ones keep theirs, as far as there is
/// room next to the names of all others. A name that does not fit either is counted.
fn skills_section(skills: &[(String, SkillSummary)]) -> Option<String> {
    const HINT: &str = "For the paths and descriptions of the skills listed by name only, run \
                        `barehand skill list <name>...`.";
    let left_out = |n: usize| {
        format!("Skills left out of this list: {n}. `barehand skill list` shows all of them.")
    };
    // With the newline that ends it.
    let size = |line: &str| line.chars().count() + 1;
    let section = |lines: &[String]| format!("<skills>\n{}\n</skills>", lines.join("\n"));
    if skills.is_empty() {
        return None;
    }
    let described: Vec<String> = skills
        .iter()
        .map(|(name, s)| s.line(name, MAX_SKILL_DESCRIPTION_CHARS))
        .collect();
    let all = section(&described);
    if all.chars().count() <= MAX_SKILLS_CHARS {
        return Some(all);
    }

    let names: Vec<String> = skills.iter().map(|(name, _)| format!("- {name}")).collect();
    let mut room = MAX_SKILLS_CHARS - section(&[]).len() - size(HINT);
    if names.iter().map(|line| size(line)).sum::<usize>() > room {
        room -= size(&left_out(skills.len()));
    }
    let mut take = |chars: usize| {
        let fits = chars <= room;
        if fits {
            room -= chars;
        }
        fits
    };
    let named: Vec<bool> = names.iter().map(|line| take(size(line))).collect();
    let mut lines = Vec::new();
    let mut by_name = Vec::new();
    let mut missing = 0;
    for ((name, line), named) in names.into_iter().zip(described).zip(named) {
        if !named {
            missing += 1;
        } else if take(size(&line) - size(&name)) {
            lines.push(line);
        } else {
            by_name.push(name);
        }
    }
    if !by_name.is_empty() {
        lines.append(&mut by_name);
        lines.push(HINT.into());
    }
    if missing > 0 {
        lines.push(left_out(missing));
    }
    Some(section(&lines))
}

/// Where to look for the skills the user can call: the same places as in
/// [`build_context_block_in`].
#[cfg(feature = "cli")]
#[derive(Clone)]
pub(crate) struct SkillPlaces {
    pub workdir: PathBuf,
    /// `~`
    pub user_home: Option<PathBuf>,
    pub barehand_home: PathBuf,
    pub trust_root: Option<PathBuf>,
}

/// The Git root of a folder, looked up on another thread.
#[cfg(feature = "cli")]
#[derive(Clone, Debug, Default)]
pub(crate) struct GitRoot {
    /// Not set until `git` is done.
    found: Arc<OnceLock<Option<PathBuf>>>,
    /// `None` if nothing is looked up.
    lookup: Option<Lookup>,
}

#[cfg(feature = "cli")]
impl GitRoot {
    pub(crate) fn look_up(workdir: PathBuf) -> Self {
        let lookup = Lookup::new();
        let root = Self {
            found: Arc::default(),
            lookup: Some(lookup.clone()),
        };
        let found = root.found.clone();
        std::thread::spawn(move || {
            found.set(Self::keep_trying(&lookup, || git_root_command(&workdir)))
        });
        root
    }

    /// Ends the lookup, for the end of the session.
    pub(crate) fn stop(&self) {
        if let Some(lookup) = &self.lookup {
            lookup.stop();
        }
    }

    /// The result is kept for the session, so a `git` that could not be started, for example on a
    /// busy machine, or was killed does not count as "no repository" at once.
    fn keep_trying(lookup: &Lookup, git: impl Fn() -> Command) -> Option<PathBuf> {
        let look = || git_root_from(lookup.output(&mut git()));
        for _ in 1..5 {
            match look() {
                Ok(root) => return root,
                Err(_) if lookup.is_stopped() => return None,
                Err(_) => std::thread::sleep(std::time::Duration::from_secs(1)),
            }
        }
        look().ok().flatten()
    }
}

#[cfg(feature = "cli")]
impl SkillPlaces {
    fn skills(&self) -> BTreeMap<String, SkillSummary> {
        let trusted = self.trust_root.is_some();
        let git_root = trusted.then(|| detect_git_root(&self.workdir)).flatten();
        self.skills_in(self.project_root(git_root.as_deref()))
    }

    fn project_root(&self, git_root: Option<&Path>) -> Option<PathBuf> {
        project_root(&self.workdir, self.trust_root.as_deref(), git_root)
    }

    /// The skills of the user, and those of the project in `project_root`.
    fn skills_in(&self, project_root: Option<PathBuf>) -> BTreeMap<String, SkillSummary> {
        find_skills(
            self.user_home.as_deref(),
            &self.barehand_home,
            project_root.as_deref(),
        )
    }

    /// The `SKILL.md` of the skill the user calls `name`.
    pub(crate) fn find(&self, name: &str) -> Option<PathBuf> {
        self.skills().remove(name).map(|s| s.path)
    }

    /// The names that [`SkillPlaces::find`] finds, without starting `git`. Those of the project are
    /// missing while `git_root` is not known.
    pub(crate) fn names(&self, git_root: &GitRoot) -> Vec<String> {
        let known = git_root.found.get();
        let project_root = known.and_then(|root| self.project_root(root.as_deref()));
        self.skills_in(project_root).into_keys().collect()
    }

    /// The skills `<skills>` is made from, one line for each, with the whole description: those
    /// called `names`, or all if there are none. An error if one of the names is unknown.
    pub(crate) fn describe(&self, names: &[String]) -> Result<String, String> {
        let skills = for_model(self.skills());
        let unknown: Vec<String> = names
            .iter()
            .filter(|name| !skills.iter().any(|(known, _)| known == *name))
            .map(|name| format!("{name:?}"))
            .collect();
        if !unknown.is_empty() {
            return Err(format!(
                "no skill named {}; `barehand skill list` shows all of them",
                unknown.join(", ")
            ));
        }
        Ok(skills
            .iter()
            .filter(|(name, _)| names.is_empty() || names.contains(name))
            .map(|(name, s)| s.line(name, usize::MAX) + "\n")
            .collect())
    }
}

/// The instruction files from `walk_root` down to `workdir` with their text, outermost first.
fn project_instructions(workdir: &Path, walk_root: Option<&Path>) -> Vec<(PathBuf, String)> {
    project_walk_dirs(workdir, walk_root)
        .into_iter()
        .filter_map(|dir| {
            let path = ["AGENTS.md", "CLAUDE.md"]
                .into_iter()
                .map(|name| dir.join(name))
                .find(|p| p.is_file())?;
            let content = std::fs::read_to_string(&path).ok()?;
            (!content.trim().is_empty()).then_some((path, content))
        })
        .collect()
}

/// Project instructions and skills that were left out of the `<context>` block because the
/// folder has no trust decision. Its `Display` is a warning for the user.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SkippedContext {
    /// The folder to trust to have them loaded.
    pub folder: PathBuf,
    /// The instruction files and skill directories.
    pub paths: Vec<PathBuf>,
}

impl std::fmt::Display for SkippedContext {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        // Quoted with control characters escaped: a repository chooses its directory names.
        let paths: Vec<_> = self.paths.iter().map(|p| format!("{p:?}")).collect();
        let folder = &self.folder;
        write!(
            f,
            "not loaded, because the folder has no trust decision: {}. To load them in new \
             sessions, run `barehand trust` in {folder:?}, or set that folder to true under \
             \"projects\" in $BAREHAND_HOME/config.json. Trust also covers every folder below it",
            paths.join(", ")
        )
    }
}

/// What [`build_context_block_in`] would load in `workdir` if the folder were trusted. `None`
/// if there is nothing. When the whole repository has to be trusted, skills in a `workdir`
/// below its root are not listed, because that decision would not load them.
pub(crate) fn skipped_context(
    workdir: &Path,
    user_home: Option<&Path>,
    barehand_home: &Path,
    cfg: &Config,
) -> Option<SkippedContext> {
    let canonical = |p: &Path| std::fs::canonicalize(p).unwrap_or_else(|_| p.to_path_buf());
    // These are loaded as the user's own, trusted folder or not.
    let user: Vec<PathBuf> = user_skill_dirs(user_home, barehand_home)
        .chain([barehand_home.join("AGENTS.md")])
        .map(|path| canonical(&path))
        .collect();
    let found = |root: &Path| -> Vec<PathBuf> {
        let instructions = project_instructions(workdir, Some(root))
            .into_iter()
            .map(|(path, _)| path);
        // Only directories with a skill that would be listed: another one can hide it.
        let mut listed = find_skills(user_home, barehand_home, Some(root));
        listed.retain(|_, s| !s.user_only && !cfg.no_tools);
        let skills = PROJECT_SKILL_DIRS
            .iter()
            .map(|rel| root.join(rel))
            .filter(|dir| listed.values().any(|s| s.path.starts_with(dir)));
        instructions
            .chain(skills)
            .filter(|p| !user.contains(&canonical(p)))
            .collect()
    };
    let workdir = canonical(workdir);
    let mut skipped = SkippedContext {
        paths: found(&workdir),
        folder: workdir.clone(),
    };
    // The whole repository only if it has something that trusting `workdir` would not load.
    if let Some(root) = detect_git_root(&workdir).map(|r| canonical(&r)) {
        let paths = found(&root);
        if paths.iter().any(|p| !skipped.paths.contains(p)) {
            skipped = SkippedContext {
                folder: root,
                paths,
            };
        }
    }
    (!skipped.paths.is_empty()).then_some(skipped)
}

fn detect_git_root(workdir: &Path) -> Option<PathBuf> {
    git_root_from(git_root_command(workdir).output())
        .ok()
        .flatten()
}

fn git_root_command(workdir: &Path) -> Command {
    let mut git = Command::new("git");
    git.args(["-c", "core.fsmonitor=false", "rev-parse", "--show-toplevel"])
        .env("GIT_CONFIG_NOSYSTEM", "1")
        .env("GIT_CONFIG_GLOBAL", "/dev/null")
        .current_dir(workdir);
    git
}

/// The root that `git` printed, or `None` if there is none. An error if it did not get to an answer.
fn git_root_from(output: std::io::Result<Output>) -> std::io::Result<Option<PathBuf>> {
    let output = match output {
        // Trying again would not help: there is no `git`, or no such folder.
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(None),
        output => output?,
    };
    if output.status.code().is_none() {
        return Err(std::io::Error::other("git was killed"));
    }
    if !output.status.success() {
        return Ok(None);
    }
    let root = String::from_utf8(output.stdout).unwrap_or_default();
    let root = root.trim();
    Ok((!root.is_empty()).then(|| PathBuf::from(root)))
}

fn project_walk_dirs(workdir: &Path, git_root: Option<&Path>) -> Vec<PathBuf> {
    let canonical_wd = std::fs::canonicalize(workdir).unwrap_or_else(|_| workdir.to_path_buf());
    let Some(root) = git_root else {
        return vec![canonical_wd];
    };
    let canonical_root = std::fs::canonicalize(root).unwrap_or_else(|_| root.to_path_buf());
    let Ok(rel) = canonical_wd.strip_prefix(&canonical_root) else {
        return vec![canonical_wd];
    };
    let mut dirs = vec![canonical_root.clone()];
    let mut cur = canonical_root;
    for comp in rel.components() {
        cur = cur.join(comp);
        dirs.push(cur.clone());
    }
    dirs
}

fn truncate_instruction(content: &str, path: &Path) -> String {
    if content.chars().count() <= MAX_USER_INSTRUCTIONS_CHARS {
        return content.to_string();
    }
    let truncated: String = content.chars().take(MAX_USER_INSTRUCTIONS_CHARS).collect();
    format!(
        "{truncated}\n...[truncated at {MAX_USER_INSTRUCTIONS_CHARS} chars; full file: {}]",
        path.display()
    )
}

/// The skills in `dir`, sorted by the names of their folders. `project` says whose they are.
fn scan_skills_dir(dir: &Path, project: bool) -> Vec<SkillSummary> {
    let Ok(entries) = std::fs::read_dir(dir) else {
        return Vec::new();
    };
    let mut folders: Vec<PathBuf> = entries.flatten().map(|entry| entry.path()).collect();
    folders.sort();
    let mut out = Vec::new();
    for folder in folders {
        let skill_md = folder.join("SKILL.md");
        if !skill_md.is_file() {
            continue;
        }
        let Ok(raw) = std::fs::read_to_string(&skill_md) else {
            continue;
        };
        if let Some(summary) = parse_skill_frontmatter(&raw, &skill_md) {
            out.push(SkillSummary { project, ..summary });
        }
    }
    out
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum BlockScalarStyle {
    Folded,
    Literal,
}

fn strip_inline_comment(s: &str) -> &str {
    match s.split_once([' ', '\t']) {
        Some((head, rest)) if rest.trim_start().starts_with('#') => head,
        _ => s,
    }
}

fn strip_top_level_key<'a>(line: &'a str, key: &str) -> Option<&'a str> {
    let rest = line.strip_prefix(key)?.strip_prefix(':')?;
    if rest.is_empty() || rest.starts_with([' ', '\t', '\r']) {
        Some(rest)
    } else {
        None
    }
}

fn block_scalar_style(value: &str) -> Option<BlockScalarStyle> {
    match strip_inline_comment(value) {
        ">" | ">-" | ">+" => Some(BlockScalarStyle::Folded),
        "|" | "|-" | "|+" => Some(BlockScalarStyle::Literal),
        _ => None,
    }
}

fn parse_yaml_value(raw_val: &str, lines: &[&str], next_idx: usize) -> (String, usize) {
    let trimmed = raw_val.trim();
    if let Some(style) = block_scalar_style(trimmed) {
        collect_block_scalar(lines, next_idx, style)
    } else {
        (unquote_yaml_scalar(trimmed), next_idx)
    }
}

fn collect_block_scalar(lines: &[&str], start: usize, style: BlockScalarStyle) -> (String, usize) {
    let mut idx = start;
    let mut block_lines = Vec::new();
    while idx < lines.len() {
        let line = lines[idx];
        if line.trim().is_empty() {
            block_lines.push("");
            idx += 1;
        } else if line.starts_with([' ', '\t']) {
            block_lines.push(line);
            idx += 1;
        } else {
            break;
        }
    }

    let Some(first) = block_lines.iter().position(|l| !l.is_empty()) else {
        return (String::new(), idx);
    };
    let last = block_lines
        .iter()
        .rposition(|l| !l.is_empty())
        .unwrap_or(first);
    let block_lines = &block_lines[first..=last];

    let text = match style {
        BlockScalarStyle::Folded => block_lines
            .iter()
            .map(|l| l.trim())
            .filter(|l| !l.is_empty())
            .collect::<Vec<_>>()
            .join(" "),
        BlockScalarStyle::Literal => {
            let min_indent = block_lines
                .iter()
                .filter(|l| !l.is_empty())
                .map(|l| l.bytes().take_while(|b| *b == b' ' || *b == b'\t').count())
                .min()
                .unwrap_or(0);
            block_lines
                .iter()
                .map(|l| {
                    if l.is_empty() {
                        ""
                    } else {
                        l[min_indent..].trim_end()
                    }
                })
                .collect::<Vec<_>>()
                .join("\n")
        }
    };

    (text.trim().to_string(), idx)
}

pub(crate) fn collapse_newlines(s: &str) -> String {
    s.split(['\n', '\r'])
        .map(str::trim)
        .filter(|l| !l.is_empty())
        .collect::<Vec<_>>()
        .join(" ")
}

fn parse_skill_frontmatter(raw: &str, path: &Path) -> Option<SkillSummary> {
    let mut lines = raw.strip_prefix('\u{feff}').unwrap_or(raw).lines();
    if lines.next()?.trim_end() != "---" {
        return None;
    }

    let mut fm_lines = Vec::new();
    let mut closed = false;
    for line in lines {
        if line.trim_end() == "---" {
            closed = true;
            break;
        }
        fm_lines.push(line);
    }
    if !closed {
        return None;
    }

    let mut name = None;
    let mut description = None;
    let mut disabled = false;

    let mut i = 0;
    while i < fm_lines.len() {
        let line = fm_lines[i];
        i += 1;
        if let Some(v) = strip_top_level_key(line, "name") {
            let (val, next) = parse_yaml_value(v, &fm_lines, i);
            name = Some(val);
            i = next;
        } else if let Some(v) = strip_top_level_key(line, "description") {
            let (val, next) = parse_yaml_value(v, &fm_lines, i);
            description = Some(val);
            i = next;
        } else if let Some(v) = strip_top_level_key(line, "disable-model-invocation") {
            disabled = strip_inline_comment(v.trim()).eq_ignore_ascii_case("true");
        }
    }

    let name = name.filter(|s| !s.trim().is_empty())?;
    let description = description.unwrap_or_default();
    Some(SkillSummary {
        name,
        description,
        path: path.to_path_buf(),
        user_only: disabled,
        project: false,
    })
}

fn unquote_yaml_scalar(s: &str) -> String {
    if ((s.starts_with('"') && s.ends_with('"')) || (s.starts_with('\'') && s.ends_with('\'')))
        && s.len() >= 2
    {
        s[1..s.len() - 1].to_string()
    } else {
        s.to_string()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_lock_file_that_was_removed_or_replaced_locks_nothing() {
        let root = tempfile::TempDir::new().unwrap();
        let dir = root.path().join("s");
        for replaced in [false, true] {
            // Another process opened the file before the directory was removed.
            let lock = SessionLock::acquire(&dir).unwrap();
            let open = || File::open(&lock.path).unwrap();
            let (early, late) = (open(), open());
            let path = lock.path.clone();
            let busy = SessionLock::lock(early, path.clone());
            assert!(matches!(busy, Err(SessionError::SessionBusy)));
            std::fs::remove_dir_all(&dir).unwrap();
            drop(lock);
            let ours = replaced.then(|| SessionLock::acquire(&dir).unwrap());
            let stale = SessionLock::lock(late, path);
            assert!(matches!(stale, Err(SessionError::SessionBusy)));
            drop(ours);
        }
        SessionLock::acquire(&dir).unwrap();
    }

    #[test]
    fn a_dropped_session_lock_is_free_although_a_copy_of_its_descriptor_is_open() {
        let dir = tempfile::TempDir::new().unwrap();
        let lock = SessionLock::acquire(dir.path()).unwrap();
        let copy = lock._file.copy();
        assert!(matches!(
            SessionLock::acquire(dir.path()),
            Err(SessionError::SessionBusy)
        ));
        drop(lock);
        SessionLock::acquire(dir.path()).unwrap();
        drop(copy);
    }

    #[cfg(unix)]
    #[test]
    fn a_forked_child_that_drops_its_copy_does_not_unlock_the_file_of_its_parent() {
        let file = tempfile::NamedTempFile::new().unwrap();
        let lock = LockedFile::try_lock(file.reopen().unwrap()).unwrap();
        let other = file.reopen().unwrap();
        // SAFETY: the child only makes system calls (getpid, close, _exit), which are allowed
        // after a fork in a process with several threads.
        let child = unsafe { libc::fork() };
        if child == 0 {
            drop(lock);
            unsafe { libc::_exit(0) };
        }
        assert!(child > 0);
        let mut status = 0;
        assert_eq!(unsafe { libc::waitpid(child, &mut status, 0) }, child);
        assert_eq!(status, 0);
        assert!(matches!(other.try_lock(), Err(TryLockError::WouldBlock)));
        drop(lock);
        other.try_lock().unwrap();
    }

    /// The lock of a process that was killed must not stay with the commands it started.
    #[cfg(unix)]
    #[test]
    fn a_started_program_does_not_inherit_the_session_lock() {
        use std::os::fd::AsRawFd;
        let dir = tempfile::TempDir::new().unwrap();
        let lock = SessionLock::acquire(dir.path()).unwrap();
        let flags = unsafe { libc::fcntl(lock._file.file.as_raw_fd(), libc::F_GETFD) };
        assert_ne!(flags, -1);
        assert_ne!(flags & libc::FD_CLOEXEC, 0);
    }

    #[test]
    fn a_draft_that_cannot_be_saved_leaves_nothing_and_can_be_saved_later() {
        let home = tempfile::TempDir::new().unwrap();
        let root = home.path().join("sessions");
        let cfg = Config::defaults(true);
        let (mut session, mut files) = Session::draft(&root, &cfg, true).unwrap();
        assert!(!root.exists());
        let dir = session.dir.clone();
        failpoint::arm(None, usize::MAX);
        drop(Session::create(&root, &cfg, true).unwrap());
        let writes = failpoint::disarm();
        assert!(writes >= 5, "{writes}");
        std::fs::remove_dir_all(&root).unwrap();
        for n in 0..writes {
            for after in [false, true] {
                match after {
                    true => failpoint::arm_after_rename(n, usize::MAX),
                    false => failpoint::arm(Some(n), usize::MAX),
                }
                assert!(session.save_draft(&mut files).is_err(), "write {n}");
                failpoint::disarm();
                assert_eq!(std::fs::read_dir(&root).unwrap().count(), 0, "write {n}");
                assert_eq!(session.dir, dir);
            }
        }
        let lock = session.save_draft(&mut files).unwrap();
        assert_eq!(session.dir, dir);
        let busy = SessionLock::acquire(&dir);
        assert!(matches!(busy, Err(SessionError::SessionBusy)));
        drop(lock);
        let meta = std::fs::read(session.meta_path()).unwrap();
        let meta: Meta = serde_json::from_slice(&meta).unwrap();
        assert_eq!(meta.session_id, session.session_id.as_str());
    }

    #[test]
    fn utc_civil_matches_known_dates() {
        assert_eq!(utc_civil(0), (1970, 1, 1, 0, 0, 0));
        assert_eq!(utc_civil(951_782_400), (2000, 2, 29, 0, 0, 0));
        assert_eq!(utc_civil(1_709_251_199), (2024, 2, 29, 23, 59, 59));
        assert_eq!(utc_civil(1_735_689_599), (2024, 12, 31, 23, 59, 59));
        assert_eq!(utc_civil(4_102_444_800), (2100, 1, 1, 0, 0, 0));
        assert_eq!(utc_civil(4_107_542_400), (2100, 3, 1, 0, 0, 0));
    }

    #[test]
    fn replace_whole_path_skips_path_suffixes() {
        let prompt = "Edit /work/sessions/A/transcript.json or `sessions/A/transcript.json`.";
        let out = replace_whole_path(
            prompt,
            "sessions/A/transcript.json",
            "sessions/C/transcript.json",
        );
        assert_eq!(
            out,
            "Edit /work/sessions/A/transcript.json or `sessions/C/transcript.json`."
        );
    }

    #[test]
    fn retarget_prefers_rendered_path_and_handles_reverse_symlink_spelling() {
        // Rendered through `/tmp`, forked through its canonical `/private/tmp` spelling.
        let prompt = "Your transcript is /tmp/s/A/transcript.json.";
        let out = retarget_transcript_path(
            prompt,
            Some("/tmp/s/A/transcript.json"),
            Path::new("/private/tmp/s/A"),
            "/private/tmp/s/C/transcript.json",
        );
        assert_eq!(out, "Your transcript is /private/tmp/s/C/transcript.json.");
    }

    /// Recursively snapshots every directory (`None`) and file (`Some(bytes)`) under `root`.
    fn snapshot_tree(root: &Path) -> BTreeMap<PathBuf, Option<Vec<u8>>> {
        fn walk(base: &Path, dir: &Path, out: &mut BTreeMap<PathBuf, Option<Vec<u8>>>) {
            for entry in std::fs::read_dir(dir).expect("read_dir") {
                let entry = entry.expect("dir entry");
                let path = entry.path();
                let rel = path.strip_prefix(base).expect("strip_prefix").to_path_buf();
                let ty = entry.file_type().expect("file_type");
                if ty.is_dir() {
                    out.insert(rel, None);
                    walk(base, &path, out);
                } else {
                    out.insert(rel, Some(std::fs::read(&path).expect("read file")));
                }
            }
        }
        let mut out = BTreeMap::new();
        walk(root, root, &mut out);
        out
    }

    #[test]
    fn create_retries_on_colliding_id_without_overwriting_existing_session() {
        let tmp = tempfile::TempDir::new().expect("tempdir");
        let sessions_root = tmp.path().join("sessions");
        let existing_cfg = Config::defaults(false);
        let new_cfg = Config::defaults(true);

        let colliding_id = SessionId("20260101-000000-aaaaaa".to_string());
        let fresh_id = SessionId("20260101-000000-bbbbbb".to_string());

        let existing = Session::create_with_id_source(&sessions_root, &existing_cfg, false, || {
            colliding_id.clone()
        })
        .expect("create existing session");
        write_bytes_atomic(
            &existing.transcript_path(),
            b"{\n \"items\": [{\"role\": \"user\", \"content\": \"keep me\"}]\n}\n",
        )
        .expect("customize existing transcript");
        let existing_before = snapshot_tree(&existing.dir);

        let mut ids = [colliding_id, fresh_id.clone()].into_iter();
        let created = Session::create_with_id_source(&sessions_root, &new_cfg, true, || {
            ids.next().expect("enough ids")
        })
        .expect("create with retry");

        assert_eq!(created.session_id, fresh_id);
        assert_eq!(created.dir, sessions_root.join(fresh_id.as_str()));
        assert_ne!(created.dir, existing.dir);
        assert_eq!(created.meta.session_id, fresh_id.as_str());
        assert!(created.dir.join("log").join("outputs").is_dir());
        assert!(created.images_dir().is_dir());
        assert!(created.dir.join("prompt.md").is_file());
        assert!(created.dir.join("config.json").is_file());
        assert!(created.transcript_path().is_file());
        assert!(created.meta_path().is_file());
        assert_eq!(snapshot_tree(&existing.dir), existing_before);
    }

    #[test]
    fn create_errors_when_all_attempts_collide_and_writes_nothing() {
        let tmp = tempfile::TempDir::new().expect("tempdir");
        let sessions_root = tmp.path().join("sessions");
        let colliding_id = SessionId("20260101-000000-aaaaaa".to_string());
        let existing_dir = sessions_root.join(colliding_id.as_str());
        std::fs::create_dir_all(&existing_dir).expect("create colliding dir");
        std::fs::write(existing_dir.join("sentinel.txt"), b"do not touch").expect("write sentinel");
        let root_before = snapshot_tree(&sessions_root);

        let cfg = Config::defaults(false);
        let mut attempts = 0usize;
        let err = Session::create_with_id_source(&sessions_root, &cfg, false, || {
            attempts += 1;
            colliding_id.clone()
        })
        .expect_err("all colliding attempts must fail");

        assert_eq!(attempts, MAX_SESSION_ID_ATTEMPTS);
        assert!(
            matches!(err, SessionError::Io(ref io) if io.kind() == std::io::ErrorKind::AlreadyExists),
            "expected AlreadyExists error, got {err:?}"
        );
        assert_eq!(snapshot_tree(&sessions_root), root_before);
    }

    #[test]
    fn fork_retries_on_colliding_id_without_overwriting_existing_session() {
        let tmp = tempfile::TempDir::new().expect("tempdir");
        let sessions_root = tmp.path().join("sessions");
        let cfg = Config::defaults(false);

        let parent_id = SessionId("20260101-000000-111111".to_string());
        let colliding_id = SessionId("20260101-000000-aaaaaa".to_string());
        let fresh_id = SessionId("20260101-000000-bbbbbb".to_string());

        let parent =
            Session::create_with_id_source(&sessions_root, &cfg, false, || parent_id.clone())
                .expect("create parent");
        write_bytes_atomic(&parent.images_dir().join("snap.png"), b"img-bytes")
            .expect("seed parent image");
        // What a parent that is storing an image has for a moment.
        std::fs::write(parent.images_dir().join(".barehand.x1.tmp"), b"img")
            .expect("seed temporary file");

        let existing =
            Session::create_with_id_source(&sessions_root, &cfg, true, || colliding_id.clone())
                .expect("create existing");
        write_bytes_atomic(
            &existing.transcript_path(),
            b"{\n \"items\": [{\"role\": \"user\", \"content\": \"existing\"}]\n}\n",
        )
        .expect("customize existing transcript");

        let parent_before = snapshot_tree(&parent.dir);
        let existing_before = snapshot_tree(&existing.dir);

        let mut ids = [parent_id, colliding_id, fresh_id.clone()].into_iter();
        let child = Session::fork_with_id_source(&parent.dir, &sessions_root, || {
            ids.next().expect("enough ids")
        })
        .expect("fork with retry");

        assert_eq!(child.session_id, fresh_id);
        assert_eq!(child.dir, sessions_root.join(fresh_id.as_str()));
        assert_ne!(child.dir, existing.dir);
        assert_ne!(child.dir, parent.dir);
        assert_eq!(child.cache_key, parent.cache_key);
        assert_eq!(child.meta.session_id, fresh_id.as_str());
        assert_eq!(
            std::fs::read(child.images_dir().join("snap.png")).expect("copied image"),
            b"img-bytes"
        );
        let copied = std::fs::read_dir(child.images_dir()).expect("child images");
        assert_eq!(copied.count(), 1, "the temporary file is not copied");
        let child_prompt =
            std::fs::read_to_string(child.dir.join("prompt.md")).expect("child prompt");
        assert!(child_prompt.contains(&child.transcript_path().to_string_lossy().to_string()));
        assert!(!child_prompt.contains(&parent.transcript_path().to_string_lossy().to_string()));
        assert_eq!(snapshot_tree(&existing.dir), existing_before);
        assert_eq!(snapshot_tree(&parent.dir), parent_before);
    }

    #[test]
    fn fork_errors_when_all_attempts_collide_and_writes_nothing() {
        let tmp = tempfile::TempDir::new().expect("tempdir");
        let sessions_root = tmp.path().join("sessions");
        let cfg = Config::defaults(false);

        let parent_id = SessionId("20260101-000000-111111".to_string());
        let colliding_id = SessionId("20260101-000000-aaaaaa".to_string());

        let parent =
            Session::create_with_id_source(&sessions_root, &cfg, false, || parent_id.clone())
                .expect("create parent");
        let existing_dir = sessions_root.join(colliding_id.as_str());
        std::fs::create_dir_all(&existing_dir).expect("create colliding dir");
        std::fs::write(existing_dir.join("sentinel.txt"), b"do not touch").expect("write sentinel");
        let root_before = snapshot_tree(&sessions_root);

        let mut attempts = 0usize;
        let err = Session::fork_with_id_source(&parent.dir, &sessions_root, || {
            attempts += 1;
            colliding_id.clone()
        })
        .expect_err("all colliding fork attempts must fail");

        assert_eq!(attempts, MAX_SESSION_ID_ATTEMPTS);
        assert!(
            matches!(err, SessionError::Io(ref io) if io.kind() == std::io::ErrorKind::AlreadyExists),
            "expected AlreadyExists error, got {err:?}"
        );
        assert_eq!(snapshot_tree(&sessions_root), root_before);
    }

    #[test]
    fn frontmatter_parses_plain_and_quoted_scalars() {
        let path = Path::new("/skills/demo/SKILL.md");

        let plain = "---\nname: demo\ndescription: Plain one-line description\n---\nbody\n";
        let summary = parse_skill_frontmatter(plain, path).expect("plain frontmatter");
        assert_eq!(summary.name, "demo");
        assert_eq!(summary.description, "Plain one-line description");

        let double_quoted =
            "---\nname: \"quoted-skill\"\ndescription: \"Use when editing: > and |\"\n---\n";
        let summary = parse_skill_frontmatter(double_quoted, path).expect("double quoted");
        assert_eq!(summary.name, "quoted-skill");
        assert_eq!(summary.description, "Use when editing: > and |");

        let single_quoted = "---\nname: 'single-quoted'\ndescription: '>'\n---\n";
        let summary = parse_skill_frontmatter(single_quoted, path).expect("single quoted");
        assert_eq!(summary.name, "single-quoted");
        assert_eq!(summary.description, ">");
    }

    #[test]
    fn frontmatter_parses_folded_and_literal_block_scalars() {
        let path = Path::new("/skills/demo/SKILL.md");

        let folded = "\
---
name: folded-skill
description: >
  First sentence of the skill
  continues on the next line.

  Second paragraph here.
---
# Body
";
        let summary = parse_skill_frontmatter(folded, path).expect("folded >");
        assert_eq!(summary.name, "folded-skill");
        assert_eq!(
            summary.description,
            "First sentence of the skill continues on the next line. Second paragraph here."
        );

        let folded_strip = "\
---
name: >-
  folded-name
description: >-
  Folded with strip chomping
  across two lines.
disable-model-invocation: false
---
";
        let summary = parse_skill_frontmatter(folded_strip, path).expect("folded >-");
        assert_eq!(summary.name, "folded-name");
        assert_eq!(
            summary.description,
            "Folded with strip chomping across two lines."
        );

        let folded_keep = "\
---
name: folded-keep
description: >+
  Line A
  Line B

---
";
        let summary = parse_skill_frontmatter(folded_keep, path).expect("folded >+");
        assert_eq!(summary.description, "Line A Line B");

        let literal = "\
---
name: literal-skill
description: |
  Line one
  Line two
    Indented line three
---
";
        let summary = parse_skill_frontmatter(literal, path).expect("literal |");
        assert_eq!(summary.name, "literal-skill");
        assert_eq!(
            summary.description,
            "Line one\nLine two\n  Indented line three"
        );

        let literal_strip = "\
---
name: literal-strip
description: |-
  Alpha

  Beta
---
";
        let summary = parse_skill_frontmatter(literal_strip, path).expect("literal |-");
        assert_eq!(summary.description, "Alpha\n\nBeta");

        let literal_keep = "\
---
name: literal-keep
description: |+
  One
  Two

---
";
        let summary = parse_skill_frontmatter(literal_keep, path).expect("literal |+");
        assert_eq!(summary.description, "One\nTwo");
    }

    #[test]
    fn frontmatter_ignores_nested_keys_under_other_sections() {
        let path = Path::new("/skills/demo/SKILL.md");
        let raw = "\
---
name: real-skill
metadata:
  name: nested-override
  description: nested description
  disable-model-invocation: true
description: real description
---
body
";
        let summary = parse_skill_frontmatter(raw, path).expect("top-level keys win");
        assert_eq!(summary.name, "real-skill");
        assert_eq!(summary.description, "real description");

        let only_nested_name = "\
---
metadata:
  name: only-nested
description: orphan
---
";
        assert!(parse_skill_frontmatter(only_nested_name, path).is_none());
    }

    #[test]
    fn frontmatter_delimiter_requires_exact_triple_dash() {
        let path = Path::new("/skills/demo/SKILL.md");

        let four_dashes_top_level = "\
---
name: dashed
----
description: still inside frontmatter
---   
body
";
        let summary = parse_skill_frontmatter(four_dashes_top_level, path)
            .expect("four dashes is not a closing delimiter");
        assert_eq!(summary.name, "dashed");
        assert_eq!(summary.description, "still inside frontmatter");

        let four_dashes_in_block = "\
---
name: dashed-block
description: |
  before
  ----
  ---
  after
---
";
        let summary = parse_skill_frontmatter(four_dashes_in_block, path)
            .expect("indented dashes stay in block scalar");
        assert_eq!(summary.description, "before\n----\n---\nafter");

        let unclosed = "---\nname: unclosed\ndescription: nope\n----\n";
        assert!(parse_skill_frontmatter(unclosed, path).is_none());
    }

    #[test]
    fn frontmatter_handles_crlf_line_endings() {
        let path = Path::new("/skills/demo/SKILL.md");
        let raw = "---\r\nname: crlf-skill\r\ndescription: >\r\n  First line\r\n  second line.\r\nmetadata:\r\n  name: ignored\r\n---  \r\nbody\r\n";
        let summary = parse_skill_frontmatter(raw, path).expect("crlf frontmatter");
        assert_eq!(summary.name, "crlf-skill");
        assert_eq!(summary.description, "First line second line.");
    }

    #[test]
    fn build_context_block_renders_folded_and_literal_skills_as_single_lines() {
        let dir = tempfile::TempDir::new().expect("tempdir");
        let workdir = dir.path().join("work");
        let home = dir.path().join("home");
        std::fs::create_dir_all(&workdir).expect("mkdir work");

        let folded_dir = home.join("skills").join("folded");
        std::fs::create_dir_all(&folded_dir).expect("mkdir folded");
        let folded_path = folded_dir.join("SKILL.md");
        std::fs::write(
            &folded_path,
            "---\nname: folded\ndescription: >\n  Folded line one\n  folded line two.\n---\nbody\n",
        )
        .expect("write folded skill");

        let literal_dir = home.join("skills").join("literal");
        std::fs::create_dir_all(&literal_dir).expect("mkdir literal");
        let literal_path = literal_dir.join("SKILL.md");
        std::fs::write(
            &literal_path,
            "---\nname: literal\ndescription: |\n  Literal line one\n  Literal line two\n---\nbody\n",
        )
        .expect("write literal skill");

        let cfg = Config::defaults(false);
        let ctx = build_context_block(&workdir, None, &home, false, &cfg);

        let skills_start =
            ctx.find("<skills>\n").expect("skills block present") + "<skills>\n".len();
        let skills_end = ctx[skills_start..]
            .find("\n</skills>")
            .expect("skills block closed");
        let skill_lines: Vec<&str> = ctx[skills_start..skills_start + skills_end]
            .lines()
            .collect();

        assert_eq!(skill_lines.len(), 2);
        assert_eq!(
            skill_lines[0],
            format!(
                "- folded ({}): Folded line one folded line two.",
                folded_path.display()
            )
        );
        assert_eq!(
            skill_lines[1],
            format!(
                "- literal ({}): Literal line one Literal line two",
                literal_path.display()
            )
        );
    }

    #[test]
    fn frontmatter_edge_cases_comments_empty_blocks_utf8_and_key_boundaries() {
        let path = Path::new("/skills/demo/SKILL.md");

        // Key-prefix collisions must not overwrite keys or clear disable-model-invocation.
        let key_collisions = "\
---
name: real-name
name:alias: wrong-name
description: real desc
description:short: wrong desc
disable-model-invocation: true
disable-model-invocation:reason: keep disabled
---
";
        let summary = parse_skill_frontmatter(key_collisions, path).expect("a skill of the user");
        assert!(summary.user_only);

        let key_collisions_enabled = "\
---
name: real-name
name:alias: wrong-name
description: real desc
description:short: wrong desc
---
";
        let summary =
            parse_skill_frontmatter(key_collisions_enabled, path).expect("prefix keys ignored");
        assert_eq!(summary.name, "real-name");
        assert_eq!(summary.description, "real desc");
        assert!(!summary.user_only);

        // Whitespace-only quoted name is rejected.
        let blank_name = "---\nname: \"   \"\ndescription: desc\n---\n";
        assert!(parse_skill_frontmatter(blank_name, path).is_none());

        // Empty block scalars followed immediately by another key or delimiter.
        let empty_blocks = "\
---
name: empty-desc
description: >
disable-model-invocation: false
---
";
        let summary = parse_skill_frontmatter(empty_blocks, path).expect("empty folded block");
        assert_eq!(summary.name, "empty-desc");
        assert_eq!(summary.description, "");

        let blank_only_block = "---\nname: blank-block\ndescription: |\n  \n\t\n---";
        let summary = parse_skill_frontmatter(blank_only_block, path)
            .expect("blank-only block and EOF delimiter without trailing newline");
        assert_eq!(summary.description, "");

        // Inline comments on block headers and disable-model-invocation, plus UTF-8 BOM.
        let commented_and_bom = "\u{feff}---\r\nname: bom-skill\r\ndescription: >- # folded\r\n  日本語の行\r\n    🚀 second line\r\n---";
        let summary =
            parse_skill_frontmatter(commented_and_bom, path).expect("bom and commented block");
        assert_eq!(summary.name, "bom-skill");
        assert_eq!(summary.description, "日本語の行 🚀 second line");

        let commented_disabled =
            "---\nname: hidden\ndisable-model-invocation: true # internal only\n---\n";
        let summary = parse_skill_frontmatter(commented_disabled, path).expect("disabled");
        assert!(summary.user_only);

        // Multi-byte UTF-8 inside literal block scalar with varying indentation.
        let utf8_literal = "---\nname: utf8\ndescription: |\n  日本語\n    絵文字🚀\n---\n";
        let summary = parse_skill_frontmatter(utf8_literal, path).expect("utf8 literal");
        assert_eq!(summary.description, "日本語\n  絵文字🚀");

        // Missing description defaults to empty string.
        let no_desc = "---\nname: no-desc\n---\n";
        let summary = parse_skill_frontmatter(no_desc, path).expect("missing description");
        assert_eq!(summary.name, "no-desc");
        assert_eq!(summary.description, "");
    }

    #[test]
    fn a_workdir_outside_the_trust_root_gets_no_project_instructions() {
        let dir = tempfile::TempDir::new().expect("tempdir");
        let trusted = dir.path().join("trusted");
        let other = dir.path().join("other");
        let home = dir.path().join("home");
        std::fs::create_dir_all(&trusted).expect("mkdir");
        std::fs::create_dir_all(&other).expect("mkdir");
        std::fs::write(other.join("AGENTS.md"), "untrusted rules").expect("write");
        let cfg = Config::defaults(false);
        let ctx = build_context_block_in(&other, None, &home, Some(&trusted), &cfg);
        assert!(!ctx.contains("untrusted rules"), "{ctx}");
        let ctx = build_context_block_in(&other, None, &home, Some(&other), &cfg);
        assert!(ctx.contains("untrusted rules"), "{ctx}");
    }

    #[test]
    fn skipped_context_names_what_trust_would_load() {
        let dir = tempfile::TempDir::new().expect("tempdir");
        let root = std::fs::canonicalize(dir.path()).expect("canonicalize");
        let (repo, home) = (root.join("repo"), root.join("home"));
        let sub = repo.join("sub");
        std::fs::create_dir_all(&sub).expect("mkdir");
        std::fs::create_dir_all(&home).expect("mkdir");
        let mut cfg = Config::defaults(false);
        let git = Command::new("git")
            .args(["init", "-q"])
            .current_dir(&repo)
            .status()
            .expect("git");
        assert!(git.success());
        assert_eq!(skipped_context(&sub, None, &home, &cfg), None);

        // Blank files are not loaded either.
        std::fs::write(sub.join("AGENTS.md"), " \n").expect("write");
        assert_eq!(skipped_context(&sub, None, &home, &cfg), None);

        // Trusting the working directory is enough for what is in it.
        std::fs::write(sub.join("AGENTS.md"), "sub rules").expect("write");
        let skipped = skipped_context(&sub, None, &home, &cfg).expect("skipped");
        assert_eq!(skipped.folder, sub);
        assert_eq!(skipped.paths, [sub.join("AGENTS.md")]);

        let skill = repo.join(".agents/skills/deploy");
        std::fs::create_dir_all(&skill).expect("mkdir");
        std::fs::write(skill.join("SKILL.md"), "---\nname: deploy\n---\n").expect("write");
        std::fs::write(repo.join("CLAUDE.md"), "repo rules").expect("write");
        let skipped = skipped_context(&sub, None, &home, &cfg).expect("skipped");
        assert_eq!(skipped.folder, repo);
        let files = [repo.join("CLAUDE.md"), sub.join("AGENTS.md")];
        assert_eq!(skipped.paths[..2], files);
        assert_eq!(skipped.paths[2..], [repo.join(".agents/skills")]);
        let ctx = build_context_block_in(&sub, None, &home, Some(&skipped.folder), &cfg);
        for text in ["repo rules", "sub rules", "- deploy ("] {
            assert!(ctx.contains(text), "{text}: {ctx}");
        }

        // Skills are never offered without tools.
        cfg.no_tools = true;
        let skipped = skipped_context(&sub, None, &home, &cfg).expect("skipped");
        assert_eq!(skipped.paths, files);
    }

    #[test]
    fn a_skipped_path_cannot_forge_output() {
        let skipped = SkippedContext {
            folder: PathBuf::from("/r"),
            paths: vec![PathBuf::from(
                "/r/a\nbarehand: session /x\u{1b}[2J\u{9b}/AGENTS.md",
            )],
        };
        let text = skipped.to_string();
        assert!(!text.contains(char::is_control), "{text:?}");
    }

    #[test]
    fn the_users_own_instructions_and_skills_are_not_skipped_context() {
        let dir = tempfile::TempDir::new().expect("tempdir");
        let home = dir.path().join(".barehand");
        let skill = home.join("skills/mine");
        std::fs::create_dir_all(&skill).expect("mkdir");
        std::fs::write(skill.join("SKILL.md"), "---\nname: mine\n---\n").expect("write");
        std::fs::write(home.join("AGENTS.md"), "user rules").expect("write");
        let cfg = Config::defaults(false);
        assert_eq!(skipped_context(dir.path(), None, &home, &cfg), None);
        assert_eq!(skipped_context(&home, None, &home, &cfg), None);
    }

    fn write_skill(dir: &Path, name: &str, frontmatter: &str) -> PathBuf {
        let path = dir.join(name).join("SKILL.md");
        std::fs::create_dir_all(dir.join(name)).expect("mkdir");
        std::fs::write(&path, format!("---\nname: {name}\n{frontmatter}---\n")).expect("write");
        path
    }

    #[test]
    fn skills_in_the_home_directory_are_listed_in_an_untrusted_folder() {
        let dir = tempfile::TempDir::new().expect("tempdir");
        let [user, home, work] = ["user", "home", "work"].map(|name| dir.path().join(name));
        std::fs::create_dir_all(&work).expect("mkdir");
        let shared = user.join(".agents/skills");
        let common = write_skill(&shared, "common", "description: for all agents\n");
        write_skill(&shared, "hidden", "disable-model-invocation: true\n");
        write_skill(&work.join(".agents/skills"), "project", "");
        let mut cfg = Config::defaults(false);
        let ctx = build_context_block(&work, Some(&user), &home, false, &cfg);
        let list = format!(
            "<skills>\n- common ({}): for all agents\n</skills>",
            common.display()
        );
        assert!(ctx.contains(&list), "{ctx}");
        cfg.no_tools = true;
        let ctx = build_context_block(&work, Some(&user), &home, false, &cfg);
        assert!(!ctx.contains("<skills>"), "{ctx}");
    }

    #[cfg(feature = "cli")]
    #[test]
    fn the_model_and_the_user_get_the_same_skill_for_a_name() {
        let dir = tempfile::TempDir::new().expect("tempdir");
        let [user, home, work] = ["user", "home", "work"].map(|name| dir.path().join(name));
        std::fs::create_dir_all(&work).expect("mkdir");
        let cfg = Config::defaults(false);
        let places = SkillPlaces {
            workdir: work.clone(),
            user_home: Some(user.clone()),
            barehand_home: home.clone(),
            trust_root: Some(work.clone()),
        };
        let context = || build_context_block_in(&work, Some(&user), &home, Some(&work), &cfg);
        // In ascending priority.
        let dirs = [
            user.join(".agents/skills"),
            home.join("skills"),
            work.join(".agents/skills"),
            work.join(".barehand/skills"),
        ];
        for skills in &dirs {
            let path = write_skill(skills, "same", "");
            assert_eq!(places.find("same").as_ref(), Some(&path));
            let ctx = context();
            let line = format!("- same ({})", path.display());
            assert!(ctx.contains(&line), "{line}: {ctx}");
            assert_eq!(ctx.matches("- same (").count(), 1, "{ctx}");
        }
        // The model is not offered another skill than the one the user would start.
        let path = write_skill(&dirs[3], "same", "disable-model-invocation: true\n");
        assert_eq!(places.find("same"), Some(path));
        assert!(!context().contains("- same ("));
    }

    #[cfg(feature = "cli")]
    #[test]
    fn the_lookup_of_the_git_root_goes_on_after_a_git_that_was_killed() {
        let dir = tempfile::TempDir::new().expect("tempdir");
        let runs = |script: &str| {
            let log = dir.path().join("log");
            let _ = std::fs::remove_file(&log);
            let root = GitRoot::keep_trying(&Lookup::new(), || {
                let mut git = Command::new("sh");
                git.args(["-c", &format!("echo run >> log; {script}")])
                    .current_dir(dir.path());
                git
            });
            let log = std::fs::read_to_string(log).expect("log");
            (root, log.lines().count())
        };
        let root = Some(PathBuf::from("/repo"));
        let killed_once = "[ $(wc -l < log) -gt 1 ] || kill -9 $$; echo /repo";
        assert_eq!(runs(killed_once), (root.clone(), 2));
        assert_eq!(runs("echo /repo"), (root, 1));
        // These are answers.
        assert_eq!(runs("exit 128"), (None, 1));
        let missing = Command::new(dir.path().join("none")).output();
        assert_eq!(git_root_from(missing).expect("an answer"), None);
    }

    #[cfg(feature = "cli")]
    #[test]
    fn completion_has_the_skills_of_a_trusted_project_once_its_root_is_known() {
        let dir = tempfile::TempDir::new().expect("tempdir");
        let [home, repo] = ["home", "repo"].map(|name| dir.path().join(name));
        let sub = repo.join("sub");
        std::fs::create_dir_all(&sub).expect("mkdir");
        write_skill(&home.join("skills"), "own", "");
        write_skill(&repo.join(".agents/skills"), "of-repo", "");
        write_skill(&sub.join(".agents/skills"), "of-sub", "");
        write_skill(&dir.path().join(".agents/skills"), "of-parent", "");
        let known = |root: Option<&Path>| GitRoot {
            found: Arc::new(OnceLock::from(root.map(Path::to_path_buf))),
            lookup: None,
        };
        let names = |trust_root: Option<&Path>, root: &GitRoot| {
            let places = SkillPlaces {
                workdir: sub.clone(),
                user_home: None,
                barehand_home: home.clone(),
                trust_root: trust_root.map(Path::to_path_buf),
            };
            places.names(root)
        };
        let in_repo = known(Some(&repo));
        assert_eq!(names(Some(&repo), &in_repo), ["of-repo", "own"]);
        assert_eq!(names(Some(&sub), &in_repo), ["of-sub", "own"]);
        assert_eq!(names(Some(&sub), &known(None)), ["of-sub", "own"]);
        assert_eq!(names(Some(dir.path()), &in_repo), ["of-repo", "own"]);
        assert_eq!(names(Some(dir.path()), &known(None)), ["of-parent", "own"]);
        assert_eq!(names(Some(&repo), &GitRoot::default()), ["own"]);
        assert_eq!(names(None, &in_repo), ["own"]);
    }

    #[test]
    fn of_skills_with_one_name_in_a_directory_the_last_folder_counts() {
        let dir = tempfile::TempDir::new().expect("tempdir");
        let skills = dir.path().join("skills");
        // Not created in sorted order, and enough that the file system's order is not the sorted one.
        for i in (0..20).rev() {
            let folder = skills.join(format!("s{i:02}"));
            std::fs::create_dir_all(&folder).expect("mkdir");
            std::fs::write(folder.join("SKILL.md"), "---\nname: same\n---\n").expect("write");
        }
        let found = find_skills(None, dir.path(), None);
        assert_eq!(found["same"].path, skills.join("s19/SKILL.md"));
    }

    #[test]
    fn a_skill_that_trust_would_not_list_is_not_skipped_context() {
        let dir = tempfile::TempDir::new().expect("tempdir");
        let root = std::fs::canonicalize(dir.path()).expect("canonicalize");
        let [home, work] = ["home", "work"].map(|name| root.join(name));
        let [agents, own] = PROJECT_SKILL_DIRS.map(|rel| work.join(rel));
        let cfg = Config::defaults(false);
        let skipped = || skipped_context(&work, None, &home, &cfg).map(|s| s.paths);
        write_skill(&agents, "foo", "");
        assert_eq!(skipped(), Some(vec![agents.clone()]));
        // This one goes before the other, and only the user starts it.
        write_skill(&own, "foo", "disable-model-invocation: true\n");
        assert_eq!(skipped(), None);
        let ctx = build_context_block_in(&work, None, &home, Some(&work), &cfg);
        assert!(!ctx.contains("<skills>"), "{ctx}");
        write_skill(&agents, "bar", "");
        assert_eq!(skipped(), Some(vec![agents]));
    }

    #[test]
    fn skills_in_the_home_directory_are_not_skipped_context() {
        let dir = tempfile::TempDir::new().expect("tempdir");
        let user = dir.path();
        let home = user.join(".barehand");
        write_skill(&user.join(".agents/skills"), "common", "");
        let cfg = Config::defaults(false);
        assert_eq!(skipped_context(user, Some(user), &home, &cfg), None);
        // Of another folder, they are.
        assert!(skipped_context(user, None, &home, &cfg).is_some());
    }

    #[test]
    fn stripping_tool_hints_matches_a_no_tools_block_and_keeps_user_text() {
        let tmp = tempfile::TempDir::new().expect("tempdir");
        let (home, work) = (tmp.path().join("home"), tmp.path().join("work"));
        std::fs::create_dir_all(home.join("skills/demo")).expect("skills");
        std::fs::create_dir_all(&work).expect("work");
        std::fs::write(
            home.join("skills/demo/SKILL.md"),
            "---\nname: demo\ndescription: a demo skill\n---\n",
        )
        .expect("skill");
        let lookalikes = "shell: zsh (commands run in bash -lc)\n\n<skills>\n- mine\n</skills>\n\n<mcp_servers>\nmine\n</mcp_servers>";
        std::fs::write(home.join("AGENTS.md"), lookalikes).expect("agents");

        for (skills, mcp) in [(true, true), (true, false), (false, true), (false, false)] {
            if !skills {
                let _ = std::fs::remove_dir_all(home.join("skills"));
            }
            let mut cfg = Config::defaults(false);
            if mcp {
                let settings = serde_json::json!({"command": "S3CRET"});
                cfg.mcp_servers = [("b".into(), settings.clone()), ("a".into(), settings)].into();
            }
            let with_tools = build_context_block(&work, None, &home, false, &cfg);
            let section = "\n\n<mcp_servers>\nConfigured servers: a, b\nInvoke via: \
                           `barehand mcp tools <server>`, `barehand mcp tools <server> <tool>`, \
                           `barehand mcp call <server> <tool> '<json>'` (`-` instead of the JSON \
                           reads it from stdin)\n</mcp_servers>\n</context>";
            assert_eq!(with_tools.ends_with(section), mcp, "{with_tools}");
            assert!(!with_tools.contains("S3CRET"));
            cfg.no_tools = true;
            let no_tools = build_context_block(&work, None, &home, false, &cfg);
            assert!(no_tools.contains(lookalikes));
            assert_eq!(strip_tool_hints(&with_tools).as_ref(), Some(&no_tools));
            assert_eq!(strip_tool_hints(&no_tools), None);
        }
        assert_eq!(strip_tool_hints(lookalikes), None);
    }

    #[test]
    fn build_context_block_deduplicates_multiline_skill_name_override() {
        let dir = tempfile::TempDir::new().expect("tempdir");
        let workdir = dir.path().join("work");
        let home = dir.path().join("home");
        std::fs::create_dir_all(&workdir).expect("mkdir work");

        let user_dir = home.join("skills").join("s");
        std::fs::create_dir_all(&user_dir).expect("mkdir user skill");
        std::fs::write(
            user_dir.join("SKILL.md"),
            "---\nname: foo bar\ndescription: user version\n---\n",
        )
        .expect("write user skill");

        let proj_dir = workdir.join(".agents").join("skills").join("s");
        std::fs::create_dir_all(&proj_dir).expect("mkdir proj skill");
        let proj_path = proj_dir.join("SKILL.md");
        std::fs::write(
            &proj_path,
            "---\nname: |\n  foo\n  bar\ndescription: project version\n---\n",
        )
        .expect("write proj skill");

        let cfg = Config::defaults(false);
        let ctx = build_context_block(&workdir, None, &home, true, &cfg);
        let skills_start =
            ctx.find("<skills>\n").expect("skills block present") + "<skills>\n".len();
        let skills_end = ctx[skills_start..]
            .find("\n</skills>")
            .expect("skills block closed");
        let skill_lines: Vec<&str> = ctx[skills_start..skills_start + skills_end]
            .lines()
            .collect();

        assert_eq!(skill_lines.len(), 1);
        assert_eq!(
            skill_lines[0],
            format!("- foo bar ({}): project version", proj_path.display())
        );
    }

    /// `n` skills called `<prefix>000` and so on, with descriptions of `len` characters.
    fn some_skills(
        prefix: &str,
        n: usize,
        len: usize,
        project: bool,
    ) -> Vec<(String, SkillSummary)> {
        (0..n)
            .map(|i| {
                let name = format!("{prefix}{i:03}");
                let skill = SkillSummary {
                    path: format!("/skills/{name}/SKILL.md").into(),
                    name: name.clone(),
                    description: "d".repeat(len),
                    user_only: false,
                    project,
                };
                (name, skill)
            })
            .collect()
    }

    #[test]
    fn only_a_long_description_is_cut() {
        for c in ["x", "é", "🦀"] {
            let fits = c.repeat(MAX_SKILL_DESCRIPTION_CHARS);
            let mut skills = some_skills("s", 1, 0, false);
            skills[0].1.description = fits.clone();
            let line = format!("- s000 (/skills/s000/SKILL.md): {fits}\n");
            assert!(skills_section(&skills).unwrap().contains(&line));

            skills[0].1.description = fits.clone() + c;
            let kept = c.repeat(MAX_SKILL_DESCRIPTION_CHARS - 3);
            let line = format!("- s000 (/skills/s000/SKILL.md): {kept}...\n");
            let section = skills_section(&skills).unwrap();
            assert!(section.contains(&line), "{section}");
            assert!(!section.contains("barehand skill list"), "{section}");
        }
    }

    #[test]
    fn a_list_up_to_the_limit_has_every_description() {
        // Lines of 100 characters with the newline, 80 of which are as long as the limit.
        let len = 99 - "- s000 (/skills/s000/SKILL.md): ".len();
        let mut skills = some_skills("s", 80, len, false);
        let frame = "<skills>\n\n</skills>".len() - 1;
        let last = &mut skills[79].1.description;
        last.truncate(len - frame);
        let section = skills_section(&skills).unwrap();
        assert_eq!(section.len(), MAX_SKILLS_CHARS);
        assert_eq!(section.matches("/SKILL.md): d").count(), 80);
        assert!(!section.contains("barehand skill list"), "{section}");

        skills[79].1.description.push('d');
        let section = skills_section(&skills).unwrap();
        assert!(section.len() <= MAX_SKILLS_CHARS);
        assert!(section.contains("barehand skill list <name>..."));
    }

    #[test]
    fn over_the_limit_project_skills_keep_their_descriptions_first() {
        let skills = some_skills("z", 20, 1_000, true)
            .into_iter()
            .chain(some_skills("a", 40, 1_000, false))
            .collect();
        let section = skills_section(&for_model(skills)).unwrap();
        assert!(section.chars().count() <= MAX_SKILLS_CHARS);
        let lines: Vec<&str> = section.lines().collect();
        let described = lines.iter().filter(|l| l.contains("SKILL.md")).count();
        // As many as fit.
        assert!(section.len() + 300 > MAX_SKILLS_CHARS, "{}", section.len());
        assert!((21..60).contains(&described), "{described}");
        for i in 0..20 {
            assert!(lines[1 + i].starts_with(&format!("- z{i:03} (/skills/")));
        }
        for i in described - 20..40 {
            assert_eq!(lines[21 + i], format!("- a{i:03}"));
        }
        // Every skill, the frame, and the hint.
        assert_eq!(lines.len(), 63);
        assert!(lines[61].contains("`barehand skill list <name>...`"));
        assert!(!section.contains("left out"));
    }

    #[test]
    fn names_that_do_not_fit_are_counted() {
        let skills = some_skills("a-rather-long-name-of-a-skill-", 900, 10, false);
        let section = skills_section(&skills).unwrap();
        assert!(section.chars().count() <= MAX_SKILLS_CHARS);
        let listed = section.lines().filter(|l| l.starts_with("- ")).count();
        assert!(listed > 200, "{listed}");
        let count = format!("Skills left out of this list: {}. ", 900 - listed);
        assert!(section.contains(&count), "{section}");
        assert!(section.contains("`barehand skill list` shows all of them"));
        assert!(section.contains("`barehand skill list <name>...`"));

        // One that never fits does not take the place of others.
        let mut skills = some_skills("s", 2, 10, false);
        skills[0].0 = "x".repeat(MAX_SKILLS_CHARS);
        let section = skills_section(&skills).unwrap();
        assert_eq!(
            section,
            "<skills>\n- s001 (/skills/s001/SKILL.md): dddddddddd\nSkills left out of this list: \
             1. `barehand skill list` shows all of them.\n</skills>"
        );
    }
}
