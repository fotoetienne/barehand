//! Snapshots of the working directory, for `/undo`. The design is in `docs/design-spec.md`,
//! section 9.
//!
//! One is taken when a turn starts and one when it ends. The first runs in the background, and only
//! the first command of the turn waits for it ([`Agent::pass_tools_gate`]).
//!
//! Each working directory has a [`Store`] in `$BAREHAND_HOME/snapshots`: a private git directory
//! with the contents of files, and a [`Step`] for each turn, which names the trees from before and
//! after it. Contents that the project's repository has are borrowed from there. Nothing is ever
//! written to that repository, so what it borrows is gone if the user removes it there.

use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::fmt::{Display, Formatter};
use std::fs::{File, Metadata, OpenOptions, TryLockError};
use std::io::{Error, ErrorKind};
use std::path::{Path, PathBuf};
use std::process::Stdio;
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use serde::{Deserialize, Serialize};
use serde_json::json;
use tokio::sync::oneshot;
use tokio::task::JoinHandle;
use tokio::time::Instant;
use tokio_util::sync::CancellationToken;

mod restore;

use restore::{Job, Seen};

use crate::agent::{Agent, AgentError};
use crate::events::{AgentEvent, SNAPSHOT_FAILED};
use crate::resume::{earlier_sessions, format_age};
use crate::session::{
    LockedFile, is_session_dir, sha256_hex, write_bytes_atomic, write_json_atomic,
};

/// How the note about files that `/undo` restored starts.
pub(crate) const UNDO_MARKER: &str = "[harness] the user ran /undo";

/// Larger files are left out.
const MAX_FILE: u64 = 1024 * 1024;
/// Left out also where git does not ignore them.
const CACHE_FOLDERS: [&str; 3] = ["node_modules/", ".venv/", "__pycache__/"];

/// How many turns of a working directory can be undone, and for how long.
const MAX_STEPS: usize = 20;
const MAX_AGE: Duration = Duration::from_secs(7 * 24 * 60 * 60);

/// How long a snapshot can take. The first command of the turn waits for the first one, and the
/// prompt for the second one, which is quicker, because it only reads what has changed.
const BEFORE_LIMIT: Duration = Duration::from_secs(30);
const AFTER_LIMIT: Duration = Duration::from_secs(10);
/// How long git can look for contents that nothing needs any more, while snapshots wait for it.
const CLEAN_LIMIT: Duration = Duration::from_secs(5);
/// How long a snapshot can wait for another one and still count as slow by itself.
const SHORT_WAIT: Duration = Duration::from_secs(1);

/// How many files git adds to the index at a time, and about how many bytes. It saves the index
/// only at the end, so this is the most that a snapshot loses when its time is up.
const MAX_BATCH: usize = 2_000;
const MAX_BATCH_BYTES: u64 = 64 * 1024 * 1024;

/// How many files a report names, and how many large ones.
const MAX_NAMED: usize = 50;
const MAX_LARGE_NAMED: usize = 10;

// ----- what a snapshot is -----

/// Shows whether a file that is not in the tree has changed.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
struct Stamp {
    size: u64,
    mtime_ns: u64,
    /// Which file it is, and when its contents, its name, or anything about it last changed. Unlike
    /// the time above, a program cannot set that one, as `cp -p` does. Zeros where there is no such
    /// thing.
    inode: (u64, i64, i64),
}

impl Stamp {
    fn of(meta: &Metadata) -> Self {
        let mtime = meta.modified().ok();
        let since = mtime.and_then(|t| t.duration_since(UNIX_EPOCH).ok());
        Self {
            size: meta.len(),
            mtime_ns: since.map_or(0, |d| d.as_nanos() as u64),
            #[cfg(unix)]
            inode: {
                use std::os::unix::fs::MetadataExt;
                (meta.ino(), meta.ctime(), meta.ctime_nsec())
            },
            #[cfg(not(unix))]
            inode: (0, 0, 0),
        }
    }
}

/// The files of the working directory at one time. Paths are relative to it.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
struct Snapshot {
    tree: String,
    /// Files over [`MAX_FILE`].
    large: BTreeMap<String, Stamp>,
    /// Other git repositories in the working directory, as `name/`.
    repositories: BTreeSet<String>,
    /// What git ignores, and what cannot be read. Folders end with `/`, and [`EVERYTHING`] is the
    /// working directory itself.
    skipped: BTreeSet<String>,
    /// Names that are not UTF-8, as well as they can be shown. These files are left out.
    not_utf8: BTreeSet<String>,
    /// Not there, although `skipped` says that nothing is known. Only for [`Take::include`].
    absent: BTreeSet<String>,
    /// The permissions of files and folders that are less open than new ones are for this user, so
    /// that nobody else can read them once they are restored. Folders end with `/`. Empty in the
    /// snapshot after a turn.
    closed: BTreeMap<String, u32>,
}

const EVERYTHING: &str = "./";

impl Snapshot {
    /// Whether `path` could have been there although the tree does not have it.
    fn leaves_out(&self, path: &str) -> bool {
        !self.absent.contains(path) && (self.large.contains_key(path) || self.skips(path))
    }

    fn skips(&self, path: &str) -> bool {
        let has = |name: &str| self.skipped.contains(name) || self.repositories.contains(name);
        has(EVERYTHING)
            || has(path)
            || has(&format!("{path}/"))
            || path
                .match_indices('/')
                .any(|(slash, _)| has(&path[..=slash]))
    }

    /// What `path` was, if `blob` is what the tree has of it. `None` if that is not known.
    fn state<'a>(&'a self, path: &str, blob: Option<&'a Blob>) -> Option<State<'a>> {
        match (blob, self.large.get(path)) {
            (Some(blob), _) => Some(State::File(blob)),
            (None, Some(stamp)) => Some(State::Large(stamp)),
            (None, None) if self.absent.contains(path) => Some(State::Absent),
            (None, None) => (!self.skips(path)).then_some(State::Absent),
        }
    }
}

#[derive(Debug, PartialEq, Eq)]
enum State<'a> {
    File(&'a Blob),
    Large(&'a Stamp),
    Absent,
}

/// A file or symbolic link in a tree.
#[derive(Debug, Clone, PartialEq, Eq)]
struct Blob {
    mode: String,
    sha: String,
}

/// What differs between two trees: what the first and the second have at each path.
type Diff = BTreeMap<String, (Option<Blob>, Option<Blob>)>;

/// What the snapshot at the end of a turn says.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
enum After {
    /// No command or hook was started, so barehand has changed nothing.
    Same,
    /// The turn still runs, its process has died, or there is no snapshot.
    Unknown,
    Files(Snapshot),
}

/// What `/undo` can take back: a turn, or an earlier `/undo --force`. A plain `/undo` has one too,
/// which counts as undone from the start: it keeps what that has replaced, so that nothing `/undo`
/// does is final.
#[derive(Debug, Clone, Serialize, Deserialize)]
struct Step {
    /// The name of its file. Steps are in the order of their ids, which start with the time.
    #[serde(skip)]
    id: String,
    /// The directory of the session.
    session: PathBuf,
    /// Where git looks for `.gitignore` files: the top of the project, or the working directory.
    root: PathBuf,
    /// How many commands the session had run when it started, and when it ended (`None` until
    /// then). Shows whether commands ran that no step knows of, as in a headless run.
    calls: u64,
    calls_end: Option<u64>,
    /// `turn` in the `meta.json` of the session when it started.
    turn: u64,
    before: Snapshot,
    after: After,
    /// It was taken back, or there was nothing to take back.
    undone: bool,
    /// The step that this one, a `/undo`, has taken back.
    undid: Option<String>,
}

impl Step {
    /// Whether `/undo` may have something to do with it.
    fn can_be_undone(&self) -> bool {
        let has_changed = match &self.after {
            After::Same => false,
            After::Unknown => true,
            After::Files(after) => after.tree != self.before.tree,
        };
        has_changed && !self.undone
    }

    fn age(&self) -> Duration {
        Duration::from_millis(now_ms().saturating_sub(id_ms(&self.id).unwrap_or(0)))
    }
}

fn now_ms() -> u64 {
    let now = SystemTime::now().duration_since(UNIX_EPOCH);
    now.map_or(0, |d| d.as_millis() as u64)
}

fn id_ms(id: &str) -> Option<u64> {
    id.split_once('-')?.0.parse().ok()
}

const NO_EARLIER_TURN: &str = "there is no earlier turn in this session";

/// The step to take back next, for a session that has run `calls` commands. `uncovered` is its
/// [`Meta::uncovered_turn`](crate::config::Meta::uncovered_turn). `steps` are its own, oldest
/// first. With `force` it is a turn: only without it, an earlier `/undo --force` is taken back.
fn next_step(steps: &[Step], mut calls: u64, uncovered: u64, force: bool) -> Result<&Step, String> {
    for step in steps.iter().rev() {
        let fits = match step.calls_end {
            Some(end) => end == calls,
            // Its process has died, so what the session counted since then may be lost.
            None => step.calls <= calls,
        };
        // The count is not enough: what a killed process has counted may be lost too.
        if !fits || step.turn < uncovered {
            break;
        }
        if !(step.undone || force && step.undid.is_some()) {
            return Ok(step);
        }
        calls = step.calls;
    }
    Err(if calls == 0 && uncovered == 0 {
        NO_EARLIER_TURN.to_string()
    } else {
        format!(
            "there is no snapshot from before the last commands of this session. Snapshots are \
             only taken in interactive mode, and kept for {} days and {MAX_STEPS} turns",
            MAX_AGE.as_secs() / 86_400
        )
    })
}

// ----- failures -----

#[derive(Debug, Clone, PartialEq, Eq)]
enum Failure {
    /// The snapshot itself is slow.
    TimedOut(Duration),
    /// The time went by while it waited for another one.
    Busy(Duration),
    Other(String),
}

impl Display for Failure {
    fn fmt(&self, f: &mut Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::TimedOut(limit) => {
                write!(f, "it took more than {} seconds", limit.as_secs())
            }
            Self::Busy(limit) => write!(
                f,
                "it was not done after {} seconds, because the snapshots of this folder were in \
                 use",
                limit.as_secs()
            ),
            Self::Other(why) => f.write_str(why),
        }
    }
}

impl From<Error> for Failure {
    fn from(e: Error) -> Self {
        Self::Other(e.to_string())
    }
}

impl From<crate::session::SessionError> for Failure {
    fn from(e: crate::session::SessionError) -> Self {
        Self::Other(e.to_string())
    }
}

async fn limited<T>(
    limit: Duration,
    work: impl Future<Output = Result<T, Failure>>,
) -> Result<T, Failure> {
    let done = tokio::time::timeout(limit, work).await;
    done.unwrap_or(Err(Failure::TimedOut(limit)))
}

/// Runs `work`, which can block, on a thread of its own. Not `spawn_blocking`: the runtime would
/// wait for it at exit.
async fn on_thread<T: Send + 'static>(
    work: impl FnOnce() -> T + Send + 'static,
) -> Result<T, Failure> {
    let (done, result) = oneshot::channel();
    std::thread::Builder::new().spawn(move || {
        let _ = done.send(work());
    })?;
    result
        .await
        .map_err(|_| Failure::Other("a thread has panicked".to_string()))
}

// ----- git -----

/// git in `cwd`. Variables such as `GIT_DIR` and `GIT_INDEX_FILE` do not reach it: with them, it
/// could write to the project's repository.
fn git_in(cwd: &Path) -> std::process::Command {
    let mut cmd = std::process::Command::new("git");
    for (name, _) in std::env::vars_os() {
        if name.to_string_lossy().starts_with("GIT_") {
            cmd.env_remove(name);
        }
    }
    cmd.args(["-c", "core.fsmonitor=false"])
        .args(["-c", "core.hooksPath=/dev/null"])
        .env("LC_ALL", "C")
        .env("GIT_OPTIONAL_LOCKS", "0")
        // In a partial clone, git could run a command from the configuration of the repository.
        .env("GIT_NO_LAZY_FETCH", "1")
        .current_dir(cwd)
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
    // Out of reach of `Ctrl-C`, which stops the turn, but not the snapshot after it.
    #[cfg(unix)]
    std::os::unix::process::CommandExt::process_group(&mut cmd, 0);
    cmd
}

/// Runs `cmd` with `input`. It is killed if this is dropped.
async fn output(
    mut cmd: std::process::Command,
    input: Vec<u8>,
) -> Result<std::process::Output, Failure> {
    if !input.is_empty() {
        cmd.stdin(Stdio::piped());
    }
    let mut child = tokio::process::Command::from(cmd)
        .kill_on_drop(true)
        .spawn()
        .map_err(|e| Failure::Other(format!("cannot start git: {e}")))?;
    let stdin = child.stdin.take();
    let write = async move {
        if let Some(mut stdin) = stdin {
            // It fails if git has ended, whose exit code says more.
            let _ = tokio::io::AsyncWriteExt::write_all(&mut stdin, &input).await;
        }
    };
    let (_, output) = tokio::join!(write, child.wait_with_output());
    Ok(output?)
}

/// Its output, if `git` ran without an error.
async fn stdout(cmd: std::process::Command) -> Option<String> {
    let output = output(cmd, Vec::new()).await.ok()?;
    let text = String::from_utf8(output.stdout).ok()?;
    (output.status.success() && !text.is_empty()).then_some(text)
}

/// `names`, each with a NUL after it, as git reads them with `-z`.
fn nul_separated(names: &[String]) -> Vec<u8> {
    names
        .iter()
        .flat_map(|name| name.bytes().chain([0]))
        .collect()
}

fn from_nul_separated(output: &[u8]) -> impl Iterator<Item = String> {
    output
        .split(|b| *b == 0)
        .filter(|name| !name.is_empty())
        .filter_map(|name| String::from_utf8(name.to_vec()).ok())
}

/// What the user's git knows about a working directory.
struct Project {
    /// See [`Step::root`].
    root: PathBuf,
    /// Where its objects are.
    objects: Option<PathBuf>,
    /// What it ignores besides the `.gitignore` files.
    exclude: String,
}

impl Project {
    async fn of(workdir: &Path) -> Result<Self, Failure> {
        let mut ask = git_in(workdir);
        ask.args(["config", "--path", "--get", "core.excludesFile"]);
        // Fails if there is no git, unlike the others below.
        let user = output(ask, Vec::new()).await?;
        let user = match user.status.success() {
            true => {
                let path = String::from_utf8_lossy(&user.stdout);
                PathBuf::from(path.strip_suffix('\n').unwrap_or(&path))
            }
            false => default_excludes_file(),
        };
        // A relative one starts where the work tree does.
        let user_exclude = |root: &Path| match user.as_os_str().is_empty() {
            true => String::new(),
            false => read_text(&root.join(&user)),
        };
        let mut project = Self {
            root: workdir.to_path_buf(),
            objects: None,
            exclude: user_exclude(workdir),
        };
        let mut ask = git_in(workdir);
        ask.args(["rev-parse", "--show-toplevel"])
            .args(["--git-path", "objects", "--git-path", "info/exclude"])
            .arg("--show-object-format");
        let Some(found) = stdout(ask).await else {
            return Ok(project);
        };
        let [root, objects, exclude, format] = found.lines().collect::<Vec<_>>()[..] else {
            return Ok(project);
        };
        // Objects of another format have other names.
        if format != "sha256" {
            project.objects = Some(workdir.join(objects));
        }
        let root = Path::new(root);
        project.exclude = user_exclude(root);
        if root != workdir && workdir.starts_with(root) {
            // In a folder that the project ignores, its rules would leave out everything. That it
            // has a file of the folder nevertheless makes no difference.
            let mut ask = git_in(workdir);
            ask.args(["check-ignore", "--no-index", "-q", "."]);
            if output(ask, Vec::new()).await?.status.success() {
                return Ok(project);
            }
            project.root = root.to_path_buf();
        }
        // The last rule that fits counts, and those of the project come first.
        project.exclude.push('\n');
        project.exclude += &read_text(&workdir.join(exclude));
        Ok(project)
    }
}

/// What git reads if `core.excludesFile` is not set.
fn default_excludes_file() -> PathBuf {
    let dir = |name| std::env::var_os(name).filter(|dir| !dir.is_empty());
    let config = dir("XDG_CONFIG_HOME").map(PathBuf::from);
    let config = config.or_else(|| Some(PathBuf::from(dir("HOME")?).join(".config")));
    config.map_or_else(PathBuf::new, |config| config.join("git/ignore"))
}

/// The text in `file`, or none if there is no such file.
fn read_text(file: &Path) -> String {
    if !file.is_file() {
        return String::new();
    }
    let bytes = std::fs::read(file).unwrap_or_default();
    String::from_utf8_lossy(&bytes).into_owned()
}

// ----- the store of a working directory -----

/// The snapshots of one working directory, for all its sessions.
#[derive(Debug, Clone)]
struct Store {
    dir: PathBuf,
    /// Without symbolic links.
    workdir: PathBuf,
    /// Directories in it that belong to barehand, and are never in a snapshot.
    private: Vec<PathBuf>,
    /// See [`ignores_case`].
    ignore_case: bool,
}

/// Characters of the hash that names a store.
const KEY_LEN: usize = 32;

impl Store {
    /// `stores` is where those of all working directories are.
    fn new(stores: &Path, workdir: &Path, private: &[&Path]) -> Result<Self, Failure> {
        let workdir = std::fs::canonicalize(workdir)
            .map_err(|e| Failure::Other(format!("cannot find {}: {e}", workdir.display())))?;
        let key = &sha256_hex(workdir.as_os_str().as_encoded_bytes())[..KEY_LEN];
        let private = private.iter().filter_map(|p| std::fs::canonicalize(p).ok());
        Ok(Self {
            dir: stores.join(key),
            private: private
                .filter(|p| *p != workdir && p.starts_with(&workdir))
                .collect(),
            ignore_case: ignores_case(&workdir),
            workdir,
        })
    }

    fn git_dir(&self) -> PathBuf {
        self.dir.join("git")
    }

    fn steps_dir(&self) -> PathBuf {
        self.dir.join("turns")
    }

    fn step_path(&self, id: &str) -> PathBuf {
        self.steps_dir().join(format!("{id}.json"))
    }

    /// Next to the store, so that it can stay when that is removed: whoever waits for a removed
    /// lock would get one that nobody else sees.
    fn lock_file(&self) -> Result<Option<LockedFile>, Failure> {
        create_private_dir(self.dir.parent().unwrap_or(&self.dir))?;
        let file = OpenOptions::new()
            .create(true)
            .truncate(false)
            .write(true)
            .open(self.dir.with_extension("lock"))?;
        match LockedFile::try_lock(file) {
            Ok(lock) => Ok(Some(lock)),
            Err(TryLockError::WouldBlock) => Ok(None),
            Err(TryLockError::Error(e)) => Err(e.into()),
        }
    }

    /// Waits until no other session uses the store. A tree has to be in a step before the lock is
    /// given up, or [`Store::clean`] could remove it.
    async fn lock(&self) -> Result<LockedFile, Failure> {
        loop {
            if let Some(lock) = self.lock_file()? {
                return Ok(lock);
            }
            tokio::time::sleep(Duration::from_millis(20)).await;
        }
    }

    /// Does `work` once the task `previous` is over and no other session uses the store, all of it
    /// within `limit`.
    async fn locked<T>(
        &self,
        limit: Duration,
        previous: Option<JoinHandle<()>>,
        work: impl Future<Output = Result<T, Failure>>,
    ) -> Result<(T, LockedFile), Failure> {
        let start = Instant::now();
        let ready = async {
            wait_for(previous).await;
            self.lock().await
        };
        let ready = tokio::time::timeout(limit, ready).await;
        let lock = ready.unwrap_or(Err(Failure::Busy(limit)))?;
        let waited = start.elapsed();
        match tokio::time::timeout(limit.saturating_sub(waited), work).await {
            Ok(done) => Ok((done?, lock)),
            Err(_) if waited > SHORT_WAIT => Err(Failure::Busy(limit)),
            Err(_) => Err(Failure::TimedOut(limit)),
        }
    }

    /// Makes the private git directory, and tells it about `project`.
    async fn prepare(&self, project: &Project) -> Result<(), Failure> {
        let git_dir = self.git_dir();
        if !git_dir.is_dir() {
            create_private_dir(&self.dir)?;
            // Under another name until it is complete.
            let new = self.dir.join("git.new");
            if new.exists() {
                std::fs::remove_dir_all(&new)?;
            }
            let mut init = git_in(&self.dir);
            init.args(["init", "--quiet", "--bare", "--template="])
                .arg(&new)
                .env("GIT_DEFAULT_HASH", "sha1");
            without_config(&mut init);
            checked("init", output(init, Vec::new()).await?)?;
            std::fs::rename(&new, &git_dir)?;
        }
        let write = |name: &str, text: &str| {
            let path = git_dir.join(name);
            match std::fs::read(&path) {
                Ok(old) if old == text.as_bytes() => Ok(()),
                _ => write_bytes_atomic(&path, text.as_bytes()),
            }
        };
        // Contents are kept as they are, whatever the `.gitattributes` of the project say.
        write(
            "info/attributes",
            "* -text -ident -filter !eol !working-tree-encoding -export-ignore -export-subst\n",
        )?;
        write("info/exclude", &project.exclude)?;
        // Earlier snapshots may have borrowed from another repository, such as that of a folder
        // above, before this folder got its own.
        if let Some(objects) = project.objects.as_ref().and_then(|p| p.to_str())
            && !objects.contains('\n')
        {
            let old = read_text(&git_dir.join("objects/info/alternates"));
            let mut lines = vec![objects];
            lines.extend(
                old.lines()
                    .filter(|l| *l != objects && Path::new(l).is_dir()),
            );
            write("objects/info/alternates", &(lines.join("\n") + "\n"))?;
        }
        Ok(())
    }

    /// The steps of all sessions, oldest first, without those that cannot be read.
    fn steps(&self) -> Vec<Step> {
        self.step_ids()
            .into_iter()
            .filter_map(|id| {
                let raw = std::fs::read(self.step_path(&id)).ok()?;
                let step: Step = serde_json::from_slice(&raw).ok()?;
                Some(Step { id, ..step })
            })
            .collect()
    }

    fn step_ids(&self) -> Vec<String> {
        let Ok(entries) = std::fs::read_dir(self.steps_dir()) else {
            return Vec::new();
        };
        let mut ids: Vec<String> = entries
            .flatten()
            .filter_map(|e| Some(e.file_name().to_str()?.strip_suffix(".json")?.to_string()))
            .filter(|id| id_ms(id).is_some())
            .collect();
        ids.sort();
        ids
    }

    fn save(&self, step: &Step) -> Result<(), Failure> {
        write_json_atomic(&self.step_path(&step.id), step)?;
        Ok(())
    }

    /// Later than every other one, also if the clock was set back.
    fn new_id(&self) -> String {
        let last = self.step_ids().last().and_then(|id| id_ms(id));
        let ms = now_ms().max(last.map_or(0, |ms| ms + 1));
        format!("{ms:015}-{:08x}", rand::random::<u32>())
    }

    /// Takes the snapshot from before a turn. Needs the lock.
    async fn begin(&self, session: PathBuf, calls: u64, turn: u64) -> Result<Step, Failure> {
        let project = Project::of(&self.workdir).await?;
        self.prepare(&project).await?;
        let before = self.repo(&project.root).take(&Take::before()).await?;
        let step = Step {
            id: self.new_id(),
            session,
            root: project.root,
            calls,
            calls_end: Some(calls),
            turn,
            before,
            after: After::Same,
            undone: false,
            undid: None,
        };
        self.save(&step)?;
        Ok(step)
    }

    /// Takes the snapshot from after the turn of `step`. Needs the lock.
    async fn finish(&self, step: &mut Step) -> Result<(), Failure> {
        step.after = After::Files(self.repo(&step.root).take(&Take::after()).await?);
        self.save(step)
    }

    fn repo<'a>(&'a self, root: &'a Path) -> Repo<'a> {
        Repo { store: self, root }
    }

    /// Removes the steps over the limits, and the contents that only they had. Needs the lock.
    /// The index for `root` stays, or else the last one that was in use. Returns whether the store
    /// is still needed: it has a step, or a snapshot whose time was up has left an index there
    /// within [`MAX_AGE`], from which the next one goes on.
    async fn clean(&self, root: Option<&Path>) -> bool {
        let ids = self.step_ids();
        let steps = self.steps();
        let mut turns = steps.iter().rev().filter(|step| step.undid.is_none());
        // `None`, which is less than any id, while there are not that many.
        let first = turns.nth(MAX_STEPS - 1).map(|step| &step.id);
        let oldest = now_ms().saturating_sub(MAX_AGE.as_millis() as u64);
        let is_over =
            |id: &String| Some(id) < first || id_ms(id).is_none_or(|started| started < oldest);
        let over = &ids[..ids.partition_point(is_over)];
        for id in over {
            let _ = std::fs::remove_file(self.step_path(id));
        }
        let steps = self.steps();
        let indexes = self.indexes();
        let last = indexes.iter().max_by_key(|(_, written)| *written);
        let is_old = |written: &SystemTime| written.elapsed().is_ok_and(|age| age > MAX_AGE);
        let is_needed = !steps.is_empty() || last.is_some_and(|(_, written)| !is_old(written));
        if over.is_empty() || !is_needed {
            return is_needed;
        }
        let index = match (root, last) {
            (Some(root), _) => self.repo(root).index(),
            (None, Some((last, _))) => last.clone(),
            (None, None) => self.git_dir().join("no-index"),
        };
        // The others refer to contents that go now.
        for (other, _) in indexes.iter().filter(|(path, _)| *path != index) {
            let _ = std::fs::remove_file(other);
        }
        // The working directory of another store may be gone.
        let mut prune = git_in(&self.dir);
        prune
            .env("GIT_DIR", self.git_dir())
            .env("GIT_INDEX_FILE", index)
            .args(["prune", "--expire=now", "--"]);
        without_config(&mut prune);
        for step in &steps {
            prune.arg(&step.before.tree);
            if let After::Files(after) = &step.after {
                prune.arg(&after.tree);
            }
        }
        let _ = limited(CLEAN_LIMIT, output(prune, Vec::new())).await;
        true
    }

    /// The indexes in the store, and when each was written.
    fn indexes(&self) -> Vec<(PathBuf, SystemTime)> {
        let entries = std::fs::read_dir(self.git_dir());
        let entries = entries.into_iter().flatten().flatten();
        entries
            .filter(|entry| {
                let name = entry.file_name();
                let name = name.to_string_lossy();
                // `Repo::take` removes a lock that was left.
                name.starts_with("index.") && !name.ends_with(".lock")
            })
            .filter_map(|entry| Some((entry.path(), entry.metadata().ok()?.modified().ok()?)))
            .collect()
    }

    /// Does the same for the stores of all other working directories, and removes those that are
    /// not needed any more.
    async fn clean_others(&self) {
        let stores = self.dir.parent().map(std::fs::read_dir);
        for entry in stores.into_iter().flatten().flatten().flatten() {
            let name = entry.file_name();
            let is_store = name.len() == KEY_LEN
                && name
                    .to_string_lossy()
                    .bytes()
                    .all(|b| b.is_ascii_hexdigit());
            let store = Self {
                dir: entry.path(),
                ..self.clone()
            };
            if !is_store || store.dir == self.dir {
                continue;
            }
            // One that is in use is not old.
            if let Ok(Some(_lock)) = store.lock_file()
                && !store.clean(None).await
            {
                let _ = std::fs::remove_dir_all(&store.dir);
            }
        }
    }
}

/// Whether names in `dir` that only differ in case are the same file. git finds that out where its
/// own directory is, which can be on another file system.
fn ignores_case(dir: &Path) -> bool {
    let is_same = |path: &Path| {
        let name = path.file_name()?.to_str()?;
        let has_letter = |c: char| c.is_ascii_alphabetic();
        name.contains(has_letter).then(|| {
            let flip = |c: char| match c.is_ascii_lowercase() {
                true => c.to_ascii_uppercase(),
                false => c.to_ascii_lowercase(),
            };
            let other = path.with_file_name(name.chars().map(flip).collect::<String>());
            is_same_file(path, &other)
        })
    };
    let entries = std::fs::read_dir(dir).into_iter().flatten().flatten();
    entries
        .map(|entry| entry.path())
        .find_map(|path| is_same(&path))
        .or_else(|| is_same(dir))
        .unwrap_or(false)
}

fn is_same_file(a: &Path, b: &Path) -> bool {
    match (std::fs::symlink_metadata(a), std::fs::symlink_metadata(b)) {
        #[cfg(unix)]
        (Ok(a), Ok(b)) => {
            use std::os::unix::fs::MetadataExt;
            (a.dev(), a.ino()) == (b.dev(), b.ino())
        }
        #[cfg(not(unix))]
        (Ok(_), Ok(_)) => true,
        _ => false,
    }
}

fn create_private_dir(dir: &Path) -> std::io::Result<()> {
    let mut builder = std::fs::DirBuilder::new();
    builder.recursive(true);
    #[cfg(unix)]
    std::os::unix::fs::DirBuilderExt::mode(&mut builder, 0o700);
    builder.create(dir)
}

/// Keeps filters and hooks of the user away from the private git directory.
fn without_config(cmd: &mut std::process::Command) {
    cmd.env("GIT_CONFIG_NOSYSTEM", "1")
        .env("GIT_CONFIG_GLOBAL", "/dev/null");
}

/// The standard output, or what git said about its failure.
fn checked(what: &str, output: std::process::Output) -> Result<Vec<u8>, Failure> {
    if output.status.success() {
        return Ok(output.stdout);
    }
    let stderr = String::from_utf8_lossy(&output.stderr);
    let why = stderr.trim().lines().last().unwrap_or("no message");
    Err(Failure::Other(format!("git {what} failed: {why}")))
}

// ----- the private git directory -----

/// The private git directory, with the work tree `root`. Git runs in the working directory, so
/// all paths are relative to that.
struct Repo<'a> {
    store: &'a Store,
    root: &'a Path,
}

const GONE: &str = "the snapshot cannot be read. It had borrowed contents from the project's git \
                    repository, and they may be gone from there";

/// How [`Repo::take`] takes a snapshot.
#[derive(Default)]
struct Take {
    /// The index still has files that git has ignored since the last one. Leave them out. Not in
    /// the snapshot after a turn, because a turn can change what is ignored.
    drop_ignored: bool,
    /// Make sure that all contents are there. A borrowed one can be gone, and git does not look
    /// for those of files that have not changed.
    verify: bool,
    /// Take these files also if git ignores them, and find out whether they are there.
    include: BTreeSet<String>,
}

impl Take {
    fn before() -> Self {
        Self {
            drop_ignored: true,
            verify: true,
            ..Self::default()
        }
    }

    fn after() -> Self {
        Self::default()
    }

    /// For the files as they are when `/undo` starts.
    fn now(include: BTreeSet<String>) -> Self {
        Self {
            verify: true,
            include,
            ..Self::default()
        }
    }
}

/// What [`Repo::take`] does with the files that are new or have changed.
#[derive(Default)]
struct Sorted {
    /// Not looked at yet.
    left: VecDeque<String>,
    /// See [`Take`].
    include: BTreeSet<String>,
    /// For git to do before more files are looked at.
    add: Vec<String>,
    remove: Vec<String>,
    large: BTreeMap<String, Stamp>,
    repositories: BTreeSet<String>,
    unreadable: BTreeSet<String>,
    /// See [`Snapshot`].
    absent: BTreeSet<String>,
}

/// What git lists.
#[derive(Default)]
struct Listed {
    names: Vec<String>,
    /// See [`Snapshot`].
    not_utf8: BTreeSet<String>,
    warnings: String,
}

impl Repo<'_> {
    /// Each work tree has its own, which has all paths relative to it.
    fn index(&self) -> PathBuf {
        let key = &sha256_hex(self.root.as_os_str().as_encoded_bytes())[..8];
        self.store.git_dir().join(format!("index.{key}"))
    }

    fn command(&self, args: &[&str]) -> std::process::Command {
        let mut cmd = git_in(&self.store.workdir);
        cmd.arg("-c")
            .arg(format!("core.ignorecase={}", self.store.ignore_case))
            // [`Project::exclude`] has what the user has set, or the file that git would read now.
            .args(["-c", "core.excludesFile=/dev/null"])
            .args(args)
            .env("GIT_DIR", self.store.git_dir())
            .env("GIT_WORK_TREE", self.root)
            .env("GIT_INDEX_FILE", self.index());
        without_config(&mut cmd);
        cmd
    }

    async fn git(&self, args: &[&str], input: Vec<u8>) -> Result<Vec<u8>, Failure> {
        checked(args[0], output(self.command(args), input).await?)
    }

    /// The working directory as seen from the root, with a `/` at the end, or nothing.
    fn prefix(&self) -> Result<String, Failure> {
        let path = self.store.workdir.strip_prefix(self.root);
        match path.ok().and_then(Path::to_str) {
            Some("") => Ok(String::new()),
            Some(path) => Ok(format!("{path}/")),
            None => Err(Failure::Other("its path is not valid UTF-8".to_string())),
        }
    }

    /// Lists files. `kinds` are options of `git ls-files`.
    async fn list(&self, kinds: &[&str]) -> Result<Listed, Failure> {
        let mut cmd = self.command(&["ls-files", "-z", "--exclude-standard"]);
        cmd.args(kinds);
        for folder in CACHE_FOLDERS {
            cmd.args(["-x", folder]);
        }
        for dir in &self.store.private {
            // Starts at the root.
            let Some(dir) = dir.strip_prefix(self.root).ok().and_then(Path::to_str) else {
                continue;
            };
            let mut pattern = String::from("/");
            for c in dir.chars() {
                if matches!(c, '*' | '?' | '[' | '\\') {
                    pattern.push('\\');
                }
                pattern.push(c);
            }
            cmd.args(["-x", &format!("{pattern}/")]);
        }
        let output = output(cmd, Vec::new()).await?;
        let mut listed = Listed {
            warnings: String::from_utf8_lossy(&output.stderr).into_owned(),
            ..Listed::default()
        };
        for name in checked("ls-files", output)?.split(|b| *b == 0) {
            match std::str::from_utf8(name) {
                Ok("") => {}
                Ok(name) => listed.names.push(name.to_string()),
                Err(_) => {
                    let name = String::from_utf8_lossy(name).into_owned();
                    listed.not_utf8.insert(name);
                }
            }
        }
        Ok(listed)
    }

    async fn ignored(&self) -> Result<Listed, Failure> {
        self.list(&["--others", "--ignored", "--directory"]).await
    }

    /// Takes a snapshot of the files as they are now.
    async fn take(&self, how: &Take) -> Result<Snapshot, Failure> {
        let index = self.index();
        // Left by a git that was killed, since the store is locked.
        let mut lock = index.clone().into_os_string();
        lock.push(".lock");
        let _ = std::fs::remove_file(lock);
        match self.try_take(how).await {
            Err(Failure::Other(_)) if index.exists() => {
                // It can name contents that were borrowed and are gone. Without it, all files are
                // read again.
                std::fs::remove_file(&index)?;
                self.try_take(how).await
            }
            taken => taken,
        }
    }

    async fn try_take(&self, how: &Take) -> Result<Snapshot, Failure> {
        let prefix = self.prefix()?;
        let (changed, mut ignored, dropped) = tokio::try_join!(
            self.list(&["--others", "--modified", "--deleted"]),
            self.ignored(),
            async {
                match how.drop_ignored {
                    true => self.list(&["--cached", "--ignored"]).await,
                    false => Ok(Listed::default()),
                }
            },
        )?;
        let workdir = self.store.workdir.clone();
        let (changed, sessions) = on_thread(move || without_sessions(&workdir, changed)).await?;
        let has_dropped = !dropped.names.is_empty();
        let is_dropped: BTreeSet<&String> = dropped.names.iter().collect();
        let mut left: BTreeSet<String> = changed.names.into_iter().collect();
        left.extend(how.include.iter().cloned());
        left.retain(|path| !is_dropped.contains(path));
        let mut sorted = Sorted {
            left: left.into_iter().collect(),
            include: how.include.clone(),
            remove: dropped.names,
            ..Sorted::default()
        };
        loop {
            let workdir = self.store.workdir.clone();
            sorted = on_thread(move || {
                sort_out(&workdir, &mut sorted);
                sorted
            })
            .await?;
            let remove = std::mem::take(&mut sorted.remove);
            if !remove.is_empty() {
                let args = ["update-index", "-z", "--force-remove", "--stdin"];
                self.git(&args, nul_separated(&remove)).await?;
            }
            let add = std::mem::take(&mut sorted.add);
            if !add.is_empty() {
                let args = [
                    "update-index",
                    "-z",
                    "--add",
                    // It can be gone by now.
                    "--remove",
                    "--replace",
                    "--stdin",
                ];
                self.git(&args, nul_separated(&add)).await?;
            }
            if sorted.left.is_empty() {
                break;
            }
        }
        if has_dropped {
            // Git does not list them as ignored while the index has them.
            ignored = self.ignored().await?;
        }
        let mut skipped = without_parents(ignored.names);
        skipped.extend(unreadable_folders(&changed.warnings, &prefix));
        skipped.extend(sorted.unreadable);
        skipped.extend(sessions);
        let mut not_utf8 = changed.not_utf8;
        not_utf8.extend(ignored.not_utf8);
        let tree = self.write_tree(&prefix).await?;
        let mut closed = BTreeMap::new();
        if how.verify {
            let paths = self.verify(&tree).await?;
            let store = self.store.clone();
            closed = on_thread(move || closed_paths(&store.workdir, &store.dir, &paths)).await??;
        }
        Ok(Snapshot {
            tree,
            large: sorted.large,
            repositories: sorted.repositories,
            skipped,
            not_utf8,
            absent: sorted.absent,
            closed,
        })
    }

    /// Fails if a part of `tree` is gone. Returns the paths in it.
    async fn verify(&self, tree: &str) -> Result<Vec<String>, Failure> {
        let args = ["ls-tree", "--full-tree", "-r", "-z", tree];
        let files = self.git(&args, Vec::new()).await?;
        let sha_and_path = |file: String| {
            let (about, path) = file.split_once('\t')?;
            Some((about.rsplit_once(' ')?.1.to_string(), path.to_string()))
        };
        let (shas, paths): (BTreeSet<String>, Vec<String>) =
            from_nul_separated(&files).filter_map(sha_and_path).unzip();
        // No more than that they are there. Git would have to open each one, which alone takes
        // longer than a snapshot can in a large folder.
        self.check("--batch-check=%(objectname)", shas).await?;
        Ok(paths)
    }

    async fn write_tree(&self, prefix: &str) -> Result<String, Failure> {
        let below = format!("--prefix={prefix}");
        let args = match prefix {
            "" => vec!["write-tree"],
            _ => vec!["write-tree", &below],
        };
        let tree = match self.git(&args, Vec::new()).await {
            // There are no files.
            Err(Failure::Other(why)) if !prefix.is_empty() && why.ends_with("not found") => {
                self.git(&["mktree"], Vec::new()).await?
            }
            tree => tree?,
        };
        Ok(String::from_utf8_lossy(&tree).trim().to_string())
    }

    async fn diff(&self, from: &str, to: &str) -> Result<Diff, Failure> {
        if from == to {
            return Ok(Diff::new());
        }
        let args = ["diff-tree", "-r", "-z", "--raw", "--no-renames", from, to];
        let output = self.git(&args, Vec::new()).await.map_err(|e| match e {
            // Trees can be borrowed too.
            Failure::Other(why) => Failure::Other(format!("{GONE} ({why})")),
            e => e,
        })?;
        let mut fields = from_nul_separated(&output);
        let mut diff = Diff::new();
        while let (Some(change), Some(path)) = (fields.next(), fields.next()) {
            let change: Vec<&str> = change.trim_start_matches(':').split(' ').collect();
            let [old_mode, new_mode, old, new, _] = change[..] else {
                return Err(Failure::Other(
                    "git diff-tree has an unknown output".to_string(),
                ));
            };
            let blob = |mode: &str, sha: &str| {
                (mode != "000000").then(|| Blob {
                    mode: mode.to_string(),
                    sha: sha.to_string(),
                })
            };
            diff.insert(path, (blob(old_mode, old), blob(new_mode, new)));
        }
        Ok(diff)
    }

    /// Fails if one of these contents is gone, as a borrowed one can be. `how` is the option for
    /// `git cat-file`.
    async fn check(&self, how: &str, shas: BTreeSet<String>) -> Result<(), Failure> {
        if shas.is_empty() {
            return Ok(());
        }
        let names: String = shas.iter().map(|sha| format!("{sha}\n")).collect();
        let found = self.git(&["cat-file", how], names.into_bytes()).await?;
        let found = String::from_utf8_lossy(&found);
        if found.lines().any(|line| line.ends_with(" missing")) {
            return Err(Failure::Other(GONE.to_string()));
        }
        Ok(())
    }
}

/// What `git ls-files --ignored --directory` lists, without the folders that are only listed
/// because they have something ignored in them. Those have something else after them.
fn without_parents(names: Vec<String>) -> BTreeSet<String> {
    let names: BTreeSet<String> = names.into_iter().collect();
    let next = names.iter().skip(1).map(Some).chain([None]);
    names
        .iter()
        .zip(next)
        .filter(|(name, next)| {
            !(name.ends_with('/') && next.is_some_and(|next| next.starts_with(*name)))
        })
        .map(|(name, _)| name.clone())
        .collect()
}

/// The folders that git could not list, according to its `warnings`, whose paths start at the root.
fn unreadable_folders(warnings: &str, prefix: &str) -> impl Iterator<Item = String> {
    warnings.lines().filter_map(move |line| {
        let path = line.strip_prefix("warning: could not open directory '")?;
        let (path, _) = path.rsplit_once("': ")?;
        Some(path.strip_prefix(prefix)?.to_string())
    })
}

/// Decides what to do with each of the files that are `left`, until [`MAX_BATCH`] of them, or
/// [`MAX_BATCH_BYTES`], are to be added.
fn sort_out(workdir: &Path, sorted: &mut Sorted) {
    let mut folders = Folders::new(workdir);
    let mut bytes = 0;
    while sorted.add.len() < MAX_BATCH
        && bytes < MAX_BATCH_BYTES
        && let Some(path) = sorted.left.pop_front()
    {
        // Git does not look into other repositories.
        if path.ends_with('/') {
            sorted.repositories.insert(path);
            continue;
        }
        let file = workdir.join(&path);
        let meta = match folders.has_real_parent(&path) {
            // The path leads somewhere else by now.
            false => Err(ErrorKind::NotFound.into()),
            true => std::fs::symlink_metadata(&file),
        };
        let size = meta.as_ref().map_or(0, Metadata::len);
        let add = match meta {
            Ok(meta) if meta.is_symlink() => true,
            Ok(meta) if meta.is_file() && meta.len() > MAX_FILE => {
                sorted.large.insert(path.clone(), Stamp::of(&meta));
                false
            }
            Ok(meta) if meta.is_file() => {
                let readable = File::open(&file).is_ok();
                if !readable {
                    sorted.unreadable.insert(path.clone());
                }
                readable
            }
            Ok(_) => false,
            Err(e) if is_gone(&e) => false,
            Err(_) => {
                sorted.unreadable.insert(path.clone());
                false
            }
        };
        if add {
            sorted.add.push(path);
            bytes += size;
            continue;
        }
        let is_there = sorted.large.contains_key(&path) || sorted.unreadable.contains(&path);
        if sorted.include.contains(&path) && !is_there {
            sorted.absent.insert(path.clone());
        }
        sorted.remove.push(path);
    }
}

fn is_gone(e: &Error) -> bool {
    matches!(e.kind(), ErrorKind::NotFound | ErrorKind::NotADirectory)
}

/// Takes the files of barehand sessions out of `listed`, and returns the folders of these sessions,
/// with a `/` at the end. A turn can start a session, or go on while the user does, and `/undo`
/// must not take its history away.
fn without_sessions(workdir: &Path, mut listed: Listed) -> (Listed, BTreeSet<String>) {
    let folders = |path: &String| {
        let state = path.match_indices("/.state/").map(|(slash, _)| slash);
        let transcript = path.strip_suffix("/transcript.json").map(str::len);
        let ends = state.chain(transcript);
        ends.map(|end| path[..=end].to_string()).collect::<Vec<_>>()
    };
    let mut sessions: BTreeSet<String> = listed.names.iter().flat_map(folders).collect();
    sessions.retain(|folder| is_session_dir(&workdir.join(folder)));
    if !sessions.is_empty() {
        let is_in_one = |path: &String| {
            let mut slashes = path.match_indices('/');
            slashes.any(|(slash, _)| sessions.contains(&path[..=slash]))
        };
        listed.names.retain(|path| !is_in_one(path));
    }
    (listed, sessions)
}

/// See [`Snapshot::closed`]. `paths` are files in `workdir`. Makes a file in `scratch` for a moment.
#[cfg(unix)]
fn closed_paths(
    workdir: &Path,
    scratch: &Path,
    paths: &[String],
) -> std::io::Result<BTreeMap<String, u32>> {
    use std::os::unix::fs::PermissionsExt;
    let mode = |meta: &Metadata| meta.permissions().mode() & 0o777;
    // The umask of the user takes something away from this.
    let mut new = tempfile::Builder::new();
    new.permissions(PermissionsExt::from_mode(0o666));
    let new = mode(&new.tempfile_in(scratch)?.as_file().metadata()?);
    let is_closed = |mode: u32| {
        let new = match mode & 0o100 {
            0 => new,
            _ => new | (new & 0o444) >> 2,
        };
        new & !mode & 0o077 != 0
    };
    let mut closed = BTreeMap::new();
    let mut folders = BTreeSet::new();
    for path in paths {
        for (slash, _) in path.rmatch_indices('/') {
            // Those above it were seen then too.
            if !folders.insert(&path[..=slash]) {
                break;
            }
        }
        if let Ok(meta) = std::fs::symlink_metadata(workdir.join(path))
            && meta.is_file()
            && is_closed(mode(&meta))
        {
            closed.insert(path.clone(), mode(&meta));
        }
    }
    for folder in folders {
        if let Ok(meta) = std::fs::symlink_metadata(workdir.join(folder.trim_end_matches('/')))
            && meta.is_dir()
            && is_closed(mode(&meta))
        {
            closed.insert(folder.to_string(), mode(&meta));
        }
    }
    Ok(closed)
}

#[cfg(not(unix))]
fn closed_paths(_: &Path, _: &Path, _: &[String]) -> std::io::Result<BTreeMap<String, u32>> {
    Ok(BTreeMap::new())
}

/// Remembers which folders are there and not behind a symbolic link, which could lead out of the
/// working directory.
struct Folders<'a> {
    workdir: &'a Path,
    real: BTreeSet<String>,
}

impl<'a> Folders<'a> {
    fn new(workdir: &'a Path) -> Self {
        Self {
            workdir,
            real: BTreeSet::new(),
        }
    }

    fn has_real_parent(&mut self, path: &str) -> bool {
        let Some((parent, _)) = path.rsplit_once('/') else {
            return true;
        };
        if self.real.contains(parent) {
            return true;
        }
        let real = self.has_real_parent(parent)
            && std::fs::symlink_metadata(self.workdir.join(parent)).is_ok_and(|m| m.is_dir());
        if real {
            self.real.insert(parent.to_string());
        }
        real
    }
}

// ----- undoing -----

/// What came of [`Agent::undo`]. Only `Undone` has changed files.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum UndoOutcome {
    Undone(Undone),
    /// The turn has changed no file that a snapshot has, or they are as before already. The next
    /// `/undo` is about the turn before it.
    NothingToUndo(NotCovered),
    /// Files that would be restored have changed since the turn ended, or something else is in
    /// their place.
    Changed(Changed),
    /// This is why.
    Unavailable(String),
    /// There is no earlier turn in this session, but in the one with this name, which it continues.
    InEarlierSession(String),
    Cancelled,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Changed {
    /// None if something else is in the way: see `kept`.
    pub files: Vec<String>,
    /// Files that would be restored, but `force` leaves them as they are, and why.
    pub kept: Vec<(String, String)>,
    /// Whether `force` would restore any file.
    pub force_helps: bool,
    /// There is no snapshot from the end of the turn, so all of them could have.
    pub end_unknown: bool,
    /// If this was about to take back an undo with `force`: the command that brings back what
    /// that has saved. `force` is no help then: it goes one turn further back.
    pub saved_by_force: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Undone {
    pub files: Vec<RestoredFile>,
    /// Files that could not be restored, and why.
    pub failed: Vec<(String, String)>,
    pub not_covered: NotCovered,
    /// How long ago the turn started, in seconds.
    pub age_s: u64,
    /// How many turns were undone before this one, and not repeated.
    pub turns_before: usize,
    /// The next undo without `force` brings back the files as they were before this.
    pub forced: bool,
    /// This was not about a turn, but took back an undo with `force`.
    pub took_back: bool,
    /// The command that writes the files as they were before this to a folder.
    pub get_back: String,
    /// Files that were replaced, but which `get_back` does not have.
    pub not_saved: Vec<String>,
    /// Why the note for the model could not be saved. The next request has it nevertheless.
    pub note_error: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RestoredFile {
    /// Relative to the working directory.
    pub path: String,
    pub change: Restored,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Restored {
    /// It has its earlier contents again.
    Reset,
    /// It was gone.
    Recreated,
    /// It was not there before the turn.
    Removed,
}

/// What the snapshots of a turn have left out, as far as it has names.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct NotCovered {
    /// Files over 1 MB, and whether the turn has changed them. Those that it has come first.
    pub large: Vec<(String, bool)>,
    /// Git repositories in the working directory.
    pub repositories: Vec<String>,
    /// Files that the turn has changed, and that only the snapshot after it has. They are not
    /// new, so they stay.
    pub without_earlier_contents: Vec<String>,
    /// What the snapshot from before the turn had left out, and is gone now. The turn may have
    /// moved it: a new file can be all that is left of it.
    pub gone: Vec<String>,
}

impl NotCovered {
    fn new(before: &Snapshot, after: Option<&Snapshot>) -> Self {
        let after = after.unwrap_or(before);
        let names: BTreeSet<&String> = before.large.keys().chain(after.large.keys()).collect();
        let mut large: Vec<(String, bool)> = names
            .into_iter()
            .map(|name| {
                (
                    name.clone(),
                    before.large.get(name) != after.large.get(name),
                )
            })
            .collect();
        large.sort_by_key(|(_, changed)| !changed);
        let repositories = before.repositories.union(&after.repositories);
        Self {
            large,
            repositories: repositories.cloned().collect(),
            ..Self::default()
        }
    }

    fn report(&self) -> String {
        let mut text = String::new();
        if !self.without_earlier_contents.is_empty() {
            let names = self.without_earlier_contents.iter();
            text +=
                "left as they are, because the snapshot from before the turn does not have them:";
            text += &indented(names.map(|path| shown(path)));
            text += "\n";
        }
        if !self.gone.is_empty() {
            let names = self.gone.iter().map(|path| shown(path));
            text += "gone since before the turn, and in no snapshot: ";
            text += &listed(names, MAX_LARGE_NAMED, ", ");
            text += "\n";
        }
        text += "not covered: what .gitignore names, node_modules/, .venv/, and __pycache__/ \
                 folders, names that are not UTF-8, and files over 1 MB";
        if !self.large.is_empty() {
            let names = self.large.iter().map(|(name, changed)| {
                let note = if *changed { " (changed)" } else { "" };
                format!("{}{note}", shown(name))
            });
            text += &format!(" ({})", listed(names, MAX_LARGE_NAMED, ", "));
        }
        if !self.repositories.is_empty() {
            let names = self.repositories.iter().map(|name| shown(name));
            text += &format!(
                "; nor other git repositories in this folder ({})",
                listed(names, MAX_LARGE_NAMED, ", ")
            );
        }
        text + "\nnot undone either: git commits, and anything outside this folder"
    }
}

/// `path` on one line.
fn shown(path: &str) -> String {
    if path.chars().any(char::is_control) {
        format!("{path:?}")
    } else {
        path.to_string()
    }
}

/// The first `max` of `names`, and how many more there are.
fn listed(names: impl ExactSizeIterator<Item = String>, max: usize, separator: &str) -> String {
    let more = names.len().saturating_sub(max);
    let mut names: Vec<String> = names.take(max).collect();
    if more > 0 {
        names.push(format!("and {more} more"));
    }
    names.join(separator)
}

fn indented(names: impl ExactSizeIterator<Item = String>) -> String {
    format!("\n  {}", listed(names, MAX_NAMED, "\n  "))
}

fn with_reasons(files: &[(String, String)]) -> String {
    let line = |(path, why): &(String, String)| format!("{}: {why}", shown(path));
    indented(files.iter().map(line))
}

/// `text` as one word for a shell.
fn shell_word(text: &str) -> String {
    let is_plain = |c: char| c.is_ascii_alphanumeric() || "/._-+".contains(c);
    if text.chars().all(is_plain) {
        return text.to_string();
    }
    format!("'{}'", text.replace('\'', r"'\''"))
}

impl Changed {
    fn report(&self) -> String {
        let why = match (&self.saved_by_force, self.end_unknown) {
            (Some(_), _) => "these files have changed since /undo --force",
            (None, true) => {
                "it is not known how the turn left these files, so they may have changed since"
            }
            (None, false) => "these files have changed since the turn ended",
        };
        let mut text = if self.files.is_empty() {
            "nothing was undone, because something else is in the place of a file\n".to_string()
        } else {
            let files = indented(self.files.iter().map(|path| shown(path)));
            format!("nothing was undone: {why}:{files}\n")
        };
        if let Some(command) = &self.saved_by_force {
            text += &format!(
                "to write what /undo --force saved to a folder: {command}\n/undo --force goes one \
                 more turn back"
            );
            return text;
        }
        text += match (self.force_helps, self.kept.is_empty()) {
            (_, true) => "/undo --force restores them anyway, and saves them as they are now first",
            (true, false) => {
                "/undo --force saves the files as they are now, and restores all but these:"
            }
            (false, false) => "/undo --force does not restore these either:",
        };
        if !self.kept.is_empty() {
            text += &with_reasons(&self.kept);
        }
        text
    }
}

impl Undone {
    fn file_list(&self, max: usize) -> String {
        let files = self.files.iter().map(|file| {
            let note = match file.change {
                Restored::Reset => "",
                Restored::Recreated => " (was gone)",
                Restored::Removed => " (removed: it was not there before)",
            };
            format!("{}{note}", shown(&file.path))
        });
        format!("\n  {}", listed(files, max, "\n  "))
    }

    fn report(&self) -> String {
        let count = match self.files.len() {
            0 => "no file is".to_string(),
            1 => "1 file is".to_string(),
            n => format!("{n} files are"),
        };
        let mut text = if self.took_back {
            format!("{count} as before /undo --force again")
        } else {
            let age = format_age(self.age_s as f64);
            let turn = match self.turns_before {
                0 => "the last turn",
                _ => "one more turn",
            };
            format!("undid {turn}, which started {age} ago; {count} as before it")
        };
        if !self.files.is_empty() {
            text += ":";
            text += &self.file_list(MAX_NAMED);
        }
        if !self.failed.is_empty() {
            text += "\nnot restored:";
            text += &with_reasons(&self.failed);
            if self.forced {
                text += "\nto restore these too, run /undo, move away what is there, and run /undo \
                         --force again";
            }
        }
        text += "\n";
        if self.forced {
            text += "the files as they were until now are saved: the next /undo brings them back, \
                     and /undo --force goes one more turn back";
        } else {
            text += &format!(
                "what this replaced is saved for up to {} days. To write it to a folder: {}",
                MAX_AGE.as_secs() / 86_400,
                self.get_back
            );
        }
        if !self.not_saved.is_empty() {
            let names = self.not_saved.iter().map(|path| shown(path));
            let names = listed(names, MAX_LARGE_NAMED, ", ");
            text += &format!("\nreplaced, but not saved (over 1 MB, or unreadable): {names}");
        }
        if let Some(why) = &self.note_error {
            text += &format!(
                "\nthe model will be told with your next message, but if you leave before that, it \
                 will not know, because the note could not be saved: {why}"
            );
        }
        format!("{text}\n{}", self.not_covered.report())
    }

    /// What the model is told. A long list would stay in the history for good, so the note then
    /// says where in the `journal` the model finds all of it: in the line with `id`. Without a
    /// journal, it has the whole list.
    fn note(&self, workdir: &Path, journal: Option<&Path>, id: &str) -> String {
        let when = match (self.took_back, self.turns_before) {
            (true, _) => {
                " again, to take back the last one. These files are as they were before that"
                    .to_string()
            }
            (_, 0) => {
                ". These files are as they were before your last turn, and what you did to them \
                       since is gone"
                    .to_string()
            }
            (_, n) => format!(
                ". These files are as they were before your last {} turns, and what you did to them \
                 since is gone",
                n + 1
            ),
        };
        let mut note = format!(
            "{UNDO_MARKER}{when} (paths in {}):",
            shown(&workdir.to_string_lossy())
        );
        match journal.filter(|_| self.files.len() > MAX_NAMED) {
            Some(journal) => {
                note += &self.file_list(MAX_NAMED);
                note += &format!(
                    "\nThe complete list is \"files\" in the line with \"{id}\" of {}",
                    shown(&journal.to_string_lossy())
                );
            }
            None => note += &self.file_list(usize::MAX),
        }
        note
    }
}

impl UndoOutcome {
    /// What to tell the user, on several lines.
    pub fn report(&self) -> String {
        match self {
            Self::Undone(done) => done.report(),
            Self::NothingToUndo(not_covered) => format!(
                "nothing to undo: the turn has changed no file that /undo covers, or they are as \
                 before already; the next /undo goes one turn further back\n{}",
                not_covered.report()
            ),
            Self::Changed(changed) => changed.report(),
            Self::Unavailable(why) => format!("cannot undo: {why}"),
            Self::InEarlierSession(id) => format!(
                "cannot undo: {NO_EARLIER_TURN}. It continues session {id}, where /undo works for \
                 the turns before it; to open that one, use: barehand --resume {} --full",
                shell_word(id)
            ),
            Self::Cancelled => "stopped; nothing was undone".to_string(),
        }
    }
}

/// What [`Store::plan`] decided.
enum Plan {
    /// Nothing is to be restored.
    Over(Box<UndoOutcome>),
    Restore(Box<Restore>),
}

impl Plan {
    fn over(outcome: UndoOutcome) -> Self {
        Self::Over(Box::new(outcome))
    }
}

struct Restore {
    step: Step,
    turns_before: usize,
    /// The files as they are now.
    now: Snapshot,
    files: Files,
    /// What is there now, of those of `files` that are there.
    seen: BTreeMap<String, Seen>,
    /// These stay as they are, and why.
    kept: Vec<(String, String)>,
    /// Those of `files` that are not in `now`.
    not_saved: Vec<String>,
    not_covered: NotCovered,
}

/// What is to be at each path, if anything.
type Files = Vec<(String, Option<Blob>)>;

/// `/undo --force` promises that nothing is lost.
const NOT_SAVED: &str = "it is over 1 MB or cannot be read, so it cannot be saved first";
const NO_FILE: &str = "something that is no file is in its place";

/// For [`Store::undo`].
struct Request {
    /// See [`Step`].
    session: PathBuf,
    calls: u64,
    turn: u64,
    /// See [`Meta::uncovered_turn`](crate::config::Meta::uncovered_turn).
    uncovered: u64,
    force: bool,
    cancel: CancellationToken,
    /// See [`Snapshots`].
    last_task: Option<JoinHandle<()>>,
    /// The directories of the sessions that this one continues, the last one first.
    earlier: Vec<PathBuf>,
}

/// What [`Store::undo`] has come to.
enum Undoing {
    /// Nothing is to be restored.
    Over(Box<UndoOutcome>),
    /// The files are being restored.
    Restoring(JoinHandle<Result<UndoOutcome, Failure>>),
}

impl Store {
    async fn undo(self, mut request: Request) -> Result<Undoing, Failure> {
        let last = request.last_task.take();
        let ready = self.locked(BEFORE_LIMIT, last, self.plan(&request));
        let (plan, lock) = tokio::select! {
            biased;
            () = request.cancel.cancelled() => {
                return Ok(Undoing::Over(Box::new(UndoOutcome::Cancelled)));
            }
            ready = ready => ready?,
        };
        Ok(match plan {
            Plan::Over(outcome) => Undoing::Over(outcome),
            // From here on it is not stopped halfway, also if nobody waits for it. It keeps the lock
            // until it is done.
            Plan::Restore(restore) => Undoing::Restoring(tokio::spawn(async move {
                let _lock = lock;
                self.restore(*restore, request).await
            })),
        })
    }

    async fn plan(&self, request: &Request) -> Result<Plan, Failure> {
        let mut steps = self.steps();
        steps.retain(|step| step.age() <= MAX_AGE);
        let of = |session: &Path| {
            let steps = steps.iter().filter(|step| step.session == session);
            steps.cloned().collect::<Vec<_>>()
        };
        let own = of(&request.session);
        let step = match next_step(&own, request.calls, request.uncovered, request.force) {
            Ok(step) => step.clone(),
            Err(why) => {
                let has_turns = |dir: &&PathBuf| of(dir).iter().any(Step::can_be_undone);
                let earlier = match why == NO_EARLIER_TURN {
                    true => request.earlier.iter().find(has_turns),
                    false => None,
                };
                return Ok(Plan::over(match earlier.and_then(|dir| dir.file_name()) {
                    Some(id) => UndoOutcome::InEarlierSession(id.to_string_lossy().into_owned()),
                    None => UndoOutcome::Unavailable(why),
                }));
            }
        };
        let is_turn = |s: &&Step| s.undone && s.undid.is_none() && s.id > step.id;
        let turns_before = own.iter().filter(is_turn).count();
        let nothing = |mut step: Step, not_covered| {
            self.set_undone(&mut step)?;
            Ok(Plan::over(UndoOutcome::NothingToUndo(not_covered)))
        };
        if step.after == After::Same {
            let not_covered = NotCovered::new(&step.before, None);
            return nothing(step, not_covered);
        }
        if !self.git_dir().is_dir() {
            return Err(Failure::Other("the snapshots are gone".to_string()));
        }
        let repo = self.repo(&step.root);
        let (after, by_turn) = match &step.after {
            After::Files(after) => {
                let diff = repo.diff(&step.before.tree, &after.tree).await?;
                (Some(after.clone()), Some(diff))
            }
            After::Same | After::Unknown => (None, None),
        };
        // Also if git ignores them by now, so that they can be compared and saved.
        let include = by_turn.iter().flat_map(|diff| diff.keys().cloned());
        let mut now = repo.take(&Take::now(include.collect())).await?;
        let mut to_now = repo.diff(&step.before.tree, &now.tree).await?;
        if by_turn.is_none() {
            // It is not known what the turn changed, but these are gone, or are ignored by now.
            let gone = to_now.iter().filter(|(_, (_, new))| new.is_none());
            let gone: BTreeSet<String> = gone.map(|(path, _)| path.clone()).collect();
            if !gone.is_empty() {
                now = repo.take(&Take::now(gone)).await?;
                to_now = repo.diff(&step.before.tree, &now.tree).await?;
            }
        }

        // What the turn has made, and what no snapshot has now, although something is there.
        let made = by_turn.iter().flatten();
        let made = made.filter(|(path, (old, _))| old.is_none() && !to_now.contains_key(*path));
        let made: Vec<String> = made.map(|(path, _)| path.clone()).collect();
        let workdir = self.workdir.clone();
        let made = on_thread(move || still_there(&workdir, made)).await?;

        let mut files = Files::new();
        let mut seen = BTreeMap::new();
        let mut changed = BTreeSet::new();
        let mut not_saved = Vec::new();
        let mut without = Vec::new();
        // What `/undo --force` leaves as it is.
        let mut kept = BTreeMap::new();
        for (path, is_file) in made {
            if step.before.leaves_out(&path) {
                without.push(path);
                continue;
            }
            let why = if is_file { NOT_SAVED } else { NO_FILE };
            changed.insert(path.clone());
            kept.insert(path.clone(), why.to_string());
            files.push((path, None));
        }
        for (path, (old, new)) in to_now {
            let left = by_turn.as_ref().map(|diff| diff.get(&path));
            if left == Some(None) {
                // The turn did not change it.
                continue;
            }
            if old.is_none() && step.before.leaves_out(&path) {
                // It is not new.
                without.push(path);
                continue;
            }
            let left = left
                .flatten()
                .and_then(|(_, left)| after.as_ref()?.state(&path, left.as_ref()));
            let is = now.state(&path, new.as_ref());
            if left.is_none() || left != is {
                changed.insert(path.clone());
            }
            match is {
                Some(State::Absent) => {}
                Some(State::File(blob)) => {
                    seen.insert(path.clone(), Seen::File(blob.clone()));
                }
                Some(State::Large(stamp)) => {
                    seen.insert(path.clone(), Seen::Large(stamp.clone()));
                    not_saved.push(path.clone());
                }
                None => not_saved.push(path.clone()),
            }
            files.push((path, old));
        }
        without.sort();
        files.sort_by(|(a, _), (b, _)| a.cmp(b));
        if self.ignore_case
            && let Some(diff) = &by_turn
        {
            restore_other_case(&mut files, diff);
        }
        let left_out = step.before.clone();
        let workdir = self.workdir.clone();
        let (files, in_the_way, mut gone) = on_thread(move || {
            let in_the_way = in_the_way(&workdir, &files);
            (files, in_the_way, gone(&workdir, &left_out))
        })
        .await?;
        gone.extend(step.before.not_utf8.difference(&now.not_utf8).cloned());

        let not_kept = not_saved.iter();
        kept.extend(not_kept.map(|path| (path.clone(), NOT_SAVED.to_string())));
        let is_free = in_the_way.is_empty();
        kept.extend(in_the_way);
        if !(changed.is_empty() && is_free || request.force) {
            return Ok(Plan::over(UndoOutcome::Changed(Changed {
                files: changed.into_iter().collect(),
                force_helps: kept.len() < files.len(),
                kept: kept.into_iter().collect(),
                end_unknown: after.is_none(),
                saved_by_force: step
                    .undid
                    .is_some()
                    .then(|| self.get_back(&step.before.tree)),
            })));
        }
        let mut files = files;
        if request.force {
            files.retain(|(path, _)| !kept.contains_key(path));
            not_saved.clear();
        } else {
            // The turn has made them like that, and that is what the user wants undone.
            kept.clear();
        }
        let not_covered = NotCovered {
            without_earlier_contents: without,
            gone,
            ..NotCovered::new(&step.before, after.as_ref().or(Some(&now)))
        };
        if files.is_empty() && kept.is_empty() {
            return nothing(step, not_covered);
        }
        let old = files.iter().filter_map(|(_, blob)| blob.as_ref());
        repo.check("--batch-check", old.map(|blob| blob.sha.clone()).collect())
            .await?;
        Ok(Plan::Restore(Box::new(Restore {
            step,
            turns_before,
            now,
            files,
            seen,
            kept: kept.into_iter().collect(),
            not_saved,
            not_covered,
        })))
    }

    /// The command that writes the files in `tree` to a folder.
    fn get_back(&self, tree: &str) -> String {
        let git_dir = shell_word(&self.git_dir().to_string_lossy());
        format!("git --git-dir={git_dir} archive {tree} | tar -x -C <folder>")
    }

    /// The next `/undo` is about the step before `step`, or about what that had taken back.
    fn set_undone(&self, step: &mut Step) -> Result<(), Failure> {
        step.undone = true;
        self.save(step)?;
        let undid = step.undid.as_ref();
        if let Some(mut turn) = undid.and_then(|id| self.steps().into_iter().find(|s| s.id == *id))
        {
            turn.undone = false;
            self.save(&turn)?;
        }
        Ok(())
    }

    async fn restore(&self, restore: Restore, request: Request) -> Result<UndoOutcome, Failure> {
        let mut step = restore.step;
        let mut saved = Step {
            id: self.new_id(),
            calls: request.calls,
            calls_end: Some(request.calls),
            turn: request.turn,
            before: restore.now,
            after: After::Unknown,
            undone: !request.force,
            undid: Some(step.id.clone()),
            ..step.clone()
        };
        self.save(&saved)?;
        let root = step.root.clone();
        let repo = self.repo(&root);
        let workdir = self.workdir.clone();
        let touched = restore.files.iter().map(|(path, _)| path.clone());
        let touched = touched.collect();
        let job = Job {
            files: restore.files,
            seen: restore.seen,
            closed: step.before.closed.clone(),
            cat: repo.command(&["cat-file", "--batch"]),
        };
        let (files, mut failed) = on_thread(move || job.run(&workdir)).await?;
        failed.extend(restore.kept);
        // What follows is for the next `/undo`. If it fails, that asks for `--force`, or finds that
        // there is nothing left to restore. After an error, a plain one tries again. One with
        // `--force` goes on, or it would come back to a file that it keeps for ever.
        if failed.is_empty() || request.force {
            let _ = self.set_undone(&mut step);
        }
        if request.force
            && let Ok(after) = limited(BEFORE_LIMIT, repo.take(&Take::now(touched))).await
        {
            saved.after = After::Files(after);
            let _ = self.save(&saved);
        }
        Ok(UndoOutcome::Undone(Undone {
            files,
            failed,
            not_covered: restore.not_covered,
            age_s: step.age().as_secs(),
            turns_before: restore.turns_before,
            forced: request.force,
            took_back: step.undid.is_some(),
            get_back: self.get_back(&saved.before.tree),
            not_saved: restore.not_saved,
            note_error: None,
        }))
    }
}

/// For a folder where the case of names does not count. If the turn has only changed the case of a
/// name, the file is there under both. Then the old one looks as if nothing had happened to it, but
/// goes with the new one.
fn restore_other_case(files: &mut Files, by_turn: &Diff) {
    let removed = files.iter().filter(|(_, blob)| blob.is_none());
    let removed: BTreeSet<String> = removed.map(|(path, _)| path.to_lowercase()).collect();
    let known: BTreeSet<String> = files.iter().map(|(path, _)| path.clone()).collect();
    for (path, (old, _)) in by_turn {
        if old.is_some() && !known.contains(path) && removed.contains(&path.to_lowercase()) {
            files.push((path.clone(), old.clone()));
        }
    }
    files.sort_by(|(a, _), (b, _)| a.cmp(b));
}

/// What makes it impossible to put one of `files` back without losing something else, by path.
/// Asks the file system, since a snapshot does not know of everything that can be there.
fn in_the_way(workdir: &Path, files: &Files) -> BTreeMap<String, String> {
    let goes = |path: &str| {
        let found = files.binary_search_by(|(other, _)| other.as_str().cmp(path));
        found.is_ok_and(|n| files[n].1.is_none())
    };
    let what = |path: &str| -> Option<String> {
        for (slash, _) in path.match_indices('/') {
            let folder = &path[..slash];
            match std::fs::symlink_metadata(workdir.join(folder)) {
                Ok(meta) if meta.is_dir() => {}
                Ok(_) if goes(folder) => return None,
                Ok(_) => return Some(no_folder(folder)),
                Err(e) if is_gone(&e) => return None,
                Err(e) => return Some(e.to_string()),
            }
        }
        match std::fs::symlink_metadata(workdir.join(path)) {
            Ok(meta) if meta.is_dir() => has_other_files(workdir, path, &goes)
                .then(|| "a folder with other files is in its place".to_string()),
            Ok(meta) if meta.is_file() || meta.is_symlink() => None,
            Ok(_) => Some("something that is no file is in its place".to_string()),
            Err(e) if is_gone(&e) => None,
            Err(e) => Some(e.to_string()),
        }
    };
    let old = files.iter().filter(|(_, blob)| blob.is_some());
    old.filter_map(|(path, _)| Some((path.clone(), what(path)?)))
        .collect()
}

/// Those of `paths` where something is, and whether that is a file.
fn still_there(workdir: &Path, paths: Vec<String>) -> Vec<(String, bool)> {
    let mut folders = Folders::new(workdir);
    let is_file = |path: String| {
        let meta = folders.has_real_parent(&path).then(|| workdir.join(&path));
        let meta = std::fs::symlink_metadata(meta?).ok()?;
        Some((path, meta.is_file() || meta.is_symlink()))
    };
    paths.into_iter().filter_map(is_file).collect()
}

fn no_folder(path: &str) -> String {
    format!("{} is no folder any more", shown(path))
}

/// Whether there is anything but folders, and files that go, in the folder at `path`.
fn has_other_files(workdir: &Path, path: &str, goes: &impl Fn(&str) -> bool) -> bool {
    let Ok(entries) = std::fs::read_dir(workdir.join(path)) else {
        return true;
    };
    entries.into_iter().any(|entry| {
        let entry = entry.and_then(|e| Ok((e.file_name(), e.file_type()?)));
        let Ok((name, kind)) = entry else { return true };
        let Some(name) = name.to_str() else {
            return true;
        };
        let path = format!("{path}/{name}");
        match kind.is_dir() {
            true => has_other_files(workdir, &path, goes),
            false => !goes(&path),
        }
    })
}

/// What `snapshot` left out and is not there any more.
fn gone(workdir: &Path, snapshot: &Snapshot) -> Vec<String> {
    let left_out = snapshot.large.keys().chain(&snapshot.repositories);
    let mut gone: Vec<String> = left_out
        .chain(&snapshot.skipped)
        .filter(|path| {
            let meta = std::fs::symlink_metadata(workdir.join(path));
            meta.is_err_and(|e| is_gone(&e))
        })
        .cloned()
        .collect();
    gone.sort();
    gone
}

// ----- the agent -----

/// What an [`Agent`] whose turns can be undone knows about its snapshots.
pub(crate) struct Snapshots {
    /// Where the stores of all working directories are.
    stores: PathBuf,
    turn: Option<Turn>,
    /// Takes the snapshot from before the last turn. The next one waits for it, so that steps are
    /// in the order of their turns, and so does `/undo`, which would miss the last one.
    task: Option<JoinHandle<()>>,
    /// Restores files for a call of [`Agent::undo`]. Is still there if that was dropped.
    undoing: Option<JoinHandle<Result<UndoOutcome, Failure>>>,
    /// Why no more are taken in this session. `/undo` still works with those that there are.
    off: Option<String>,
    /// Why the last turn has no snapshot from before it.
    missing: Option<String>,
    /// The failure the user was told about, until a turn has both of its snapshots.
    told: Option<String>,
    /// The stores of other working directories were looked at.
    cleaned_others: bool,
}

async fn wait_for(task: Option<JoinHandle<()>>) {
    if let Some(task) = task {
        let _ = task.await;
    }
}

/// The turn that runs.
enum Turn {
    /// No command or hook was started yet. The first one waits here for the snapshot.
    Waiting {
        store: Store,
        tools_gate: oneshot::Receiver<Result<Step, Failure>>,
    },
    /// Commands or hooks run, and this is the snapshot from before them, if there is one.
    Running(Option<Box<(Store, Step)>>),
}

impl Snapshots {
    /// `home` is `$BAREHAND_HOME`.
    pub(crate) fn new(home: &Path) -> std::io::Result<Self> {
        Ok(Self {
            stores: std::path::absolute(home)?.join("snapshots"),
            turn: None,
            task: None,
            undoing: None,
            off: None,
            missing: None,
            told: None,
            cleaned_others: false,
        })
    }
}

impl Agent {
    /// Takes back what the commands of the last turn did to the files of the working directory. If
    /// it was called before, goes one turn further back. Call it while no turn runs.
    /// [`Agent::cancel_token`] stops it, but not once it changes files, and then has to be replaced
    /// with [`Agent::rearm`]. An error means that nothing was undone.
    ///
    /// Needs [`AgentBuilder::undo_snapshots`](crate::agent::AgentBuilder::undo_snapshots). Without
    /// `force`, nothing is restored if one of the files has changed since the turn ended. With it,
    /// the files as they are now are saved first, and the next call without it brings them back.
    ///
    /// The history stays, and gets a note for the model that lists the files.
    ///
    /// If the future is dropped once files are being changed, that goes on in the background. The
    /// next call then does not go further back: it waits for that and returns what came of it. So
    /// does [`Agent::run_turn`], for the note.
    pub async fn undo(&mut self, force: bool) -> Result<UndoOutcome, AgentError> {
        // Another process may have worked on the files.
        self.sync_with_disk()?;
        if let Some(outcome) = self.finish_undo().await {
            return Ok(outcome);
        }
        if let Some(why) = self.no_snapshots() {
            return Ok(UndoOutcome::Unavailable(why));
        }
        let session = self.session_path();
        let request = Request {
            earlier: earlier_sessions(&session),
            session,
            calls: self.meta().bash_calls,
            turn: self.meta().turn,
            uncovered: self.meta().uncovered_turn,
            force,
            cancel: self.cancel_token(),
            last_task: self.snapshots.as_mut().and_then(|s| s.task.take()),
        };
        let result = match self.snapshot_store() {
            Ok(store) => store.undo(request).await,
            Err(e) => Err(e),
        };
        let mut outcome = match result {
            Ok(Undoing::Over(outcome)) => *outcome,
            Ok(Undoing::Restoring(task)) => {
                if let Some(snapshots) = &mut self.snapshots {
                    snapshots.undoing = Some(task);
                }
                let outcome = self.finish_undo().await;
                return Ok(outcome.unwrap_or(UndoOutcome::Cancelled));
            }
            Err(e) => UndoOutcome::Unavailable(e.to_string()),
        };
        if let UndoOutcome::Unavailable(why) = &mut outcome
            && let Some(missing) = self.snapshots.as_ref().and_then(|s| s.missing.as_ref())
        {
            *why = format!("the last turn has no snapshot from before it: {missing}");
        }
        Ok(outcome)
    }

    /// Waits until the files of an undo are restored, and tells the model. `None` if there is
    /// nothing to wait for. If this is dropped, the next call goes on.
    pub(crate) async fn finish_undo(&mut self) -> Option<UndoOutcome> {
        let task = self.snapshots.as_mut()?.undoing.as_mut()?;
        let result = task.await;
        self.snapshots.as_mut()?.undoing = None;
        let failed = |why: String| UndoOutcome::Unavailable(why);
        let mut outcome = match result {
            Ok(Ok(outcome)) => outcome,
            Ok(Err(e)) => failed(e.to_string()),
            Err(_) => failed("its task has panicked".to_string()),
        };
        if let UndoOutcome::Undone(done) = &mut outcome {
            let id = format!("undo-{:08x}", rand::random::<u32>());
            self.journal(
                "undo",
                json!({
                    "id": id,
                    "files": done.files.iter().map(|f| &f.path).collect::<Vec<_>>(),
                    "failed": done.failed.len(),
                    "force": done.forced,
                    "get_back": done.get_back,
                }),
            );
            if !done.files.is_empty() {
                let note = done.note(&self.config().workdir, self.journal_path(), &id);
                done.note_error = self.add_note(note).err().map(|e| e.to_string());
            }
        }
        Some(outcome)
    }

    /// Why this session never has snapshots.
    fn no_snapshots(&self) -> Option<String> {
        let cfg = self.config();
        if self.snapshots.is_none() {
            return Some("snapshots are not turned on".to_string());
        }
        if cfg.no_tools {
            return Some("the model has no tools in this session".to_string());
        }
        if !cfg.undo_snapshots {
            return Some("undo_snapshots is false in $BAREHAND_HOME/config.json".to_string());
        }
        let real = |path: &Path| std::fs::canonicalize(path).ok();
        let workdir = real(&cfg.workdir)?;
        if workdir.ancestors().any(is_session_dir) {
            return Some("there are no snapshots of the folder of a session".to_string());
        }
        let is_above = |dir: Option<&Path>| {
            dir.and_then(real)
                .is_some_and(|dir| dir.starts_with(&workdir))
        };
        if is_above(self.user_home()) {
            return Some("there are no snapshots of a home folder, or one above it".to_string());
        }
        if real(self.home()).is_some_and(|home| home == workdir) {
            return Some("there are no snapshots of barehand's own folder".to_string());
        }
        None
    }

    /// See [`Step::session`].
    fn session_path(&self) -> PathBuf {
        let dir = &self.session().dir;
        std::fs::canonicalize(dir).unwrap_or_else(|_| dir.clone())
    }

    fn snapshot_store(&self) -> Result<Store, Failure> {
        let Some(snapshots) = &self.snapshots else {
            return Err(Failure::Other("snapshots are not turned on".to_string()));
        };
        let private = [self.home(), &self.session().dir];
        Store::new(&snapshots.stores, &self.config().workdir, &private)
    }

    /// Starts to take the snapshot from before a turn.
    pub(crate) fn start_snapshot(&mut self) {
        let has_none = self.no_snapshots().is_some();
        let Some(snapshots) = &mut self.snapshots else {
            return;
        };
        snapshots.turn = None;
        snapshots.missing = snapshots.off.clone();
        if has_none || snapshots.off.is_some() {
            return;
        }
        let store = match self.snapshot_store() {
            Ok(store) => store,
            Err(e) => return self.report_no_snapshot(&e),
        };
        let session = self.session_path();
        let (calls, started) = (self.meta().bash_calls, self.meta().turn);
        let Some(snapshots) = &mut self.snapshots else {
            return;
        };
        let clean_others = !std::mem::replace(&mut snapshots.cleaned_others, true);
        let (done, tools_gate) = oneshot::channel();
        let (previous, task) = (snapshots.task.take(), store.clone());
        snapshots.task = Some(tokio::spawn(async move {
            let begin = task.begin(session, calls, started);
            let (step, lock) = match task.locked(BEFORE_LIMIT, previous, begin).await {
                Ok(begun) => begun,
                Err(e) => {
                    let _ = done.send(Err(e));
                    return;
                }
            };
            let root = step.root.clone();
            let _ = done.send(Ok(step));
            // Nobody waits for this, except the snapshot at the end.
            task.clean(Some(&root)).await;
            drop(lock);
            if clean_others {
                tokio::spawn(async move { task.clean_others().await });
            }
        }));
        snapshots.turn = Some(Turn::Waiting { store, tools_gate });
    }

    /// The first command or hook of a turn waits here until the snapshot from before it is done or
    /// has failed. Returns `false` if the turn was cancelled meanwhile.
    pub(crate) async fn pass_tools_gate(&mut self) -> bool {
        let cancel = self.cancel_token();
        let turn = self.snapshots.as_mut().and_then(|s| s.turn.as_mut());
        let Some(Turn::Waiting { store, tools_gate }) = turn else {
            return true;
        };
        let result = tokio::select! {
            biased;
            () = cancel.cancelled() => return false,
            result = tools_gate => result
                .unwrap_or_else(|_| Err(Failure::Other("its task has panicked".to_string()))),
        };
        let store = store.clone();
        let step = result.and_then(|mut step| {
            // Until the end of the turn. Also if its process dies.
            step.after = After::Unknown;
            step.calls_end = None;
            store.save(&step)?;
            Ok(Box::new((store, step)))
        });
        if let Err(e) = &step {
            self.report_no_snapshot(e);
        }
        if let Some(snapshots) = &mut self.snapshots {
            snapshots.turn = Some(Turn::Running(step.ok()));
        }
        true
    }

    /// Whether there is a snapshot from before the commands of the turn that runs.
    pub(crate) fn is_covered(&self) -> bool {
        let turn = self.snapshots.as_ref().and_then(|s| s.turn.as_ref());
        matches!(turn, Some(Turn::Running(Some(_))))
    }

    /// Takes the snapshot from after a turn, however it ended. Without a command or hook, there is
    /// no need to.
    pub(crate) async fn finish_snapshot(&mut self) {
        let (store, mut step) = match self.snapshots.as_mut().and_then(|s| s.turn.take()) {
            Some(Turn::Waiting { mut tools_gate, .. }) => {
                if let Ok(Err(e)) = tools_gate.try_recv() {
                    self.report_no_snapshot(&e);
                }
                return;
            }
            Some(Turn::Running(Some(running))) => *running,
            Some(Turn::Running(None)) | None => return,
        };
        step.calls_end = Some(self.meta().bash_calls);
        let cancel = self.cancel_token();
        let is_cancelled = cancel.is_cancelled();
        let stopped = async {
            match is_cancelled {
                // That was about the turn.
                true => std::future::pending().await,
                false => cancel.cancelled().await,
            }
        };
        let result = tokio::select! {
            result = store.locked(AFTER_LIMIT, None, store.finish(&mut step)) => result,
            () = stopped => Err(Failure::Other("it was stopped".to_string())),
        };
        let Err(e) = result else {
            if let Some(snapshots) = &mut self.snapshots {
                // The next failure is news again.
                snapshots.told = None;
            }
            return;
        };
        step.after = After::Unknown;
        let _ = store.save(&step);
        self.report_snapshot_failure(format!(
            "/undo needs --force for this turn, because there is no snapshot from after it: {e}"
        ));
    }

    fn report_no_snapshot(&mut self, e: &Failure) {
        let mut why = e.to_string();
        if let Some(snapshots) = &mut self.snapshots {
            if matches!(e, Failure::TimedOut(_)) {
                // Every turn would wait as long.
                why += ", and no more are taken until the session is opened again";
                snapshots.off = Some(format!("an earlier one failed: {why}"));
            }
            snapshots.missing = Some(why.clone());
        }
        self.report_snapshot_failure(format!(
            "/undo will not work for this turn, because there is no snapshot from before it: {why}"
        ));
    }

    /// Tells the user, unless that was the last thing the user was told.
    fn report_snapshot_failure(&mut self, message: String) {
        let Some(snapshots) = &mut self.snapshots else {
            return;
        };
        if snapshots.told.as_ref() == Some(&message) {
            return;
        }
        snapshots.told = Some(message.clone());
        self.journal("snapshot_failed", json!({"error": message}));
        self.event(AgentEvent::Recovery {
            turn: self.meta().turn,
            action: SNAPSHOT_FAILED,
            message,
        });
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn snapshot(large: &[&str], skipped: &[&str]) -> Snapshot {
        let stamp = Stamp {
            size: 1,
            mtime_ns: 1,
            inode: (1, 1, 1),
        };
        Snapshot {
            tree: String::new(),
            large: large
                .iter()
                .map(|p| (p.to_string(), stamp.clone()))
                .collect(),
            repositories: BTreeSet::from(["repo/".to_string()]),
            skipped: skipped.iter().map(ToString::to_string).collect(),
            not_utf8: BTreeSet::new(),
            absent: BTreeSet::new(),
            closed: BTreeMap::new(),
        }
    }

    fn step(id: &str, calls: u64, calls_end: Option<u64>, undone: bool) -> Step {
        Step {
            id: id.to_string(),
            session: PathBuf::new(),
            root: PathBuf::new(),
            calls,
            calls_end,
            turn: calls,
            before: snapshot(&[], &[]),
            after: After::Unknown,
            undone,
            undid: None,
        }
    }

    /// A store in `home`, without anything in it.
    fn store(home: &Path, name: &str) -> Store {
        let workdir = home.join(name);
        std::fs::create_dir_all(&workdir).unwrap();
        Store::new(&home.join("snapshots"), &workdir, &[]).unwrap()
    }

    #[tokio::test(start_paused = true)]
    async fn only_a_snapshot_that_is_slow_by_itself_counts_as_slow() {
        let home = tempfile::TempDir::new().unwrap();
        let store = store(home.path(), "work");
        let secs = Duration::from_secs;
        for (waits, takes, expected) in [
            (0, 29, Ok(())),
            (0, 31, Err(Failure::TimedOut(BEFORE_LIMIT))),
            (10, 19, Ok(())),
            (10, 21, Err(Failure::Busy(BEFORE_LIMIT))),
            (31, 0, Err(Failure::Busy(BEFORE_LIMIT))),
        ] {
            let previous = tokio::spawn(tokio::time::sleep(secs(waits)));
            let work = async {
                tokio::time::sleep(secs(takes)).await;
                Ok(())
            };
            let start = Instant::now();
            let result = store.locked(BEFORE_LIMIT, Some(previous), work).await;
            let case = format!("waits {waits} s, takes {takes} s");
            assert_eq!(result.map(|(done, _)| done), expected, "{case}");
            assert!(start.elapsed() <= BEFORE_LIMIT + secs(1), "{case}");
            assert!(store.lock_file().unwrap().is_some(), "{case}");
        }
    }

    #[test]
    fn batches_are_limited_by_files_and_by_bytes() {
        let home = tempfile::TempDir::new().unwrap();
        let of_1_mb = MAX_BATCH_BYTES / MAX_FILE;
        let mut sorted = Sorted::default();
        for i in 0..of_1_mb + 1 {
            let name = format!("{i:03}");
            let file = File::create(home.path().join(&name)).unwrap();
            // Takes no space.
            file.set_len(MAX_FILE).unwrap();
            sorted.left.push_back(name);
        }
        let first = sorted.left[0].clone();
        sorted.left.extend(vec![first; MAX_BATCH]);
        sorted.left.push_back("gone".to_string());
        let mut sizes = Vec::new();
        while !sorted.left.is_empty() {
            sort_out(home.path(), &mut sorted);
            sizes.push(std::mem::take(&mut sorted.add).len());
        }
        assert_eq!(sizes[0] as u64, of_1_mb);
        assert_eq!(
            sizes.iter().sum::<usize>() as u64,
            of_1_mb + 1 + MAX_BATCH as u64
        );
        assert_eq!(sorted.remove, ["gone"]);

        File::create(home.path().join("empty")).unwrap();
        sorted.left.extend(vec!["empty".to_string(); MAX_BATCH + 1]);
        sort_out(home.path(), &mut sorted);
        assert_eq!((sorted.add.len(), sorted.left.len()), (MAX_BATCH, 1));
    }

    /// The names in the index of `repo`.
    async fn in_index(repo: &Repo<'_>) -> usize {
        repo.list(&["--cached"]).await.unwrap().names.len()
    }

    #[tokio::test]
    async fn a_snapshot_that_is_not_done_leaves_its_part_to_the_next_one() {
        let home = tempfile::TempDir::new().unwrap();
        let store = store(home.path(), "work");
        for i in 0..MAX_BATCH {
            File::create(store.workdir.join(format!("{i:04}"))).unwrap();
        }
        // In the second batch.
        std::fs::write(store.workdir.join("last"), "x\n").unwrap();
        let project = Project::of(&store.workdir).await.unwrap();
        store.prepare(&project).await.unwrap();
        // Its contents cannot be saved, because this is no folder.
        let sha = "587be6b4c3f93f93c489c0111bba5596147a26cb";
        let in_the_way = store.git_dir().join("objects").join(&sha[..2]);
        std::fs::write(&in_the_way, "").unwrap();
        let repo = store.repo(&project.root);
        repo.try_take(&Take::before()).await.unwrap_err();
        assert_eq!(in_index(&repo).await, MAX_BATCH);

        std::fs::remove_file(&in_the_way).unwrap();
        let listed = repo.list(&["--others", "--modified", "--deleted"]);
        assert_eq!(listed.await.unwrap().names, ["last"]);
        repo.try_take(&Take::before()).await.unwrap();
        assert_eq!(in_index(&repo).await, MAX_BATCH + 1);
        assert!(in_the_way.join(&sha[2..]).is_file());
    }

    #[tokio::test]
    async fn the_start_of_a_first_snapshot_is_kept_as_long_as_a_turn() {
        let home = tempfile::TempDir::new().unwrap();
        let days = |n: u64| SystemTime::now() - Duration::from_secs(n * 24 * 60 * 60);
        let with_index = |name: &str, age| {
            let store = store(home.path(), name);
            std::fs::create_dir_all(store.git_dir()).unwrap();
            let index = File::create(store.git_dir().join("index.0")).unwrap();
            index.set_modified(days(age)).unwrap();
            store
        };
        let recent = with_index("recent", 6);
        let old = with_index("old", 8);
        let empty = store(home.path(), "empty");
        std::fs::create_dir_all(empty.git_dir()).unwrap();
        // A git that was killed before it had saved anything.
        File::create(empty.git_dir().join("index.0.lock")).unwrap();
        store(home.path(), "work").clean_others().await;
        assert!(recent.git_dir().join("index.0").exists());
        assert!(!old.dir.exists());
        assert!(!empty.dir.exists());
    }

    #[tokio::test]
    async fn the_last_index_of_another_folder_stays_when_its_old_turns_go() {
        let home = tempfile::TempDir::new().unwrap();
        let other = store(home.path(), "other");
        std::fs::create_dir_all(other.git_dir()).unwrap();
        let day = 24 * 60 * 60 * 1_000;
        for days in [8, 1] {
            let id = format!("{:015}-00000000", now_ms() - days * day);
            other.save(&step(&id, 0, Some(1), false)).unwrap();
            let index = File::create(other.git_dir().join(format!("index.{days}"))).unwrap();
            let written = SystemTime::now() - Duration::from_millis(days * day);
            index.set_modified(written).unwrap();
        }
        store(home.path(), "work").clean_others().await;
        assert_eq!(other.step_ids().len(), 1);
        assert!(other.git_dir().join("index.1").exists());
        assert!(!other.git_dir().join("index.8").exists());
    }

    /// A store of the folder `work` in `home`, and the git directory in it.
    async fn ready_store(home: &Path) -> (Store, PathBuf) {
        let store = store(home, "work");
        let project = Project::of(&store.workdir).await.unwrap();
        store.prepare(&project).await.unwrap();
        (store, project.root)
    }

    #[tokio::test]
    async fn what_changes_after_undo_has_looked_is_left_alone() {
        let home = tempfile::TempDir::new().unwrap();
        let (store, root) = ready_store(home.path()).await;
        let path = |name: &str| store.workdir.join(name);
        let write = |name: &str, text: &str| std::fs::write(path(name), text).unwrap();
        for name in ["edited", "same", "linked", "gone"] {
            write(name, "1");
        }
        let mut step = Step {
            id: store.new_id(),
            root: root.clone(),
            before: store.repo(&root).take(&Take::before()).await.unwrap(),
            ..step("", 0, Some(1), false)
        };
        for name in ["edited", "same", "linked", "gone", "new", "new_edited"] {
            write(name, "2");
        }
        store.finish(&mut step).await.unwrap();
        let request = Request {
            session: PathBuf::new(),
            calls: 1,
            turn: 0,
            uncovered: 0,
            force: false,
            cancel: CancellationToken::new(),
            last_task: None,
            earlier: Vec::new(),
        };
        let Plan::Restore(restore) = store.plan(&request).await.unwrap() else {
            panic!("the files are as the turn left them");
        };
        // As an editor could do it at this moment.
        write("edited", "3");
        write("new_edited", "3");
        std::fs::remove_file(path("gone")).unwrap();
        std::fs::remove_file(path("linked")).unwrap();
        #[cfg(unix)]
        std::os::unix::fs::symlink("same", path("linked")).unwrap();

        let outcome = store.restore(*restore, request).await.unwrap();
        let UndoOutcome::Undone(done) = outcome else {
            panic!("{outcome:?}");
        };
        let restored: Vec<&str> = done.files.iter().map(|f| f.path.as_str()).collect();
        assert_eq!(restored, ["gone", "new", "same"]);
        let mut failed: Vec<&str> = done.failed.iter().map(|(path, _)| path.as_str()).collect();
        failed.sort_unstable();
        assert_eq!(failed, ["edited", "linked", "new_edited"]);
        assert!(
            done.failed[0]
                .1
                .contains("has changed while /undo was running")
        );
        let read = |name: &str| std::fs::read_to_string(path(name)).unwrap();
        assert_eq!([read("edited"), read("new_edited")], ["3", "3"]);
        assert!(path("linked").is_symlink());
        assert_eq!([read("same"), read("gone")], ["1", "1"]);
        // Nothing is left of the new versions either.
        let mut names: Vec<_> = std::fs::read_dir(&store.workdir)
            .unwrap()
            .map(|entry| entry.unwrap().file_name())
            .collect();
        names.sort();
        assert_eq!(names, ["edited", "gone", "linked", "new_edited", "same"]);
        // The next `/undo` tries again.
        assert!(!store.steps()[0].undone);
    }

    #[test]
    fn no_step_from_before_a_command_without_a_snapshot_is_undone() {
        let mut steps = [step("1", 0, Some(2), false), step("2", 2, None, false)];
        let next = |steps: &[Step], uncovered| {
            next_step(steps, 2, uncovered, false).map(|step| step.id.clone())
        };
        // `turn` of the steps is 0 and 2.
        assert_eq!(next(&steps, 0), Ok("2".to_string()));
        assert_eq!(next(&steps, 2), Ok("2".to_string()));
        assert!(
            next(&steps, 3)
                .unwrap_err()
                .contains("no snapshot from before")
        );
        steps[1].undone = true;
        assert_eq!(next(&steps, 0), Ok("1".to_string()));
        assert!(
            next(&steps, 2)
                .unwrap_err()
                .contains("no snapshot from before")
        );
        // A killed process may not have saved that it had run any.
        let why = next_step(&[], 0, 1, false).unwrap_err();
        assert!(why.contains("no snapshot from before"), "{why}");
    }

    #[test]
    fn the_next_step_is_the_last_one_that_was_not_undone() {
        let next = |steps: &[Step], calls| next_step(steps, calls, 0, false).map(|s| s.id.clone());
        let ok = |id: &str| Ok(id.to_string());
        let mut steps = vec![
            step("1", 0, Some(2), false),
            step("2", 2, Some(2), false),
            step("3", 2, Some(5), false),
        ];
        assert_eq!(next(&steps, 5), ok("3"));
        steps[2].undone = true;
        assert_eq!(next(&steps, 5), ok("2"));
        steps[1].undone = true;
        assert_eq!(next(&steps, 5), ok("1"));
        steps[0].undone = true;
        assert!(next(&steps, 5).unwrap_err().contains("no earlier turn"));
        // Commands ran after the last step, or between two.
        assert!(next(&steps, 6).unwrap_err().contains("last commands"));
        steps.remove(1);
        steps[0] = step("1", 0, Some(1), false);
        assert!(next(&steps, 5).unwrap_err().contains("last commands"));
        // How many commands a turn ran whose process died is not known.
        steps[0] = step("1", 0, None, false);
        assert_eq!(next(&steps, 5), ok("1"));
        assert!(next(&[], 0).unwrap_err().contains("no earlier turn"));
    }

    #[test]
    fn a_folder_that_only_has_something_ignored_in_it_is_not_ignored() {
        let names = ["a/", "a/b/", "a/b/x.log", "c/", "c.log", "d/", "d/e/"];
        let ignored = without_parents(names.map(String::from).to_vec());
        let ignored: Vec<&str> = ignored.iter().map(String::as_str).collect();
        assert_eq!(ignored, ["a/b/x.log", "c.log", "c/", "d/e/"]);
    }

    #[test]
    fn folders_that_git_cannot_read_are_found_in_its_warnings() {
        let warnings = "warning: could not open directory 'sub/it's/': Permission denied\n\
                        warning: could not open directory 'other/': Permission denied\n\
                        warning: something else\n";
        let below = |prefix| unreadable_folders(warnings, prefix).collect::<Vec<_>>();
        assert_eq!(below("sub/"), ["it's/"]);
        assert_eq!(below(""), ["sub/it's/", "other/"]);
    }

    #[test]
    fn what_a_snapshot_left_out_is_known_also_below_a_folder() {
        let snapshot = snapshot(&["big"], &["out/", "x.log"]);
        for path in ["big", "out/deep/f", "out", "x.log", "repo/f"] {
            assert!(snapshot.leaves_out(path), "{path}");
        }
        for path in ["f", "outside", "big/f", "sub/out/f"] {
            assert!(!snapshot.leaves_out(path), "{path}");
        }
    }

    #[test]
    fn long_lists_are_cut_off() {
        let names = || (1..=4).map(|n| n.to_string()).collect::<Vec<_>>();
        assert_eq!(listed(names().into_iter(), 4, ", "), "1, 2, 3, 4");
        assert_eq!(listed(names().into_iter(), 2, ", "), "1, 2, and 2 more");
        assert_eq!(shown("a\nb"), r#""a\nb""#);
    }
}
