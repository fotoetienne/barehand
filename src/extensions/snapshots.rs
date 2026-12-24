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

use std::collections::{BTreeMap, BTreeSet};
use std::fmt::{Display, Formatter};
use std::fs::{File, Metadata, OpenOptions, TryLockError};
use std::io::{BufRead, BufReader, Error, ErrorKind, Read, Write};
use std::path::{Path, PathBuf};
use std::process::Stdio;
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use serde::{Deserialize, Serialize};
use serde_json::json;
use tokio::sync::oneshot;
use tokio::task::JoinHandle;
use tokio_util::sync::CancellationToken;

use crate::agent::{Agent, AgentError};
use crate::events::{AgentEvent, SNAPSHOT_FAILED};
use crate::resume::format_age;
use crate::session::{LockedFile, sha256_hex, write_bytes_atomic, write_json_atomic};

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

/// How many files a report names, and how many large ones.
const MAX_NAMED: usize = 50;
const MAX_LARGE_NAMED: usize = 10;

// ----- what a snapshot is -----

/// Shows whether a file that is not in the tree has changed.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
struct Stamp {
    size: u64,
    mtime_ns: u64,
}

impl Stamp {
    fn of(meta: &Metadata) -> Self {
        let mtime = meta.modified().ok();
        let since = mtime.and_then(|t| t.duration_since(UNIX_EPOCH).ok());
        Self {
            size: meta.len(),
            mtime_ns: since.map_or(0, |d| d.as_nanos() as u64),
        }
    }
}

/// The files of the working directory at one time. Paths are relative to it. One that is not UTF-8
/// is left out without a word.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
struct Snapshot {
    tree: String,
    /// Files over [`MAX_FILE`].
    large: BTreeMap<String, Stamp>,
    /// Other git repositories in the working directory, as `name/`.
    repositories: BTreeSet<String>,
    /// What git ignores, and what cannot be read. Folders end with `/`.
    skipped: BTreeSet<String>,
}

impl Snapshot {
    /// Whether `path` could have been there although the tree does not have it.
    fn leaves_out(&self, path: &str) -> bool {
        self.large.contains_key(path) || self.skips(path)
    }

    fn skips(&self, path: &str) -> bool {
        let has = |name: &str| self.skipped.contains(name) || self.repositories.contains(name);
        has(path)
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
    /// No command was started, so the turn has changed nothing.
    Same,
    /// The turn still runs, its process has died, or there is no snapshot.
    Unknown,
    Files(Snapshot),
}

/// What `/undo` can take back: a turn, or an earlier `/undo --force`.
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
    before: Snapshot,
    after: After,
    /// It was taken back, or there was nothing to take back.
    undone: bool,
    /// The step that this one, a `/undo --force`, has taken back.
    undid: Option<String>,
}

impl Step {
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

/// The step to take back next, for a session that has run `calls` commands. `steps` are its own,
/// oldest first.
fn next_step(steps: &[Step], mut calls: u64) -> Result<&Step, String> {
    for step in steps.iter().rev() {
        let fits = match step.calls_end {
            Some(end) => end == calls,
            // Its process has died, so what the session counted since then may be lost.
            None => step.calls <= calls,
        };
        if !fits {
            break;
        }
        if !step.undone {
            return Ok(step);
        }
        calls = step.calls;
    }
    Err(if calls == 0 {
        "there is no earlier turn in this session".to_string()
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
    TimedOut(Duration),
    Other(String),
}

impl Display for Failure {
    fn fmt(&self, f: &mut Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::TimedOut(limit) => {
                write!(f, "it took more than {} seconds", limit.as_secs())
            }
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
        let user = String::from_utf8_lossy(&user.stdout).trim_end().to_string();
        let mut project = Self {
            root: workdir.to_path_buf(),
            objects: None,
            exclude: read_text(Path::new(&user)),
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
        if root != workdir && workdir.starts_with(root) {
            // In a folder that the project ignores, its rules would leave out everything.
            let mut ask = git_in(workdir);
            ask.args(["check-ignore", "-q", "."]);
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
            "* -text -ident -filter !eol !working-tree-encoding\n",
        )?;
        write("info/exclude", &project.exclude)?;
        // Stays if the project is gone. What was borrowed may be somewhere else then, but not here.
        if let Some(objects) = project.objects.as_ref().and_then(|p| p.to_str())
            && !objects.contains('\n')
        {
            write("objects/info/alternates", &format!("{objects}\n"))?;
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

    /// Takes the snapshot from before a turn. The lock is for [`Store::clean`].
    async fn begin(&self, session: PathBuf, calls: u64) -> Result<(Step, LockedFile), Failure> {
        let lock = self.lock().await?;
        let project = Project::of(&self.workdir).await?;
        self.prepare(&project).await?;
        let before = self.repo(&project.root).take(true).await?;
        let step = Step {
            id: self.new_id(),
            session,
            root: project.root,
            calls,
            calls_end: Some(calls),
            before,
            after: After::Same,
            undone: false,
            undid: None,
        };
        self.save(&step)?;
        Ok((step, lock))
    }

    /// Takes the snapshot from after the turn of `step`.
    async fn finish(&self, step: &mut Step) -> Result<(), Failure> {
        let _lock = self.lock().await?;
        step.after = After::Files(self.repo(&step.root).take(false).await?);
        self.save(step)
    }

    fn repo<'a>(&'a self, root: &'a Path) -> Repo<'a> {
        Repo { store: self, root }
    }

    /// Removes the steps over the limits, and the contents that only they had. Needs the lock.
    /// Returns whether any step is left. The index for `root` stays.
    async fn clean(&self, root: Option<&Path>) -> bool {
        let ids = self.step_ids();
        let oldest = now_ms().saturating_sub(MAX_AGE.as_millis() as u64);
        let too_many = ids.len().saturating_sub(MAX_STEPS);
        let too_old = ids.partition_point(|id| id_ms(id).is_none_or(|started| started < oldest));
        let over = &ids[..too_many.max(too_old)];
        for id in over {
            let _ = std::fs::remove_file(self.step_path(id));
        }
        let steps = self.steps();
        if over.is_empty() || steps.is_empty() {
            return !steps.is_empty();
        }
        let index = match root {
            Some(root) => self.repo(root).index(),
            None => self.git_dir().join("no-index"),
        };
        // The others refer to contents that go now.
        for entry in std::fs::read_dir(self.git_dir())
            .into_iter()
            .flatten()
            .flatten()
        {
            let is_index = entry.file_name().to_string_lossy().starts_with("index.");
            if is_index && entry.path() != index {
                let _ = std::fs::remove_file(entry.path());
            }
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

    /// Does the same for the stores of all other working directories. One that is empty then goes.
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

/// What [`Repo::take`] does with the files that are new or have changed.
#[derive(Default)]
struct Sorted {
    add: Vec<String>,
    remove: Vec<String>,
    large: BTreeMap<String, Stamp>,
    repositories: BTreeSet<String>,
    unreadable: BTreeSet<String>,
}

impl Repo<'_> {
    /// Each work tree has its own, which has all paths relative to it.
    fn index(&self) -> PathBuf {
        let key = &sha256_hex(self.root.as_os_str().as_encoded_bytes())[..8];
        self.store.git_dir().join(format!("index.{key}"))
    }

    fn command(&self, args: &[&str]) -> std::process::Command {
        let mut cmd = git_in(&self.store.workdir);
        cmd.args(args)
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

    /// Lists files. `kinds` are options of `git ls-files`. Also returns its warnings.
    async fn list(&self, kinds: &[&str]) -> Result<(Vec<String>, String), Failure> {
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
        let warnings = String::from_utf8_lossy(&output.stderr).into_owned();
        let names = from_nul_separated(&checked("ls-files", output)?).collect();
        Ok((names, warnings))
    }

    /// Takes a snapshot of the files as they are now. The index still has files that git has
    /// ignored since the last one: with `drop_ignored` they are left out. The one after a turn has
    /// to have them, because a turn can change what is ignored.
    async fn take(&self, drop_ignored: bool) -> Result<Snapshot, Failure> {
        let index = self.index();
        // Left by a git that was killed, since the store is locked.
        let mut lock = index.clone().into_os_string();
        lock.push(".lock");
        let _ = std::fs::remove_file(lock);
        match self.try_take(drop_ignored).await {
            Err(Failure::Other(_)) if index.exists() => {
                // It can name contents that were borrowed and are gone. Without it, all files are
                // read again.
                std::fs::remove_file(&index)?;
                self.try_take(drop_ignored).await
            }
            taken => taken,
        }
    }

    async fn try_take(&self, drop_ignored: bool) -> Result<Snapshot, Failure> {
        let prefix = self.prefix()?;
        let ((changed, warnings), (ignored, _), (dropped, _)) = tokio::try_join!(
            self.list(&["--others", "--modified", "--deleted"]),
            self.list(&["--others", "--ignored", "--directory"]),
            async {
                match drop_ignored {
                    true => self.list(&["--cached", "--ignored"]).await,
                    false => Ok(Default::default()),
                }
            },
        )?;
        let mut skipped = without_parents(ignored);
        skipped.extend(unreadable_folders(&warnings, &prefix));
        let workdir = self.store.workdir.clone();
        let sorted = on_thread(move || sort_out(&workdir, changed, dropped)).await?;
        skipped.extend(sorted.unreadable);
        if !sorted.remove.is_empty() {
            let args = ["update-index", "-z", "--force-remove", "--stdin"];
            self.git(&args, nul_separated(&sorted.remove)).await?;
        }
        if !sorted.add.is_empty() {
            let args = [
                "update-index",
                "-z",
                "--add",
                // It can be gone by now.
                "--remove",
                "--replace",
                "--stdin",
            ];
            self.git(&args, nul_separated(&sorted.add)).await?;
        }
        Ok(Snapshot {
            tree: self.write_tree(&prefix).await?,
            large: sorted.large,
            repositories: sorted.repositories,
            skipped,
        })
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

    /// Fails if one of `blobs` is gone, as a borrowed one can be.
    async fn check(&self, blobs: impl Iterator<Item = &Blob>) -> Result<(), Failure> {
        let names: String = blobs.map(|b| format!("{}\n", b.sha)).collect();
        if names.is_empty() {
            return Ok(());
        }
        let found = self
            .git(&["cat-file", "--batch-check"], names.into_bytes())
            .await?;
        if String::from_utf8_lossy(&found)
            .lines()
            .all(|line| line.contains(" blob "))
        {
            return Ok(());
        }
        Err(Failure::Other(GONE.to_string()))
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

/// Decides what to do with each of the `changed` files. The `dropped` ones leave the index.
fn sort_out(workdir: &Path, changed: Vec<String>, dropped: Vec<String>) -> Sorted {
    let dropped: BTreeSet<String> = dropped.into_iter().collect();
    let changed: BTreeSet<String> = changed.into_iter().collect();
    let mut sorted = Sorted::default();
    let mut folders = Folders::new(workdir);
    for path in changed {
        // Git does not look into other repositories.
        if path.ends_with('/') {
            sorted.repositories.insert(path);
            continue;
        }
        if dropped.contains(&path) {
            continue;
        }
        let file = workdir.join(&path);
        let meta = match folders.has_real_parent(&path) {
            // The path leads somewhere else by now.
            false => Err(ErrorKind::NotFound.into()),
            true => std::fs::symlink_metadata(&file),
        };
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
        } else {
            sorted.remove.push(path);
        }
    }
    sorted.remove.extend(dropped);
    sorted
}

fn is_gone(e: &Error) -> bool {
    matches!(e.kind(), ErrorKind::NotFound | ErrorKind::NotADirectory)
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
    /// These files would be restored, but they have changed since the turn ended.
    Changed {
        files: Vec<String>,
        /// There is no snapshot from the end of the turn, so all of them could have.
        end_unknown: bool,
    },
    /// This is why.
    Unavailable(String),
    Cancelled,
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
    /// The state before this was saved, and the next `/undo` brings it back.
    pub forced: bool,
    /// This was not about a turn, but took back a `/undo --force`.
    pub took_back: bool,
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
}

impl NotCovered {
    fn new(before: &Snapshot, after: Option<&Snapshot>, without: Vec<String>) -> Self {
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
            without_earlier_contents: without,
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
        text += "not covered: what .gitignore names, node_modules/, .venv/, and __pycache__/ \
                 folders, and files over 1 MB";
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

impl Undone {
    fn file_list(&self) -> String {
        indented(self.files.iter().map(|file| {
            let note = match file.change {
                Restored::Reset => "",
                Restored::Recreated => " (was gone)",
                Restored::Removed => " (removed: it was not there before)",
            };
            format!("{}{note}", shown(&file.path))
        }))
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
            text += &self.file_list();
        }
        if !self.failed.is_empty() {
            let failed = self.failed.iter();
            text += "\nnot restored:";
            text += &indented(failed.map(|(path, why)| format!("{}: {why}", shown(path))));
        }
        if self.forced {
            text += "\nthe files as they were until now are saved; the next /undo brings them back";
        }
        format!("{text}\n{}", self.not_covered.report())
    }

    /// What the model is told.
    fn note(&self, workdir: &Path) -> String {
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
        format!(
            "{UNDO_MARKER}{when} (paths in {}):{}",
            shown(&workdir.to_string_lossy()),
            self.file_list()
        )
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
            Self::Changed { files, end_unknown } => {
                let why = if *end_unknown {
                    "it is not known how the turn left these files, so they may have changed since"
                } else {
                    "these files have changed since the turn ended"
                };
                format!(
                    "nothing was undone: {why}:{}\n/undo --force restores them anyway, and saves \
                     them as they are now first",
                    indented(files.iter().map(|path| shown(path)))
                )
            }
            Self::Unavailable(why) => format!("cannot undo: {why}"),
            Self::Cancelled => "stopped; nothing was undone".to_string(),
        }
    }
}

/// What [`Store::plan`] decided.
enum Plan {
    /// Nothing is to be restored.
    Over(UndoOutcome),
    Restore(Box<Restore>),
}

struct Restore {
    step: Step,
    turns_before: usize,
    /// The files as they are now.
    now: Snapshot,
    /// What is to be at each path, if anything.
    files: Vec<(String, Option<Blob>)>,
    /// Changed since the turn, but not in `now`, and why. They stay as they are.
    unsaved: Vec<(String, String)>,
    not_covered: NotCovered,
}

/// `/undo --force` promises that nothing is lost.
const NOT_SAVED: &str = "it has changed since, and is now over 1 MB, ignored, or unreadable, so it \
                         cannot be saved first. Move it away to restore it";

/// For [`Store::undo`].
struct Request {
    /// See [`Step`].
    session: PathBuf,
    calls: u64,
    force: bool,
    cancel: CancellationToken,
    /// See [`Snapshots`].
    last_task: Option<JoinHandle<()>>,
}

impl Store {
    async fn undo(&self, mut request: Request) -> Result<UndoOutcome, Failure> {
        let last = request.last_task.take();
        let ready = async {
            wait_for(last).await;
            let lock = self.lock().await?;
            Ok((self.plan(&request).await?, lock))
        };
        let (plan, _lock) = tokio::select! {
            biased;
            () = request.cancel.cancelled() => return Ok(UndoOutcome::Cancelled),
            ready = limited(BEFORE_LIMIT, ready) => ready?,
        };
        // From here on it is not stopped halfway.
        match plan {
            Plan::Over(outcome) => Ok(outcome),
            Plan::Restore(restore) => self.restore(*restore, request).await,
        }
    }

    async fn plan(&self, request: &Request) -> Result<Plan, Failure> {
        let mut own = self.steps();
        own.retain(|step| step.session == request.session && step.age() <= MAX_AGE);
        let step = match next_step(&own, request.calls) {
            Ok(step) => step.clone(),
            Err(why) => return Ok(Plan::Over(UndoOutcome::Unavailable(why))),
        };
        let is_turn = |s: &&Step| s.undone && s.undid.is_none() && s.id > step.id;
        let turns_before = own.iter().filter(is_turn).count();
        let nothing = |mut step: Step, not_covered| {
            self.set_undone(&mut step)?;
            Ok(Plan::Over(UndoOutcome::NothingToUndo(not_covered)))
        };
        if step.after == After::Same {
            let not_covered = NotCovered::new(&step.before, None, Vec::new());
            return nothing(step, not_covered);
        }
        if !self.git_dir().is_dir() {
            return Err(Failure::Other("the snapshots are gone".to_string()));
        }
        let repo = self.repo(&step.root);
        let now = repo.take(false).await?;
        let to_now = repo.diff(&step.before.tree, &now.tree).await?;
        let (after, by_turn) = match &step.after {
            After::Files(after) => {
                let diff = repo.diff(&step.before.tree, &after.tree).await?;
                (Some(after.clone()), Some(diff))
            }
            After::Same | After::Unknown => (None, None),
        };
        let mut files = Vec::new();
        let mut changed = Vec::new();
        let mut unsaved = Vec::new();
        let mut without = Vec::new();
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
                changed.push(path.clone());
                if !matches!(is, Some(State::File(_) | State::Absent)) {
                    unsaved.push((path, NOT_SAVED.to_string()));
                    continue;
                }
            }
            files.push((path, old));
        }
        if !changed.is_empty() && !request.force {
            return Ok(Plan::Over(UndoOutcome::Changed {
                files: changed,
                end_unknown: after.is_none(),
            }));
        }
        let not_covered = NotCovered::new(&step.before, after.as_ref().or(Some(&now)), without);
        if files.is_empty() && unsaved.is_empty() {
            return nothing(step, not_covered);
        }
        repo.check(files.iter().filter_map(|(_, blob)| blob.as_ref()))
            .await?;
        Ok(Plan::Restore(Box::new(Restore {
            step,
            turns_before,
            now,
            files,
            unsaved,
            not_covered,
        })))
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
        let mut forced = None;
        if request.force {
            let saved = Step {
                id: self.new_id(),
                calls: request.calls,
                calls_end: Some(request.calls),
                before: restore.now,
                after: After::Unknown,
                undid: Some(step.id.clone()),
                ..step.clone()
            };
            self.save(&saved)?;
            forced = Some(saved);
        }
        let root = step.root.clone();
        let repo = self.repo(&root);
        let cat = repo.command(&["cat-file", "--batch"]);
        let (workdir, files) = (self.workdir.clone(), restore.files);
        let (files, mut failed) = on_thread(move || restore_files(&workdir, cat, files)).await?;
        failed.extend(restore.unsaved);
        // What follows is for the next `/undo`. If it fails, that asks for `--force`, or finds that
        // there is nothing left to restore.
        if failed.is_empty() {
            let _ = self.set_undone(&mut step);
        }
        if let Some(saved) = &mut forced
            && let Ok(after) = limited(BEFORE_LIMIT, repo.take(false)).await
        {
            saved.after = After::Files(after);
            let _ = self.save(saved);
        }
        Ok(UndoOutcome::Undone(Undone {
            files,
            failed,
            not_covered: restore.not_covered,
            age_s: step.age().as_secs(),
            turns_before: restore.turns_before,
            forced: forced.is_some(),
            took_back: step.undid.is_some(),
        }))
    }
}

type Outcomes = (Vec<RestoredFile>, Vec<(String, String)>);

/// Puts each of `files` back. `cat` is `git cat-file --batch`. Also returns those that failed, and
/// why.
fn restore_files(
    workdir: &Path,
    cat: std::process::Command,
    files: Vec<(String, Option<Blob>)>,
) -> Outcomes {
    let mut done = Outcomes::default();
    let mut add = |path: String, result: std::io::Result<Restored>| match result {
        Ok(change) => done.0.push(RestoredFile { path, change }),
        Err(e) => done.1.push((path, e.to_string())),
    };
    // First what is in the way: a file can have taken the place of a folder, or the other way round.
    let (old, new): (Vec<_>, Vec<_>) = files.into_iter().partition(|(_, blob)| blob.is_some());
    for (path, _) in new {
        let removed = remove_file(workdir, &path);
        add(path, removed.map(|()| Restored::Removed));
    }
    let mut blobs = Blobs::new(cat);
    for (path, blob) in old {
        let Some(blob) = blob else { continue };
        let written = blobs
            .read(&blob.sha)
            .and_then(|bytes| write_file(workdir, &path, &blob.mode, &bytes));
        add(path, written);
    }
    done.0.sort_by(|a, b| a.path.cmp(&b.path));
    done
}

/// Removes the file, and the folders that are empty without it.
fn remove_file(workdir: &Path, path: &str) -> std::io::Result<()> {
    if !Folders::new(workdir).has_real_parent(path) {
        return Ok(());
    }
    match std::fs::remove_file(workdir.join(path)) {
        Err(e) if !is_gone(&e) => return Err(e),
        _ => {}
    }
    let mut path = path;
    while let Some((parent, _)) = path.rsplit_once('/') {
        if std::fs::remove_dir(workdir.join(parent)).is_err() {
            break;
        }
        path = parent;
    }
    Ok(())
}

/// Removes `dir` if there are no files in it.
fn remove_empty_folders(dir: &Path) -> std::io::Result<()> {
    for entry in std::fs::read_dir(dir)? {
        let entry = entry?;
        if entry.file_type()?.is_dir() {
            remove_empty_folders(&entry.path())?;
        }
    }
    std::fs::remove_dir(dir)
}

/// Makes the folders that `path` is in. Does not follow symbolic links, which could lead out of the
/// working directory.
fn create_folders(workdir: &Path, path: &str) -> std::io::Result<()> {
    for (slash, _) in path.match_indices('/') {
        let folder = workdir.join(&path[..slash]);
        match std::fs::symlink_metadata(&folder) {
            Ok(meta) if meta.is_dir() => {}
            Ok(_) => {
                let what = format!("{} is no folder any more", shown(&path[..slash]));
                return Err(Error::other(what));
            }
            Err(e) if is_gone(&e) => std::fs::create_dir(&folder)?,
            Err(e) => return Err(e),
        }
    }
    Ok(())
}

fn write_file(workdir: &Path, path: &str, mode: &str, bytes: &[u8]) -> std::io::Result<Restored> {
    let file = workdir.join(path);
    let parent = file.parent().unwrap_or(workdir);
    create_folders(workdir, path)?;
    let old = match std::fs::symlink_metadata(&file) {
        Ok(meta) if meta.is_dir() => {
            remove_empty_folders(&file)
                .map_err(|e| Error::new(e.kind(), format!("a folder is in its place: {e}")))?;
            None
        }
        Ok(meta) => Some(meta),
        Err(e) if is_gone(&e) => None,
        Err(e) => return Err(e),
    };
    // Written next to it first, so that it is never there in part.
    let mut builder = tempfile::Builder::new();
    builder.prefix(".barehand-undo-");
    if mode == "120000" {
        let link = builder.make_in(parent, |temp| symlink(bytes, temp))?;
        link.into_temp_path().persist(&file).map_err(|e| e.error)?;
    } else {
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            // What a new file has, less what the user's umask takes away.
            let new = if mode == "100755" { 0o777 } else { 0o666 };
            builder.permissions(std::fs::Permissions::from_mode(new));
        }
        let mut temp = builder.tempfile_in(parent)?;
        #[cfg(unix)]
        if let Some(old) = old.as_ref().filter(|meta| meta.is_file()) {
            use std::os::unix::fs::PermissionsExt;
            // Git only knows whether a file is executable. The rest stays, above all if nobody
            // else could read it.
            let old = old.permissions().mode() & 0o777;
            let new = match mode {
                "100755" => old | (old & 0o444) >> 2,
                _ => old & !0o111,
            };
            temp.as_file()
                .set_permissions(std::fs::Permissions::from_mode(new))?;
        }
        temp.write_all(bytes)?;
        temp.persist(&file).map_err(|e| e.error)?;
    }
    Ok(match old {
        Some(_) => Restored::Reset,
        None => Restored::Recreated,
    })
}

#[cfg(unix)]
fn symlink(target: &[u8], link: &Path) -> std::io::Result<()> {
    use std::os::unix::ffi::OsStrExt;
    std::os::unix::fs::symlink(std::ffi::OsStr::from_bytes(target), link)
}

#[cfg(not(unix))]
fn symlink(_: &[u8], _: &Path) -> std::io::Result<()> {
    Err(ErrorKind::Unsupported.into())
}

/// Reads contents from `git cat-file --batch`, which starts when it is needed.
struct Blobs {
    command: std::process::Command,
    git: Option<(
        std::process::Child,
        std::process::ChildStdin,
        BufReader<std::process::ChildStdout>,
    )>,
}

impl Blobs {
    fn new(mut command: std::process::Command) -> Self {
        command.stdin(Stdio::piped()).stderr(Stdio::null());
        Self { command, git: None }
    }

    fn read(&mut self, sha: &str) -> std::io::Result<Vec<u8>> {
        let unreadable = || Error::other("its contents cannot be read from the snapshot");
        if self.git.is_none() {
            let mut child = self.command.spawn()?;
            let stdin = child.stdin.take().ok_or_else(unreadable)?;
            let stdout = child.stdout.take().ok_or_else(unreadable)?;
            self.git = Some((child, stdin, BufReader::new(stdout)));
        }
        let (_, stdin, stdout) = self.git.as_mut().ok_or_else(unreadable)?;
        writeln!(stdin, "{sha}")?;
        stdin.flush()?;
        let mut header = String::new();
        stdout.read_line(&mut header)?;
        let size = match header.split_whitespace().collect::<Vec<_>>()[..] {
            [found, "blob", size] if found == sha => size.parse::<usize>().ok(),
            _ => None,
        };
        // With the newline after it.
        let mut bytes = vec![0; size.ok_or_else(unreadable)? + 1];
        stdout.read_exact(&mut bytes)?;
        bytes.pop();
        Ok(bytes)
    }
}

impl Drop for Blobs {
    fn drop(&mut self) {
        if let Some((mut child, stdin, _)) = self.git.take() {
            // Ends it.
            drop(stdin);
            let _ = child.wait();
        }
    }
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
    /// Why there are no more in this session.
    off: Option<String>,
    /// Why the last turn has no snapshot from before it.
    missing: Option<String>,
    /// The last failure the user was told about.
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
    /// No command was started yet. The first one waits here for the snapshot.
    Waiting {
        store: Store,
        tools_gate: oneshot::Receiver<Result<Step, Failure>>,
    },
    /// Commands run, and this is the snapshot from before them, if there is one.
    Running(Option<Box<(Store, Step)>>),
}

impl Snapshots {
    /// `home` is `$BAREHAND_HOME`.
    pub(crate) fn new(home: &Path) -> std::io::Result<Self> {
        Ok(Self {
            stores: std::path::absolute(home)?.join("snapshots"),
            turn: None,
            task: None,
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
    /// with [`Agent::rearm`].
    ///
    /// Needs [`AgentBuilder::undo_snapshots`](crate::agent::AgentBuilder::undo_snapshots). Without
    /// `force`, nothing is restored if one of the files has changed since the turn ended. With it,
    /// the files as they are now are saved first, and the next call brings them back.
    ///
    /// The history stays, and gets a note for the model that lists the files. An error means that
    /// this note could not be saved. It is in the next request nevertheless.
    pub async fn undo(&mut self, force: bool) -> Result<UndoOutcome, AgentError> {
        // Another process may have worked on the files.
        self.sync_with_disk()?;
        if let Some(why) = self.no_snapshots() {
            return Ok(UndoOutcome::Unavailable(why));
        }
        let request = Request {
            session: self.session_path(),
            calls: self.meta().bash_calls,
            force,
            cancel: self.cancel_token(),
            last_task: self.snapshots.as_mut().and_then(|s| s.task.take()),
        };
        let result = match self.snapshot_store() {
            Ok(store) => store.undo(request).await,
            Err(e) => Err(e),
        };
        let mut outcome = result.unwrap_or_else(|e| UndoOutcome::Unavailable(e.to_string()));
        if let UndoOutcome::Unavailable(why) = &mut outcome
            && let Some(missing) = self.snapshots.as_ref().and_then(|s| s.missing.as_ref())
        {
            *why = format!("the last turn has no snapshot from before it: {missing}");
        }
        if let UndoOutcome::Undone(done) = &outcome {
            self.journal(
                "undo",
                json!({
                    "files": done.files.iter().map(|f| &f.path).collect::<Vec<_>>(),
                    "failed": done.failed.len(),
                    "force": force,
                }),
            );
            if !done.files.is_empty() {
                let note = done.note(&self.config().workdir);
                self.add_note(note)?;
            }
        }
        Ok(outcome)
    }

    /// Why there are no snapshots in this session, whatever happens.
    fn no_snapshots(&self) -> Option<String> {
        let cfg = self.config();
        let Some(snapshots) = &self.snapshots else {
            return Some("snapshots are not turned on".to_string());
        };
        if cfg.no_tools {
            return Some("the model has no tools in this session".to_string());
        }
        if !cfg.undo_snapshots {
            return Some("undo_snapshots is false in $BAREHAND_HOME/config.json".to_string());
        }
        let real = |path: &Path| std::fs::canonicalize(path).ok();
        let workdir = real(&cfg.workdir)?;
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
        snapshots.off.clone()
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
        let is_off = self.no_snapshots().is_some();
        if let Some(snapshots) = &mut self.snapshots {
            snapshots.turn = None;
            snapshots.missing = None;
        }
        if is_off {
            return;
        }
        let store = match self.snapshot_store() {
            Ok(store) => store,
            Err(e) => return self.report_no_snapshot(&e),
        };
        let (session, calls) = (self.session_path(), self.meta().bash_calls);
        let Some(snapshots) = &mut self.snapshots else {
            return;
        };
        let clean_others = !std::mem::replace(&mut snapshots.cleaned_others, true);
        let (done, tools_gate) = oneshot::channel();
        let (previous, task) = (snapshots.task.take(), store.clone());
        snapshots.task = Some(tokio::spawn(async move {
            let begin = async {
                wait_for(previous).await;
                task.begin(session, calls).await
            };
            let (step, lock) = match limited(BEFORE_LIMIT, begin).await {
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

    /// The first command of a turn waits here until the snapshot from before it is done or has
    /// failed. Returns `false` if the turn was cancelled meanwhile.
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

    /// Takes the snapshot from after a turn, however it ended. Without a command, there is no need
    /// to.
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
            result = limited(AFTER_LIMIT, store.finish(&mut step)) => result,
            () = stopped => Err(Failure::Other("it was stopped".to_string())),
        };
        if let Err(e) = result {
            step.after = After::Unknown;
            let _ = store.save(&step);
            self.report_snapshot_failure(format!(
                "/undo needs --force for this turn, because there is no snapshot from after it: {e}"
            ));
        }
    }

    fn report_no_snapshot(&mut self, e: &Failure) {
        let mut why = e.to_string();
        if let Some(snapshots) = &mut self.snapshots {
            if matches!(e, Failure::TimedOut(_)) {
                // Every turn would wait as long.
                why += ", and no more are taken until the session is opened again";
                snapshots.off = Some(format!("the last snapshot failed: {why}"));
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
        };
        Snapshot {
            tree: String::new(),
            large: large
                .iter()
                .map(|p| (p.to_string(), stamp.clone()))
                .collect(),
            repositories: BTreeSet::from(["repo/".to_string()]),
            skipped: skipped.iter().map(ToString::to_string).collect(),
        }
    }

    fn step(id: &str, calls: u64, calls_end: Option<u64>, undone: bool) -> Step {
        Step {
            id: id.to_string(),
            session: PathBuf::new(),
            root: PathBuf::new(),
            calls,
            calls_end,
            before: snapshot(&[], &[]),
            after: After::Unknown,
            undone,
            undid: None,
        }
    }

    #[test]
    fn the_next_step_is_the_last_one_that_was_not_undone() {
        let next = |steps: &[Step], calls| next_step(steps, calls).map(|s| s.id.clone());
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
