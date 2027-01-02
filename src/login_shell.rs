//! A snapshot of the login shell, so that not every command has to run the user's dotfiles, which
//! can take seconds.
//!
//! `bash -l` runs once per session, in the background. Its functions, aliases, options, umask,
//! resource limits, and `PATH` go into a script that the plain `bash -c` of each command reads first. No other variable
//! does: `shell_environment_policy` may have removed it.
//!
//! The script is passed in `BASH_ENV`, so the command itself is not changed, and the line numbers in
//! its error messages are right. The script gives `BASH_ENV` back the value it had, and reads that file, as a
//! login shell does after the dotfiles.

use std::collections::BTreeMap;
use std::ffi::{OsStr, OsString};
use std::io::Write as _;
use std::path::{Path, PathBuf};
use std::process::{Command, ExitStatus, Stdio};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, MutexGuard, Once, OnceLock, PoisonError};
use std::time::{Duration, Instant};

use tokio_util::sync::CancellationToken;

use crate::bash::{ProcessGroupGuard, detect_shell_resolved, shell_env, shell_word};
use crate::config::Config;
use crate::shellenv::filter_env_os;

/// How long after the start of the login shell commands still wait for it.
const WAIT: Duration = Duration::from_secs(10);

/// How long the dotfiles can take. Commands that come after [`WAIT`] run without them meanwhile.
const LIMIT: Duration = Duration::from_secs(60);

/// How often the end of the login shell is looked for.
const TICK: Duration = Duration::from_millis(10);

/// In `.state/`.
const FILE: &str = "shell_snapshot.sh";

pub(crate) const BASH_ENV: &str = "BASH_ENV";

/// The options of `ulimit` for the limits that commands take over. Not every system has all of them.
const LIMITS: &str = "cdflnstuv";

/// The exit code of a shell that has read the whole script.
const VERIFIED: i32 = 42;

/// How a command is to be started.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum Startup {
    /// With the dotfiles (`bash -lc`).
    Login,
    /// By a plain `bash -c`, without the dotfiles.
    Plain,
    /// By a plain `bash -c` that has this as `BASH_ENV`, which names the script.
    Script(String),
}

/// What came of the login shell.
struct Outcome {
    kind: Kind,
    /// Why this is not a snapshot of the login shell.
    problem: Option<String>,
}

enum Kind {
    /// The script.
    Snapshot(Vec<u8>),
    /// Commands have to use `bash -lc`.
    Login,
    /// `bash -lc` would not get to a command.
    Plain,
}

/// The login shell of one session. Dropping it kills the shell if it still runs.
pub(crate) struct LoginShell(Arc<Shared>);

struct Shared {
    started: Once,
    wait: Duration,
    limit: Duration,
    /// Until when commands wait.
    until: OnceLock<tokio::time::Instant>,
    /// It was reported that commands do not wait any longer.
    told_late: AtomicBool,
    outcome: OnceLock<Outcome>,
    /// Cancelled when the thread is done, also without an outcome.
    ended: CancellationToken,
    running: Mutex<Running>,
    written: Mutex<Written>,
    /// The problem to report, until that is done.
    unreported: Mutex<Option<String>>,
}

/// What this process has written. An older file may be a snapshot of older dotfiles.
#[derive(Default)]
struct Written {
    file: Option<PathBuf>,
    /// It could not be written, which was reported.
    failed: bool,
}

impl Shared {
    /// Adds to a problem that nobody has asked for yet: a command may have run with that one.
    fn report(&self, problem: &str) {
        let mut unreported = lock(&self.unreported);
        *unreported = Some(match unreported.take() {
            Some(earlier) => format!("{earlier}; {problem}"),
            None => problem.to_string(),
        });
    }
}

/// The shell that runs now, if any.
#[derive(Default)]
struct Running {
    group: Option<ProcessGroupGuard>,
    /// The session is over, so no other shell may start.
    dropped: bool,
}

impl Running {
    /// Kills the shell with the programs it waits for, also one that it is just starting.
    fn kill(&mut self) {
        #[cfg(unix)]
        if let Some(group) = self.group.as_ref().and_then(ProcessGroupGuard::leader) {
            running::kill_groups(&[group]);
        }
        self.group = None;
    }
}

fn lock<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    mutex.lock().unwrap_or_else(PoisonError::into_inner)
}

impl Drop for LoginShell {
    fn drop(&mut self) {
        let mut running = lock(&self.0.running);
        running.dropped = true;
        // On Linux, this blocks for about 10 ms if the shell still runs: it stays a zombie until the
        // thread waits for it, which needs the lock. Without the lock, its id could be reused.
        running.kill();
    }
}

impl LoginShell {
    pub fn new() -> Self {
        Self::with_limits(WAIT, LIMIT)
    }

    fn with_limits(wait: Duration, limit: Duration) -> Self {
        running::prepare();
        Self(Arc::new(Shared {
            started: Once::new(),
            wait,
            limit,
            until: OnceLock::new(),
            told_late: AtomicBool::new(false),
            outcome: OnceLock::new(),
            ended: CancellationToken::new(),
            running: Mutex::default(),
            written: Mutex::default(),
            unreported: Mutex::default(),
        }))
    }

    /// Starts to take the snapshot, on a thread of its own, unless that was done before. The dotfiles
    /// can depend on the working directory. If that is not there yet, this does nothing: it is not
    /// created for a session that is only opened, but the first command creates it.
    pub fn start(&self, cfg: &Config, session_dir: &Path) {
        if !cfg.workdir.is_dir() {
            return;
        }
        self.0.started.call_once(|| {
            // Also dropped if the thread panics or cannot be started.
            let ended = self.0.ended.clone().drop_guard();
            let ("bash", bash, _) = detect_shell_resolved() else {
                return;
            };
            let build = Build {
                bash,
                env: shell_env(cfg, session_dir),
                keeps_path: allows_path(cfg),
                dir: cfg.workdir.clone(),
                shared: self.0.clone(),
            };
            let until = tokio::time::Instant::now() + self.0.wait;
            let _ = self.0.until.set(until);
            let spawned = std::thread::Builder::new()
                .name("login shell".into())
                .spawn(move || {
                    let _ended = ended;
                    let outcome = build.run();
                    if let Some(problem) = &outcome.problem {
                        build.shared.report(problem);
                    }
                    let _ = build.shared.outcome.set(outcome);
                });
            if let Err(e) = spawned {
                self.0
                    .report(&format!("cannot take a snapshot of the login shell: {e}"));
            }
        });
    }

    /// How to start a command in the session. Waits for the snapshot. `session_dir` is on disk.
    pub async fn startup(&self, cfg: &Config, session_dir: &Path) -> Startup {
        self.start(cfg, session_dir);
        let Some(until) = self.0.until.get() else {
            return Startup::Login;
        };
        let wait = self.0.ended.cancelled();
        if tokio::time::timeout_at(*until, wait).await.is_err() {
            if !self.0.told_late.swap(true, Ordering::Relaxed) {
                self.0.report(&format!(
                    "the dotfiles of bash take more than {} seconds; commands run without them \
                     until they are done",
                    self.0.wait.as_secs()
                ));
            }
            // `bash -lc` could hang as well.
            return Startup::Plain;
        }
        match self.0.outcome.get().map(|outcome| &outcome.kind) {
            Some(Kind::Snapshot(script)) => self
                .write(script, &session_dir.join(".state"))
                .map_or(Startup::Login, Startup::Script),
            Some(Kind::Plain) => Startup::Plain,
            Some(Kind::Login) | None => Startup::Login,
        }
    }

    /// Why commands do not run with a snapshot, once.
    pub fn take_problem(&self) -> Option<String> {
        lock(&self.0.unreported).take()
    }

    /// Writes the script to `dir`, if this process did not do that yet or it is gone, and returns the
    /// `BASH_ENV` for it. `None` if that fails.
    fn write(&self, script: &[u8], dir: &Path) -> Option<String> {
        let path = dir.join(FILE);
        let mut written = lock(&self.0.written);
        let is_there = written.file.as_ref() == Some(&path) && path.is_file();
        let save = || {
            // Not synced: the next process writes it again.
            let mut file = tempfile::NamedTempFile::new_in(dir)?;
            file.write_all(script)?;
            file.persist(&path).map(drop).map_err(|e| e.error)
        };
        let problem = match bash_env(&path) {
            None => "its path is not UTF-8".to_string(),
            Some(value) if is_there => return Some(value),
            Some(value) => match save() {
                Ok(()) => {
                    written.file = Some(path);
                    return Some(value);
                }
                Err(e) => e.to_string(),
            },
        };
        if !written.failed {
            written.failed = true;
            self.0.report(&format!(
                "cannot save the shell snapshot: {problem}; each command starts a login shell"
            ));
        }
        None
    }
}

/// Whether commands may get the `PATH` of the login shell.
fn allows_path(cfg: &Config) -> bool {
    let policy = cfg.shell_environment_policy.as_ref();
    let path = || OsString::from("PATH");
    !policy.is_some_and(|policy| policy.set.contains_key("PATH"))
        && filter_env_os([(path(), path())], policy, Path::new("")).contains_key(&path())
}

/// The value of `BASH_ENV` for the script `path`. Bash expands it as if it were in double quotes.
/// `None` if the path is not UTF-8.
fn bash_env(path: &Path) -> Option<String> {
    let mut value = String::new();
    for c in path.to_str()?.chars() {
        if matches!(c, '\\' | '$' | '`' | '"') {
            value.push('\\');
        }
        value.push(c);
    }
    Some(value)
}

struct Build {
    bash: PathBuf,
    env: BTreeMap<OsString, OsString>,
    keeps_path: bool,
    dir: PathBuf,
    shared: Arc<Shared>,
}

/// How a shell ended.
enum Ended {
    Itself(ExitStatus),
    /// It was killed: it took too long, or the session is over.
    Killed,
}

impl Build {
    fn run(&self) -> Outcome {
        let login = |problem: String| Outcome {
            kind: Kind::Login,
            problem: Some(format!("{problem}; each command starts a login shell")),
        };
        // `bash -lc` would not get to the command either.
        let without_dotfiles = |problem: String| Outcome {
            kind: Kind::Plain,
            problem: Some(format!("{problem}; commands run without them")),
        };
        let dump = match tempfile::NamedTempFile::new() {
            Ok(file) => file.into_temp_path(),
            Err(e) => return login(format!("cannot create a file for the shell snapshot: {e}")),
        };
        let Some(dump_path) = dump.to_str() else {
            return login("the path of the temporary folder is not UTF-8".to_string());
        };
        // An option that this system does not have leaves a line without a value.
        let limits: String = LIMITS
            .chars()
            .flat_map(|limit| ["S", "H"].map(|kind| format!("-{kind} -{limit}")))
            .map(|limit| {
                format!(
                    "builtin printf '%s ' 'ulimit {limit}'; \
                     builtin ulimit {limit} || builtin printf '\\n'; "
                )
            })
            .collect();
        // The dotfiles can print, set `noclobber`, and define functions with these names. The first
        // byte says that they are done. A `DEBUG` trap could print into the file. No subshell: bash
        // would turn some options off there.
        let command = format!(
            "builtin trap - DEBUG; {{ builtin printf '\\0'; \
             builtin declare -f; builtin printf '\\0'; \
             builtin alias -p; builtin printf '\\0'; \
             builtin shopt -p; builtin printf '\\0'; \
             builtin umask -p; builtin printf '\\0'; \
             {limits} builtin printf '\\0'; \
             builtin set +o; builtin printf '\\0'; \
             builtin printf '%s\\0' \"${{PATH+=$PATH}}\"; }} >| {}",
            shell_word(dump_path)
        );
        // Each command reads that file itself.
        let mut env = self.env.clone();
        env.remove(OsStr::new(BASH_ENV));
        let ended = match self.shell(&["-l", "-c", &command], &env) {
            Ok(ended) => ended,
            Err(e) => return login(format!("cannot start a login shell: {e}")),
        };
        let dumped = match std::fs::read(&dump) {
            Ok(dumped) => dumped,
            Err(e) => return login(format!("cannot read the shell snapshot: {e}")),
        };
        if dumped.is_empty() {
            return without_dotfiles(match ended {
                Ended::Itself(status) => {
                    format!("the dotfiles of bash end the login shell ({status})")
                }
                Ended::Killed => format!(
                    "the dotfiles of bash take more than {} seconds",
                    self.shared.limit.as_secs()
                ),
            });
        }
        let scripts = [true, false].map(|reads_bash_env| self.script(&dumped, reads_bash_env));
        let [Some(script), Some(checked)] = scripts else {
            return login("the snapshot of the login shell is not complete".to_string());
        };
        match self.verify(&checked) {
            Ok(Ended::Itself(status)) if status.code() == Some(VERIFIED) => Outcome {
                kind: Kind::Snapshot(script),
                problem: None,
            },
            Ok(Ended::Killed) => {
                login("bash takes too long to read the snapshot of the login shell".to_string())
            }
            Ok(_) => login("bash cannot read the snapshot of the login shell".to_string()),
            Err(e) => login(format!("cannot check the shell snapshot: {e}")),
        }
    }

    /// The script made of what the login shell printed. `None` if a part is missing. Without
    /// `reads_bash_env`, bash only parses the part that reads the file in `BASH_ENV`.
    fn script(&self, dumped: &[u8], reads_bash_env: bool) -> Option<Vec<u8>> {
        let parts: Vec<&[u8]> = dumped.split(|b| *b == 0).collect();
        let [
            _,
            functions,
            aliases,
            shopts,
            umask,
            limits,
            options,
            path,
            _,
        ] = parts[..]
        else {
            return None;
        };
        // Before the functions, because one can be called `alias`. The value of an alias can have
        // several lines, so `builtin` cannot be put before each. Bash
        // 3.2 prints one called `-` in a way that it cannot read, so that one is left out.
        let mut script = b"{\nbuiltin shopt -u expand_aliases\nbuiltin unset -f alias\n".to_vec();
        script.extend(aliases);
        for name in asking_aliases(aliases) {
            script.extend(format!("builtin unalias {name}\n").bytes());
        }
        script.extend(b"} 2>/dev/null\n");
        // Some functions can only be read with it. An option that is off comes later.
        script.extend(b"builtin shopt -s extglob\n");
        script.extend(functions);
        script.extend(b"\n{\n");
        script.extend(builtins_but(shopts, |line| {
            // The first two cannot be changed. Without the third, a line below could be read with an
            // alias in it. Turning off the others would set a variable.
            [" login_shell", " restricted_shell", " expand_aliases"]
                .iter()
                .any(|name| line.ends_with(name))
                || line.starts_with("shopt -u compat")
        }));
        script.extend(builtins_but(umask, |_| false));
        let limits = builtins_but(limits, |line| line.split_whitespace().count() < 4);
        script.extend(&limits);
        // As root, a soft limit can be over the hard one of `barehand`, which was only raised now.
        script.extend(&limits);
        // With `xtrace`, what follows would be printed if it were not in this block. Turning off
        // `posix` resets other options.
        script.extend(builtins_but(options, |line| line == "set +o posix"));
        if self.keeps_path {
            match path.strip_prefix(b"=") {
                Some(path) => {
                    script.extend(b"builtin export PATH=");
                    script.extend(quoted(path));
                }
                None => script.extend(b"builtin unset PATH"),
            }
            script.push(b'\n');
        }
        // The value that the policy leaves it.
        let bash_env = self.env.get(OsStr::new(BASH_ENV));
        match bash_env {
            Some(value) => {
                script.extend(b"builtin export BASH_ENV=");
                script.extend(quoted(value.as_encoded_bytes()));
            }
            None => script.extend(b"builtin unset BASH_ENV"),
        }
        script.extend(b"\n} 2>/dev/null\n");
        if let Some(value) = bash_env {
            // As bash does it: after the dotfiles, with the value expanded as in double quotes, and
            // without an error if there is no such file. `.` would look for a name without a
            // slash in `PATH`.
            let value = value.as_encoded_bytes();
            for part in [
                match reads_bash_env {
                    true => &b"if builtin test -r \""[..],
                    false => b"if builtin false && builtin test -r \"",
                },
                value,
                b"\"; then case \"",
                value,
                b"\" in */*) builtin . \"",
                value,
                b"\" ;; *) builtin . \"./",
                value,
                b"\" ;; esac; fi\n",
            ] {
                script.extend(part);
            }
        }
        // Off in shells that are not interactive.
        script.extend(b"{ builtin shopt -s expand_aliases; } 2>/dev/null\n");
        Some(script)
    }

    /// Has a plain shell read `script`, which does not read the file in `BASH_ENV`: what that does is
    /// only for commands. It ends with [`VERIFIED`] if it got to the end of that: `BASH_ENV` has
    /// changed, and the last line, which a syntax error in the one before would skip, has run.
    fn verify(&self, script: &[u8]) -> std::io::Result<Ended> {
        let mut file = tempfile::NamedTempFile::new()?;
        file.write_all(script)?;
        let value = bash_env(file.path())
            .ok_or_else(|| std::io::Error::other("the path of its file is not UTF-8"))?;
        let own = shell_word(&value);
        let mut env = self.env.clone();
        env.insert(BASH_ENV.into(), value.into());
        let command = format!(
            "if builtin test \"${{BASH_ENV-}}\" != {own} && builtin shopt -q expand_aliases; then builtin exit {VERIFIED}; fi; builtin exit 1"
        );
        self.shell(&["-c", &command], &env)
    }

    /// Runs bash until it ends or the time is over. Like the commands of the user, it has no
    /// terminal, so nothing in the dotfiles can use or wait for that.
    fn shell(&self, args: &[&str], env: &BTreeMap<OsString, OsString>) -> std::io::Result<Ended> {
        let mut cmd = Command::new(&self.bash);
        cmd.args(args)
            .current_dir(&self.dir)
            .env_clear()
            .envs(env)
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null());
        #[cfg(unix)]
        crate::bash::own_session(&mut cmd);
        let mut slot = running::Slot::take(&mut cmd)?;
        let deadline = Instant::now() + self.shared.limit;
        let mut child = {
            let mut running = lock(&self.shared.running);
            if running.dropped || running::is_ending() {
                return Ok(Ended::Killed);
            }
            let child = cmd.spawn()?;
            running.group = Some(ProcessGroupGuard::new(Some(child.id())));
            child
        };
        loop {
            {
                // Under the lock, so that nobody kills a group whose id is free again.
                let mut running = lock(&self.shared.running);
                if running::has_ended(&mut child)? {
                    // What the dotfiles left in the background goes on.
                    if let Some(group) = &mut running.group {
                        group.disarm();
                    }
                    running.group = None;
                    if !slot.release() {
                        return Ok(Ended::Killed);
                    }
                    let status = child.wait()?;
                    return Ok(match running.dropped {
                        true => Ended::Killed,
                        false => Ended::Itself(status),
                    });
                }
                if Instant::now() >= deadline {
                    running.kill();
                    if slot.release() {
                        let _ = child.kill();
                        let _ = child.wait();
                    }
                    return Ok(Ended::Killed);
                }
            }
            std::thread::sleep(TICK);
        }
    }
}

/// The commands in `text`, one per line, that `skip` does not return `true` for. They work also if
/// the user has functions with their names.
fn builtins_but(text: &[u8], skip: impl Fn(&str) -> bool) -> Vec<u8> {
    text.split_inclusive(|b| *b == b'\n')
        .filter(|line| !skip(String::from_utf8_lossy(line).trim_end()))
        .flat_map(|line| [b"builtin ", line].concat())
        .collect()
}

/// Which of `aliases` have a command ask before it replaces or deletes a file, such as
/// `alias rm='rm -i'`. Commands have no input, so it would do nothing, and `rm` even succeed.
fn asking_aliases(aliases: &[u8]) -> Vec<&'static str> {
    let aliases = String::from_utf8_lossy(aliases);
    let asks = |word: &str| {
        let word = word.trim_matches('\'');
        word.starts_with("--interactive")
            || (word.starts_with('-') && !word.starts_with("--") && word.contains(['i', 'I']))
    };
    ["cp", "ln", "mv", "rm"]
        .into_iter()
        .filter(|name| {
            let start = format!("alias {name}=");
            aliases
                .lines()
                .filter_map(|line| line.strip_prefix(&start))
                .any(|value| value.split_whitespace().any(asks))
        })
        .collect()
}

/// `value` as one word for a shell.
fn quoted(value: &[u8]) -> Vec<u8> {
    let mut word = vec![b'\''];
    for b in value {
        match b {
            b'\'' => word.extend(br"'\''"),
            b => word.push(*b),
        }
    }
    word.push(b'\'');
    word
}

/// What the end of the process needs to kill the login shells of all sessions. [`Drop`] of
/// [`LoginShell`] does not run if a signal ends the process at once.
///
/// It is in memory that a login shell shares until it becomes `bash`: the child itself notes its
/// group there, and only then looks whether the process is ending. So either the child sees that,
/// or [`stop_all`] sees the group, and nobody has to wait for a `spawn` that is under way.
///
/// A group that [`stop_all`] has seen must not get its id reused while it is still being killed. So
/// a shell is only waited for, which frees its id, after its slot was released and if the process
/// was not ending then: whoever reads the slots later does not see the group any more.
#[cfg(unix)]
mod running {
    use std::io::{Error, Result};
    use std::process::{Child, Command};
    use std::sync::OnceLock;
    use std::sync::atomic::{AtomicBool, AtomicI32, Ordering};

    /// More than one only while sessions are switched, or if a library has several.
    const SLOTS: usize = 256;

    /// In a slot that is taken, but has no group yet.
    const TAKEN: i32 = -1;

    /// Valid if all bytes are 0.
    struct Shared {
        ending: AtomicBool,
        /// The process groups of the shells that run; 0 in a free slot.
        groups: [AtomicI32; SLOTS],
    }

    /// `None` if there is no memory for it.
    static SHARED: OnceLock<Option<&'static Shared>> = OnceLock::new();

    fn map() -> Option<&'static Shared> {
        // SAFETY: a new mapping, which is never unmapped. It is zeroed, aligned to a page, and large
        // enough, and all its fields are atomics, so other processes may change them.
        unsafe {
            let memory = libc::mmap(
                std::ptr::null_mut(),
                size_of::<Shared>(),
                libc::PROT_READ | libc::PROT_WRITE,
                libc::MAP_SHARED | libc::MAP_ANON,
                -1,
                0,
            );
            (memory != libc::MAP_FAILED).then(|| &*memory.cast::<Shared>())
        }
    }

    /// The same as in [`Shared`], for when that is not there (yet).
    static ENDING: AtomicBool = AtomicBool::new(false);

    /// Call it before a login shell can start: [`stop_all`] cannot do this.
    pub(super) fn prepare() {
        SHARED.get_or_init(map);
    }

    fn shared() -> Option<&'static Shared> {
        SHARED.get().copied().flatten()
    }

    /// See [`super::stop_all`].
    pub(super) fn stop_all() {
        ENDING.store(true, Ordering::SeqCst);
        let Some(shared) = shared() else {
            return;
        };
        shared.ending.store(true, Ordering::SeqCst);
        kill_groups(&shared.groups.each_ref().map(|g| g.load(Ordering::SeqCst)));
    }

    /// How often, and how many milliseconds apart, [`kill_groups`] tries.
    const TRIES: usize = 10;
    const PAUSE_MS: libc::c_int = 1;

    /// Kills the process groups in `groups` that are more than 1. macOS signals the processes of a
    /// group one after the other, so it can miss one that the shell is just starting. So this tries
    /// again until nothing in them is left to signal, for about 10 ms at most. On Linux, that
    /// includes a dead shell that was not waited for yet, so there it often takes all that time.
    /// Async-signal-safe.
    pub(super) fn kill_groups(groups: &[libc::pid_t]) {
        for attempt in 0..TRIES {
            if attempt > 0 {
                // SAFETY: without descriptors, it only waits.
                unsafe { libc::poll(std::ptr::null_mut(), 0, PAUSE_MS) };
            }
            let mut alive = false;
            for group in groups.iter().filter(|group| **group > 1) {
                // SAFETY: a plain call. The group is that of a child that nobody waits for
                // meanwhile, so its id is not in use again.
                alive |= unsafe { libc::kill(-group, libc::SIGKILL) } == 0;
            }
            if !alive {
                return;
            }
        }
    }

    pub(super) fn is_ending() -> bool {
        ENDING.load(Ordering::SeqCst)
    }

    /// Whether `child` has ended. It still has to be waited for.
    pub(super) fn has_ended(child: &mut Child) -> Result<bool> {
        // SAFETY: `waitid` fills a zeroed `siginfo_t`. It leaves it that way if the child runs.
        unsafe {
            let mut info: libc::siginfo_t = std::mem::zeroed();
            let options = libc::WEXITED | libc::WNOHANG | libc::WNOWAIT;
            match libc::waitid(libc::P_PID, child.id() as libc::id_t, &mut info, options) {
                0 => Ok(info.si_signo != 0),
                _ => Err(Error::last_os_error()),
            }
        }
    }

    /// The place of one shell, until [`Slot::release`].
    pub(super) struct Slot(Option<&'static AtomicI32>);

    impl Slot {
        /// Has `cmd`, which leaves its process group before, note its group here. If the process is
        /// ending, the child ends before it becomes `cmd`. Fails if there is no place: [`stop_all`]
        /// could not kill the shell.
        pub(super) fn take(cmd: &mut Command) -> Result<Self> {
            use std::os::unix::process::CommandExt as _;
            let take = |slot: &&AtomicI32| {
                slot.compare_exchange(0, TAKEN, Ordering::SeqCst, Ordering::SeqCst)
                    .is_ok()
            };
            let shared = shared().ok_or_else(|| Error::other("no shared memory"))?;
            let slot = shared.groups.iter().find(take);
            let slot = slot.ok_or_else(|| Error::other("too many of them run"))?;
            let note = move || {
                // SAFETY: `getpid` is async-signal-safe.
                slot.store(unsafe { libc::getpid() }, Ordering::SeqCst);
                if shared.ending.load(Ordering::SeqCst) {
                    // Not an error, after which `spawn` would wait for the child.
                    // SAFETY: `_exit` is async-signal-safe.
                    unsafe { libc::_exit(1) };
                }
                Ok(())
            };
            // SAFETY: it only makes async-signal-safe calls, and does not allocate.
            unsafe { cmd.pre_exec(note) };
            Ok(Self(Some(slot)))
        }

        /// Call it before the shell is waited for. Returns whether that is allowed: not if the
        /// process is ending, because its group may be being killed.
        pub(super) fn release(&mut self) -> bool {
            if let Some(slot) = self.0.take() {
                slot.store(0, Ordering::SeqCst);
            }
            // After that, as [`stop_all`] does the two in the other order.
            !is_ending()
        }
    }

    impl Drop for Slot {
        fn drop(&mut self) {
            self.release();
        }
    }

    /// As if there were no memory. Only for a process that has no login shell yet.
    #[cfg(test)]
    pub(super) fn prepare_without_memory() {
        assert!(SHARED.set(None).is_ok());
    }
}

/// Without signals, the sessions are always dropped.
#[cfg(not(unix))]
mod running {
    use std::io::Result;
    use std::process::{Child, Command};

    pub(super) fn prepare() {}

    pub(super) fn is_ending() -> bool {
        false
    }

    pub(super) fn has_ended(child: &mut Child) -> Result<bool> {
        child.try_wait().map(|status| status.is_some())
    }

    pub(super) struct Slot;

    impl Slot {
        pub(super) fn take(_: &mut Command) -> Result<Self> {
            Ok(Self)
        }

        pub(super) fn release(&mut self) -> bool {
            true
        }
    }
}

/// Kills the login shells of all sessions, with the programs they wait for, and lets no other start.
/// Call it right before the process ends: it takes about 10 ms at most. Does not reach jobs
/// that got a process group of their own, because the dotfiles turned on job control (`set -m`).
/// Async-signal-safe.
#[cfg(unix)]
pub(crate) fn stop_all() {
    running::stop_all();
}

#[cfg(all(test, unix))]
#[path = "../tests/support/processes.rs"]
mod processes;

#[cfg(all(test, unix))]
mod tests {
    use super::*;
    use serde_json::{Value, json};

    /// A session whose commands have a home of their own.
    struct Env {
        /// With characters that mean something to bash, in the path of the snapshot too.
        root: tempfile::TempDir,
        cfg: Config,
        shell: LoginShell,
    }

    impl Env {
        fn new(profile: &str) -> Self {
            Self::with_policy(profile, json!({}))
        }

        fn with_policy(profile: &str, mut policy: Value) -> Self {
            let root = tempfile::Builder::new()
                .prefix("a $HOME `b` \"c\" \\d 'e'")
                .tempdir()
                .unwrap();
            std::fs::create_dir_all(root.path().join("session/.state")).unwrap();
            std::fs::write(root.path().join(".bash_profile"), profile).unwrap();
            policy["set"]["HOME"] = json!(root.path());
            let mut cfg = Config::defaults(false);
            cfg.workdir = root.path().to_path_buf();
            cfg.shell_environment_policy = Some(serde_json::from_value(policy).unwrap());
            Self {
                root,
                cfg,
                shell: LoginShell::new(),
            }
        }

        fn session(&self) -> PathBuf {
            self.root.path().join("session")
        }

        async fn startup(&self) -> Startup {
            self.shell.startup(&self.cfg, &self.session()).await
        }

        /// What `command` prints, on stderr too.
        async fn run(&self, command: &str) -> String {
            let startup = self.startup().await;
            let out = crate::bash::shell_command(command, &self.cfg, &self.session(), &startup)
                .output()
                .await
                .unwrap();
            [out.stdout, out.stderr]
                .map(|text| String::from_utf8(text).unwrap())
                .concat()
        }

        async fn has_snapshot(&self) -> bool {
            matches!(self.startup().await, Startup::Script(_))
                && self.shell.take_problem().is_none()
        }

        /// How often the dotfiles ran, if they start with [`COUNT`].
        fn runs(&self) -> usize {
            let count = std::fs::read_to_string(self.root.path().join("count"));
            count.unwrap_or_default().lines().count()
        }
    }

    const HANGS: &str = "sleep 100";

    const COUNT: &str = "echo >> \"$HOME/count\"\n";

    #[tokio::test]
    async fn commands_have_what_the_dotfiles_define_and_do_not_run_them() {
        let profile = r#"
            echo noise; echo noise >&2
            shopt -s extglob
            kind() { case $1 in +(a|b)) echo ab ;; *) cat <<E ;; esac
other $1
E
            }
            shopt -u extglob
            shopt -s nullglob
            alias rm='rm -i' mv='echo moving; mv'
            shopt() { echo not the builtin; }
            trap 'echo debug' DEBUG
            alias hi='echo "it'\''s me"' kind2=kind
            hi2() { echo not the alias; }
            alias hi2='echo the alias'
            printf() { echo mine; }
            exported() { echo in a child; }
            export -f exported
            set -o pipefail -o noclobber
            umask 027
            ulimit -n 99; ulimit -S -n 77
            export PATH="$PATH:/it's/added"
        "#;
        let env = Env::new(&format!("{COUNT}{profile}"));
        assert!(env.has_snapshot().await);
        // Without the option, the function can be read, but the pattern does not match.
        assert_eq!(env.run("kind ab").await, "other ab\n");
        assert_eq!(env.run("builtin shopt -s extglob; kind ab").await, "ab\n");
        assert_eq!(
            env.run("hi; kind2 a; hi2").await,
            "it's me\nother a\nthe alias\n"
        );
        assert_eq!(env.run("printf x; echo none*").await, "mine\n\n");
        assert_eq!(env.run("false | true; echo $?; umask").await, "1\n0027\n");
        assert_eq!(env.run("ulimit -S -n; ulimit -H -n").await, "77\n99\n");
        assert_eq!(
            env.run("builtin shopt -p extglob").await,
            "shopt -u extglob\n"
        );
        assert!(env.run("echo \"$PATH\"").await.ends_with(":/it's/added\n"));
        // `rm -i` would delete nothing, because nobody answers.
        let files = "touch f; mv f g; rm g; ls g 2>/dev/null; echo end";
        assert_eq!(env.run(files).await, "moving\nend\n");
        assert_eq!(env.run("bash -c exported").await, "in a child\n");
        assert_eq!(env.runs(), 1);
        // Errors name the same line as in a login shell.
        let bad = "true\nno-such-command";
        let session = env.session();
        let login = crate::bash::shell_command(bad, &env.cfg, &session, &Startup::Login);
        let login = { login }.output().await.unwrap();
        let error = env.run(bad).await;
        assert!(error.contains("no-such-command: "), "{error}");
        assert!(login.stderr.ends_with(error.as_bytes()), "{error}");
    }

    #[tokio::test]
    async fn strict_and_tracing_options_do_not_break_the_snapshot() {
        let env = Env::new("f() { echo f; }\nset -eux\n");
        assert!(env.has_snapshot().await);
        // Nothing of the snapshot is traced.
        assert_eq!(
            env.run("f; false; echo not reached").await,
            "f\n+ f\n+ echo f\n+ false\n"
        );
    }

    #[tokio::test]
    async fn no_variable_but_path_comes_from_the_dotfiles() {
        let profile = "export MY_TOKEN=secret OTHER=x BASH_ENV=/other PATH=\"$PATH:/added\"";
        let show = "echo \"[${MY_TOKEN-}${OTHER-}]\"; case $PATH in *:/added) echo added;; esac; \
                    echo \"${BASH_ENV-none}\"";
        let cases = [
            (json!({}), "[]\nadded\nnone\n"),
            (json!({"inherit": "core"}), "[]\nadded\nnone\n"),
            (json!({"inherit": "none"}), "[]\nnone\n"),
            (json!({"exclude": ["path"]}), "[]\nnone\n"),
            (json!({"set": {"PATH": "/bin"}}), "[]\nnone\n"),
            (
                json!({"set": {"BASH_ENV": "/it's $x"}}),
                "[]\nadded\n/it's $x\n",
            ),
        ];
        for (policy, expected) in cases {
            let env = Env::with_policy(profile, policy.clone());
            assert!(env.has_snapshot().await, "{policy}");
            assert_eq!(env.run(show).await, expected, "{policy}");
        }
        let env = Env::with_policy(profile, json!({"set": {"PATH": "/bin"}}));
        assert_eq!(env.run("echo $PATH").await, "/bin\n");
    }

    #[tokio::test]
    async fn commands_run_whatever_the_dotfiles_do() {
        let wait = Duration::from_secs(1);
        for (profile, problem) in [
            ("exit 3", Some("end the login shell")),
            (HANGS, Some("take more than 1 seconds")),
            ("echo noise; no-such-command; return 1", None),
            ("if", None),
        ] {
            let mut env = Env::new(&format!("{COUNT}{profile}"));
            // Others may need long only because the machine is busy.
            let hangs = profile == HANGS;
            if hangs {
                env.shell = LoginShell::with_limits(wait, LIMIT);
            }
            for _ in 0..2 {
                assert_eq!(env.run("echo ran").await, "ran\n", "{profile}");
            }
            assert_eq!(env.run("echo ${BASH_ENV-none}").await, "none\n");
            let told = env.shell.take_problem();
            assert_eq!(told.is_some(), problem.is_some(), "{profile}: {told:?}");
            assert!(told.unwrap_or_default().contains(problem.unwrap_or("")));
            assert_eq!(env.shell.take_problem(), None, "it is told once");
            // On a busy machine, bash may not have got there yet.
            assert!(env.runs() == 1 || hangs, "{profile}");
        }
    }

    #[tokio::test]
    async fn late_dotfiles_count_once_they_are_done() {
        let mut env = Env::new("while [ ! -e ~/go ]; do sleep 0.02; done; f() { echo f; }");
        env.shell = LoginShell::with_limits(Duration::from_millis(300), LIMIT);
        let command = "declare -F f || echo without";
        assert_eq!(env.run(command).await, "without\n");
        let told = env.shell.take_problem().unwrap();
        assert!(told.ends_with("until they are done"), "{told}");
        std::fs::write(env.root.path().join("go"), "").unwrap();
        env.shell.0.ended.cancelled().await;
        assert_eq!(env.run(command).await, "f\n");
        assert_eq!(env.shell.take_problem(), None);
    }

    #[tokio::test]
    async fn it_is_told_that_a_command_missed_the_dotfiles_also_if_they_are_done_before_it() {
        for (end, also) in [("", None), ("exit 3", Some("end the login shell"))] {
            let profile = format!("while [ ! -e ~/go ]; do sleep 0.02; done; {end}");
            let mut env = Env::new(&profile);
            env.shell = LoginShell::with_limits(Duration::from_millis(300), LIMIT);
            env.run("echo > ~/go").await;
            env.shell.0.ended.cancelled().await;
            let told = env.shell.take_problem().unwrap();
            assert!(told.contains("until they are done"), "{told}");
            assert_eq!(told.contains("; the dotfiles"), also.is_some(), "{told}");
            assert!(told.contains(also.unwrap_or_default()), "{told}");
        }
    }

    #[tokio::test]
    async fn functions_named_like_builtins_and_an_empty_path_are_taken_over() {
        let profile = "builtin alias hi='echo hi\nthere'; alias() { echo mine; }; export PATH=''";
        let env = Env::new(profile);
        assert!(env.has_snapshot().await);
        let shown = env.run("echo \"[$PATH]\"; alias").await;
        assert_eq!(shown, "[]\nmine\n");
        assert!(
            env.run("builtin alias hi")
                .await
                .starts_with("alias hi='echo hi\nthere'")
        );
        let env = Env::new("unset PATH");
        assert!(env.has_snapshot().await);
        assert_eq!(env.run("echo \"${PATH-unset}\"").await, "unset\n");
    }

    #[tokio::test]
    async fn each_command_reads_bash_env_after_the_dotfiles() {
        let env = Env::with_policy("export FROM=profile; f() { echo f; }", json!({}));
        let hook = env.root.path().join("hook");
        std::fs::write(
            &hook,
            "echo hook; export HOOKED=\"$(f)\"; f() { echo hooked; }",
        )
        .unwrap();
        let mut env = env;
        let policy = env.cfg.shell_environment_policy.as_mut().unwrap();
        // Bash expands the value.
        policy.set.insert(BASH_ENV.into(), "$HOME/hook".into());
        assert!(env.has_snapshot().await);
        for _ in 0..2 {
            let shown = env.run("echo \"$HOOKED\"; f; echo \"$BASH_ENV\"").await;
            assert_eq!(shown, "hook\nf\nhooked\n$HOME/hook\n");
        }
        std::fs::remove_file(hook).unwrap();
        assert_eq!(env.run("f").await, "f\n");
    }

    #[tokio::test]
    async fn bash_env_is_only_read_for_a_command() {
        let set = json!({"BASH_ENV": "$HOME/hook"});
        let env = Env::with_policy("", json!({"set": set}));
        std::fs::write(env.root.path().join("hook"), COUNT).unwrap();
        assert!(env.has_snapshot().await);
        assert_eq!(env.runs(), 0);
        for runs in 1..3 {
            env.run("true").await;
            assert_eq!(env.runs(), runs);
        }
        // The check still finds a value that the script cannot have.
        let set = json!({"BASH_ENV": "\""});
        let env = Env::with_policy("", json!({"set": set}));
        assert_eq!(env.startup().await, Startup::Login);
    }

    #[tokio::test]
    async fn a_bash_env_without_a_slash_is_not_looked_up_in_path() {
        // `PATH` has a program with that name.
        for value in ["env", "$NAME"] {
            let set = json!({"BASH_ENV": value, "NAME": "env"});
            let env = Env::with_policy("", json!({"set": set}));
            std::fs::write(env.root.path().join("env"), "echo hook").unwrap();
            let login =
                crate::bash::shell_command("echo ran", &env.cfg, &env.session(), &Startup::Login);
            let login = { login }.output().await.unwrap();
            assert_eq!(login.stdout, b"hook\nran\n", "{value}");
            assert!(env.has_snapshot().await);
            assert_eq!(env.run("echo ran").await, "hook\nran\n", "{value}");
        }
    }

    #[tokio::test]
    async fn a_command_without_the_dotfiles_has_the_bash_env_of_the_policy() {
        // Bash does not read that file then, so nothing could put the value back.
        for (set, expected) in [
            (json!({"POSIXLY_CORRECT": "1"}), "none\n"),
            (json!({"POSIXLY_CORRECT": "1", "BASH_ENV": "/x"}), "/x\n"),
        ] {
            // Such a shell does not read `.bash_profile`.
            let mut env = Env::with_policy("", json!({"set": set}));
            env.shell = LoginShell::with_limits(Duration::ZERO, LIMIT);
            assert_eq!(env.startup().await, Startup::Plain);
            assert_eq!(env.run("echo ${BASH_ENV-none}").await, expected);
        }
    }

    #[tokio::test]
    async fn the_dotfiles_run_in_the_working_directory_once_it_is_there() {
        let mut env = Env::new("export PATH=\"$PWD/bin:$PATH\"");
        env.cfg.workdir = env.root.path().canonicalize().unwrap().join("work");
        env.shell.start(&env.cfg, &env.session());
        // As a command does it.
        std::fs::create_dir(&env.cfg.workdir).unwrap();
        assert!(env.has_snapshot().await);
        let path = env.run("echo \"$PATH\"").await;
        assert!(
            path.starts_with(&format!("{}/bin:", env.cfg.workdir.display())),
            "{path}"
        );
    }

    #[tokio::test]
    async fn dotfiles_that_never_end_are_given_up() {
        let mut env = Env::new(HANGS);
        env.shell = LoginShell::with_limits(LIMIT, Duration::from_secs(1));
        assert_eq!(env.run("echo ran").await, "ran\n");
        let told = env.shell.take_problem().unwrap();
        assert!(
            told.ends_with("more than 1 seconds; commands run without them"),
            "{told}"
        );
    }

    #[tokio::test]
    async fn without_a_usable_snapshot_each_command_starts_a_login_shell() {
        // Bash does not read `BASH_ENV` then.
        let policy = json!({"set": {"POSIXLY_CORRECT": "1"}});
        let env = Env::with_policy("", policy);
        assert_eq!(env.startup().await, Startup::Login);
        assert_eq!(env.run("echo ran").await, "ran\n");
        let told = env.shell.take_problem().unwrap();
        assert!(told.contains("cannot read the snapshot"), "{told}");

        let env = Env::new("f() { echo f; }");
        std::fs::remove_dir(env.session().join(".state")).unwrap();
        assert_eq!(env.run("f").await, "f\n");
        let told = env.shell.take_problem().unwrap();
        assert!(told.contains("cannot save the shell snapshot"), "{told}");
        assert_eq!(env.run("f").await, "f\n");
        assert_eq!(env.shell.take_problem(), None, "it is told once");
    }

    #[tokio::test]
    async fn the_file_is_private_and_replaces_that_of_another_process() {
        use std::os::unix::fs::PermissionsExt;
        let env = Env::new("f() { echo new; }");
        let path = env.session().join(".state").join(FILE);
        std::fs::write(&path, "f() { echo old; }").unwrap();
        assert_eq!(env.run("f").await, "new\n");
        let mode = path.metadata().unwrap().permissions().mode();
        assert_eq!(mode & 0o777, 0o600);
        std::fs::remove_file(&path).unwrap();
        assert_eq!(env.run("f").await, "new\n");
    }

    #[tokio::test]
    async fn a_command_leaves_nothing_to_the_next() {
        let env = Env::new("f() { echo f; }");
        env.run("cd /; f() { echo changed; }; export X=1; alias f2=f; PATH=/none")
            .await;
        let work = env.root.path().canonicalize().unwrap();
        let shown = env
            .run("pwd -P; f; echo \"${X-unset}\"; alias; ls -d /")
            .await;
        assert_eq!(shown, format!("{}\nf\nunset\n/\n", work.display()));
    }

    #[tokio::test]
    async fn the_end_of_the_session_kills_the_login_shell() {
        let env = Env::new("echo $$ > \"$HOME/pid\"; sleep 60");
        env.shell.start(&env.cfg, &env.session());
        let deadline = Instant::now() + LIMIT;
        let pid = loop {
            let text = std::fs::read_to_string(env.root.path().join("pid")).unwrap_or_default();
            if let Ok(pid) = text.trim().parse::<libc::pid_t>() {
                break pid;
            }
            assert!(Instant::now() < deadline);
            tokio::time::sleep(TICK).await;
        };
        let Env { shell, root, .. } = env;
        let ended = shell.0.ended.clone();
        drop(shell);
        tokio::time::timeout(WAIT, ended.cancelled())
            .await
            .expect("it was not killed at once");
        // SAFETY: signal 0 only looks whether the process is there.
        assert_ne!(unsafe { libc::kill(pid, 0) }, 0);
        drop(root);
    }

    /// Ends in a process of its own, because no login shell can start there any more.
    #[test]
    fn the_end_of_the_process_also_stops_shells_that_are_just_starting() {
        const CHILD: &str = "BH_TEST_END_WITH_LOGIN_SHELLS";
        const SHELLS: usize = 20;
        /// After this delay, it also waits until all of them run the dotfiles.
        const ALL_RUN: u64 = 100;
        if let Some(delay) = std::env::var_os(CHILD) {
            let delay = delay.to_str().unwrap().parse().unwrap();
            let home = PathBuf::from(std::env::var_os("HOME").unwrap());
            let mut cfg = Config::defaults(false);
            cfg.workdir = home.clone();
            let shells: Vec<_> = (0..SHELLS).map(|_| LoginShell::new()).collect();
            shells.iter().for_each(|shell| shell.start(&cfg, &home));
            std::thread::sleep(Duration::from_millis(delay));
            let all_run = || {
                let pids = std::fs::read_to_string(home.join("pids")).unwrap_or_default();
                pids.lines().count() == SHELLS
            };
            let deadline = Instant::now() + LIMIT / 2;
            while delay == ALL_RUN && !all_run() {
                assert!(Instant::now() < deadline, "not all login shells started");
                std::thread::sleep(TICK);
            }
            stop_all();
            if delay == ALL_RUN {
                // Nobody waits for them, so that `stop_all` cannot hit another process.
                std::thread::sleep(10 * TICK);
                let pids = std::fs::read_to_string(home.join("pids")).unwrap();
                for pid in pids.lines().map(|pid| pid.parse().unwrap()) {
                    // SAFETY: `waitid` fills a zeroed `siginfo_t`, and leaves the child as it is.
                    let found = unsafe {
                        let mut info: libc::siginfo_t = std::mem::zeroed();
                        let options = libc::WEXITED | libc::WNOWAIT;
                        libc::waitid(libc::P_PID, pid, &mut info, options)
                    };
                    assert_eq!(found, 0, "the id of {pid} is free");
                }
            }
            let late = LoginShell::new();
            late.start(&cfg, &home);
            // Its thread got to where it would start the shell.
            let deadline = Instant::now() + WAIT;
            while !late.0.ended.is_cancelled() {
                assert!(
                    Instant::now() < deadline,
                    "a login shell started after the end"
                );
                std::thread::sleep(TICK);
            }
            // Nothing is dropped.
            std::process::exit(7);
        }
        let name =
            "login_shell::tests::the_end_of_the_process_also_stops_shells_that_are_just_starting";
        let homes: Vec<_> = [0, 1, 3, 10, 30, ALL_RUN]
            .map(|delay| {
                let home = tempfile::TempDir::new().unwrap();
                let profile = "echo $$ >> ~/pids; sleep 60";
                std::fs::write(home.path().join(".bash_profile"), profile).unwrap();
                let status = Command::new(std::env::current_exe().unwrap())
                    .args(["--exact", name])
                    .env(CHILD, delay.to_string())
                    .env("HOME", home.path())
                    .stdout(Stdio::null())
                    .status()
                    .unwrap();
                assert_eq!(status.code(), Some(7));
                home
            })
            .into();
        // Time for one that was missed to get to the dotfiles.
        std::thread::sleep(Duration::from_secs(1));
        for home in homes {
            let pids = std::fs::read_to_string(home.path().join("pids")).unwrap_or_default();
            // Also what they were just starting, which is in their process groups.
            let groups: Vec<i32> = pids.lines().map(|pid| pid.parse().unwrap()).collect();
            assert!(!processes::any_in_groups(&groups), "one still runs");
        }
    }

    /// Runs `body` in a process of its own, as the test `name` of this module.
    async fn in_own_process(name: &str, body: impl AsyncFnOnce()) {
        const CHILD: &str = "BH_TEST_LOGIN_SHELL_PROCESS";
        if std::env::var_os(CHILD).is_some() {
            body().await;
            std::process::exit(7);
        }
        let out = Command::new(std::env::current_exe().unwrap())
            .args(["--exact", &format!("login_shell::tests::{name}")])
            .env(CHILD, "1")
            .output()
            .unwrap();
        assert_eq!(out.status.code(), Some(7), "{out:?}");
    }

    #[tokio::test]
    async fn no_login_shell_starts_that_the_end_of_the_process_could_not_kill() {
        let name = "no_login_shell_starts_that_the_end_of_the_process_could_not_kill";
        in_own_process(name, async || {
            running::prepare_without_memory();
            let env = Env::new(COUNT);
            assert_eq!(env.startup().await, Startup::Login);
            let told = env.shell.take_problem().unwrap();
            assert!(told.contains("no shared memory"), "{told}");
            assert_eq!(env.runs(), 0);
        })
        .await;
    }

    /// A library can go on after `rpc::run` has returned.
    #[cfg(feature = "cli")]
    #[tokio::test]
    async fn login_shells_go_on_until_a_signal_really_ends_the_process() {
        let name = "login_shells_go_on_until_a_signal_really_ends_the_process";
        in_own_process(name, async || {
            let before = Env::new("while [ ! -e ~/go ]; do sleep 0.02; done; f() { echo f; }");
            before.shell.start(&before.cfg, &before.session());
            crate::cli::exit_on_signals();
            std::fs::write(before.root.path().join("go"), "").unwrap();
            let after = Env::new("f() { echo f; }");
            for env in [before, after] {
                assert!(env.has_snapshot().await);
                assert_eq!(env.run("f").await, "f\n");
            }
        })
        .await;
    }
}
