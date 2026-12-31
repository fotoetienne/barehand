//! A snapshot of the login shell, so that not every command has to run the user's dotfiles, which
//! can take seconds.
//!
//! `bash -l` runs once per session, in the background. Its functions, aliases, options, umask, and
//! `PATH` go into a script that the plain `bash -c` of each command reads first. No other variable
//! does: `shell_environment_policy` may have removed it.
//!
//! The script is passed in `BASH_ENV`, so the command itself is not changed, and the line numbers in
//! its error messages are right. The script gives `BASH_ENV` back the value it had.

use std::collections::BTreeMap;
use std::ffi::{OsStr, OsString};
use std::io::Write as _;
use std::path::{Path, PathBuf};
use std::process::{Command, ExitStatus, Stdio};
use std::sync::{Arc, Mutex, MutexGuard, Once, OnceLock, PoisonError};
use std::time::{Duration, Instant};

use tokio_util::sync::CancellationToken;

use crate::bash::{ProcessGroupGuard, detect_shell_resolved, shell_env, shell_word};
use crate::config::Config;
use crate::shellenv::filter_env_os;

/// How long the dotfiles can take. Commands wait at most until then.
const LIMIT: Duration = Duration::from_secs(10);

/// How often the end of the login shell is looked for.
const TICK: Duration = Duration::from_millis(10);

/// In `.state/`.
const FILE: &str = "shell_snapshot.sh";

const BASH_ENV: &str = "BASH_ENV";

/// The exit code of a shell that has read the whole script.
const VERIFIED: i32 = 42;

/// How a command is to be started.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum Startup {
    /// With the dotfiles (`bash -lc`).
    Login,
    /// With this script, by a plain `bash -c`.
    Script(PathBuf),
}

/// What came of the login shell.
struct Outcome {
    /// `None` if commands have to use `bash -lc`.
    script: Option<Vec<u8>>,
    /// Why this is not a snapshot of the login shell.
    problem: Option<String>,
}

/// The login shell of one session. Dropping it kills the shell if it still runs.
pub(crate) struct LoginShell(Arc<Shared>);

struct Shared {
    started: Once,
    outcome: OnceLock<Outcome>,
    /// Cancelled when the thread is done, also without an outcome.
    ended: CancellationToken,
    running: Mutex<Running>,
    /// Of this process: an older file may be a snapshot of older dotfiles.
    written: Mutex<Option<PathBuf>>,
    /// The problem to report, until that is done.
    unreported: Mutex<Option<String>>,
}

/// The shell that runs now, if any.
#[derive(Default)]
struct Running {
    group: Option<ProcessGroupGuard>,
    /// The session is over, so no other shell may start.
    dropped: bool,
}

fn lock<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    mutex.lock().unwrap_or_else(PoisonError::into_inner)
}

impl Drop for LoginShell {
    fn drop(&mut self) {
        let mut running = lock(&self.0.running);
        running.dropped = true;
        running.group = None;
    }
}

impl LoginShell {
    pub fn new() -> Self {
        Self(Arc::new(Shared {
            started: Once::new(),
            outcome: OnceLock::new(),
            ended: CancellationToken::new(),
            running: Mutex::default(),
            written: Mutex::default(),
            unreported: Mutex::default(),
        }))
    }

    /// Starts to take the snapshot, on a thread of its own, unless that was done before.
    pub fn start(&self, cfg: &Config, session_dir: &Path) {
        self.start_within(cfg, session_dir, LIMIT);
    }

    fn start_within(&self, cfg: &Config, session_dir: &Path, limit: Duration) {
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
                // Not created for this: a session that is only opened leaves nothing behind.
                dir: match cfg.workdir.is_dir() {
                    true => cfg.workdir.clone(),
                    false => PathBuf::from("/"),
                },
                limit,
                deadline: Instant::now() + limit,
                shared: self.0.clone(),
            };
            let _ = std::thread::Builder::new()
                .name("login shell".into())
                .spawn(move || {
                    let _ended = ended;
                    let outcome = build.run();
                    lock(&build.shared.unreported).clone_from(&outcome.problem);
                    let _ = build.shared.outcome.set(outcome);
                });
        });
    }

    /// How to start a command in the session. Waits for the snapshot. `session_dir` is on disk.
    pub async fn startup(&self, cfg: &Config, session_dir: &Path) -> Startup {
        self.start(cfg, session_dir);
        self.0.ended.cancelled().await;
        let outcome = self.0.outcome.get();
        let Some(script) = outcome.and_then(|o| o.script.as_ref()) else {
            return Startup::Login;
        };
        match self.write(script, &session_dir.join(".state")) {
            Ok(path) => Startup::Script(path),
            Err(e) => {
                *lock(&self.0.unreported) = Some(format!("cannot save the shell snapshot: {e}"));
                Startup::Login
            }
        }
    }

    /// Why commands do not run with a snapshot, once.
    pub fn take_problem(&self) -> Option<String> {
        lock(&self.0.unreported).take()
    }

    /// Writes the script to `dir`, if this process did not do that yet or it is gone.
    fn write(&self, script: &[u8], dir: &Path) -> std::io::Result<PathBuf> {
        let path = dir.join(FILE);
        let mut written = lock(&self.0.written);
        if written.as_ref() != Some(&path) || !path.is_file() {
            // Not synced: the next process writes it again.
            let mut file = tempfile::NamedTempFile::new_in(dir)?;
            file.write_all(script)?;
            file.persist(&path)?;
            *written = Some(path.clone());
        }
        Ok(path)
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

/// Has the plain `bash -c` that `env` is for read the script `path`. `false` if that cannot be done.
pub(crate) fn use_script(env: &mut BTreeMap<OsString, OsString>, path: &Path) -> bool {
    let value = bash_env(path);
    let is_some = value.is_some();
    env.extend(value.map(|value| (BASH_ENV.into(), value.into())));
    is_some
}

struct Build {
    bash: PathBuf,
    env: BTreeMap<OsString, OsString>,
    keeps_path: bool,
    dir: PathBuf,
    limit: Duration,
    deadline: Instant,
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
            script: None,
            problem: Some(format!("{problem}; each command starts a login shell")),
        };
        // `bash -lc` would not get to the command either.
        let without_dotfiles = |problem: String| Outcome {
            script: Some(self.restore_bash_env()),
            problem: Some(format!("{problem}; commands run without them")),
        };
        let dump = match tempfile::NamedTempFile::new() {
            Ok(file) => file.into_temp_path(),
            Err(e) => return login(format!("cannot create a file for the shell snapshot: {e}")),
        };
        let Some(dump_path) = dump.to_str() else {
            return login("the path of the temporary folder is not UTF-8".to_string());
        };
        // The dotfiles can print, set `noclobber`, and define functions with these names. The first
        // byte says that they are done. No subshell: bash would turn some options off there.
        let command = format!(
            "{{ builtin printf '\\0'; \
             builtin declare -f; builtin printf '\\0'; \
             builtin alias -p; builtin printf '\\0'; \
             builtin shopt -p; builtin printf '\\0'; \
             builtin umask -p; builtin printf '\\0'; \
             builtin set +o; builtin printf '\\0'; \
             builtin printf '%s\\0' \"${{PATH-}}\"; }} >| {}",
            shell_word(dump_path)
        );
        let ended = match self.shell(&["-l", "-c", &command], &self.env) {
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
                    self.limit.as_secs()
                ),
            });
        }
        let Some(script) = self.script(&dumped) else {
            return login("the snapshot of the login shell is not complete".to_string());
        };
        match self.verify(&script) {
            Ok(true) => Outcome {
                script: Some(script),
                problem: None,
            },
            Ok(false) => login("bash cannot read the snapshot of the login shell".to_string()),
            Err(e) => login(format!("cannot check the shell snapshot: {e}")),
        }
    }

    /// The script made of what the login shell printed. `None` if a part is missing.
    fn script(&self, dumped: &[u8]) -> Option<Vec<u8>> {
        let parts: Vec<&[u8]> = dumped.split(|b| *b == 0).collect();
        let [_, functions, aliases, shopts, umask, options, path, _] = parts[..] else {
            return None;
        };
        let mut script = Vec::new();
        // Some functions can only be read with it. An option that is off comes later.
        script.extend(b"builtin shopt -s extglob\n");
        script.extend(functions);
        script.extend(b"\n{\n");
        script.extend(aliases);
        script.extend(lines_but(shopts, |line| {
            // The first two cannot be changed. Without the third, a line below could be read with an
            // alias in it. Turning off the others would set a variable.
            [" login_shell", " restricted_shell", " expand_aliases"]
                .iter()
                .any(|name| line.ends_with(name))
                || line.starts_with("shopt -u compat")
        }));
        script.extend(umask);
        // With `xtrace`, what follows would be printed if it were not in this block. Turning off
        // `posix` resets other options.
        script.extend(lines_but(options, |line| line == "set +o posix"));
        if self.keeps_path && !path.is_empty() {
            script.extend(b"export PATH=");
            script.extend(quoted(path));
            script.push(b'\n');
        }
        // Off in shells that are not interactive.
        script.extend(b"shopt -s expand_aliases\n");
        script.extend(self.restore_bash_env());
        script.extend(b"} 2>/dev/null\n");
        Some(script)
    }

    /// Gives `BASH_ENV` the value that the policy leaves it. A login shell does not read that file,
    /// but the scripts that a command starts do.
    fn restore_bash_env(&self) -> Vec<u8> {
        match self.env.get(OsStr::new(BASH_ENV)) {
            Some(value) => {
                let mut line = b"export BASH_ENV=".to_vec();
                line.extend(quoted(value.as_encoded_bytes()));
                line.push(b'\n');
                line
            }
            None => b"unset BASH_ENV\n".to_vec(),
        }
    }

    /// Whether a plain shell reads `script` to its end, where `BASH_ENV` changes.
    fn verify(&self, script: &[u8]) -> std::io::Result<bool> {
        let mut file = tempfile::NamedTempFile::new()?;
        file.write_all(script)?;
        let mut env = self.env.clone();
        if !use_script(&mut env, file.path()) {
            return Ok(false);
        }
        let own = env[OsStr::new(BASH_ENV)].to_string_lossy();
        let command = format!(
            "if builtin test \"${{BASH_ENV-}}\" != {}; then builtin exit {VERIFIED}; fi; builtin exit 1",
            shell_word(&own)
        );
        let ended = self.shell(&["-c", &command], &env)?;
        Ok(matches!(ended, Ended::Itself(status) if status.code() == Some(VERIFIED)))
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
        let mut child = {
            let mut running = lock(&self.shared.running);
            if running.dropped {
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
                if let Some(status) = child.try_wait()? {
                    // What the dotfiles left in the background goes on.
                    if let Some(group) = &mut running.group {
                        group.disarm();
                    }
                    running.group = None;
                    return Ok(match running.dropped {
                        true => Ended::Killed,
                        false => Ended::Itself(status),
                    });
                }
                if Instant::now() >= self.deadline {
                    // Kills it.
                    running.group = None;
                    let _ = child.kill();
                    let _ = child.wait();
                    return Ok(Ended::Killed);
                }
            }
            std::thread::sleep(TICK);
        }
    }
}

/// The lines of `text` that `skip` does not return `true` for.
fn lines_but(text: &[u8], skip: impl Fn(&str) -> bool) -> Vec<u8> {
    text.split_inclusive(|b| *b == b'\n')
        .filter(|line| !skip(String::from_utf8_lossy(line).trim_end()))
        .flatten()
        .copied()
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
            alias hi='echo "it'\''s me"' kind2=kind
            hi2() { echo not the alias; }
            alias hi2='echo the alias'
            printf() { echo mine; }
            set -o pipefail -o noclobber
            umask 027
            export PATH="$PATH:/it's/added"
        "#;
        let env = Env::new(&format!("{COUNT}{profile}"));
        assert!(env.has_snapshot().await);
        // Without the option, the function can be read, but the pattern does not match.
        assert_eq!(env.run("kind ab").await, "other ab\n");
        assert_eq!(env.run("shopt -s extglob; kind ab").await, "ab\n");
        assert_eq!(
            env.run("hi; kind2 a; hi2").await,
            "it's me\nother a\nthe alias\n"
        );
        assert_eq!(env.run("printf x; echo none*").await, "mine\n\n");
        assert_eq!(env.run("false | true; echo $?; umask").await, "1\n0027\n");
        assert_eq!(env.run("shopt extglob").await, "extglob        \toff\n");
        assert!(env.run("echo \"$PATH\"").await.ends_with(":/it's/added\n"));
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
            ("sleep 60", Some("take more than 1 seconds")),
            ("echo noise; no-such-command; return 1", None),
            ("if", None),
        ] {
            let env = Env::new(&format!("{COUNT}{profile}"));
            // Others may need long only because the machine is busy.
            let limit = if profile == "sleep 60" { wait } else { LIMIT };
            env.shell.start_within(&env.cfg, &env.session(), limit);
            for _ in 0..2 {
                assert_eq!(env.run("echo ran").await, "ran\n", "{profile}");
            }
            assert_eq!(env.run("echo ${BASH_ENV-none}").await, "none\n");
            let told = env.shell.take_problem();
            assert_eq!(told.is_some(), problem.is_some(), "{profile}: {told:?}");
            assert!(told.unwrap_or_default().contains(problem.unwrap_or("")));
            assert_eq!(env.shell.take_problem(), None, "it is told once");
            assert_eq!(env.runs(), 1, "{profile}");
        }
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
        tokio::time::timeout(LIMIT / 2, ended.cancelled())
            .await
            .expect("it was not killed at once");
        // SAFETY: signal 0 only looks whether the process is there.
        assert_ne!(unsafe { libc::kill(pid, 0) }, 0);
        drop(root);
    }
}
