//! Single `bash` tool execution engine with process-group cleanup, file-backed stdio,
//! seeked header stripping, 4 MB body read cap, and UTF-8 char-safe middle truncation.

use std::collections::BTreeMap;
use std::ffi::{OsStr, OsString};
use std::fs::{File, OpenOptions};
use std::io::{Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::process::Stdio;
use std::time::{Duration, Instant};

use barehand_core::truncate::{split_halves_utf8, split_middle_utf8};
use serde_json::{Map, Value, json};
use thiserror::Error;
use tokio::process::Command;
use tokio_util::sync::CancellationToken;

use crate::config::{Config, HooksConfig};
use crate::hooks::HookRunner;
use crate::login_shell::{BASH_ENV, LoginShell, Startup};
use crate::shellenv::{filter_env_os, keep_home};

const MAX_READ_BODY_BYTES: u64 = 4_000_000;
const HALF_READ_BODY_BYTES: usize = 2_000_000;
const MIN_TIMEOUT_S: u64 = 1;
const MAX_TIMEOUT_S: u64 = 86_400;

#[derive(Debug, Error)]
pub enum BashError {
    #[error("command cancelled")]
    Cancelled,
    #[error("I/O error running bash command: {0}")]
    Io(#[from] std::io::Error),
}

/// Drop guard that sends `SIGKILL` to the child's process group (`-pid`) if the
/// owning future is dropped before `disarm()` is called.
#[derive(Debug)]
pub struct ProcessGroupGuard {
    pid: Option<u32>,
}

impl ProcessGroupGuard {
    pub fn new(pid: Option<u32>) -> Self {
        Self { pid }
    }

    pub fn kill_group(&self) {
        #[cfg(unix)]
        self.signal_group(libc::SIGKILL);
    }

    #[cfg(unix)]
    pub(crate) fn signal_group(&self, signal: libc::c_int) {
        if let Some(pid) = self.pid
            && pid > 1
            && let Ok(pgid) = libc::pid_t::try_from(pid)
        {
            // SAFETY: `pgid > 1` guarantees we never signal PID 0 or -1; the child
            // was spawned with [`own_group`] or [`own_session`], so `pgid` owns its process group.
            unsafe {
                libc::kill(-pgid, signal);
            }
        }
    }

    pub fn disarm(&mut self) {
        self.pid = None;
    }
}

impl Drop for ProcessGroupGuard {
    fn drop(&mut self) {
        self.kill_group();
    }
}

/// Has `cmd` run in a process group of its own.
#[cfg(unix)]
pub(crate) fn own_group(cmd: &mut std::process::Command) {
    // SAFETY: `setpgid` is async-signal-safe.
    leave_group(cmd, || unsafe { libc::setpgid(0, 0) });
}

/// Has `cmd` run in the process group `group`, which another child of this process leads.
#[cfg(all(unix, feature = "cli"))]
pub(crate) fn join_group(cmd: &mut std::process::Command, group: libc::pid_t) {
    // SAFETY: `setpgid` is async-signal-safe.
    leave_group(cmd, move || unsafe { libc::setpgid(0, group) });
}

/// Has `cmd` run in a session of its own, so also in a process group of its own, and without the
/// terminal.
#[cfg(unix)]
pub(crate) fn own_session(cmd: &mut std::process::Command) {
    // SAFETY: `setsid` is async-signal-safe.
    leave_group(cmd, || unsafe { libc::setsid() });
}

/// Has the child call `leave`, which only makes async-signal-safe calls, before it becomes `cmd`.
///
/// `CommandExt::process_group` alone is not safe. What stops this process, such as `Ctrl-Z` or
/// using the terminal from the background, stops its whole process group. That can still reach a
/// child that is just leaving the group and stop it afterwards. The shell continues only the group,
/// so the child would never become `cmd`, and `spawn`, which waits for that, would never return.
/// So these signals do nothing in the child until it calls `exec`, and not only until it has left:
/// macOS signals the processes of a group one after the other, so one can arrive a bit later. It can
/// even arrive during `exec`, which brings the default action back, or just after it. Then
/// [`continue_stopped`] continues the child. Only `SIGSTOP`, which `kill` can send, still stops it.
///
/// With `pre_exec`, the standard library starts `cmd` with `fork` and `exec` instead of the faster
/// `posix_spawn`, which cannot install a handler in the child.
#[cfg(unix)]
fn leave_group(
    cmd: &mut std::process::Command,
    leave: impl Fn() -> libc::c_int + Send + Sync + 'static,
) {
    use std::os::unix::process::CommandExt as _;
    extern "C" fn go_on(_: libc::c_int) {}
    let started = started_commands();
    let leave_unstopped = move || {
        // SAFETY: `signal`, `getpid`, and `write` are async-signal-safe, and the handler does
        // nothing. `started` stays open.
        unsafe {
            for sig in STOPS {
                // `cmd` gets the default action back, but would go on ignoring an ignored signal.
                let before = libc::signal(sig, go_on as *const () as libc::sighandler_t);
                if before == libc::SIG_IGN {
                    libc::signal(sig, before);
                }
            }
            if let Some(started) = started {
                let pid = libc::getpid();
                libc::write(started, (&raw const pid).cast(), size_of_val(&pid));
            }
        }
        match leave() {
            -1 => Err(std::io::Error::last_os_error()),
            _ => Ok(()),
        }
    };
    // SAFETY: it only makes async-signal-safe calls, and does not allocate.
    unsafe { cmd.pre_exec(leave_unstopped) };
}

/// What stops a process because of its terminal.
#[cfg(unix)]
const STOPS: [libc::c_int; 3] = [libc::SIGTSTP, libc::SIGTTIN, libc::SIGTTOU];

/// Where the children that [`leave_group`] prepares write their pids, for a thread that runs
/// [`continue_stopped`]. `None` if the system has no pipe or thread left.
#[cfg(unix)]
fn started_commands() -> Option<std::os::fd::RawFd> {
    use std::os::fd::AsRawFd as _;
    static STARTED: std::sync::OnceLock<Option<std::io::PipeWriter>> = std::sync::OnceLock::new();
    let writer = STARTED.get_or_init(|| {
        let (reader, writer) = std::io::pipe().ok()?;
        std::thread::Builder::new()
            .name("started-commands".into())
            .spawn(move || continue_stopped(reader))
            .ok()?;
        Some(writer)
    });
    writer.as_ref().map(|writer| writer.as_raw_fd())
}

/// Continues each child whose pid comes from `started` when one of [`STOPS`] stops it while it
/// starts. Such a signal is most likely for the group that it has left, and then nobody else would
/// continue it. If it is for the child itself, which uses the terminal from the background, the
/// child only stops a bit later.
///
/// If `barehand` is stopped too, so is this thread, and the child goes on when `barehand` does.
#[cfg(unix)]
fn continue_stopped(mut started: std::io::PipeReader) {
    use std::os::fd::AsRawFd as _;
    const TICK: Duration = Duration::from_millis(10);
    // Much longer than a signal is on its way. It starts before `exec`, whose end this thread does
    // not see: if `exec` takes longer than this, a stop that takes effect after it is missed.
    const WATCHED: Duration = Duration::from_secs(2);
    // When macOS also gets a `SIGCONT` for a child that does not count as stopped. A stop during
    // `exec` can leave it suspended even after it was continued, and only another one ends that.
    // They are few, because a command can have a handler for it.
    const AGAIN: [Duration; 5] = [
        Duration::from_millis(50),
        Duration::from_millis(200),
        Duration::from_millis(500),
        Duration::from_secs(1),
        WATCHED,
    ];
    let mut children: Vec<(libc::pid_t, Duration)> = Vec::new();
    let mut last = Instant::now();
    loop {
        let mut ready = libc::pollfd {
            fd: started.as_raw_fd(),
            events: libc::POLLIN,
            revents: 0,
        };
        let wait = match children.is_empty() {
            true => -1,
            false => TICK.as_millis() as libc::c_int,
        };
        // SAFETY: `ready` is one valid `pollfd`.
        let is_ready = unsafe { libc::poll(&raw mut ready, 1, wait) } > 0;
        // At most one tick, so that the time in which `barehand` is stopped does not count.
        let passed = last.elapsed().min(TICK);
        last = Instant::now();
        children.retain_mut(|(pid, age)| {
            let before = *age;
            *age += passed;
            let is_due = AGAIN.iter().any(|at| before < *at && *at <= *age);
            continue_child(*pid, cfg!(target_os = "macos") && is_due) && *age < WATCHED
        });
        if is_ready {
            let mut pid = [0; size_of::<libc::pid_t>()];
            if started.read_exact(&mut pid).is_err() {
                return;
            }
            children.push((libc::pid_t::from_ne_bytes(pid), Duration::ZERO));
        }
    }
}

/// Continues the child `pid` if one of [`STOPS`] has stopped it, and with `always` also if it does
/// not count as stopped, but not if `SIGSTOP` has stopped it. Returns whether it is still a child of
/// this process.
///
/// Just before the signal, another thread can wait for the child, which frees its pid, or a
/// `SIGSTOP` can arrive. That is very unlikely, and a stray `SIGCONT` does little harm.
#[cfg(unix)]
fn continue_child(pid: libc::pid_t, always: bool) -> bool {
    let Ok(id) = libc::id_t::try_from(pid) else {
        return false;
    };
    // `WNOWAIT` leaves the status to whoever waits for the child.
    let flags = libc::WSTOPPED | libc::WNOHANG | libc::WNOWAIT;
    // SAFETY: all zeros are a valid `siginfo_t`, which `waitid` fills in if the child is stopped.
    unsafe {
        let mut info: libc::siginfo_t = std::mem::zeroed();
        if libc::waitid(libc::P_PID, id, &raw mut info, flags) != 0 {
            return false;
        }
        let go_on = match info.si_pid() == pid {
            true => STOPS.contains(&info.si_status()),
            false => always,
        };
        if go_on {
            libc::kill(pid, libc::SIGCONT);
        }
    }
    true
}

fn is_executable_file(path: &Path) -> bool {
    let Ok(meta) = std::fs::metadata(path) else {
        return false;
    };
    if !meta.is_file() {
        return false;
    }
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        meta.permissions().mode() & 0o111 != 0
    }
    #[cfg(not(unix))]
    {
        true
    }
}

/// Searches `path_var` for executable `bin`, resolving relative or empty entries
/// against `parent_cwd` so the returned path is always absolute and cannot re-resolve
/// under a different `current_dir()`.
pub fn find_in_path_with_cwd(
    bin: &str,
    path_var: &OsStr,
    parent_cwd: Option<&Path>,
) -> Option<PathBuf> {
    for dir in std::env::split_paths(path_var) {
        let candidate = if dir.is_absolute() {
            dir.join(bin)
        } else if let Some(cwd) = parent_cwd
            && cwd.is_absolute()
        {
            cwd.join(&dir).join(bin)
        } else {
            continue;
        };
        if is_executable_file(&candidate) {
            return Some(candidate);
        }
    }
    None
}

fn find_in_parent_path(bin: &str) -> Option<PathBuf> {
    let path_var = std::env::var_os("PATH")?;
    let parent_cwd = std::env::current_dir().ok();
    find_in_path_with_cwd(bin, &path_var, parent_cwd.as_deref())
}

/// The environment of commands: what `shell_environment_policy` allows, and what `barehand` needs to
/// find this session and its settings.
pub(crate) fn shell_env(cfg: &Config, session_dir: &Path) -> BTreeMap<OsString, OsString> {
    let policy = cfg.shell_environment_policy.as_ref();
    let mut env = filter_env_os(std::env::vars_os(), policy, session_dir);
    let home = crate::agent::default_home();
    let home = match std::env::current_dir() {
        Ok(dir) => dir.join(home),
        Err(_) => home,
    };
    keep_home(&mut env, policy, &home);
    env
}

/// What starts this program in a command: its name, or its path if the shell would not find it, or
/// another version of it.
pub(crate) fn own_name(cfg: &Config) -> String {
    let env = shell_env(cfg, Path::new(""));
    let path = env.get(OsStr::new("PATH")).map(OsString::as_os_str);
    // On some systems it is as it was entered, such as `./barehand`.
    match std::env::current_exe().and_then(std::path::absolute) {
        Ok(exe) => name_of(&exe, path.unwrap_or_default()),
        Err(_) => OWN_NAME.to_string(),
    }
}

const OWN_NAME: &str = "barehand";

/// [`own_name`] of the program `exe` with `path` as the `PATH`.
fn name_of(exe: &Path, path: &OsStr) -> String {
    let real = exe.canonicalize().unwrap_or_else(|_| exe.to_path_buf());
    // Another program that uses this library cannot do what `barehand` can.
    let is_own = [exe, &real].map(|path| path.file_name() == Some(OWN_NAME.as_ref()));
    let Some(exe_path) = exe.to_str().filter(|_| is_own.contains(&true)) else {
        return OWN_NAME.to_string();
    };
    // A relative folder is another one after a `cd`.
    let found = std::env::split_paths(path)
        .take_while(|dir| dir.is_absolute())
        .map(|dir| dir.join(OWN_NAME))
        .find(|path| is_executable_file(path));
    match found.is_some_and(|found| found.canonicalize().is_ok_and(|found| found == real)) {
        true => OWN_NAME.to_string(),
        false => shell_word(exe_path),
    }
}

/// `text` as one word for a shell.
pub(crate) fn shell_word(text: &str) -> String {
    let is_plain = |c: char| c.is_ascii_alphanumeric() || "/._-+".contains(c);
    if text.chars().all(is_plain) {
        return text.to_string();
    }
    format!("'{}'", text.replace('\'', r"'\''"))
}

/// `command` for the shell, in the working directory, with the environment that
/// `shell_environment_policy` allows and no input.
pub(crate) fn shell_command(
    command: &str,
    cfg: &Config,
    session_dir: &Path,
    startup: &Startup,
) -> Command {
    let mut env = shell_env(cfg, session_dir);
    let (shell, shell_path, mut shell_flag) = detect_shell_resolved();
    if shell == "bash" && *startup != Startup::Login {
        shell_flag = "-c";
    }
    if let Startup::Script(script) = startup {
        env.insert(BASH_ENV.into(), script.into());
    }
    let mut cmd = Command::new(&shell_path);
    cmd.arg(shell_flag)
        .arg(command)
        .current_dir(&cfg.workdir)
        .env_clear()
        .envs(env)
        .stdin(Stdio::null());
    cmd
}

fn create_private_output_file(path: &Path) -> Result<File, std::io::Error> {
    let mut opts = OpenOptions::new();
    opts.create(true).write(true).truncate(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::{OpenOptionsExt, PermissionsExt};
        opts.mode(0o600);
        let file = opts.open(path)?;
        file.set_permissions(std::fs::Permissions::from_mode(0o600))?;
        Ok(file)
    }
    #[cfg(not(unix))]
    {
        opts.open(path)
    }
}

/// Resolves the shell executable against the parent `PATH` so child environment
/// policies (`inherit: "none"` or custom `set.PATH`) cannot break shell spawning.
///
/// Returns `(display_name, executable_path, flag)`.
pub fn detect_shell_resolved() -> (&'static str, PathBuf, &'static str) {
    if let Some(bash_path) = find_in_parent_path("bash") {
        return ("bash", bash_path, "-lc");
    }
    let sh_path = find_in_parent_path("sh")
        .or_else(|| {
            let fallback = PathBuf::from("/bin/sh");
            is_executable_file(&fallback).then_some(fallback)
        })
        .unwrap_or_else(|| PathBuf::from("sh"));
    ("sh", sh_path, "-c")
}

/// Detects `bash -lc` when `bash` is on `PATH`, falling back to `sh -c`.
pub fn detect_shell() -> (&'static str, &'static str) {
    let (name, _, flag) = detect_shell_resolved();
    (name, flag)
}

/// Builds the single `bash` function tool schema with exact deterministic key order.
///
/// Omits `description` from both `properties` and `required` when `include_description`
/// is false (headless runs).
pub fn bash_tool_schema(user: &str, include_description: bool) -> Value {
    let (shell_bin, shell_flag) = detect_shell();
    let shell_desc = format!("{shell_bin} {shell_flag}");
    let tool_desc = format!(
        "Run a bash command ({shell_desc}) as {user} in the workdir from config.json. Returns combined stdout+stderr and the exit code; the process group is killed after timeout_s seconds (default from config.json). For a job that should keep running, start it detached and log to a file: nohup CMD > LOG 2>&1 &  then read LOG later."
    );

    let mut properties = Map::new();
    properties.insert("command".to_string(), json!({ "type": "string" }));
    properties.insert(
        "timeout_s".to_string(),
        json!({ "type": "integer", "description": "seconds before the command is killed" }),
    );
    let mut required = vec![Value::String("command".to_string())];
    if include_description {
        properties.insert(
            "description".to_string(),
            json!({
                "type": "string",
                "description": "Short active-voice plain-language description of what this command does for the UI."
            }),
        );
        required.push(Value::String("description".to_string()));
    }

    let mut params = Map::new();
    params.insert("type".to_string(), Value::String("object".to_string()));
    params.insert("properties".to_string(), Value::Object(properties));
    params.insert("required".to_string(), Value::Array(required));
    params.insert("additionalProperties".to_string(), Value::Bool(false));

    let mut tool = Map::new();
    tool.insert("type".to_string(), Value::String("function".to_string()));
    tool.insert("name".to_string(), Value::String("bash".to_string()));
    tool.insert("description".to_string(), Value::String(tool_desc));
    tool.insert("parameters".to_string(), Value::Object(params));
    Value::Object(tool)
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BashArgs {
    pub command: String,
    pub timeout_s: u64,
    pub description: Option<String>,
}

/// Validates JSON arguments for `bash` without crashing the agent loop.
pub fn validate_bash_args(args: &Value, default_timeout_s: u64) -> Result<BashArgs, String> {
    let obj = args
        .as_object()
        .ok_or_else(|| "bash: invalid arguments: expected a JSON object".to_string())?;
    let command = obj
        .get("command")
        .and_then(Value::as_str)
        .ok_or_else(|| "bash: invalid arguments: missing string field `command`".to_string())?
        .to_string();

    let timeout_s = match obj.get("timeout_s") {
        None | Some(Value::Null) => default_timeout_s,
        Some(v) => {
            let parsed = v.as_i64().ok_or_else(|| {
                "bash: invalid arguments: `timeout_s` must be an integer between 1 and 86400"
                    .to_string()
            })?;
            if !(MIN_TIMEOUT_S as i64..=MAX_TIMEOUT_S as i64).contains(&parsed) {
                return Err(format!(
                    "bash: invalid arguments: `timeout_s` must be between {MIN_TIMEOUT_S} and {MAX_TIMEOUT_S}, got {parsed}"
                ));
            }
            parsed as u64
        }
    };

    let description = obj
        .get("description")
        .and_then(Value::as_str)
        .map(ToOwned::to_owned);

    Ok(BashArgs {
        command,
        timeout_s,
        description,
    })
}

#[derive(Debug, Clone)]
pub struct BashOutput {
    pub text: String,
    pub exit_code: Option<i32>,
    pub killed: bool,
    pub duration_s: f64,
    pub output_path: PathBuf,
    /// Whether the command started. Otherwise `text` says why not, and no output file was
    /// written.
    pub ran: bool,
}

pub struct BashExecutor<'a> {
    pub session_dir: &'a Path,
    pub cfg: &'a Config,
    pub hooks: &'a HooksConfig,
}

impl<'a> BashExecutor<'a> {
    pub fn new(session_dir: &'a Path, cfg: &'a Config) -> Self {
        Self {
            session_dir,
            cfg,
            hooks: &cfg.hooks,
        }
    }

    /// Executes one `bash` tool call (turn `turn`, call index `call_idx`). `Cancelled` means
    /// the command did not finish; a cancellation during `post_bash` still returns its output.
    pub async fn run(
        &self,
        args: &Value,
        turn: u64,
        call_idx: usize,
        cancel: &CancellationToken,
    ) -> Result<BashOutput, BashError> {
        self.run_with(None, args, turn, call_idx, cancel).await
    }

    /// [`Self::run`] with the snapshot of `login_shell`. Without one, the command starts a login
    /// shell of its own.
    pub(crate) async fn run_with(
        &self,
        login_shell: Option<&LoginShell>,
        args: &Value,
        turn: u64,
        call_idx: usize,
        cancel: &CancellationToken,
    ) -> Result<BashOutput, BashError> {
        if cancel.is_cancelled() {
            return Err(BashError::Cancelled);
        }

        let outputs_dir = self.session_dir.join("log").join("outputs");
        std::fs::create_dir_all(&outputs_dir)?;
        let outfile_path = outputs_dir.join(format!("t{turn:03}_c{call_idx}.txt"));

        let parsed = match validate_bash_args(args, self.cfg.bash_timeout_s) {
            Ok(a) => a,
            Err(msg) => {
                return Ok(BashOutput {
                    text: msg,
                    exit_code: None,
                    killed: false,
                    duration_s: 0.0,
                    output_path: outfile_path,
                    ran: false,
                });
            }
        };

        // Ensure workdir exists before running pre_bash hooks so hooks never fail on
        // a fresh nonexistent workdir.
        std::fs::create_dir_all(&self.cfg.workdir)?;

        // Run pre_bash hooks if configured
        if !self.hooks.pre_bash.is_empty() {
            let event = json!({
                "event": "pre_bash",
                "session": self.session_dir.to_string_lossy(),
                "cwd": self.cfg.workdir.to_string_lossy(),
                "command": parsed.command,
            });
            if let Err(blocked) =
                HookRunner::run_blocking(&self.hooks.pre_bash, &event, &self.cfg.workdir, cancel)
                    .await
            {
                if blocked.cancelled {
                    return Err(BashError::Cancelled);
                }
                return Ok(BashOutput {
                    text: format!("bash: blocked by hook: {}", blocked.message),
                    exit_code: None,
                    killed: false,
                    duration_s: 0.0,
                    output_path: outfile_path,
                    ran: false,
                });
            }
        }

        if cancel.is_cancelled() {
            return Err(BashError::Cancelled);
        }

        // Not a part of the time that the command has.
        let startup = match login_shell {
            Some(shell) => tokio::select! {
                biased;
                () = cancel.cancelled() => return Err(BashError::Cancelled),
                startup = shell.startup(self.cfg, self.session_dir) => startup,
            },
            None => Startup::Login,
        };

        let header = format!("$ {}\n", parsed.command);
        let mut outfile = create_private_output_file(&outfile_path)?;
        outfile.write_all(header.as_bytes())?;
        outfile.flush()?;
        let out_fd = outfile.try_clone()?;
        let err_fd = outfile.try_clone()?;
        drop(outfile);

        let mut cmd = shell_command(&parsed.command, self.cfg, self.session_dir, &startup);
        cmd.stdout(Stdio::from(out_fd)).stderr(Stdio::from(err_fd));
        #[cfg(unix)]
        own_group(cmd.as_std_mut());

        let start = Instant::now();
        let mut child = cmd.spawn()?;
        let mut pg_guard = ProcessGroupGuard::new(child.id());

        let timeout = Duration::from_secs(parsed.timeout_s);
        let (exit_code, killed) = tokio::select! {
            biased;
            () = cancel.cancelled() => {
                pg_guard.kill_group();
                let _ = child.wait().await;
                pg_guard.disarm();
                return Err(BashError::Cancelled);
            }
            status_res = child.wait() => {
                pg_guard.disarm();
                let status = status_res?;
                (status.code(), false)
            }
            () = tokio::time::sleep(timeout) => {
                pg_guard.kill_group();
                let _ = child.wait().await;
                pg_guard.disarm();
                (None, true)
            }
        };

        let duration_s = start.elapsed().as_secs_f64();
        let body = read_and_truncate_output(
            &outfile_path,
            header.len() as u64,
            self.cfg.tool_output_max_chars,
        )?;

        let trailer = if killed {
            format!("[killed after {}s timeout]", parsed.timeout_s)
        } else {
            format!("[exit {}, {:.1}s]", exit_code.unwrap_or(-1), duration_s)
        };

        let text = with_trailer(&body, &trailer);

        // Run observational post_bash hooks (never failing the turn)
        if !self.hooks.post_bash.is_empty() {
            let event = json!({
                "event": "post_bash",
                "session": self.session_dir.to_string_lossy(),
                "cwd": self.cfg.workdir.to_string_lossy(),
                "command": parsed.command,
                "exit_code": exit_code,
                "killed": killed,
                "duration_s": duration_s,
            });
            HookRunner::run_observational(&self.hooks.post_bash, &event, &self.cfg.workdir, cancel)
                .await;
        }

        // Also when a hook was cancelled: the command itself finished.
        Ok(BashOutput {
            text,
            exit_code,
            killed,
            duration_s,
            output_path: outfile_path,
            ran: true,
        })
    }
}

/// The output of a command, and a last line that says how it ended.
pub(crate) fn with_trailer(body: &str, trailer: &str) -> String {
    let newline = if body.is_empty() || body.ends_with('\n') {
        ""
    } else {
        "\n"
    };
    format!("{body}{newline}{trailer}")
}

/// Seeks directly past `header_len` bytes, enforces the 4 MB body read cap,
/// lossy-decodes UTF-8, and applies UTF-8 char-safe middle truncation.
pub fn read_and_truncate_output(
    outfile_path: &Path,
    header_len: u64,
    max_chars: usize,
) -> Result<String, std::io::Error> {
    let mut reader = File::open(outfile_path)?;
    let file_len = reader.metadata()?.len();
    let seek_pos = header_len.min(file_len);
    let body_len = file_len.saturating_sub(seek_pos);

    if body_len > MAX_READ_BODY_BYTES {
        reader.seek(SeekFrom::Start(seek_pos))?;
        let mut head_buf = vec![0u8; HALF_READ_BODY_BYTES];
        reader.read_exact(&mut head_buf)?;

        let tail_offset = file_len.saturating_sub(HALF_READ_BODY_BYTES as u64);
        reader.seek(SeekFrom::Start(tail_offset))?;
        let mut tail_buf = vec![0u8; HALF_READ_BODY_BYTES];
        reader.read_exact(&mut tail_buf)?;

        let head_decoded = String::from_utf8_lossy(&head_buf);
        let tail_decoded = String::from_utf8_lossy(&tail_buf);
        let omitted_bytes = body_len - MAX_READ_BODY_BYTES;
        let (head, tail, removed_chars) =
            split_halves_utf8(&head_decoded, &tail_decoded, max_chars);

        let marker = format!(
            "\n…[{removed_chars} chars truncated, {omitted_bytes} bytes skipped on read; full output: {}]…\n",
            outfile_path.display()
        );
        let mut out = String::with_capacity(head.len() + marker.len() + tail.len());
        out.push_str(head);
        out.push_str(&marker);
        out.push_str(tail);
        return Ok(out);
    }

    reader.seek(SeekFrom::Start(seek_pos))?;
    let mut buf = Vec::with_capacity(body_len as usize);
    reader.take(body_len).read_to_end(&mut buf)?;
    let decoded = String::from_utf8_lossy(&buf).into_owned();

    let (head, tail, removed_chars) = split_middle_utf8(&decoded, max_chars);
    if removed_chars == 0 {
        return Ok(decoded);
    }

    let marker = format!(
        "\n…[{removed_chars} chars truncated; full output: {}]…\n",
        outfile_path.display()
    );
    let mut out = String::with_capacity(head.len() + marker.len() + tail.len());
    out.push_str(head);
    out.push_str(&marker);
    out.push_str(tail);
    Ok(out)
}

#[cfg(all(test, unix, feature = "cli"))]
mod tests {
    use super::*;

    /// Each signal arrives when the child has left the group, but is not the command yet.
    /// In a session of its own, the kernel drops it then, also without the protection.
    #[test]
    fn a_late_stop_does_nothing_until_the_command_runs() {
        use std::os::unix::process::CommandExt as _;
        let starts = [
            ("group", own_group as fn(&mut std::process::Command)),
            ("session", own_session),
        ];
        for (kind, start) in starts {
            for stop in [libc::SIGTSTP, libc::SIGTTIN, libc::SIGTTOU] {
                let mut cmd = std::process::Command::new("true");
                start(&mut cmd);
                let (mut child, to_parent) = std::io::pipe().unwrap();
                let (parent, mut to_child) = std::io::pipe().unwrap();
                let wait_for_stop = move || {
                    // SAFETY: `getpid` is async-signal-safe.
                    let pid = unsafe { libc::getpid() };
                    (&to_parent).write_all(&pid.to_ne_bytes())?;
                    (&parent).read_exact(&mut [0])
                };
                // SAFETY: the closure only calls `getpid`, `write`, and `read`, and does not
                // allocate. It runs after the one that `start` has added.
                unsafe { cmd.pre_exec(wait_for_stop) };
                let (done, is_done) = std::sync::mpsc::channel::<()>();
                // On a thread, because `status` only returns when the child is the command.
                let sender = std::thread::spawn(move || {
                    let mut pid = [0; 4];
                    child.read_exact(&mut pid).unwrap();
                    let signal = |sig| {
                        // SAFETY: `status` still waits for the child, so the pid is its own.
                        unsafe { libc::kill(libc::pid_t::from_ne_bytes(pid), sig) }
                    };
                    signal(stop);
                    to_child.write_all(&[0]).unwrap();
                    let waited = is_done.recv_timeout(Duration::from_secs(30));
                    if waited == Err(std::sync::mpsc::RecvTimeoutError::Timeout) {
                        signal(libc::SIGKILL);
                    }
                });
                let status = cmd.status().unwrap();
                drop(done);
                sender.join().unwrap();
                assert!(status.success(), "signal {stop}, own {kind}: {status}");
            }
        }
    }

    /// Like a stop of the group of `barehand` that arrives when the command already runs.
    #[test]
    fn a_stop_that_arrives_after_the_start_does_not_last() {
        let status_after = |stop, limit| {
            let mut cmd = std::process::Command::new("sleep");
            cmd.arg("0.2");
            own_group(&mut cmd);
            let mut child = cmd.spawn().unwrap();
            // SAFETY: our own child, which was not waited for yet.
            unsafe { libc::kill(child.id() as libc::pid_t, stop) };
            let deadline = Instant::now() + limit;
            while Instant::now() < deadline {
                if let Some(status) = child.try_wait().unwrap() {
                    return Some(status);
                }
                std::thread::sleep(Duration::from_millis(5));
            }
            child.kill().unwrap();
            child.wait().unwrap();
            None
        };
        for stop in STOPS {
            let status = status_after(stop, Duration::from_secs(30));
            assert!(status.is_some_and(|s| s.success()), "signal {stop}");
        }
        // Nobody sends this one because of the terminal.
        assert_eq!(status_after(libc::SIGSTOP, Duration::from_secs(1)), None);
    }

    /// Other commands that start all the time do not delay the `SIGCONT` for a child that does not
    /// count as stopped.
    #[cfg(target_os = "macos")]
    #[test]
    fn a_burst_of_starts_does_not_delay_the_extra_signals() {
        let mut cmd = std::process::Command::new("sh");
        cmd.args(["-c", "trap 'exit 7' CONT; while :; do sleep 0.01; done"]);
        own_group(&mut cmd);
        let mut child = cmd.spawn().unwrap();
        let started = started_commands().unwrap();
        // The last of them comes after two seconds.
        let deadline = Instant::now() + Duration::from_secs(6);
        let status = loop {
            if let Some(status) = child.try_wait().unwrap() {
                break Some(status);
            }
            if Instant::now() > deadline {
                child.kill().unwrap();
                child.wait().unwrap();
                break None;
            }
            // No child has this pid, so it is dropped at once.
            let pid: libc::pid_t = 0;
            // SAFETY: `started` stays open, and `pid` is as long as it says.
            unsafe { libc::write(started, (&raw const pid).cast(), size_of_val(&pid)) };
            std::thread::sleep(Duration::from_millis(1));
        };
        assert_eq!(status.and_then(|s| s.code()), Some(7));
    }

    /// Starts commands in a process of its own, whose group is stopped and continued again and
    /// again, as a shell does with a job.
    #[test]
    fn a_stop_while_a_command_starts_does_not_block_it() {
        use std::os::unix::process::CommandExt as _;
        const CHILD: &str = "BH_TEST_STOPS_DURING_START";
        // With `CommandExt::process_group`, one of about 20 gets stuck. With a bare `setsid`, macOS
        // stops one now and then, and Linux none.
        const COMMANDS: usize = 300;
        if std::env::var_os(CHILD).is_some() {
            for i in 0..COMMANDS {
                let mut cmd = std::process::Command::new("true");
                match i % 2 {
                    0 => own_group(&mut cmd),
                    _ => own_session(&mut cmd),
                }
                assert!(cmd.status().unwrap().success());
            }
            println!("all have run");
            return;
        }
        let name = "bash::tests::a_stop_while_a_command_starts_does_not_block_it";
        let mut job = std::process::Command::new(std::env::current_exe().unwrap())
            .args(["--exact", name, "--nocapture"])
            .env(CHILD, "1")
            .process_group(0)
            .stdout(Stdio::piped())
            .spawn()
            .unwrap();
        let group = -(job.id() as libc::pid_t);
        let deadline = Instant::now() + Duration::from_secs(60);
        while job.try_wait().unwrap().is_none() {
            // SAFETY: the group of our own child, which was not waited for yet.
            unsafe {
                if Instant::now() > deadline {
                    kill_with_commands(&mut job);
                    panic!("a command got stuck, or this machine is very slow");
                }
                libc::kill(group, libc::SIGTSTP);
                std::thread::sleep(Duration::from_micros(300));
                libc::kill(group, libc::SIGCONT);
            }
            std::thread::sleep(Duration::from_micros(700));
        }
        let out = job.wait_with_output().unwrap();
        assert!(out.status.success(), "{out:?}");
        assert!(String::from_utf8_lossy(&out.stdout).contains("all have run"));
    }

    /// Kills `job` and the command it is starting. macOS would keep one that is stopped in a session
    /// of its own forever.
    fn kill_with_commands(job: &mut std::process::Child) {
        let id = job.id() as libc::pid_t;
        // Then it starts no more commands, and does not wait for those that end.
        // SAFETY: our own child, which was not waited for yet.
        unsafe { libc::kill(id, libc::SIGSTOP) };
        let list = std::process::Command::new("ps")
            .args(["-A", "-o", "pid=", "-o", "ppid="])
            .output();
        let list = list.map(|l| l.stdout).unwrap_or_default();
        for line in String::from_utf8_lossy(&list).lines() {
            let ids: Vec<libc::pid_t> = line.split_whitespace().flat_map(str::parse).collect();
            if let [pid, parent] = ids[..]
                && parent == id
            {
                // SAFETY: `job` cannot wait for its child now, so the pid is still its own.
                unsafe { libc::kill(pid, libc::SIGKILL) };
            }
        }
        job.kill().unwrap();
        job.wait().unwrap();
    }

    #[test]
    fn a_command_that_the_shell_would_not_find_is_named_by_its_path() {
        use std::os::unix::fs::{PermissionsExt, symlink};
        let root = tempfile::TempDir::new().unwrap();
        let folder = |name: &str| {
            let dir = root.path().join(name);
            std::fs::create_dir_all(&dir).unwrap();
            dir
        };
        let program = |dir: &Path, name: &str| {
            let path = dir.join(name);
            std::fs::write(&path, "x").unwrap();
            std::fs::set_permissions(&path, std::fs::Permissions::from_mode(0o755)).unwrap();
            path
        };
        let (own, linked, other, empty) = (
            folder("own"),
            folder("linked"),
            folder("another version"),
            folder("empty"),
        );
        let exe = program(&own, OWN_NAME);
        symlink(&exe, linked.join(OWN_NAME)).unwrap();
        let quoted = program(&other, OWN_NAME);
        let path = |dirs: &[&Path]| std::env::join_paths(dirs).unwrap();

        for dirs in [
            &[&*empty, &*own][..],
            &[&linked, &other],
            &[&own, Path::new(".")],
        ] {
            assert_eq!(name_of(&exe, &path(dirs)), "barehand", "{dirs:?}");
        }
        for dirs in [
            &[&*empty][..],
            &[&other, &own],
            &[Path::new("."), &own],
            &[],
        ] {
            assert_eq!(
                name_of(&exe, &path(dirs)),
                exe.to_str().unwrap(),
                "{dirs:?}"
            );
        }
        let short = empty.join("bh");
        symlink(&exe, &short).unwrap();
        assert_eq!(name_of(&short, &path(&[&empty])), short.to_str().unwrap());
        assert_eq!(name_of(&short, &path(&[&own])), "barehand");
        let shown = name_of(&quoted, &path(&[&own]));
        assert_eq!(shown, format!("'{}'", quoted.display()));
        // A program that uses the library.
        assert_eq!(name_of(&program(&own, "app"), &path(&[&empty])), "barehand");
    }
}
