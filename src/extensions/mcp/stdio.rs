//! A server that is a program: started for one call, spoken to over its stdin and stdout, and ended.
//!
//! `bash` ends a command at its timeout or `Ctrl-C` with `SIGKILL`, which this process cannot act
//! on, and which must not leave the server behind. So the server runs in the process group of a
//! second process, [`watch`], which only waits until this one is gone and then ends the group. A
//! program that puts itself into a session of its own is not covered, unless it is the server and
//! this process can end it.

use std::collections::{BTreeMap, VecDeque};
use std::ffi::{OsStr, OsString};
use std::path::PathBuf;
use std::process::Stdio as Io;
use std::sync::{Arc, Mutex, PoisonError};
use std::time::Duration;

use serde_json::Value;
use tokio::io::{AsyncBufReadExt as _, AsyncReadExt as _, AsyncWriteExt as _, BufReader};
use tokio::process::{Child, ChildStderr, ChildStdout, Command};
use tokio::sync::mpsc::{Sender, channel};
use tokio::time::{sleep, timeout};

use super::MAX_MESSAGE_BYTES;
use super::client::{Failure, Incoming, reply};
use crate::bash::{ProcessGroupGuard, find_in_path_with_cwd, join_group, own_group};
use crate::shellenv::CORE_ENV_KEYS;

/// Hidden (not in `--help`): the binary runs [`watch`] when this is its first argument.
pub const WATCH_ARG: &str = "__mcp-watch";

/// How long a server may take to end after its stdin was closed, and again after `SIGTERM`.
const GRACE: Duration = Duration::from_secs(1);

/// How long to wait for the exit status and the last output of a server that has closed its stdout,
/// and for more output of one that has ended.
const LAST_WORDS: Duration = Duration::from_millis(500);

/// How much of the end of a server's stderr is kept.
const MAX_LOG_BYTES: usize = 64 * 1024;

/// How many messages can wait until the server reads them. After that, it is not read from either.
const MAX_UNREAD: usize = 256;

pub(super) struct Stdio {
    /// To the server's stdin, which is closed when this is gone and everything is written.
    lines: Option<Sender<Vec<u8>>>,
    stdout: BufReader<ChildStdout>,
    /// The start of a line whose end has not come yet.
    partial: Vec<u8>,
    /// Received, but not looked at yet.
    waiting: VecDeque<Incoming>,
    log: Arc<Mutex<Log>>,
    log_reader: tokio::task::JoinHandle<()>,
    server: Child,
    /// Its stdin closes when this process ends in any way. Not reaped before the group has been
    /// ended, so that the number of the group stays taken.
    watcher: Child,
    group: ProcessGroupGuard,
}

/// The end of what the server wrote to its stderr.
#[derive(Default)]
struct Log {
    bytes: Vec<u8>,
    cut: bool,
}

impl Stdio {
    /// Starts `command`. Besides `env`, it gets only the variables every program needs, so that it
    /// has no credential that would not be recognized in its output.
    pub(super) fn start(
        command: &str,
        args: &[String],
        env: &BTreeMap<String, String>,
    ) -> Result<Self, String> {
        let path = std::env::var_os("PATH").map(|path| absolute_only(&path));
        let program = find_program(command, env.get("PATH").map(OsStr::new).or(path.as_deref()))
            .ok_or(format!(
                "cannot run {command:?}: no absolute folder of PATH has such a program"
            ))?;
        let watcher = std::env::current_exe().and_then(|barehand| {
            let mut watcher = Command::new(barehand);
            watcher
                .arg(WATCH_ARG)
                .stdin(Io::piped())
                .stdout(Io::null())
                .stderr(Io::null());
            own_group(watcher.as_std_mut());
            watcher.spawn()
        });
        let watcher = watcher.map_err(|e| format!("cannot run barehand to watch it: {e}"))?;
        let group = ProcessGroupGuard::new(watcher.id());
        let leader = watcher
            .id()
            .and_then(|pid| i32::try_from(pid).ok())
            .ok_or("the process that watches it has ended")?;
        let inherited = CORE_ENV_KEYS
            .iter()
            .filter_map(|key| Some((key, std::env::var_os(key)?)));
        let mut server = Command::new(program);
        server
            .args(args)
            .env_clear()
            .envs(inherited)
            .envs(path.map(|path| ("PATH", path)))
            .envs(env)
            .stdin(Io::piped())
            .stdout(Io::piped())
            .stderr(Io::piped());
        join_group(server.as_std_mut(), leader);
        let mut server = server
            .spawn()
            .map_err(|e| format!("cannot run {command:?}: {e}"))?;
        let (Some(mut stdin), Some(stdout), Some(stderr)) = (
            server.stdin.take(),
            server.stdout.take(),
            server.stderr.take(),
        ) else {
            unreachable!("all three are piped");
        };
        let (lines, mut to_write) = channel::<Vec<u8>>(MAX_UNREAD);
        // Apart from reading, so that neither side can wait for the other one to read.
        tokio::spawn(async move {
            while let Some(line) = to_write.recv().await {
                // The server has ended or closed it, which reading notices.
                if stdin.write_all(&line).await.is_err() {
                    break;
                }
            }
        });
        let log = Arc::new(Mutex::new(Log::default()));
        let log_reader = tokio::spawn(read_log(stderr, log.clone()));
        Ok(Self {
            lines: Some(lines),
            stdout: BufReader::new(stdout),
            partial: Vec::new(),
            waiting: VecDeque::new(),
            log,
            log_reader,
            server,
            watcher,
            group,
        })
    }

    pub(super) async fn send(&self, message: &Value) {
        if let Some(lines) = &self.lines {
            // JSON has no newline outside of strings, and escapes those inside.
            let _ = lines.send(format!("{message}\n").into_bytes()).await;
        }
    }

    /// Whether the server has ended by itself.
    pub(super) fn has_ended(&mut self) -> bool {
        matches!(self.server.try_wait(), Ok(Some(_)))
    }

    /// Waits for the answer to one of the requests `ids`, and says which one it is. `Err` if there
    /// will be none. Can be cancelled and called again.
    pub(super) async fn answer(
        &mut self,
        ids: &[u64],
    ) -> Result<(u64, Result<Value, Failure>), Failure> {
        loop {
            let Some(message) = self.waiting.pop_front() else {
                let line = self.read_line().await?;
                if !line.trim_ascii().is_empty() {
                    self.waiting.extend(Incoming::parse(&line)?);
                }
                continue;
            };
            match message {
                Incoming::Answer { id, outcome } => {
                    let of = ids.iter().find(|wanted| id.as_u64() == Some(**wanted));
                    match (of, &outcome) {
                        (Some(id), _) => return Ok((*id, outcome)),
                        // It could not tell what it is an answer to.
                        (None, Err(_)) if id.is_null() => return Err(outcome.unwrap_err()),
                        _ => {}
                    }
                }
                Incoming::Request { id, method } => self.send(&reply(&id, &method)).await,
                Incoming::Notification => {}
            }
        }
    }

    /// The next line from the server, without its end.
    async fn read_line(&mut self) -> Result<Vec<u8>, Failure> {
        let Self { stdout, server, .. } = self;
        loop {
            // A program that it has started can keep its stdout open.
            let ended = async {
                let _ = server.wait().await;
                sleep(LAST_WORDS).await;
            };
            let read = tokio::select! {
                biased;
                read = stdout.fill_buf() => read,
                () = ended => Ok(&[][..]),
            };
            let read = read.map_err(|e| Failure::Lost(format!("cannot be read from: {e}")))?;
            if read.is_empty() {
                if !self.partial.is_empty() {
                    return Ok(std::mem::take(&mut self.partial));
                }
                return Err(self.closed().await);
            }
            let end = read.iter().position(|b| *b == b'\n');
            self.partial
                .extend_from_slice(&read[..end.unwrap_or(read.len())]);
            let used = end.map_or(read.len(), |at| at + 1);
            stdout.consume(used);
            if self.partial.len() > MAX_MESSAGE_BYTES {
                return Err(Failure::Lost("sent a message of over 64 MB".into()));
            }
            if end.is_some() {
                return Ok(std::mem::take(&mut self.partial));
            }
        }
    }

    /// Says how the server ended, which has closed its stdout.
    async fn closed(&mut self) -> Failure {
        let status = timeout(LAST_WORDS, self.server.wait()).await;
        let _ = timeout(LAST_WORDS, &mut self.log_reader).await;
        Failure::Lost(match status {
            Ok(Ok(status)) => format!("ended without an answer ({status})"),
            _ => "closed its output without an answer".into(),
        })
    }

    /// The end of what the server wrote to its stderr so far.
    pub(super) fn stderr(&self) -> String {
        let log = self.log.lock().unwrap_or_else(PoisonError::into_inner);
        let text = String::from_utf8_lossy(&log.bytes);
        match text.split_once('\n') {
            // The rest of a line could start in the middle of a credential.
            Some((_, whole)) if log.cut => whole.to_string(),
            None if log.cut => String::new(),
            _ => text.into_owned(),
        }
    }

    /// Ends the server and all it has started: asks first, by closing its stdin and with `SIGTERM`.
    /// Can be called again if it was cancelled.
    pub(super) async fn end(&mut self) {
        self.lines = None;
        if timeout(GRACE, self.server.wait()).await.is_err() {
            self.group.signal_group(libc::SIGTERM);
            let _ = timeout(GRACE, self.server.wait()).await;
        }
        self.group.kill_group();
        // It may have left the group.
        let _ = self.server.start_kill();
        let _ = timeout(GRACE, self.server.wait()).await;
        let _ = self.watcher.wait().await;
        self.group.disarm();
    }
}

/// The entries of `path` that do not depend on the current directory, which can be a project.
fn absolute_only(path: &OsStr) -> OsString {
    let dirs = std::env::split_paths(path).filter(|dir| dir.is_absolute());
    std::env::join_paths(dirs).expect("they were joined before")
}

/// The file of the program `command`. A name is only looked up in the absolute entries of `path`.
fn find_program(command: &str, path: Option<&OsStr>) -> Option<PathBuf> {
    if command.contains('/') {
        return Some(command.into());
    }
    find_in_path_with_cwd(command, path.unwrap_or(OsStr::new("/usr/bin:/bin")), None)
}

async fn read_log(mut stderr: ChildStderr, log: Arc<Mutex<Log>>) {
    let mut chunk = [0; 8 * 1024];
    while let Ok(count @ 1..) = stderr.read(&mut chunk).await {
        let mut log = log.lock().unwrap_or_else(PoisonError::into_inner);
        log.bytes.extend_from_slice(&chunk[..count]);
        let over = log.bytes.len().saturating_sub(MAX_LOG_BYTES);
        if over > 0 {
            log.bytes.drain(..over);
            log.cut = true;
        }
    }
}

/// Waits until the process that started this one has ended, however that happened, and then ends the
/// own process group, which has the MCP server. Returns the exit code.
pub fn watch() -> i32 {
    for signal in [libc::SIGINT, libc::SIGTERM, libc::SIGHUP] {
        // SAFETY: ignores the signal, without a handler.
        unsafe { libc::signal(signal, libc::SIG_IGN) };
    }
    let _ = std::io::copy(&mut std::io::stdin().lock(), &mut std::io::sink());
    // SAFETY: these only read the numbers of this process.
    if unsafe { libc::getpgrp() != libc::getpid() } {
        // Somebody else started it, and the group is theirs.
        return 1;
    }
    // SAFETY: 0 is the own process group, which this process leads.
    unsafe { libc::kill(0, libc::SIGTERM) };
    std::thread::sleep(GRACE);
    // SAFETY: as above. This process is in the group too.
    unsafe { libc::kill(0, libc::SIGKILL) };
    0
}
