//! Phase 8: the prompt editor (`src/input.rs`) driven through the real binary on a
//! pseudo-terminal: multiline input, history, signals, and the terminal state afterwards.
#![cfg(unix)]

#[path = "support/mock_server.rs"]
mod mock_server;

use std::io::{Read, Write};
use std::num::NonZeroU16;
use std::os::fd::{AsRawFd, FromRawFd, OwnedFd};
use std::os::unix::fs::{OpenOptionsExt, PermissionsExt};
use std::os::unix::process::CommandExt;
use std::path::PathBuf;
use std::process::{Child, Command};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, OnceLock};
use std::time::{Duration, Instant};

use mock_server::{MockServer, Reply};
use regex::Regex;
use serde_json::{Value, json};
use tempfile::TempDir;
use unicode_width::UnicodeWidthStr;

const CTRL_C: &str = "\x03";
const CTRL_D: &str = "\x04";
const CTRL_L: &str = "\x0c";
const CTRL_R: &str = "\x12";
const UP: &str = "\x1b[A";
const PASTE_ON: &str = "\x1b[?2004h";
const PASTE_OFF: &str = "\x1b[?2004l";
/// Turn the kitty keyboard protocol on and off.
const KEYBOARD_ON: &str = "\x1b[>1u";
const KEYBOARD_OFF: &str = "\x1b[<1u";
const CURSOR_ON: &str = "\x1b[?25h";
/// The label of the prompt during a turn: the spinner, the phase, the time, and the queue.
const TURN_LABEL: &str = "([⠋⠙⠹⠸⠼⠴⠦⠧⠇⠏] )?(working|waiting for model|thinking|writing|running|retrying) \
                     ([0-9]+h [0-9]+m|([0-9]+m )?[0-9]+s)( \\| [0-9]+ queued)?";
/// The label between turns when every call had one input token, as in most tests.
const SMALL_LABEL: &str = "1 | <$0.01";
/// The pipe in the folder of an [`Env`] that stands for the certificates of the system.
const CERTIFICATES: &str = "certificates";
const COLUMNS: u16 = 80;
const ROWS: u16 = 24;

fn label() -> &'static Regex {
    static REGEX: OnceLock<Regex> = OnceLock::new();
    REGEX.get_or_init(|| Regex::new(&format!("{TURN_LABEL}$")).unwrap())
}

fn has_label(text: &str) -> bool {
    static REGEX: OnceLock<Regex> = OnceLock::new();
    let anywhere = REGEX.get_or_init(|| Regex::new(TURN_LABEL).unwrap());
    anywhere.is_match(text)
}

/// `line` as [`working`] gives it if it ends with the label of a turn, up to the last column.
fn without_time(line: &str, columns: u16) -> String {
    match label().captures(line) {
        Some(found) if line.width() == usize::from(columns) => {
            let queued = found.get(5).map_or("", |m| m.as_str());
            let text = &line[..found.get(0).unwrap().start()];
            working_at(text.trim_end(), &format!("{}{queued}", &found[2]), columns)
        }
        _ => line.to_string(),
    }
}

/// `line` without [`SMALL_LABEL`] at its end.
fn without_small_label(line: &str) -> &str {
    match line.strip_suffix(SMALL_LABEL) {
        Some(text) if text.ends_with(' ') => text.trim_end(),
        _ => line,
    }
}

fn completed(output: Value) -> Reply {
    completed_with(1, output)
}

fn completed_with(input_tokens: u64, output: Value) -> Reply {
    let data = json!({"type": "response.completed", "response": {
        "id": "r", "status": "completed", "model": "gpt-5.4", "output": output,
        "usage": {"input_tokens": input_tokens, "output_tokens": 1},
    }});
    Reply::sse_bytes(format!("event: response.completed\ndata: {data}\n\n").as_bytes())
}

fn say(text: &str) -> Reply {
    say_with(1, text)
}

/// A reply to a request that had `input_tokens`.
fn say_with(input_tokens: u64, text: &str) -> Reply {
    completed_with(
        input_tokens,
        json!([{"type": "message", "role": "assistant", "status": "completed",
                "content": [{"type": "output_text", "text": text}]}]),
    )
}

fn sleep_call() -> Reply {
    completed(
        json!([{"type": "function_call", "status": "completed", "call_id": "c1",
                      "name": "bash", "arguments": json!({"command": "sleep 60"}).to_string()}]),
    )
}

struct Env {
    root: TempDir,
    server: MockServer,
    /// Its terminals support the kitty keyboard protocol.
    keyboard: bool,
}

impl Env {
    /// `extra` goes into the user's `config.json`. The work folder is trusted.
    async fn new(replies: Vec<Reply>, extra: Value) -> Self {
        let env = Self {
            root: TempDir::new().unwrap(),
            server: MockServer::start(replies).await,
            keyboard: false,
        };
        std::fs::create_dir_all(env.path("work")).unwrap();
        std::fs::create_dir_all(env.path("home")).unwrap();
        let work = std::fs::canonicalize(env.path("work")).unwrap();
        let mut cfg = json!({
            "request_max_retries": 0,
            "stream_max_retries": 0,
            "unbounded_connection_retries": false,
            "projects": { work.to_string_lossy(): true },
        });
        for (k, v) in extra.as_object().unwrap() {
            cfg[k] = v.clone();
        }
        std::fs::write(env.path("home/config.json"), cfg.to_string()).unwrap();
        env
    }

    /// Like [`Env::new`], with terminals that support the kitty keyboard protocol.
    async fn with_keyboard(replies: Vec<Reply>, extra: Value) -> Self {
        let mut env = Self::new(replies, extra).await;
        env.keyboard = true;
        env
    }

    fn path(&self, name: &str) -> PathBuf {
        self.root.path().join(name)
    }

    fn read(&self, name: &str) -> String {
        std::fs::read_to_string(self.path(name)).unwrap_or_default()
    }

    /// Starts `barehand` on a new terminal, under a shell that records the terminal settings
    /// before and after it, its pid, and its exit code.
    fn spawn(&self) -> Term {
        self.spawn_as(r#"run "$@"; code=$?"#)
    }

    /// Like [`Env::spawn`], with the shell commands that call `run "$@"` and set `code`.
    fn spawn_as(&self, run: &str) -> Term {
        self.spawn_on(run, true)
    }

    /// Like [`Env::spawn_as`]. Without `controlling`, the terminal is not the session's
    /// controlling terminal, so it has no job control and sends no signals.
    fn spawn_on(&self, run: &str, controlling: bool) -> Term {
        for name in ["pid", "before", "after", "code"] {
            let _ = std::fs::remove_file(self.path(name));
        }
        let (mut master, mut slave) = (0, 0);
        let mut size = libc::winsize {
            ws_row: ROWS,
            ws_col: COLUMNS,
            ws_xpixel: 0,
            ws_ypixel: 0,
        };
        // SAFETY: openpty fills both fds; the name and termios pointers may be null.
        let ok = unsafe {
            libc::openpty(
                &mut master,
                &mut slave,
                std::ptr::null_mut(),
                std::ptr::null_mut(),
                // `*const` on Linux, `*mut` on macOS.
                &raw mut size,
            )
        };
        assert_eq!(ok, 0);
        // SAFETY: both fds were just opened and belong to nobody else. Children must not keep
        // the master open.
        let (master, slave) = unsafe {
            libc::fcntl(master, libc::F_SETFD, libc::FD_CLOEXEC);
            (OwnedFd::from_raw_fd(master), OwnedFd::from_raw_fd(slave))
        };
        // `trap` keeps the shell alive on Ctrl-C without changing what its child does.
        let script = format!(
            r#"trap : INT; stty -a > "$OUT/before"
            run() {{ sh -c 'echo $$ > "$OUT/pid.tmp"; mv "$OUT/pid.tmp" "$OUT/pid"; exec "$@"' sh "$@"; }}
            {run}
            stty -a > "$OUT/after"; echo $code > "$OUT/code""#
        );
        let mut cmd = Command::new("sh");
        // Only an interactive shell notices that a job stopped.
        let flags = if run.contains("%1") { "-ic" } else { "-c" };
        cmd.args([flags, &script, "sh", env!("CARGO_BIN_EXE_barehand")])
            .args(["--api-base", &self.server.api_base()])
            .args(["--api-key-env", "BH_TEST_API_KEY"])
            .current_dir(self.path("work"))
            .env("OUT", self.root.path())
            .env("TERM", "xterm-256color")
            .env("BAREHAND_HOME", self.path("home"))
            .env("HOME", self.path("user"))
            .env("BH_TEST_API_KEY", "sk-test")
            .env_remove("BAREHAND_SESSION")
            // Tests of plain output set it themselves.
            .env_remove("NO_COLOR")
            .stdin(slave.try_clone().unwrap())
            .stdout(slave.try_clone().unwrap())
            .stderr(slave);
        if self.path(CERTIFICATES).exists() {
            cmd.env("SSL_CERT_FILE", self.path(CERTIFICATES));
            cmd.env_remove("SSL_CERT_DIR");
        }
        // SAFETY: signal, setsid, and ioctl are async-signal-safe.
        unsafe {
            cmd.pre_exec(move || {
                // A test run started in the background may have inherited these as ignored.
                for sig in [libc::SIGHUP, libc::SIGINT, libc::SIGQUIT] {
                    libc::signal(sig, libc::SIG_DFL);
                }
                if libc::setsid() < 0
                    || (controlling && libc::ioctl(0, libc::TIOCSCTTY as _, 0) < 0)
                {
                    return Err(std::io::Error::last_os_error());
                }
                if !controlling {
                    lead_session();
                }
                Ok(())
            });
        }
        let child = cmd.spawn().unwrap();
        let writer = Arc::new(Mutex::new(std::fs::File::from(master)));
        let out = Arc::new(Mutex::new(String::new()));
        let screen = Arc::new(Mutex::new(vt100::Parser::new(
            nonzero(ROWS),
            nonzero(COLUMNS),
            10_000,
        )));
        let closed = Arc::new(AtomicBool::new(false));
        let stalled = Arc::new(AtomicBool::new(false));
        let paused = Arc::new(AtomicBool::new(false));
        answer_queries(
            writer.clone(),
            out.clone(),
            screen.clone(),
            closed.clone(),
            stalled.clone(),
            paused.clone(),
            self.keyboard,
        );
        Term {
            closed,
            stalled,
            paused,
            child,
            writer,
            out,
            screen,
        }
    }

    /// From now on, a process that loads the certificates of the system waits until
    /// [`Env::release_certificates`] is called, once for each time that it loads them.
    fn hold_certificates(&self) {
        let path = self.path(CERTIFICATES);
        let path = std::ffi::CString::new(path.into_os_string().into_encoded_bytes()).unwrap();
        // SAFETY: a valid path.
        assert_eq!(unsafe { libc::mkfifo(path.as_ptr(), 0o600) }, 0);
    }

    async fn release_certificates(&self) {
        let path = self.path(CERTIFICATES);
        let (done, written) = tokio::sync::oneshot::channel();
        // Blocks until a process opens it to read. The runtime would wait for a thread of its own.
        std::thread::spawn(move || {
            let pem = include_bytes!("fixtures/test_root.pem");
            let _ = done.send(std::fs::write(path, pem));
        });
        let written = tokio::time::timeout(Duration::from_secs(30), written).await;
        written.expect("nobody loads them").unwrap().unwrap();
    }

    /// Text of the last user message in request `n`.
    fn user_text(&self, n: usize) -> String {
        let body = self.server.requests()[n].json();
        let input = body["input"].as_array().unwrap();
        let last = input.iter().rfind(|i| i["role"] == "user").unwrap();
        last["content"]
            .as_array()
            .unwrap()
            .iter()
            .filter_map(|c| c["text"].as_str())
            .collect()
    }

    /// Waits for the exit code and checks that the terminal is as it was before.
    async fn finish(&self, term: &Term) -> i32 {
        wait_until("the exit code", term, || self.read("code").ends_with('\n')).await;
        assert!(self.read("before").contains("icanon"));
        assert_eq!(self.read("after"), self.read("before"), "terminal settings");
        wait_until("bracketed paste to be off", term, || {
            let out = term.output();
            out.rfind(PASTE_OFF) >= out.rfind(PASTE_ON)
        })
        .await;
        assert_eq!(term.output().contains(KEYBOARD_ON), self.keyboard);
        wait_until("the keyboard protocol to be off", term, || {
            !keyboard_on(&term.output())
        })
        .await;
        self.read("code").trim().parse().unwrap()
    }

    fn kill(&self, sig: i32) {
        let pid: i32 = self.read("pid").trim().parse().unwrap();
        // SAFETY: the pid is our own live child.
        assert_eq!(unsafe { libc::kill(pid, sig) }, 0);
    }

    /// Waits until `sig` has reached the process: the kernel makes one signal of two that wait at
    /// the same time. Only Linux tells; elsewhere this returns at once.
    async fn signal_taken(&self, term: &Term, sig: i32) {
        if !cfg!(target_os = "linux") {
            return;
        }
        let status = format!("/proc/{}/status", self.read("pid").trim());
        wait_until("the signal to be taken", term, || {
            let status = std::fs::read_to_string(&status).unwrap();
            let waiting = status.lines().find_map(|l| l.strip_prefix("ShdPnd:"));
            let waiting = u64::from_str_radix(waiting.unwrap().trim(), 16).unwrap();
            waiting & (1 << (sig - 1)) == 0
        })
        .await;
    }
}

/// Collects the terminal output, draws it on `screen`, and answers what a terminal answers: the
/// cursor position, the device attributes, and with `keyboard` the kitty keyboard protocol.
fn answer_queries(
    tty: Arc<Mutex<std::fs::File>>,
    out: Arc<Mutex<String>>,
    screen: Arc<Mutex<vt100::Parser>>,
    closed: Arc<AtomicBool>,
    stalled: Arc<AtomicBool>,
    paused: Arc<AtomicBool>,
    keyboard: bool,
) {
    let mut reader = tty.lock().unwrap().try_clone().unwrap();
    std::thread::spawn(move || {
        let mut buf = [0u8; 4096];
        let mut answered = 0;
        let mut drawn = 0;
        let mut stop_seen = false;
        // The start of a character that a read cut off.
        let mut cut: Vec<u8> = Vec::new();
        while !closed.load(Ordering::SeqCst) {
            if paused.load(Ordering::SeqCst) {
                std::thread::sleep(Duration::from_millis(20));
                continue;
            }
            let mut fd = libc::pollfd {
                fd: reader.as_raw_fd(),
                events: libc::POLLIN,
                revents: 0,
            };
            // A blocked read would keep the terminal open after `Term::close`.
            // SAFETY: one valid pollfd.
            if unsafe { libc::poll(&mut fd, 1, 50) } == 0 {
                continue;
            }
            let Ok(n @ 1..) = reader.read(&mut buf) else {
                break;
            };
            let mut text = out.lock().unwrap();
            cut.extend_from_slice(&buf[..n]);
            let whole = match std::str::from_utf8(&cut) {
                Err(e) if e.error_len().is_none() => e.valid_up_to(),
                _ => cut.len(),
            };
            text.push_str(&String::from_utf8_lossy(&cut[..whole]));
            cut.drain(..whole);
            if !stop_seen && text.contains(STOP_READING) {
                stop_seen = true;
                paused.store(true, Ordering::SeqCst);
            }
            while let Some((at, query)) = ["\x1b[6n", "\x1b[c", "\x1b[?u"]
                .iter()
                .filter(|q| keyboard || **q != "\x1b[?u")
                .filter_map(|q| text[answered..].find(q).map(|at| (at, *q)))
                .min()
            {
                answered += at + query.len();
                let mut screen = screen.lock().unwrap();
                screen.process(&text.as_bytes()[drawn..answered]);
                drawn = answered;
                let (row, column) = screen.screen().cursor_position();
                let reply = match query {
                    "\x1b[c" => "\x1b[?62c".to_string(),
                    "\x1b[?u" => "\x1b[?0u".to_string(),
                    _ => format!("\x1b[{};{}R", row + 1, column + 1),
                };
                drop(screen);
                if !stalled.load(Ordering::SeqCst) {
                    let _ = tty.lock().unwrap().write_all(reply.as_bytes());
                }
            }
            screen.lock().unwrap().process(&text.as_bytes()[drawn..]);
            drawn = text.len();
        }
    });
}

/// Whether the keyboard protocol is on after `output`. The terminal keeps a stack: what turns it on
/// twice has to turn it off twice.
fn keyboard_on(output: &str) -> bool {
    let depth = output.split(KEYBOARD_ON).skip(1).fold(0, |depth, after| {
        (depth + 1_usize).saturating_sub(after.matches(KEYBOARD_OFF).count())
    });
    depth > 0
}

#[test]
fn the_keyboard_protocol_is_off_after_as_many_pops_as_pushes() {
    let (on, off) = (KEYBOARD_ON, KEYBOARD_OFF);
    for (output, expected) in [
        (String::new(), false),
        (format!("{on}a"), true),
        (format!("{on}a{off}"), false),
        (format!("{on}{on}{off}"), true),
        (format!("{on}{on}{off}a{off}"), false),
        // The stack was empty.
        (format!("{off}{off}{on}"), true),
        (format!("{on}{off}{off}{on}"), true),
    ] {
        assert_eq!(keyboard_on(&output), expected, "{output:?}");
    }
}

fn nonzero(size: u16) -> NonZeroU16 {
    NonZeroU16::new(size).unwrap()
}

struct Term {
    closed: Arc<AtomicBool>,
    /// While set, queries get no answer.
    stalled: Arc<AtomicBool>,
    /// While set, nothing reads the output. [`STOP_READING`] sets it.
    paused: Arc<AtomicBool>,
    child: Child,
    writer: Arc<Mutex<std::fs::File>>,
    out: Arc<Mutex<String>>,
    screen: Arc<Mutex<vt100::Parser>>,
}

impl Term {
    /// Closes the terminal, as closing its window does.
    fn close(&self) {
        self.closed.store(true, Ordering::SeqCst);
        // The other handle belongs to the thread that reads, which ends now.
        *self.writer.lock().unwrap() = std::fs::File::open("/dev/null").unwrap();
    }

    fn keys(&self, keys: &str) {
        self.writer
            .lock()
            .unwrap()
            .write_all(keys.as_bytes())
            .unwrap();
    }

    fn paste(&self, text: &str) {
        self.keys(&format!("\x1b[200~{text}\x1b[201~"));
    }

    /// Pastes as a terminal does: with marks around the text only if they are turned on.
    fn paste_if_marked(&self, text: &str) {
        let out = self.output();
        if out.rfind(PASTE_ON) > out.rfind(PASTE_OFF) {
            self.paste(text);
        } else {
            self.keys(text);
        }
    }

    /// Checks that the keyboard protocol was on before the first `text` in the output, and off when
    /// that was printed.
    fn keyboard_off_at(&self, text: &str) {
        let out = self.output();
        let before = &out[..out.find(text).unwrap()];
        assert!(before.contains(KEYBOARD_ON), "{before:?}");
        assert!(!keyboard_on(before), "{before:?}");
    }

    fn output(&self) -> String {
        self.out.lock().unwrap().clone()
    }

    /// Waits until the editor has been opened `count` times, trust questions included. Those
    /// during a turn do not count.
    async fn prompt(&self, count: usize) {
        wait_until("the prompt", self, || {
            let out = self.output();
            let drawn = out
                .split(PASTE_ON)
                .skip(1)
                .filter(|o| o.contains(CURSOR_ON));
            drawn.filter(|o| !has_label(o)).count() >= count
        })
        .await;
    }

    /// Waits for the prompt of a running turn, which follows `text`.
    async fn turn_prompt_after(&self, text: &str) {
        wait_until("the prompt of the turn", self, || {
            let out = self.output();
            out.find(text).is_some_and(|at| has_label(&out[at..]))
        })
        .await;
    }

    /// Waits until the end of the screen, without empty lines, is `lines`. The label of a turn is
    /// compared as [`working`] gives it, and [`SMALL_LABEL`] is left out.
    async fn ends_with(&self, lines: &[&str]) {
        wait_until(&format!("{lines:#?} at the end"), self, || {
            let mut all = self.lines_without_time();
            while all.last().is_some_and(String::is_empty) {
                all.pop();
            }
            all.ends_with(&lines.iter().map(|l| l.to_string()).collect::<Vec<_>>())
        })
        .await;
    }

    /// What the first group of `label`, a regular expression, matches if this is the label of an
    /// empty prompt at the end of the screen.
    fn label(&self, label: &str) -> Option<String> {
        let regex = Regex::new(&format!("^> +{label}$")).unwrap();
        let lines = self.lines();
        let found = regex.captures(lines.iter().rfind(|l| !l.is_empty())?)?;
        Some(found.get(1).map_or("", |m| m.as_str()).to_string())
    }

    /// Waits for [`Term::label`].
    async fn shows_label(&self, label: &str) -> String {
        wait_until(label, self, || self.label(label).is_some()).await;
        self.label(label).unwrap()
    }

    /// Waits until the last line that is not empty is `line`, which may have a label.
    async fn shows_prompt_end(&self, line: &str) {
        wait_until(&format!("{line:?} at the end"), self, || {
            let lines = self.lines();
            lines
                .iter()
                .rfind(|l| !l.is_empty())
                .is_some_and(|l| l == line)
        })
        .await;
    }

    /// Waits until the last line that is not empty ends with `text`, or has [`SMALL_LABEL`] after it.
    async fn shows_end(&self, text: &str) {
        wait_until(&format!("{text} at the end"), self, || {
            let lines = self.lines();
            let last = lines.iter().rfind(|l| !l.is_empty());
            last.is_some_and(|l| without_small_label(l).ends_with(text))
        })
        .await;
    }

    fn resize(&self, columns: u16) {
        let size = libc::winsize {
            ws_row: ROWS,
            ws_col: columns,
            ws_xpixel: 0,
            ws_ypixel: 0,
        };
        let mut screen = self.screen.lock().unwrap();
        screen
            .screen_mut()
            .set_size(nonzero(ROWS), nonzero(columns));
        let fd = self.writer.lock().unwrap().as_raw_fd();
        // SAFETY: a valid fd and winsize.
        assert_eq!(unsafe { libc::ioctl(fd, libc::TIOCSWINSZ, &size) }, 0);
    }

    /// Every line in the scrollback and on the screen, without spaces at the end.
    fn lines(&self) -> Vec<String> {
        let mut parser = self.screen.lock().unwrap();
        let screen = parser.screen_mut();
        let columns = screen.size().1.into();
        screen.set_scrollback(usize::MAX);
        let mut lines = Vec::new();
        for offset in (1..=screen.scrollback()).rev() {
            screen.set_scrollback(offset);
            lines.extend(screen.rows(0, columns).next());
        }
        screen.set_scrollback(0);
        lines.extend(screen.rows(0, columns));
        lines.iter().map(|l| l.trim_end().to_string()).collect()
    }

    fn lines_without_time(&self) -> Vec<String> {
        let columns = self.screen.lock().unwrap().screen().size().1.get();
        let lines = self.lines();
        let lines = lines.iter().map(|l| without_small_label(l));
        lines.map(|l| without_time(l, columns)).collect()
    }

    fn cursor(&self) -> (u16, u16) {
        self.screen.lock().unwrap().screen().cursor_position()
    }

    /// Waits until the label starts with `phase` after its spinner, and has been there for `seconds`.
    async fn phase(&self, phase: &str, seconds: u64) {
        wait_until(&format!("{phase} for {seconds} s"), self, || {
            self.lines().iter().any(|line| {
                label().captures(line).is_some_and(|found| {
                    let s = found[3].strip_suffix('s').unwrap().parse::<u64>();
                    found[2] == *phase && s.is_ok_and(|s| s >= seconds)
                })
            })
        })
        .await;
    }

    /// The width of each separator, made of `dash`.
    fn separators(&self, dash: char) -> Vec<usize> {
        self.lines()
            .iter()
            .filter(|l| !l.is_empty() && l.chars().all(|c| c == dash))
            .map(|l| l.chars().count())
            .collect()
    }

    /// Waits until these lines follow each other, with a separator in front of them. [`SMALL_LABEL`]
    /// is left out.
    async fn shows_prompt(&self, prompt: &[&str]) {
        wait_until(&format!("{prompt:?} below a separator"), self, || {
            self.lines().windows(prompt.len() + 1).any(|lines| {
                lines[0].chars().count() == usize::from(COLUMNS) - 1
                    && lines[0].chars().all(|c| c == '─')
                    && lines[1..]
                        .iter()
                        .map(|l| without_small_label(l))
                        .eq(prompt.iter().copied())
            })
        })
        .await;
    }

    /// Waits until the editor has been opened again after it printed `text`. `text` must not occur
    /// in earlier output, or a key can be sent too early, to whatever is on the screen then.
    async fn prompt_after(&self, text: &str) {
        wait_until("the next prompt", self, || {
            let out = self.output();
            out.rfind(text)
                .is_some_and(|at| out[at..].contains(PASTE_ON))
        })
        .await;
    }

    /// Waits for the line about the session that is opened as number `count`.
    async fn session_line(&self, count: usize) {
        wait_until("the line about the session", self, || {
            // Not "barehand: session is currently locked".
            let out = self.output();
            let mut lines = out.split("barehand: session /").skip(count);
            lines.next().is_some_and(|line| line.contains('\n'))
        })
        .await;
    }

    /// Waits for the prompt of the session that is opened as number `count`.
    async fn next_session(&self, count: usize) {
        self.session_line(count).await;
        self.prompt_after("barehand: session /").await;
    }

    async fn shows(&self, text: &str) {
        wait_until(text, self, || self.output().contains(text)).await;
    }
}

/// Goes on in a child, while this process stays as the leader of the session. A shell that leads
/// a session can make any terminal it opens the controlling one.
///
/// # Safety
/// Only for a process that is about to call exec.
unsafe fn lead_session() {
    // SAFETY: all the calls are async-signal-safe.
    unsafe {
        let shell = libc::fork();
        if shell <= 0 {
            return;
        }
        libc::signal(libc::SIGINT, libc::SIG_IGN);
        // `spawn` waits until one of them is closed.
        for fd in 0..1024 {
            libc::close(fd);
        }
        libc::waitpid(shell, std::ptr::null_mut(), 0);
        libc::_exit(0);
    }
}

impl Drop for Term {
    fn drop(&mut self) {
        // A process cannot exit before its last output to the terminal has been read.
        self.paused.store(false, Ordering::SeqCst);
        // The shell leads its session, so this reaches everything under it.
        // SAFETY: the pid is our own unreaped child.
        unsafe { libc::kill(-(self.child.id() as i32), libc::SIGKILL) };
        let _ = self.child.wait();
    }
}

async fn wait_until(what: &str, term: &Term, done: impl Fn() -> bool) {
    let deadline = Instant::now() + Duration::from_secs(30);
    while !done() {
        assert!(
            Instant::now() < deadline,
            "timed out waiting for {what}: {:?}",
            term.output()
        );
        tokio::time::sleep(Duration::from_millis(20)).await;
    }
}

#[tokio::test(flavor = "multi_thread")]
async fn a_multiline_paste_is_one_message_and_history_survives_a_restart() {
    let env = Env::new(vec![say("first"), say("second"), say("third")], json!({})).await;
    let term = env.spawn();
    term.prompt(1).await;
    // Terminals send pasted line ends as carriage returns.
    term.paste("  /one\r  two\r");
    // Ctrl-J starts one more line.
    term.keys("\nthree\r");
    term.prompt(2).await;
    assert_eq!(env.server.request_count(), 1);
    assert!(env.user_text(0).ends_with("  /one\n  two\n\nthree"));
    term.keys("/exit\r");
    assert_eq!(env.finish(&term).await, 0);

    let mode = std::fs::metadata(env.path("home/history")).unwrap();
    assert_eq!(mode.permissions().mode() & 0o777, 0o600);

    // Newest first: `short`, `/exit`, then the message from the first run.
    let term = env.spawn();
    term.prompt(1).await;
    term.keys("short\r");
    term.prompt(2).await;
    term.keys(&format!("{UP}{UP}{UP}\r"));
    term.prompt(3).await;
    assert!(env.user_text(2).ends_with("  /one\n  two\n\nthree"));
    term.keys(CTRL_D);
    assert_eq!(env.finish(&term).await, 0);
}

#[tokio::test(flavor = "multi_thread")]
async fn no_history_is_written_when_it_is_turned_off() {
    let env = Env::new(
        vec![say("first"), say("second")],
        json!({"prompt_history": false}),
    )
    .await;
    let term = env.spawn();
    term.prompt(1).await;
    term.keys("hello\r");
    term.prompt(2).await;
    // Still there within the session.
    term.keys(&format!("{UP}\r"));
    term.prompt(3).await;
    assert!(env.user_text(1).ends_with("hello"));
    term.keys("/exit\r");
    assert_eq!(env.finish(&term).await, 0);
    assert!(!env.path("home/history").exists());
}

#[tokio::test(flavor = "multi_thread")]
async fn the_trust_answer_is_recorded_but_not_in_the_history() {
    let env = Env::new(vec![], json!({"projects": {}})).await;
    let term = env.spawn();
    term.prompt(1).await;
    term.keys("y\r");
    term.prompt(2).await;
    term.keys("/exit\r");
    assert_eq!(env.finish(&term).await, 0);
    let cfg: Value = serde_json::from_str(&env.read("home/config.json")).unwrap();
    let work = std::fs::canonicalize(env.path("work")).unwrap();
    assert_eq!(cfg["projects"][work.to_str().unwrap()], json!(true));
    assert_eq!(env.read("home/history"), "/exit\n");
}

#[tokio::test(flavor = "multi_thread")]
async fn a_paste_at_the_trust_prompt_becomes_the_first_message() {
    let env = Env::new(vec![say("ok")], json!({"projects": {}})).await;
    let term = env.spawn();
    term.prompt(1).await;
    term.paste("fix\rthis");
    term.keys("\r");
    term.prompt(2).await;
    assert!(env.user_text(0).ends_with("fix\nthis"));
    assert_eq!(env.read("home/history"), "fix<\\n>this\n");
    term.keys(CTRL_D);
    assert_eq!(env.finish(&term).await, 0);
}

#[tokio::test(flavor = "multi_thread")]
async fn ctrl_c_abandons_the_draft_and_interrupts_a_turn() {
    let env = Env::new(vec![sleep_call(), say("after")], json!({})).await;
    let term = env.spawn();
    term.prompt(1).await;
    term.keys("draft");
    term.keys(CTRL_C);
    term.prompt(2).await;
    // A signal from outside does the same.
    term.keys("unsent");
    term.shows("unsent").await;
    env.kill(libc::SIGINT);
    term.prompt(3).await;
    term.keys("run\r");
    wait_until("the turn", &term, || env.server.request_count() == 1).await;
    // The terminal is in its normal mode now, where Ctrl-C is a signal.
    term.keys(CTRL_C);
    term.shows("interrupted; the session can be resumed").await;
    term.prompt(4).await;
    term.keys("next\r");
    term.prompt(5).await;
    assert!(env.user_text(0).ends_with("run"));
    assert!(env.user_text(1).ends_with("next"));
    term.keys(CTRL_D);
    assert_eq!(env.finish(&term).await, 0);
}

/// What was typed before the `Ctrl-C` is dropped with the summary.
#[tokio::test(flavor = "multi_thread")]
async fn ctrl_c_during_compact_drops_what_was_typed() {
    let env = Env::new(
        vec![
            say(&"word ".repeat(4_000)),
            say("short"),
            say("never").delay(Duration::from_secs(120)),
            say("after"),
        ],
        json!({"compaction": {"keep_recent_tokens": 100}}),
    )
    .await;
    let term = env.spawn();
    term.prompt(1).await;
    term.keys("one\r");
    term.prompt(2).await;
    term.keys("two\r");
    term.prompt(3).await;
    term.keys("/compact\r");
    wait_until("the summary", &term, || env.server.request_count() == 3).await;
    term.keys("TYPED-AHEAD");
    // The terminal passes these on in order, so the signal comes after them.
    term.keys(CTRL_C);
    term.shows("stopped; the conversation is unchanged").await;
    term.prompt(4).await;
    term.keys("next\r");
    term.prompt(5).await;
    assert_eq!(env.user_text(3), "next");
    term.keys(CTRL_D);
    assert_eq!(env.finish(&term).await, 0);
}

/// Sends `sig` while a draft is being typed, at the trust question or at the prompt.
async fn killed_at_the_prompt(sig: i32, config: Value) -> i32 {
    let env = Env::with_keyboard(vec![], config).await;
    let term = env.spawn();
    term.prompt(1).await;
    term.keys("draft");
    term.shows("draft").await;
    env.kill(sig);
    let code = env.finish(&term).await;
    // Nothing was sent.
    assert!(!env.path("home/sessions").exists());
    code
}

#[tokio::test(flavor = "multi_thread")]
async fn signals_at_the_prompt_restore_the_terminal() {
    let (term, trust, hup, quit) = tokio::join!(
        killed_at_the_prompt(libc::SIGTERM, json!({})),
        killed_at_the_prompt(libc::SIGTERM, json!({"projects": {}})),
        killed_at_the_prompt(libc::SIGHUP, json!({})),
        killed_at_the_prompt(libc::SIGQUIT, json!({})),
    );
    assert_eq!((term, trust), (143, 143));
    assert_eq!((hup, quit), (128 + libc::SIGHUP, 128 + libc::SIGQUIT));
}

/// Closes the terminal at the prompt or `during_turn`. Returns how long it took until the session
/// was saved as interrupted.
async fn closed_terminal(run: &str, during_turn: bool) -> Duration {
    let slow = say("ok").delay(Duration::from_secs(60));
    let env = Env::new(vec![slow], json!({})).await;
    let term = env.spawn_as(run);
    term.shows("> ").await;
    if during_turn {
        term.keys("hello\r");
        wait_until("the turn", &term, || env.server.request_count() == 1).await;
    } else {
        // So that there is a session.
        term.keys("!true\r");
        term.shows("(exit 0, ").await;
        if !run.contains("dumb") {
            term.prompt(2).await;
        }
    }
    let sessions = std::fs::read_dir(env.path("home/sessions")).unwrap();
    let dirs: Vec<PathBuf> = sessions.map(|e| e.unwrap().path()).collect();
    assert_eq!(dirs.len(), 1);
    let start = Instant::now();
    term.close();
    let result = dirs[0].join("log/result.md");
    wait_until("the final record", &term, || {
        std::fs::read_to_string(&result).is_ok_and(|r| r.starts_with("# interrupted"))
    })
    .await;
    let took = start.elapsed();
    let meta = std::fs::read_to_string(dirs[0].join(".state/meta.json")).unwrap();
    let meta: Value = serde_json::from_str(&meta).unwrap();
    assert_eq!(meta["status"], "interrupted");
    let pid: i32 = env.read("pid").trim().parse().unwrap();
    wait_until("the end of the process", &term, || {
        // SAFETY: signal 0 only checks whether the process exists.
        unsafe { libc::kill(pid, 0) != 0 }
    })
    .await;
    took
}

#[tokio::test(flavor = "multi_thread")]
async fn closing_the_terminal_saves_the_session() {
    let run = r#"run "$@"; code=$?"#;
    let dumb = r#"export TERM=dumb; run "$@"; code=$?"#;
    tokio::join!(closed_terminal(run, true), closed_terminal(dumb, false));
    // The editor never gives a closed terminal back, which must not be waited for (5 s). More
    // than one try, as a busy machine can be slow too.
    for _ in 0..3 {
        if closed_terminal(run, false).await < Duration::from_secs(4) {
            return;
        }
    }
    panic!("the session was saved late");
}

#[tokio::test(flavor = "multi_thread")]
async fn a_signal_ends_a_suspended_job() {
    for (sig, code) in [("TERM", 143), ("HUP", 129)] {
        let env = Env::with_keyboard(vec![], json!({})).await;
        // `bg`, not `kill -CONT`: dash would still take the job for stopped, and `wait` would
        // return at once with the status of the stop.
        let term = env.spawn_as(&format!(
            r#"run "$@"; echo STOPPED; kill -{sig} %1; bg %1; wait %1; code=$?"#
        ));
        term.prompt(1).await;
        term.keys("draft");
        term.shows("draft").await;
        term.keys("\x1a");
        term.shows("STOPPED").await;
        assert_eq!(env.finish(&term).await, code, "SIG{sig}");
    }
}

#[tokio::test(flavor = "multi_thread")]
async fn a_suspended_draft_can_be_continued() {
    let env = Env::with_keyboard(vec![say("ok")], json!({})).await;
    let term = env.spawn_as(r#"run "$@"; echo STOPPED; fg %1; code=$?"#);
    term.prompt(1).await;
    term.keys("dra");
    term.shows("dra").await;
    term.keys("\x1a");
    term.shows("STOPPED").await;
    term.keyboard_off_at("STOPPED");
    term.prompt(2).await;
    term.keys("ft\r");
    term.prompt(3).await;
    assert!(env.user_text(0).ends_with("draft"));
    term.keys(CTRL_D);
    assert_eq!(env.finish(&term).await, 0);
}

/// Has the next `SIGTSTP` for a process stop it only after `delay`. Linux gives such a signal to the
/// main thread, which is held back here. The other threads go on meanwhile, as on a busy machine where
/// the main thread has to wait for a CPU. If one of them stops the process first, the shell learns of
/// that at once. (macOS stops the process in the call that sends the signal.)
#[cfg(target_os = "linux")]
fn delay_stop(pid: i32, delay: Duration) {
    let (attached, result) = std::sync::mpsc::channel();
    // Only the thread that attached can make the other calls.
    std::thread::spawn(move || {
        // SAFETY: none of the requests used here takes a pointer. The pid is also the id of the main
        // thread.
        let ptrace =
            |request, sig: i32| unsafe { libc::ptrace(request, pid, 0_usize, sig as usize) };
        attached.send(ptrace(libc::PTRACE_SEIZE, 0)).unwrap();
        loop {
            let mut status = 0;
            // SAFETY: a valid status.
            let waited = unsafe { libc::waitpid(pid, &mut status, libc::__WALL) };
            if waited != pid || !libc::WIFSTOPPED(status) {
                return;
            }
            let sig = libc::WSTOPSIG(status);
            if sig == libc::SIGTSTP {
                std::thread::sleep(delay);
                ptrace(libc::PTRACE_DETACH, sig);
                return;
            }
            ptrace(libc::PTRACE_CONT, sig);
        }
    });
    assert_eq!(result.recv().unwrap(), 0, "cannot trace the process");
}

#[cfg(target_os = "linux")]
#[tokio::test(flavor = "multi_thread")]
async fn the_prompt_is_not_drawn_before_a_late_stop() {
    let env = Env::with_keyboard(vec![], json!({})).await;
    let term = env.spawn_as(r#"run "$@"; echo STOPPED; fg %1; code=$?"#);
    term.prompt(1).await;
    term.keys("draft");
    term.shows("draft").await;
    let pid = env.read("pid").trim().parse().unwrap();
    delay_stop(pid, Duration::from_millis(500));
    term.keys("\x1a");
    term.shows("STOPPED").await;
    term.keyboard_off_at("STOPPED");
    let out = term.output();
    let before = &out[..out.find("STOPPED").unwrap()];
    assert_eq!(before.matches(PASTE_ON).count(), 1, "{before:?}");
    term.prompt(2).await;
    term.shows_prompt(&["> draft"]).await;
    term.keys(CTRL_C);
    term.prompt(3).await;
    term.keys(CTRL_D);
    assert_eq!(env.finish(&term).await, 0);
}

/// Without job control, nothing stops it either: see
/// [`a_terminal_that_is_not_the_controlling_one_works`].
#[tokio::test(flavor = "multi_thread")]
async fn the_prompt_is_back_when_the_stop_is_ignored_or_blocked() {
    for start in [
        r#"$SIG{TSTP} = "IGNORE""#,
        "sigprocmask(SIG_BLOCK, POSIX::SigSet->new(SIGTSTP))",
    ] {
        let env = Env::with_keyboard(vec![], json!({})).await;
        // The shell has job control, so it would notice a stop, and `code` would tell.
        let term = env.spawn_as(&format!(
            r#"run perl -e 'use POSIX; {start}; exec @ARGV' "$@"; code=$?; [ $code = 0 ] || kill -KILL %1"#
        ));
        term.prompt(1).await;
        term.keys("/ex\x1a");
        term.prompt(2).await;
        term.keys("it\r");
        assert_eq!(env.finish(&term).await, 0, "{start}");
    }
}

#[tokio::test(flavor = "multi_thread")]
async fn stdin_from_dev_tty_works() {
    let env = Env::new(vec![], json!({})).await;
    let term = env.spawn_as(r#"run "$@" < /dev/tty; code=$?"#);
    term.shows("> ").await;
    term.keys("/exit\r");
    assert_eq!(env.finish(&term).await, 0);
}

#[tokio::test(flavor = "multi_thread")]
async fn ctrl_d_on_dev_tty_is_no_hangup() {
    let env = Env::new(vec![], json!({})).await;
    let term = env.spawn_as(r#"run "$@" < /dev/tty; code=$?"#);
    term.shows("> ").await;
    // So that there is a session.
    term.keys("!true\r");
    wait_until("the next prompt", &term, || {
        let out = term.output();
        out.find("(exit 0, ")
            .is_some_and(|at| out[at..].contains("> "))
    })
    .await;
    term.keys(CTRL_D);
    assert_eq!(env.finish(&term).await, 0);
    let mut sessions = std::fs::read_dir(env.path("home/sessions")).unwrap();
    let dir = sessions.next().unwrap().unwrap().path();
    let meta = std::fs::read_to_string(dir.join(".state/meta.json")).unwrap();
    let meta: Value = serde_json::from_str(&meta).unwrap();
    assert_eq!(meta["status"], "idle");
    assert!(!dir.join("log/result.md").exists());
}

#[tokio::test(flavor = "multi_thread")]
async fn ctrl_d_at_the_trust_prompt_ends_the_session() {
    let env = Env::new(vec![], json!({"projects": {}})).await;
    let term = env.spawn();
    term.prompt(1).await;
    term.keys(CTRL_D);
    assert_eq!(env.finish(&term).await, 0);
}

#[tokio::test(flavor = "multi_thread")]
async fn a_terminal_that_is_not_the_controlling_one_works() {
    let run = r#"run "$@"; code=$?"#;
    let env = Env::new(vec![], json!({})).await;
    let term = env.spawn_on(run, false);
    term.prompt(1).await;
    // Nothing can suspend the process here, so it goes on with the draft.
    term.keys("/ex\x1a");
    term.prompt(2).await;
    term.keys("it\r");
    assert_eq!(env.finish(&term).await, 0);

    let term = env.spawn_on(run, false);
    term.prompt(1).await;
    term.keys("draft");
    term.shows("draft").await;
    env.kill(libc::SIGHUP);
    assert_eq!(env.finish(&term).await, 128 + libc::SIGHUP);
}

#[tokio::test(flavor = "multi_thread")]
async fn a_dumb_terminal_gets_plain_lines() {
    let env = Env::new(vec![say("ok")], json!({})).await;
    let term = env.spawn_as(r#"export TERM=dumb; run "$@"; code=$?"#);
    term.shows("> ").await;
    term.keys("hello\r");
    wait_until("the turn", &term, || env.server.request_count() == 1).await;
    term.keys("/exit\r");
    assert_eq!(env.finish(&term).await, 0);
    assert!(env.user_text(0).ends_with("hello"));
    assert!(!term.output().contains('\x1b'), "{:?}", term.output());
}

#[tokio::test(flavor = "multi_thread")]
async fn an_unusable_history_file_is_reported_once() {
    let env = Env::new(vec![say("ok")], json!({})).await;
    std::fs::create_dir(env.path("home/history")).unwrap();
    let term = env.spawn();
    term.prompt(1).await;
    term.keys("hello\r");
    term.prompt(2).await;
    term.keys("/exit\r");
    assert_eq!(env.finish(&term).await, 0);
    let out = term.output();
    assert_eq!(out.matches("cannot use the prompt history").count(), 1);
}

#[tokio::test(flavor = "multi_thread")]
async fn only_a_single_pasted_line_can_be_a_command() {
    let env = Env::new(vec![say("ok")], json!({})).await;
    let term = env.spawn();
    term.prompt(1).await;
    term.paste("/exit\rnow");
    term.keys("\r");
    term.prompt(2).await;
    assert!(env.user_text(0).ends_with("/exit\nnow"));
    // A copied command often brings its line end along.
    term.paste("/exit\r");
    term.keys("\r");
    assert_eq!(env.finish(&term).await, 0);
    assert_eq!(env.server.request_count(), 1);
}

#[tokio::test(flavor = "multi_thread")]
async fn a_message_from_the_trust_prompt_can_be_recalled_without_a_history_file() {
    let env = Env::new(
        vec![say("ok"), say("ok")],
        json!({"projects": {}, "prompt_history": false}),
    )
    .await;
    let term = env.spawn();
    term.prompt(1).await;
    term.keys("hello\r");
    term.prompt(2).await;
    term.keys(&format!("{UP}\r"));
    term.prompt(3).await;
    assert!(env.user_text(1).ends_with("hello"));
    term.keys(CTRL_D);
    assert_eq!(env.finish(&term).await, 0);
    assert!(!env.path("home/history").exists());
}

#[tokio::test(flavor = "multi_thread")]
async fn a_locked_history_file_does_not_block_the_session() {
    let env = Env::new(vec![say("ok"), say("ok")], json!({"projects": {}})).await;
    let history = std::fs::File::create(env.path("home/history")).unwrap();
    history.lock().unwrap();
    let term = env.spawn();
    term.prompt(1).await;
    term.keys("hello\r");
    term.prompt(2).await;
    term.keys(&format!("{UP}\r"));
    term.prompt(3).await;
    assert!(env.user_text(1).ends_with("hello"));
    env.kill(libc::SIGTERM);
    assert_eq!(env.finish(&term).await, 143);
}

#[tokio::test(flavor = "multi_thread")]
async fn a_fatal_signal_restores_the_latest_terminal_settings() {
    let env = Env::new(vec![], json!({})).await;
    let term = env.spawn_as(
        r#"run "$@"; echo STOPPED; while [ ! -e go ]; do sleep 0.1; done; fg %1; code=$?"#,
    );
    term.prompt(1).await;
    term.keys("\x1a");
    term.shows("STOPPED").await;
    // As `stty -echo` would while the process is stopped.
    let fd = term.writer.lock().unwrap().as_raw_fd();
    // SAFETY: the calls get a valid fd and termios.
    unsafe {
        let mut t: libc::termios = std::mem::zeroed();
        assert_eq!(libc::tcgetattr(fd, &mut t), 0);
        assert_ne!(t.c_lflag & libc::ICANON, 0, "not raw while stopped");
        t.c_lflag &= !libc::ECHO;
        assert_eq!(libc::tcsetattr(fd, libc::TCSANOW, &t), 0);
    }
    std::fs::write(env.path("work/go"), "").unwrap();
    term.prompt(2).await;
    term.keys("draft");
    term.shows("draft").await;
    env.kill(libc::SIGHUP);
    wait_until("the exit code", &term, || env.read("code").ends_with('\n')).await;
    let after = env.read("after");
    let flags: Vec<&str> = after.split_whitespace().collect();
    assert!(
        flags.contains(&"icanon") && flags.contains(&"-echo"),
        "{after}"
    );
}

// ----- output (`src/output.rs`, `src/markdown.rs`) -----

fn bash_call(command: &str) -> Reply {
    completed(
        json!([{"type": "function_call", "status": "completed", "call_id": "c1",
                      "name": "bash", "arguments": json!({"command": command}).to_string()}]),
    )
}

/// A reply streamed as one delta, then completed.
fn stream(text: &str) -> Reply {
    let delta = json!({"type": "response.output_text.delta", "delta": text});
    let data = json!({"type": "response.completed", "response": {
        "id": "r", "status": "completed", "model": "gpt-5.4",
        "output": [{"type": "message", "role": "assistant", "status": "completed",
                    "content": [{"type": "output_text", "text": text}]}],
        "usage": {"input_tokens": 1, "output_tokens": 1},
    }});
    Reply::sse_bytes(
        format!(
            "event: response.output_text.delta\ndata: {delta}\n\nevent: response.completed\ndata: {data}\n\n"
        )
        .as_bytes(),
    )
}

#[tokio::test(flavor = "multi_thread")]
async fn a_running_command_is_shown_and_its_line_completed() {
    // The command waits for a file, so the line must be there while it runs.
    let env = Env::new(
        vec![
            bash_call("while [ ! -e go ]; do sleep 0.05; done; printf '\\033[2Jout\\n'; exit 3"),
            stream("# Title\n\nall **done**"),
        ],
        json!({}),
    )
    .await;
    let term = env.spawn();
    term.prompt(1).await;
    term.keys("run\r");
    term.shows("$ while [ ! -e go ]").await;
    assert!(!term.output().contains("exit 3"));
    std::fs::write(env.path("work/go"), "").unwrap();
    term.shows("(exit 3, ").await;
    term.shows("all \x1b[1mdone\x1b[0m\r\n").await;
    term.prompt(2).await;
    let out = term.output();
    assert!(out.contains("\x1b[1;4mTitle\x1b[0m"), "{out:?}");
    assert!(out.contains("    \x1b[2mout\x1b[0m\r\n"), "{out:?}");
    assert!(!out.contains("\x1b[2J"), "{out:?}");
    term.keys(CTRL_D);
    assert_eq!(env.finish(&term).await, 0);
}

#[tokio::test(flavor = "multi_thread")]
async fn a_retry_separates_the_new_reply_and_drops_held_text() {
    let env = Env::new(
        vec![
            stream("first *part*\n\nHELD").abort_after_frames(1),
            stream("whole reply"),
        ],
        json!({"stream_max_retries": 2}),
    )
    .await;
    let term = env.spawn();
    term.prompt(1).await;
    term.keys("go\r");
    term.shows("whole reply\r\n").await;
    term.prompt(2).await;
    let out = term.output();
    assert!(out.contains("first \x1b[3mpart\x1b[0m\r\n\r\n"), "{out:?}");
    assert!(out.contains("\x1b[2m[retrying]\x1b[0m\r\n"), "{out:?}");
    let reply = ["first part", "", "[retrying]", "whole reply"];
    let lines = term.lines();
    assert!(lines.windows(4).any(|l| l == reply), "{lines:#?}");
    assert!(!out.contains("HELD"), "{out:?}");
}

#[tokio::test(flavor = "multi_thread")]
async fn an_interrupted_turn_prints_the_held_text() {
    let env = Env::new(
        vec![stream("shown\n\nstill held").hang_after_frames(1)],
        json!({}),
    )
    .await;
    let term = env.spawn();
    term.prompt(1).await;
    term.keys("go\r");
    term.shows("shown\r\n").await;
    assert!(!term.output().contains("still held"));
    term.keys(CTRL_C);
    term.shows("still held\r\n").await;
    term.shows("interrupted; the session can be resumed").await;
}

#[tokio::test(flavor = "multi_thread")]
async fn no_color_gives_plain_text_on_a_terminal() {
    let env = Env::new(
        vec![bash_call("echo hi"), stream("**raw** `text`")],
        json!({}),
    )
    .await;
    let term = env.spawn_as(r#"export NO_COLOR=1; run "$@"; code=$?"#);
    term.prompt(1).await;
    term.keys("go\r");
    term.shows("**raw** `text`\r\n").await;
    term.shows("[1] $ echo hi  (exit 0, ").await;
    term.prompt(2).await;
    assert!(!term.output().contains("\x1b[2m"), "{:?}", term.output());
}

#[tokio::test(flavor = "multi_thread")]
async fn ctrl_c_stops_a_long_output() {
    let env = Env::new(
        vec![bash_call("yes | head -n 5000000"), say("done")],
        json!({}),
    )
    .await;
    let term = env.spawn();
    term.prompt(1).await;
    term.keys("go\r");
    term.prompt(2).await;
    term.keys("/output\r");
    term.shows("y\r\ny\r\ny\r\ny\r\ny\r\n").await;
    env.kill(libc::SIGINT);
    term.prompt(3).await;
    assert!(term.output().len() < 12_000_000, "it was cut short");
    term.keys(CTRL_D);
    assert_eq!(env.finish(&term).await, 0);
}

/// The countdown and the savepoint leave what is being typed alone.
#[tokio::test(flavor = "multi_thread")]
async fn a_draft_survives_the_savepoint_and_the_countdown() {
    let savepoint = "<!-- savepoint -->\ngoal: ship it";
    let env = Env::new(
        vec![
            say_with(10, "first"),
            say_with(10, savepoint).delay(Duration::from_secs(2)),
            // Below the limit, so no other savepoint comes due.
            say("second"),
        ],
        json!({
            "prompt_cache_retention": "24h",
            "resume_fresh_tokens": 5,
            "resume_fresh_tokens_with_savepoint": 5,
            "auto_savepoint": true,
            "savepoint_lead": 90_000,
        }),
    )
    .await;
    let term = env.spawn();
    term.prompt(1).await;
    term.keys("hello\r");
    term.shows("writing a savepoint | context 1").await;
    term.keys("a dra");
    // Drawn anew when the savepoint is there.
    term.shows("cache warm 23h | 10 | <$0.01").await;
    wait_until("the savepoint", &term, || {
        let out = term.output();
        out.rfind("cache warm") > out.rfind("writing a savepoint")
    })
    .await;
    term.keys("ft\r");
    wait_until("the third request", &term, || {
        env.server.request_count() == 3
    })
    .await;
    assert_eq!(env.user_text(2), "a draft");
    term.shows("wrote a savepoint").await;
    term.shows("second").await;
    term.prompt_after("second").await;
    term.keys(CTRL_D);
    assert_eq!(env.finish(&term).await, 0);
}

#[tokio::test(flavor = "multi_thread")]
async fn a_prompt_entered_during_the_savepoint_is_sent_after_it() {
    let env = Env::new(
        vec![
            say_with(10, "first"),
            say_with(10, "no savepoint").delay(Duration::from_secs(2)),
            // Below the limit, so no other savepoint comes due.
            say("second"),
        ],
        json!({
            "prompt_cache_retention": "24h",
            "resume_fresh_tokens": 5,
            "resume_fresh_tokens_with_savepoint": 5,
            "auto_savepoint": true,
            "savepoint_lead": 90_000,
        }),
    )
    .await;
    let term = env.spawn();
    term.prompt(1).await;
    term.keys("hello\r");
    term.shows("writing a savepoint").await;
    term.keys("go on\r");
    term.shows("your message goes out after it").await;
    assert_eq!(env.server.request_count(), 2);
    term.shows("second").await;
    assert_eq!(env.user_text(2), "go on");
    term.prompt_after("second").await;
    term.keys(CTRL_D);
    assert_eq!(env.finish(&term).await, 0);
}

/// Drawing a new label would end the search.
#[tokio::test(flavor = "multi_thread")]
async fn a_history_search_survives_a_change_of_the_label() {
    let env = Env::new(
        vec![
            say("first"),
            say("no savepoint").delay(Duration::from_secs(3)),
        ],
        json!({
            "prompt_cache_retention": "24h",
            "resume_fresh_tokens": 0,
            "resume_fresh_tokens_with_savepoint": 0,
            "auto_savepoint": true,
            "savepoint_lead": 90_000,
        }),
    )
    .await;
    let term = env.spawn();
    term.prompt(1).await;
    term.keys("hello\r");
    term.shows("writing a savepoint").await;
    term.keys(CTRL_R);
    term.keys("hel");
    term.shows("(history: hel)").await;
    let session = std::fs::read_dir(env.path("home/sessions"))
        .unwrap()
        .next()
        .unwrap()
        .unwrap();
    let journal = session.path().join("log/journal.jsonl");
    let answered = || {
        let events = std::fs::read_to_string(&journal).unwrap();
        events.contains("savepoint_check")
    };
    assert!(!answered(), "the label changed before the search began");
    wait_until("the savepoint", &term, answered).await;
    // The editor looks for a wake-up every 100 ms.
    tokio::time::sleep(Duration::from_millis(500)).await;
    term.keys("lo");
    term.shows("(history: hello)").await;
    // The next key shows the new label.
    let out = term.output();
    assert!(out.rfind("cache warm") > out.rfind("writing a savepoint"));
    term.keys(CTRL_C);
    term.prompt(3).await;
    term.keys(CTRL_D);
    assert_eq!(env.finish(&term).await, 0);
}

/// The lower limit applies before the first prompt has loaded the session.
#[tokio::test(flavor = "multi_thread")]
async fn a_reopened_session_with_a_savepoint_shows_its_cache() {
    let env = Env::new(
        vec![say("<!-- savepoint -->\ngoal: ship it")],
        json!({
            "prompt_cache_retention": "24h",
            "resume_fresh_tokens": 1_000_000,
            "resume_fresh_tokens_with_savepoint": 0,
        }),
    )
    .await;
    let term = env.spawn();
    term.prompt(1).await;
    term.keys("hello\r");
    term.shows("cache warm 23h").await;
    term.keys(CTRL_D);
    assert_eq!(env.finish(&term).await, 0);

    let term = env.spawn_as(r#"run "$@" -c; code=$?"#);
    term.shows("cache warm 23h").await;
    term.keys(CTRL_D);
    assert_eq!(env.finish(&term).await, 0);
}

/// The editor owns the terminal, so a warning that comes up during the check has to wait.
#[tokio::test(flavor = "multi_thread")]
async fn an_edit_set_aside_during_the_check_is_reported_after_the_draft() {
    let env = Env::new(
        vec![
            say_with(10, "first"),
            say_with(10, "no savepoint"), // Below the limit, so no other savepoint comes due.
            say("second"),
        ],
        json!({
            "prompt_cache_retention": "24h",
            "resume_fresh_tokens": 5,
            "resume_fresh_tokens_with_savepoint": 5,
            "auto_savepoint": true,
            // Due 6 s after the turn.
            "savepoint_lead": 86_400 - 6,
        }),
    )
    .await;
    let term = env.spawn();
    term.prompt(1).await;
    term.keys("hello\r");
    term.shows("cache warm").await;
    let session = std::fs::read_dir(env.path("home/sessions"))
        .unwrap()
        .next()
        .unwrap()
        .unwrap()
        .path();
    let checked = || {
        let journal = std::fs::read_to_string(session.join("log/journal.jsonl")).unwrap();
        journal.contains("savepoint_check")
    };
    // As if undoing a provider switch had saved an edit.
    let state = session.join(".state");
    std::fs::write(state.join("switch_edit.0.json"), "{}").unwrap();
    std::fs::write(
        state.join("switch_edits.unreported"),
        "switch_edit.0.json\n",
    )
    .unwrap();
    assert!(!checked(), "the check came too early");
    term.keys("a dra");
    wait_until("the check", &term, checked).await;
    tokio::time::sleep(Duration::from_millis(500)).await;
    let warning = "that edit was saved as";
    assert!(!term.output().contains(warning), "{:?}", term.output());
    term.keys("ft\r");
    term.shows(warning).await;
    term.shows("second").await;
    assert_eq!(env.user_text(2), "a draft");
    assert_eq!(term.output().matches(warning).count(), 1);
    term.prompt_after("second").await;
    term.keys(CTRL_D);
    assert_eq!(env.finish(&term).await, 0);
}

/// What was typed before the prompt was there goes out first, even if a savepoint is due at once.
#[tokio::test(flavor = "multi_thread")]
async fn a_prompt_typed_ahead_goes_before_a_savepoint() {
    let env = Env::new(
        vec![say("first"), say("no savepoint"), say("second")],
        json!({
            "prompt_cache_retention": "24h",
            "resume_fresh_tokens": 0,
            "resume_fresh_tokens_with_savepoint": 0,
            "auto_savepoint": true,
            "savepoint_lead": 90_000,
        }),
    )
    .await;
    let term = env.spawn();
    term.prompt(1).await;
    term.keys("hello\r");
    wait_until("the savepoint", &term, || env.server.request_count() == 2).await;
    term.shows("cache warm").await;
    term.keys(CTRL_D);
    assert_eq!(env.finish(&term).await, 0);

    // As if there had been another turn since that attempt.
    let session = std::fs::read_dir(env.path("home/sessions"))
        .unwrap()
        .next()
        .unwrap()
        .unwrap();
    let path = session.path().join(".state/meta.json");
    let mut meta: Value = serde_json::from_slice(&std::fs::read(&path).unwrap()).unwrap();
    meta["savepoint_attempt_turn"] = json!(0);
    std::fs::write(&path, meta.to_string()).unwrap();
    let term = env.spawn_as(r#"run "$@" -c; code=$?"#);
    // The terminal is ready, but the editor has read nothing yet.
    term.prompt(1).await;
    term.keys("typed ahead\r");
    wait_until("the third request", &term, || {
        env.server.request_count() >= 3
    })
    .await;
    assert_eq!(env.user_text(2), "typed ahead");
    // The check still comes after the turn.
    wait_until("the fourth request", &term, || {
        env.server.request_count() >= 4
    })
    .await;
    assert!(env.user_text(3).starts_with("[harness] the prompt cache"));
}

/// Otherwise the terminal would be in normal mode for a moment, and act on keys itself: a `Ctrl-D`
/// would get lost. That moment is too short to observe, but bracketed paste, which goes on and off
/// together with raw mode, leaves a trace.
#[tokio::test(flavor = "multi_thread")]
async fn a_new_label_does_not_give_the_terminal_back() {
    tokio::join!(new_label(false), new_label(true));
}

/// `keyboard`: the terminal supports the keyboard protocol. Without that, a `Shift+Enter` would send
/// the message.
async fn new_label(keyboard: bool) {
    let mut env = Env::new(
        vec![
            say("first"),
            say("no savepoint").delay(Duration::from_secs(1)),
        ],
        json!({
            "prompt_cache_retention": "24h",
            "resume_fresh_tokens": 0,
            "resume_fresh_tokens_with_savepoint": 0,
            "auto_savepoint": true,
            "savepoint_lead": 90_000,
        }),
    )
    .await;
    env.keyboard = keyboard;
    let term = env.spawn();
    term.prompt(1).await;
    term.keys("hello\r");
    term.prompt_after("first").await;

    term.shows("writing a savepoint").await;
    wait_until("the savepoint", &term, || {
        let out = term.output();
        out.rfind("cache warm") > out.rfind("writing a savepoint")
    })
    .await;
    // Only before the first message, during its turn, and after it.
    let out = term.output();
    assert_eq!(out.matches(PASTE_ON).count(), 3);
    let expected = if keyboard { (3, 2) } else { (0, 0) };
    let on = out.matches(KEYBOARD_ON).count();
    assert_eq!((on, out.matches(KEYBOARD_OFF).count()), expected);
    term.keys(CTRL_D);
    assert_eq!(env.finish(&term).await, 0);
}

// ----- prompts in the scrollback -----

#[tokio::test(flavor = "multi_thread")]
async fn a_separator_and_styles_mark_each_prompt() {
    let env = Env::new(vec![say("first")], json!({})).await;
    let term = env.spawn();
    term.shows_prompt(&[">"]).await;
    // Neither an empty message nor an abandoned draft is followed by output.
    term.keys("\r");
    term.prompt(2).await;
    term.keys("draft");
    term.keys(CTRL_C);
    term.prompt(3).await;
    term.paste("one\r\x1b[31mtwo");
    term.keys("\r");
    term.shows_prompt(&[">"]).await;
    term.shows("first\r\n").await;
    term.prompt(4).await;
    wait_until("the second separator", &term, || {
        term.separators('─') == [79, 79]
    })
    .await;
    let out = term.output();
    assert!(out.contains("\x1b[1;32m> \x1b[0m"), "{out:?}");
    assert!(out.contains("\x1b[1mone\x1b[0m"), "{out:?}");
    assert!(
        out.contains("\r\n  \x1b[0m\x1b[1m [31mtwo\x1b[0m"),
        "{out:?}"
    );
    // The separator follows the width.
    term.resize(20);
    term.keys("/cost\r");
    term.prompt(5).await;
    wait_until("a narrow separator", &term, || {
        term.separators('─').last() == Some(&19)
    })
    .await;
    term.resize(COLUMNS);
    term.keys(CTRL_D);
    assert_eq!(env.finish(&term).await, 0);
}

#[tokio::test(flavor = "multi_thread")]
async fn plain_prompts_have_a_separator_without_styles() {
    for (setting, escapes) in [("NO_COLOR=1", true), ("TERM=dumb", false)] {
        let env = Env::new(vec![say("ok"), say("ok")], json!({})).await;
        let term = env.spawn_as(&format!(
            r#"export {setting}; run "$@" -- "one
two"; code=$?"#
        ));
        let line = "-".repeat(79);
        let start = [&line, "> one", "  two", "ok", &line, ">"];
        wait_until("the second separator", &term, || {
            let lines = term.lines();
            let lines: Vec<_> = lines.iter().map(|l| without_small_label(l)).collect();
            lines.windows(start.len()).any(|l| l == start)
        })
        .await;
        term.keys("hello\r");
        term.ends_with(&["> hello", "ok", &line, ">"]).await;
        assert_eq!(term.separators('-'), [79, 79, 79]);
        let out = term.output();
        // The editor still moves the cursor, but sets no style.
        assert_eq!(out.contains('\x1b'), escapes, "{out:?}");
        for style in ["\x1b[1", "\x1b[2m", "\x1b[3"] {
            let styled = out.split(style).skip(1).any(|rest| {
                let end = rest.find(|c: char| !c.is_ascii_digit() && c != ';');
                end.is_some_and(|at| rest[at..].starts_with('m'))
            });
            assert!(!styled, "{style:?} in {out:?}");
        }
        term.keys("/exit\r");
        assert_eq!(env.finish(&term).await, 0);
    }
}

#[tokio::test(flavor = "multi_thread")]
async fn a_message_from_the_trust_prompt_is_shown_as_a_prompt() {
    let env = Env::new(vec![say("ok")], json!({"projects": {}})).await;
    let term = env.spawn();
    term.prompt(1).await;
    assert!(term.separators('─').is_empty());
    term.paste("fix\rthis");
    term.keys("\r");
    term.shows_prompt(&["> fix", "  this", "ok"]).await;
    term.prompt(2).await;
    term.keys(CTRL_D);
    assert_eq!(env.finish(&term).await, 0);
}

/// More lines than the screen has.
fn tall() -> Vec<String> {
    (1..=30).map(|n| format!("line {n}")).collect()
}

#[tokio::test(flavor = "multi_thread")]
async fn a_message_taller_than_the_screen_is_shown_whole() {
    let env = Env::new(vec![say("ok")], json!({})).await;
    let term = env.spawn();
    term.prompt(1).await;
    term.paste(&tall().join("\r"));
    term.keys("\r");
    let mut shown: Vec<String> = tall().iter().map(|l| format!("  {l}")).collect();
    shown[0] = "> line 1".into();
    shown.push("ok".into());
    let shown: Vec<&str> = shown.iter().map(String::as_str).collect();
    term.shows_prompt(&shown).await;
    term.prompt(2).await;
    term.keys(CTRL_D);
    assert_eq!(env.finish(&term).await, 0);
}

#[tokio::test(flavor = "multi_thread")]
async fn a_cleared_screen_keeps_the_separator() {
    let env = Env::new(vec![], json!({})).await;
    let term = env.spawn();
    term.shows_prompt(&[">"]).await;
    term.keys("/co");
    term.shows("/co").await;
    // At once, as when typing fast: no key gets lost.
    term.keys(&format!("{CTRL_L}st\r"));
    term.shows_prompt(&["> /cost"]).await;
    // Also when the separator was above an earlier, empty prompt.
    term.prompt(2).await;
    term.keys("\r");
    term.prompt(3).await;
    term.keys(&format!("{CTRL_L}/context\r"));
    term.shows_prompt(&["> /context"]).await;
    term.prompt(4).await;
    // The terminal stayed in raw mode: one switch for each prompt.
    assert_eq!(term.output().matches(PASTE_ON).count(), 4);
    term.keys(CTRL_D);
    assert_eq!(env.finish(&term).await, 0);
}

#[tokio::test(flavor = "multi_thread")]
async fn a_tall_draft_does_not_cost_a_later_prompt_its_separator() {
    let env = Env::new(vec![], json!({})).await;
    let term = env.spawn();
    term.prompt(1).await;
    // The next prompt has no separator of its own.
    term.keys("\r");
    term.prompt(2).await;
    // Shortened.
    term.paste(&format!("/cost{}", "\r".repeat(30)));
    wait_until("the end of the draft", &term, || {
        term.screen.lock().unwrap().screen().cursor_position().0 == ROWS - 1
    })
    .await;
    term.keys(&"\x7f".repeat(30));
    term.keys("\r");
    term.shows_prompt(&["> /cost"]).await;
    term.prompt(3).await;
    // Abandoned.
    term.paste(&tall().join("\r"));
    term.shows("line 30").await;
    term.keys(CTRL_C);
    term.prompt(4).await;
    term.keys("/context\r");
    term.shows_prompt(&["> /context"]).await;
    term.prompt(5).await;
    term.keys(CTRL_D);
    assert_eq!(env.finish(&term).await, 0);
}

#[tokio::test(flavor = "multi_thread")]
async fn a_prompt_after_a_signal_or_a_suspension_has_a_separator() {
    let env = Env::new(vec![], json!({})).await;
    let term = env.spawn_as(r#"run "$@"; echo STOPPED; fg %1; code=$?"#);
    term.prompt(1).await;
    term.keys("unsent");
    term.shows("unsent").await;
    env.kill(libc::SIGINT);
    term.prompt(2).await;
    // Fills the screen, so that the next prompt is at the bottom.
    term.keys("/help\r");
    term.shows_prompt(&["> /help"]).await;
    term.prompt(3).await;
    term.keys("one\ntwo");
    term.shows_prompt(&["> one", "  two"]).await;
    term.keys("\x1a");
    term.shows("STOPPED").await;
    term.prompt(4).await;
    term.keys("\nthree");
    term.shows_prompt(&["> one", "  two", "  three"]).await;
    term.keys(CTRL_C);
    term.prompt(5).await;
    term.keys(CTRL_D);
    assert_eq!(env.finish(&term).await, 0);
}

#[tokio::test(flavor = "multi_thread")]
async fn a_separator_starts_a_new_line_after_echoed_keys() {
    let env = Env::new(vec![say("ok")], json!({})).await;
    let term = env.spawn();
    term.prompt(1).await;
    term.keys("go\r");
    term.prompt(2).await;
    // The terminal echoes this during the command, and the editor reads it later.
    term.keys(&format!("!echo started; {}\r", wait_for("go")));
    term.shows("started\r\n").await;
    term.keys("typed");
    term.shows("typed").await;
    std::fs::write(env.path("work/go"), "").unwrap();
    term.prompt(3).await;
    term.shows_prompt(&["> typed"]).await;
    term.keys(CTRL_C);
    term.prompt(4).await;
    term.keys(CTRL_D);
    assert_eq!(env.finish(&term).await, 0);
}

/// The configuration for a savepoint that is due so many seconds after a turn.
fn savepoint_after(seconds: u64) -> Value {
    json!({
        "prompt_cache_retention": "24h",
        "resume_fresh_tokens": 5,
        "resume_fresh_tokens_with_savepoint": 5,
        "auto_savepoint": true,
        "savepoint_lead": 86_400 - seconds,
    })
}

const LABEL: &str = "cache warm 23h | 10 | <$0.01";

/// The line with the marker of a message and the label, which ends in the last column.
fn labelled(text: &str, columns: u16) -> String {
    let room = usize::from(columns) - LABEL.len();
    format!("{text:room$}{LABEL}")
}

#[tokio::test(flavor = "multi_thread")]
async fn the_label_is_next_to_the_marker_and_not_on_the_separator() {
    let mut config = savepoint_after(0);
    config["auto_savepoint"] = json!(false);
    let env = Env::new(vec![say_with(10, "first")], config).await;
    let term = env.spawn();
    term.prompt(1).await;
    term.keys("hello\r");
    term.shows_prompt(&[&labelled(">", COLUMNS)]).await;
    term.keys("draft");
    term.shows_prompt(&[&labelled("> draft", COLUMNS)]).await;
    // Not all of the label fits next to the input at 25 columns, and nothing at 20. It comes back
    // with the width.
    for (columns, line) in [
        (40, labelled("> draft", 40)),
        (25, "> draft    cache warm 23h".to_string()),
        (20, "> draft".to_string()),
        (COLUMNS, labelled("> draft", COLUMNS)),
    ] {
        term.resize(columns);
        let separator = "─".repeat(usize::from(columns) - 1);
        wait_until(&format!("the prompt at {columns} columns"), &term, || {
            let lines = term.lines();
            let last = lines.iter().rposition(|l| l.starts_with('>')).unwrap();
            lines[last] == line && lines[last - 1] == separator
        })
        .await;
    }
    term.keys(CTRL_C);
    term.prompt(3).await;
    term.keys(CTRL_D);
    assert_eq!(env.finish(&term).await, 0);
}

/// `text` with `label`, if that is not empty, in the last columns.
fn with_label(text: &str, label: &str) -> String {
    if label.is_empty() {
        return text.to_string();
    }
    format!(
        "{text:room$}{label}",
        room = usize::from(COLUMNS) - label.len()
    )
}

/// For calls that cost a cent per 1,000 input tokens.
fn a_cent_per_1k(window: Option<u64>) -> Value {
    let mut config = json!({
        "pricing_per_token": {"*": {"input": 0.00001, "cached_input": 0.00001, "output": 0.0}},
    });
    if let Some(window) = window {
        config["context_window"] = json!(window);
    }
    config
}

#[tokio::test(flavor = "multi_thread")]
async fn the_prompt_shows_the_context_and_the_cost_between_turns() {
    let env = Env::new(
        vec![say_with(61_000, "first"), say_with(30_000, "second")],
        a_cent_per_1k(Some(200_000)),
    )
    .await;
    let term = env.spawn();
    term.prompt(1).await;
    // No call yet, so there is nothing to show.
    term.shows_prompt_end(">").await;
    term.keys("hello\r");
    let label = "61k (31%) | $0.61";
    term.shows_prompt(&[&with_label(">", label)]).await;

    // The cost goes first, then the context, and both come back.
    // One column stays free.
    let fits = |label: &str| format!("> {}", "x".repeat(usize::from(COLUMNS) - 3 - label.len()));
    let mut typed = 0;
    for (draft, label) in [
        (fits(label), label),
        (fits(label) + "x", "61k (31%)"),
        (fits("61k (31%)"), "61k (31%)"),
        (fits("61k (31%)") + "x", ""),
        (fits("61k (31%)"), "61k (31%)"),
        (fits(label), label),
    ] {
        let want = draft.len() - 2;
        match want.checked_sub(typed) {
            Some(more) => term.keys(&"x".repeat(more)),
            None => term.keys(&"\x7f".repeat(typed - want)),
        }
        typed = want;
        term.shows_prompt(&[&with_label(&draft, label)]).await;
    }
    term.keys(CTRL_C);
    term.prompt(3).await;

    // `/new` starts from nothing, and the next turn counts for the new session only.
    term.keys("/new\r");
    term.session_line(2).await;
    term.prompt_after("barehand: session /").await;
    term.shows_prompt_end(">").await;
    term.keys("again\r");
    term.shows_prompt(&[&with_label(">", "30k (15%) | $0.30")])
        .await;
    // `context_window` does not come along to another provider.
    let to = format!("--api-base {} --no-key", env.server.api_base());
    term.keys(&format!("/model openai-chat other {to}\r"));
    term.shows_label(r"[0-9]+k? \| \$0\.30").await;
    term.keys(CTRL_D);
    assert_eq!(env.finish(&term).await, 0);
    // Nothing of it is in the request.
    assert!(!env.server.requests()[1].json().to_string().contains("$0."));
}

#[tokio::test(flavor = "multi_thread")]
async fn the_label_follows_compact_edit_and_a_resume() {
    let mut config = a_cent_per_1k(None);
    config["compaction"] = json!({"keep_recent_tokens": 100});
    let long = "word ".repeat(400);
    let env = Env::new(
        vec![
            say_with(61_000, &"old ".repeat(4_000)),
            say_with(62_000, &long),
            say_with(63_000, "a summary"),
        ],
        config,
    )
    .await;
    let editor = "sed 's/word //g' \"$1\" > \"$OUT/new\" && cat \"$OUT/new\" > \"$1\"";
    std::fs::write(env.path("editor.sh"), editor).unwrap();
    let term =
        env.spawn_as(r#"unset VISUAL; export EDITOR="/bin/sh $OUT/editor.sh"; run "$@"; code=$?"#);
    term.prompt(1).await;
    term.keys("one\r");
    term.shows_label(r"61k \| \$0\.61").await;
    term.keys("two\r");
    term.shows_label(r"62k \| \$1\.23").await;
    term.keys("/compact\r");
    let compacted = term.shows_label(r"([0-9]+k?) \| \$1\.86").await;
    assert_ne!(compacted, "62k");
    term.keys("/edit\r");
    term.shows("the transcript was edited").await;
    wait_until("the size after the edit", &term, || {
        term.label(r"([0-9]+k?) \| \$1\.86")
            .is_some_and(|size| size != compacted)
    })
    .await;
    term.keys(CTRL_D);
    assert_eq!(env.finish(&term).await, 0);

    // The size of the last call is not that of the edited history, which is estimated then.
    let term = env.spawn_as(r#"run "$@" -c; code=$?"#);
    let size = term.shows_label(r"([0-9]+) \| \$1\.86").await;
    assert!(size.parse::<u64>().unwrap() < 1_000);
    term.keys(CTRL_D);
    assert_eq!(env.finish(&term).await, 0);
    assert_eq!(env.server.request_count(), 3);
}

#[tokio::test(flavor = "multi_thread")]
async fn a_reopened_session_shows_its_size_before_the_first_message() {
    let env = Env::new(vec![say_with(61_000, "first")], a_cent_per_1k(None)).await;
    let line = with_label(">", "61k | $0.61");
    let term = env.spawn();
    term.prompt(1).await;
    term.keys("hello\r");
    term.shows_prompt(&[&line]).await;
    term.keys(CTRL_D);
    assert_eq!(env.finish(&term).await, 0);

    let term = env.spawn_as(r#"run "$@" -c; code=$?"#);
    term.shows_prompt_end(&line).await;
    term.keys(CTRL_D);
    assert_eq!(env.finish(&term).await, 0);
}

#[tokio::test(flavor = "multi_thread")]
async fn the_label_does_not_stay_next_to_a_sent_message() {
    let env = Env::new(
        vec![say_with(61_000, "first"), say_with(62_000, "second")],
        a_cent_per_1k(None),
    )
    .await;
    let term = env.spawn();
    term.prompt(1).await;
    term.keys("one\r");
    term.shows_label(r"61k \| \$0\.61").await;
    // `Enter` only takes the match of a history search, and the label is still there.
    term.keys(&format!("{CTRL_R}on"));
    term.shows("(history: on)").await;
    term.keys("\r");
    term.shows_prompt(&[&with_label("> one", "61k | $0.61")])
        .await;
    term.keys("\x15");
    term.keys("two\nlines\r");
    term.shows_label(r"62k \| \$1\.23").await;
    term.keys("/context\r");
    term.shows("62k tokens").await;
    term.prompt(4).await;
    term.shows_label(r"62k \| \$1\.23").await;
    let lines = term.lines();
    for sent in ["> one", "> two", "  lines", "> /context"] {
        assert!(lines.iter().any(|l| l == sent), "{sent}: {lines:#?}");
    }
    assert_eq!(lines.iter().filter(|l| l.contains('$')).count(), 1);
    assert_eq!(env.user_text(1), "two\nlines");
    term.keys(CTRL_D);
    assert_eq!(env.finish(&term).await, 0);
}

#[tokio::test(flavor = "multi_thread")]
async fn a_nearly_full_context_shows_during_a_turn() {
    let mut config = a_cent_per_1k(Some(200_000));
    config["resume_fresh_tokens"] = json!(1_000_000);
    let env = Env::new(
        vec![
            bash_call_with(158_000, &wait_for("one")),
            bash_call_with(164_000, &wait_for("two")),
            say_with(166_000, "done"),
        ],
        config,
    )
    .await;
    let term = env.spawn();
    term.prompt(1).await;
    term.keys("go\r");
    term.phase("running", 0).await;
    assert!(!term.output().contains("context 7"));
    std::fs::write(env.path("work/one"), "").unwrap();
    term.shows(" | context 82%").await;
    // The cost shows only after the turn.
    assert!(!term.output().contains("$1."));
    let line = |draft: &str| {
        let lines = term.lines();
        lines.iter().rfind(|l| l.starts_with(draft)).cloned()
    };
    // The phase stays when the context has no room.
    term.keys(&"x".repeat(56));
    wait_until("the phase alone", &term, || {
        line("> xx").is_some_and(|l| l.contains("running") && !l.contains("context"))
    })
    .await;
    term.keys(&"\x7f".repeat(56));
    wait_until("the context", &term, || {
        line("> ").is_some_and(|l| l.contains("running") && l.ends_with(" | context 82%"))
    })
    .await;
    std::fs::write(env.path("work/two"), "").unwrap();
    term.shows_prompt(&[&with_label(">", "166k (83%) | $4.88")])
        .await;
    term.keys(CTRL_D);
    assert_eq!(env.finish(&term).await, 0);
}

#[tokio::test(flavor = "multi_thread")]
async fn new_labels_leave_one_separator_and_the_draft() {
    let env = Env::new(
        vec![
            say_with(10, "first"),
            say_with(10, "no savepoint").delay(Duration::from_secs(1)),
            say("second"),
        ],
        savepoint_after(5),
    )
    .await;
    let term = env.spawn();
    term.prompt(1).await;
    // Fills the screen, so that the prompt is at the bottom, where another line would scroll.
    term.keys("/help\r");
    term.prompt(2).await;
    term.keys("hello\r");
    term.shows_prompt(&[&labelled(">", COLUMNS)]).await;
    term.keys("one\ntwo");
    let draft = [labelled("> one", COLUMNS), "  two".to_string()];
    term.shows_prompt(&[&draft[0], &draft[1]]).await;
    let before = term.lines();
    assert_eq!(term.separators('─'), [79, 79, 79]);
    assert_eq!(
        env.server.request_count(),
        1,
        "the savepoint came too early"
    );

    term.shows("writing a savepoint").await;
    wait_until("the savepoint", &term, || {
        let out = term.output();
        out.rfind("cache warm") > out.rfind("writing a savepoint")
    })
    .await;
    wait_until("the draft as it was", &term, || term.lines() == before).await;
    term.keys(" three\r");
    term.shows("second").await;
    assert_eq!(env.user_text(2), "one\ntwo three");
    term.prompt_after("second").await;
    term.keys(CTRL_D);
    assert_eq!(env.finish(&term).await, 0);
}

#[tokio::test(flavor = "multi_thread")]
async fn a_prompt_after_a_notice_about_a_savepoint_has_a_separator() {
    let env = Env::new(
        vec![
            say_with(10, "first"),
            say_with(10, "no savepoint").delay(Duration::from_secs(2)),
        ],
        savepoint_after(0),
    )
    .await;
    let term = env.spawn();
    term.prompt(1).await;
    term.keys("hello\r");
    term.shows("writing a savepoint").await;
    // An empty message alone would not get the next prompt a separator.
    term.keys("\r");
    term.shows("the model wrote none").await;
    term.prompt_after("the model wrote none").await;
    term.shows_prompt(&[&labelled(">", COLUMNS)]).await;
    let lines = term.lines();
    let notice = lines
        .iter()
        .rposition(|l| l.contains("asked for a savepoint"));
    let separator = lines.iter().rposition(|l| l.starts_with('─'));
    assert!(notice.is_some() && notice < separator, "{lines:#?}");
    term.keys(CTRL_D);
    assert_eq!(env.finish(&term).await, 0);
}

// ----- type-ahead -----

/// Waits for the file `name` in the work folder.
fn wait_for(name: &str) -> String {
    format!("while [ ! -e {name} ]; do sleep 0.05; done")
}

/// The line with the marker during a turn, but `label` has no spinner and no time.
fn working(text: &str, label: &str) -> String {
    working_at(text, label, COLUMNS)
}

fn working_at(text: &str, label: &str, columns: u16) -> String {
    let room = usize::from(columns) - label.len() - text.width();
    format!("{text}{}{label}", " ".repeat(room))
}

/// The texts of all user messages in request `n`.
fn user_texts(env: &Env, n: usize) -> Vec<String> {
    let body = env.server.requests()[n].json();
    let input = body["input"].as_array().unwrap().clone();
    input
        .iter()
        .filter(|i| i["role"] == "user")
        .map(|i| i["content"][0]["text"].as_str().unwrap().to_string())
        .collect()
}

fn session_dir(env: &Env) -> PathBuf {
    let mut dirs = std::fs::read_dir(env.path("home/sessions")).unwrap();
    dirs.next().unwrap().unwrap().path()
}

#[tokio::test(flavor = "multi_thread")]
async fn a_message_typed_during_a_tool_call_is_in_the_next_request() {
    let env = Env::new(vec![bash_call(&wait_for("go")), say("done")], json!({})).await;
    let term = env.spawn();
    term.prompt(1).await;
    term.keys("run\r");
    let call = "[1] $ while [ ! -e go ]; do sleep 0.05; done";
    let line = "─".repeat(79);
    term.ends_with(&[call, &line, &working(">", "running")])
        .await;
    term.keys("use\nrust\r");
    let queued = ["[queued]", "> use", "  rust", call, &line];
    let label = working(">", "running | 1 queued");
    term.ends_with(&[&queued[..], &[label.as_str()]].concat())
        .await;
    // Commands are not sent as text.
    term.keys("/model gpt-5\r");
    term.shows("/model was not run").await;
    term.keys("/help\r");
    term.shows("switch model").await;
    assert_eq!(env.server.request_count(), 1);
    std::fs::write(env.path("work/go"), "").unwrap();
    term.prompt(2).await;
    assert_eq!(env.server.request_count(), 2);
    assert_eq!(env.user_text(1), "use\nrust");
    // The line of the call is complete, and nothing of the prompts is left.
    let lines = term.lines();
    let result = lines.iter().filter(|l| l.starts_with(call)).count();
    assert_eq!(result, 1, "{lines:#?}");
    assert!(
        lines
            .iter()
            .any(|l| l.starts_with(&format!("{call}  (exit 0")))
    );
    assert!(!lines.iter().any(|l| has_label(l)), "{lines:#?}");
    assert_eq!(term.separators('─'), [79, 79]);
    // It can be recalled.
    assert!(env.read("home/history").contains("use<\\n>rust\n"));
    term.keys(CTRL_D);
    assert_eq!(env.finish(&term).await, 0);
}

#[tokio::test(flavor = "multi_thread")]
async fn a_message_too_late_for_another_call_is_answered() {
    let env = Env::new(
        vec![say("first").delay(Duration::from_secs(2)), say("second")],
        json!({}),
    )
    .await;
    let term = env.spawn();
    term.prompt(1).await;
    term.keys("one\r");
    // The request is out, and its reply ends the turn.
    wait_until("the request", &term, || env.server.request_count() == 1).await;
    term.keys("two\r");
    term.shows("second").await;
    term.prompt(2).await;
    assert_eq!(env.server.request_count(), 2);
    assert_eq!(env.user_text(1), "two");
    let lines = term.lines();
    let at = |text: &str| lines.iter().position(|l| l == text);
    assert!(at("> two") < at("first") && at("first") < at("second"));
    term.keys(CTRL_D);
    assert_eq!(env.finish(&term).await, 0);
}

#[tokio::test(flavor = "multi_thread")]
async fn ctrl_c_keeps_the_draft_and_the_queued_messages() {
    let env = Env::new(vec![sleep_call(), say("after")], json!({})).await;
    let term = env.spawn();
    term.prompt(1).await;
    term.keys("run\r");
    term.turn_prompt_after("$ sleep 60").await;
    term.keys("queued one\r");
    term.shows("| 1 queued").await;
    term.keys("a dra");
    term.shows("a dra").await;
    term.keys(CTRL_C);
    term.shows("interrupted; the session can be resumed").await;
    term.shows("1 queued message was not answered").await;
    term.prompt(2).await;
    term.shows_prompt(&["> a dra"]).await;
    // Saved, but not answered.
    assert_eq!(env.server.request_count(), 1);
    let saved = std::fs::read_to_string(session_dir(&env).join("transcript.json")).unwrap();
    assert!(saved.contains("queued one"));
    term.keys("ft\r");
    term.prompt(3).await;
    let texts = user_texts(&env, 1);
    let own: Vec<&str> = texts.iter().map(String::as_str).collect();
    assert!(own.contains(&"queued one"), "{own:?}");
    assert_eq!(own.last(), Some(&"a draft"));
    term.keys(CTRL_D);
    assert_eq!(env.finish(&term).await, 0);
}

#[tokio::test(flavor = "multi_thread")]
async fn a_failed_turn_saves_the_queued_messages() {
    let env = Env::new(
        vec![
            Reply::status(400, "no").delay(Duration::from_secs(2)),
            say("ok"),
        ],
        json!({}),
    )
    .await;
    let term = env.spawn();
    term.prompt(1).await;
    term.keys("one\r");
    wait_until("the request", &term, || env.server.request_count() == 1).await;
    term.keys("two\r");
    term.shows("1 queued message was not answered").await;
    term.prompt(2).await;
    assert_eq!(env.server.request_count(), 1);
    term.keys("three\r");
    term.prompt(3).await;
    let texts = user_texts(&env, 1);
    assert!(
        texts.ends_with(&["two".into(), "three".into()]),
        "{texts:?}"
    );
}

/// A streamed reply that stops after its first piece.
fn stuck(kind: &str) -> Reply {
    let delta = json!({"type": kind, "delta": "hm"});
    Reply::sse_bytes(format!("event: {kind}\ndata: {delta}\n\ndata: {{}}\n\n").as_bytes())
        .hang_after_frames(1)
}

#[tokio::test(flavor = "multi_thread")]
async fn the_label_says_what_a_turn_waits_for_and_for_how_long() {
    let env = Env::new(
        vec![
            bash_call(&wait_for("go")).delay(Duration::from_secs(4)),
            stuck("response.reasoning_summary_text.delta"),
            stuck("response.output_text.delta"),
        ],
        json!({}),
    )
    .await;
    let term = env.spawn();
    term.prompt(1).await;
    term.keys("run\r");
    term.phase("waiting for model", 1).await;
    // The command prints nothing, and the time goes up.
    term.phase("running", 0).await;
    term.phase("running", 2).await;
    std::fs::write(env.path("work/go"), "").unwrap();
    term.phase("thinking", 1).await;
    term.keys(CTRL_C);
    term.prompt(2).await;
    term.keys("again\r");
    term.phase("writing", 1).await;
    term.keys(CTRL_C);
    term.prompt(3).await;
    assert!(!term.lines().iter().any(|l| has_label(l)));
    term.keys(CTRL_D);
    assert_eq!(env.finish(&term).await, 0);
}

/// Nothing else is drawn when the phase changes, so only the label itself can cover the old one.
#[tokio::test(flavor = "multi_thread")]
async fn a_shorter_label_leaves_nothing_behind() {
    let env = Env::new(
        vec![
            Reply::status(500, "no")
                .retry_after("2")
                .delay(Duration::from_secs(4)),
            say("done"),
        ],
        json!({"stream_max_retries": 1}),
    )
    .await;
    let term = env.spawn();
    term.prompt(1).await;
    term.keys("run\r");
    term.phase("waiting for model", 1).await;
    term.keys("draft");
    term.ends_with(&[&working("> draft", "waiting for model")])
        .await;
    term.phase("retrying", 0).await;
    term.ends_with(&[&"─".repeat(79), &working("> draft", "retrying")])
        .await;
    term.phase("retrying", 1).await;
    term.prompt(2).await;
}

#[tokio::test(flavor = "multi_thread")]
async fn typing_goes_on_while_the_spinner_moves() {
    let env = Env::new(vec![bash_call(&wait_for("go")), say("done")], json!({})).await;
    let term = env.spawn();
    term.prompt(1).await;
    term.keys("run\r");
    term.phase("running", 0).await;
    // The line of the call was new output, for which the editor asks where the cursor is.
    term.keys("|");
    term.ends_with(&[&working("> |", "running")]).await;
    let before = term.output().len();
    let text = "The quick brown fox jumps over the lazy dog";
    for key in text.chars() {
        term.keys(&key.to_string());
        // Between the words, the label is redrawn without a key.
        let pause = if key == ' ' { 300 } else { 40 };
        tokio::time::sleep(Duration::from_millis(pause)).await;
    }
    let draft = format!("> |{text}");
    term.ends_with(&[&working(&draft, "running")]).await;
    let out = term.output();
    let new = &out[before..];
    assert!(!new.contains("\x1b[6n"), "{new:?}");
    let in_place = Regex::new("\x1b7\x1b\\[[0-9]+G").unwrap();
    assert!(in_place.find_iter(new).count() > 3, "{new:?}");
    std::fs::write(env.path("work/go"), "").unwrap();
    term.prompt(2).await;
}

#[tokio::test(flavor = "multi_thread")]
async fn the_label_does_not_move_the_cursor_or_the_draft() {
    let left = "\x1b[D";
    let wrapped = format!("one\n{}", "word ".repeat(25));
    let wide = format!("日本語\n{}", "日本語 ".repeat(15));
    // Needs a row more than the editor counts.
    let miscounted = format!("one\n{}日本", "日本語 ".repeat(22));
    // The draft, how far the cursor goes back, whether there is a label, and whether it moves.
    let cases = [
        (String::new(), 0, true, true),
        ("half".to_string(), 0, true, true),
        ("one\n\ntwo\nthree".to_string(), 0, true, true),
        ("one\n\ntwo\nthree".to_string(), 7, true, true),
        (wrapped.clone(), 0, true, true),
        (wrapped, 60, true, true),
        // The cursor is at the edge, where a terminal has not wrapped the line yet.
        (format!("one\n{}", "x".repeat(78)), 0, true, true),
        (wide, 3, true, true),
        (miscounted.clone(), 0, true, true),
        (miscounted, 3, true, false),
        ("x".repeat(70), 5, false, false),
        ("long ".repeat(30), 100, false, false),
        (tall().join("\n"), 0, false, false),
    ];
    let mut tests = tokio::task::JoinSet::new();
    for (n, (draft, back, room, moves)) in cases.into_iter().enumerate() {
        tests.spawn(async move {
            let env = Env::new(vec![bash_call(&wait_for("go")), say("done")], json!({})).await;
            let term = env.spawn();
            term.prompt(1).await;
            // Most prompts are at the bottom of the screen, where a row too many would scroll.
            if n > 1 {
                term.keys("/help\r");
                term.prompt(2).await;
            }
            term.keys("run\r");
            term.phase("running", 0).await;
            term.keys(&draft);
            term.keys(&left.repeat(back));
            let shown = || (term.lines_without_time(), term.cursor());
            // Until all keys are handled.
            let (mut last, mut same) = (shown(), 0);
            let deadline = Instant::now() + Duration::from_secs(30);
            while same < 5 {
                assert!(
                    Instant::now() < deadline,
                    "the screen does not settle for {draft:?}: {last:#?}"
                );
                tokio::time::sleep(Duration::from_millis(200)).await;
                let now = shown();
                same = if now == last { same + 1 } else { 0 };
                last = now;
            }
            let (lines, cursor) = last;
            let before = term.output().len();
            let labels = lines.iter().filter(|l| l.ends_with(" running")).count();
            assert_eq!(labels, usize::from(room), "{lines:#?}");
            tokio::time::sleep(Duration::from_millis(1300)).await;
            assert_eq!(term.lines_without_time(), lines, "{draft:?}");
            assert_eq!(term.cursor(), cursor, "{draft:?}");
            // Only the label was drawn meanwhile, if anything.
            let drawn = term.output()[before..].to_string();
            assert_eq!(!drawn.is_empty(), moves, "{draft:?}: {drawn:?}");
            assert!(!drawn.contains("\x1b[J"), "{drawn:?}");
            // The draft was whole, and the cursor where it was meant to be.
            term.keys("X\r");
            term.shows("| 1 queued").await;
            std::fs::write(env.path("work/go"), "").unwrap();
            term.prompt(if n > 1 { 3 } else { 2 }).await;
            let mut sent: Vec<char> = draft.chars().collect();
            sent.insert(sent.len() - back, 'X');
            let sent: String = sent.into_iter().collect();
            // Spaces around a message are not sent.
            assert_eq!(env.user_text(1), sent.trim());
        });
    }
    while let Some(done) = tests.join_next().await {
        done.unwrap();
    }
}

#[tokio::test(flavor = "multi_thread")]
async fn the_label_leaves_a_list_and_a_search_alone() {
    let env = Env::new(vec![bash_call(&wait_for("go")), say("done")], json!({})).await;
    for name in ["aa1", "aa2"] {
        std::fs::write(env.path("work").join(name), "").unwrap();
    }
    let term = env.spawn_as(OWN_HOME);
    term.prompt(1).await;
    term.keys("run\r");
    term.phase("running", 0).await;
    term.keys("@a\t");
    let list = [&working("> @aa", "running"), "aa1  aa2"];
    term.ends_with(&list).await;
    let before = term.output().len();
    tokio::time::sleep(Duration::from_millis(1100)).await;
    term.ends_with(&list).await;
    assert!(has_label(&term.output()[before..]));
    // A search has its own text next to the marker, and nothing is drawn over it.
    term.keys(&format!("{CTRL_R}ru"));
    term.shows("(history: ru)").await;
    tokio::time::sleep(Duration::from_millis(300)).await;
    let before = term.output();
    tokio::time::sleep(Duration::from_millis(700)).await;
    assert_eq!(term.output(), before);
    // Esc ends it, and the label goes on.
    term.keys("\x1b");
    term.ends_with(&[&working("> @aa", "running")]).await;
    let before = term.output().len();
    wait_until("the label", &term, || has_label(&term.output()[before..])).await;
    std::fs::write(env.path("work/go"), "").unwrap();
    term.prompt(2).await;
}

#[tokio::test(flavor = "multi_thread")]
async fn a_resize_during_a_turn_leaves_one_label() {
    let env = Env::new(vec![bash_call(&wait_for("go")), say("done")], json!({})).await;
    let term = env.spawn();
    term.prompt(1).await;
    term.keys("run\r");
    term.phase("running", 0).await;
    term.keys("draft");
    term.ends_with(&[&working("> draft", "running")]).await;
    for columns in [60, 100, 16, COLUMNS] {
        term.resize(columns);
        let line = match columns {
            // It does not fit.
            16 => "> draft".to_string(),
            _ => working_at("> draft", "running", columns),
        };
        term.ends_with(&[&"─".repeat(usize::from(columns) - 1), &line])
            .await;
        tokio::time::sleep(Duration::from_millis(500)).await;
        term.ends_with(&[&line]).await;
        let lines = term.lines();
        let labels = lines.iter().filter(|l| has_label(l)).count();
        assert_eq!(labels, usize::from(columns != 16), "{lines:#?}");
    }
    std::fs::write(env.path("work/go"), "").unwrap();
    term.prompt(2).await;
}

/// The line of the call then needs three rows, and the editor counts two. It draws its label a row
/// too high, and one next to the marker would be the second.
#[tokio::test(flavor = "multi_thread")]
async fn a_wide_command_that_wraps_after_a_resize_gets_no_second_label() {
    let command = format!("sh w {}x", "日".repeat(20));
    let env = Env::new(vec![bash_call(&command), say("done")], json!({})).await;
    std::fs::write(env.path("work/w"), wait_for("go")).unwrap();
    let term = env.spawn();
    term.prompt(1).await;
    term.keys("run\r");
    term.phase("running", 0).await;
    term.keys("draft");
    term.ends_with(&[&working("> draft", "running")]).await;
    let before = term.output().len();
    term.resize(26);
    wait_until("the prompt at 26 columns", &term, || {
        term.output()[before..].contains(&format!("{}\x1b", "─".repeat(25)))
    })
    .await;
    tokio::time::sleep(Duration::from_millis(1000)).await;
    let lines = term.lines();
    let labels = lines.iter().filter(|l| has_label(l)).count();
    assert_eq!(labels, 1, "{lines:#?}");
    // With room for the line, the label moves again.
    term.resize(COLUMNS);
    term.ends_with(&[&working("> draft", "running")]).await;
    let before = term.output().len();
    wait_until("the label", &term, || has_label(&term.output()[before..])).await;
    std::fs::write(env.path("work/go"), "").unwrap();
    term.prompt(2).await;
}

#[tokio::test(flavor = "multi_thread")]
async fn without_the_spinner_the_time_still_goes_up() {
    let env = Env::new(
        vec![bash_call(&wait_for("go")), say("done")],
        json!({"spinner": false}),
    )
    .await;
    let term = env.spawn();
    term.prompt(1).await;
    term.keys("run\r");
    term.phase("running", 2).await;
    std::fs::write(env.path("work/go"), "").unwrap();
    term.prompt(2).await;
    let out = term.output();
    assert!(!out.contains(|c| ('\u{2800}'..='\u{28ff}').contains(&c)));
}

/// Output of many shapes above a draft: at the top of the screen, at its bottom, and with lines
/// that wrap. Nothing is lost, overwritten, or left behind.
#[tokio::test(flavor = "multi_thread")]
async fn a_draft_survives_output_of_many_lines() {
    for draft in ["half", "one\n\ntwo\nthree", &"wide 日本語 ".repeat(12)] {
        let script = format!("{}; seq 5", wait_for("go"));
        let long = "word ".repeat(50);
        let list: Vec<String> = (1..=40).map(|n| format!("- item {n}")).collect();
        let reply = format!("para\n\n{long}\n\n{}\n\nend", list.join("\n"));
        let env = Env::new(
            vec![
                bash_call(&script),
                bash_call("seq 3"),
                stream(&reply).delay(Duration::from_millis(500)),
            ],
            json!({}),
        )
        .await;
        let term = env.spawn();
        term.prompt(1).await;
        term.keys("run\r");
        term.turn_prompt_after("[1]").await;
        term.keys(draft);
        // The cursor is in the middle.
        term.keys("\x1b[D\x1b[D");
        tokio::time::sleep(Duration::from_millis(300)).await;
        std::fs::write(env.path("work/go"), "").unwrap();
        term.prompt(2).await;
        let lines = term.lines();
        // Everything from the first call on, up to the separator of the next prompt.
        let from = lines.iter().position(|l| l.starts_with("[1] $")).unwrap();
        let to = lines.iter().rposition(|l| l.starts_with('─')).unwrap();
        let shown = &lines[from..to];
        assert_eq!(
            shown[1..6],
            ["1", "2", "3", "4", "5"].map(|n| format!("    {n}")),
            "{lines:#?}"
        );
        assert!(shown[6].starts_with("[2] $ seq 3  (exit 0"), "{lines:#?}");
        assert_eq!(shown[7..10], ["    1", "    2", "    3"]);
        assert_eq!(shown[10], "para", "{lines:#?}");
        let words: usize = shown.iter().map(|l| l.matches("word").count()).sum();
        assert_eq!(words, 50, "{lines:#?}");
        let items: Vec<&String> = shown.iter().filter(|l| l.contains("item")).collect();
        assert_eq!(items.len(), 40, "{lines:#?}");
        assert_eq!(shown.last().unwrap(), "end", "{lines:#?}");
        assert_eq!(term.separators('─'), [79, 79], "{lines:#?}");
        term.keys("X\r");
        term.prompt(3).await;
        let mut sent: Vec<char> = draft.chars().collect();
        sent.insert(sent.len() - 2, 'X');
        let sent: String = sent.into_iter().collect();
        assert_eq!(env.user_text(3), sent.trim());
        term.keys(CTRL_D);
        assert_eq!(env.finish(&term).await, 0);
    }
}

/// The editor draws over the whole screen then, also over output it printed just before.
#[tokio::test(flavor = "multi_thread")]
async fn a_draft_taller_than_the_screen_costs_no_output() {
    let env = Env::new(
        vec![
            bash_call(&format!("{}; seq 3", wait_for("go"))),
            bash_call(&format!("{}; seq 4 5", wait_for("end"))),
            stream("para\n\nend"),
            say("ok"),
        ],
        json!({}),
    )
    .await;
    let term = env.spawn();
    term.prompt(1).await;
    term.keys("run\r");
    term.turn_prompt_after("[1]").await;
    term.paste(&tall().join("\r"));
    term.shows("line 30").await;
    std::fs::write(env.path("work/go"), "").unwrap();
    term.shows("(exit 0").await;
    std::fs::write(env.path("work/end"), "").unwrap();
    // The label has no room next to the draft.
    term.shows("end\r\n").await;
    term.prompt_after("end\r\n").await;
    tokio::time::sleep(Duration::from_millis(300)).await;
    let lines = term.lines();
    let results: Vec<&str> = lines
        .iter()
        .map(|l| l.trim())
        .filter(|l| ["1", "2", "3", "4", "5", "para", "end"].contains(l) || l.contains("(exit 0"))
        .map(|l| if l.contains("(exit 0") { "call" } else { l })
        .collect();
    let expected = ["call", "1", "2", "3", "call", "4", "5", "para", "end"];
    assert_eq!(results, expected, "{lines:#?}");
    term.keys("\r");
    wait_until("the draft", &term, || env.server.request_count() == 4).await;
    assert_eq!(env.user_text(3), tall().join("\n"));
}

/// The editor asks where the cursor is each time it prints output.
#[tokio::test(flavor = "multi_thread")]
async fn a_terminal_that_stalls_during_a_turn_does_not_cost_the_draft() {
    let env = Env::new(
        vec![
            bash_call(&format!("{}; seq 3", wait_for("go"))),
            bash_call(&wait_for("end")),
            say("done"),
            say("ok"),
        ],
        json!({}),
    )
    .await;
    let term = env.spawn();
    term.prompt(1).await;
    term.keys("run\r");
    term.turn_prompt_after("[1]").await;
    term.keys("one\nhalf");
    term.shows("half").await;
    term.stalled.store(true, Ordering::SeqCst);
    std::fs::write(env.path("work/go"), "").unwrap();
    term.shows("the prompt editor failed").await;
    term.stalled.store(false, Ordering::SeqCst);
    // The turn goes on, and shows its output.
    term.shows("[2]").await;
    std::fs::write(env.path("work/end"), "").unwrap();
    term.prompt(2).await;
    term.shows_prompt(&["> one", "  half"]).await;
    let lines = term.lines();
    for line in ["    1", "    2", "    3", "done"] {
        assert!(lines.iter().any(|l| l == line), "{line:?} in {lines:#?}");
    }
    assert_eq!(term.output().matches("editor failed").count(), 1);
    term.keys(" more\r");
    term.prompt(3).await;
    assert_eq!(env.user_text(3), "one\nhalf more");
    term.keys(CTRL_D);
    assert_eq!(env.finish(&term).await, 0);
}

/// The prompt goes to stderr, so there is nothing to erase on the terminal.
#[tokio::test(flavor = "multi_thread")]
async fn output_is_left_alone_when_stderr_is_not_the_terminal() {
    let env = Env::new(vec![bash_call("seq 5"), say("done")], json!({})).await;
    let term = env.spawn_as(r#"run "$@" 2> "$OUT/err"; code=$?"#);
    term.shows(PASTE_ON).await;
    term.keys("run\r");
    term.shows("done\r\n").await;
    let lines = term.lines();
    let call = lines.iter().position(|l| l.starts_with("[1] ")).unwrap();
    let output = ["1", "2", "3", "4", "5"].map(|n| format!("    {n}"));
    assert_eq!(lines[call + 1..call + 6], output, "{lines:#?}");
    term.prompt_after("done").await;
    term.keys(CTRL_D);
    assert_eq!(env.finish(&term).await, 0);
    assert!(!has_label(&env.read("err")));
}

#[tokio::test(flavor = "multi_thread")]
async fn output_is_left_alone_when_stderr_is_another_terminal() {
    let env = Env::new(vec![bash_call("seq 5"), say("done")], json!({})).await;
    let (mut master, mut slave) = (0, 0);
    // SAFETY: openpty fills both fds, which nobody else has. The other pointers may be null.
    let (mut other, slave) = unsafe {
        let null = std::ptr::null_mut();
        let ok = libc::openpty(&mut master, &mut slave, null, null.cast(), null.cast());
        assert_eq!(ok, 0);
        (
            std::fs::File::from_raw_fd(master),
            OwnedFd::from_raw_fd(slave),
        )
    };
    // SAFETY: ttyname returns a string for a terminal.
    let name = unsafe { std::ffi::CStr::from_ptr(libc::ttyname(slave.as_raw_fd())) };
    let name = name.to_str().unwrap().to_string();
    let drawn = Arc::new(Mutex::new(Vec::new()));
    let copy = drawn.clone();
    std::thread::spawn(move || {
        let mut buf = [0; 4096];
        while let Ok(n @ 1..) = other.read(&mut buf) {
            copy.lock().unwrap().extend_from_slice(&buf[..n]);
        }
    });
    let term = env.spawn_as(&format!(r#"run "$@" 2> {name}; code=$?"#));
    term.shows(PASTE_ON).await;
    term.keys("run\r");
    term.shows("done\r\n").await;
    let lines = term.lines();
    let call = lines.iter().position(|l| l.starts_with("[1] ")).unwrap();
    let output = ["1", "2", "3", "4", "5"].map(|n| format!("    {n}"));
    assert_eq!(lines[call + 1..call + 6], output, "{lines:#?}");
    term.prompt_after("done").await;
    term.keys(CTRL_D);
    assert_eq!(env.finish(&term).await, 0);
    let drawn = String::from_utf8_lossy(&drawn.lock().unwrap()).into_owned();
    assert!(drawn.contains("> ") && !has_label(&drawn), "{drawn:?}");
}

/// Output would end the search, so it waits.
#[tokio::test(flavor = "multi_thread")]
async fn a_history_search_during_a_turn_holds_the_output_back() {
    let env = Env::new(
        vec![
            bash_call(&wait_for("go")),
            bash_call(&format!("touch second; {}", wait_for("end"))),
            say("done"),
        ],
        json!({}),
    )
    .await;
    let term = env.spawn();
    term.prompt(1).await;
    term.keys("run\r");
    term.turn_prompt_after("[1]").await;
    term.keys("dra");
    term.shows("dra").await;
    term.keys(&format!("{CTRL_R}ru"));
    term.shows("(history: ru)").await;
    std::fs::write(env.path("work/go"), "").unwrap();
    wait_until("the second call", &term, || {
        env.path("work/second").exists()
    })
    .await;
    // The editor looks for output every 100 ms.
    tokio::time::sleep(Duration::from_millis(500)).await;
    term.keys("n");
    term.shows("(history: run)").await;
    assert!(!term.output().contains("(exit 0"), "{:?}", term.output());
    // Esc ends the search, and the draft is back.
    term.keys("\x1b");
    term.shows("(exit 0").await;
    std::fs::write(env.path("work/end"), "").unwrap();
    term.prompt(2).await;
    let lines = term.lines();
    assert!(!lines.iter().any(|l| l.contains("history:")), "{lines:#?}");
    let call = lines.iter().position(|l| l.starts_with("[1] ")).unwrap();
    assert!(lines[call].contains("  (exit 0, "), "{lines:#?}");
    assert!(lines[call + 1].starts_with("[2] "), "{lines:#?}");
    assert_eq!(lines[call + 2], "done", "{lines:#?}");
    term.keys(CTRL_C);
    term.prompt(3).await;
    term.keys(CTRL_D);
    assert_eq!(env.finish(&term).await, 0);
}

/// Ends the session while a command runs, with a message queued. Returns the exit code.
async fn ended_during_a_turn(end: impl Fn(&Env, &Term)) -> i32 {
    let env = Env::with_keyboard(vec![sleep_call()], json!({})).await;
    let term = env.spawn();
    term.prompt(1).await;
    term.keys("run\r");
    term.turn_prompt_after("$ sleep 60").await;
    term.keys("queued one\r");
    term.shows("| 1 queued").await;
    term.keys("draft");
    term.shows("draft").await;
    end(&env, &term);
    let code = env.finish(&term).await;
    if code != 128 + libc::SIGQUIT {
        let saved = std::fs::read_to_string(session_dir(&env).join("transcript.json")).unwrap();
        assert!(saved.contains("queued one"), "{saved}");
    }
    code
}

#[tokio::test(flavor = "multi_thread")]
async fn signals_during_a_turn_restore_the_terminal() {
    let codes = tokio::join!(
        ended_during_a_turn(|env, _| env.kill(libc::SIGTERM)),
        ended_during_a_turn(|env, _| env.kill(libc::SIGHUP)),
        ended_during_a_turn(|env, _| env.kill(libc::SIGQUIT)),
    );
    assert_eq!(codes, (143, 128 + libc::SIGHUP, 128 + libc::SIGQUIT));
}

/// Nothing is dropped then: the signal handler itself ends the process.
#[tokio::test(flavor = "multi_thread")]
async fn sigquit_kills_a_login_shell_that_hangs() {
    let env = Env::new(vec![], json!({})).await;
    std::fs::create_dir_all(env.path("user")).unwrap();
    let profile = "sleep 600 & echo $$ $! > ~/pids.tmp; mv ~/pids.tmp ~/pids; wait\n";
    std::fs::write(env.path("user/.bash_profile"), profile).unwrap();
    let term = env.spawn();
    term.prompt(1).await;
    wait_until("the login shell", &term, || env.path("user/pids").exists()).await;
    let pids = env.read("user/pids");
    let pids: Vec<i32> = pids
        .split_whitespace()
        .map(|p| p.parse().unwrap())
        .collect();
    // SAFETY: signal 0 only looks whether the process is there.
    let running = || pids.iter().any(|pid| unsafe { libc::kill(*pid, 0) } == 0);
    assert!(running());
    env.kill(libc::SIGQUIT);
    assert_eq!(env.finish(&term).await, 128 + libc::SIGQUIT);
    let deadline = Instant::now() + Duration::from_secs(5);
    while running() {
        if Instant::now() > deadline {
            // SAFETY: the login shell leads this group, and something in it still runs.
            unsafe { libc::kill(-pids[0], libc::SIGKILL) };
            panic!("the login shell still runs");
        }
        tokio::time::sleep(Duration::from_millis(10)).await;
    }
}

/// Leaves its process group, so it outlives a cancellation, and the turn waits for it until there
/// is a file `end`.
const STUBBORN: &str = r#"exec perl -e '$SIG{INT} = "IGNORE"; setpgrp(0, getpgrp(getppid())); open(F, ">on"); select(undef, undef, undef, 0.05) until -e "end"'"#;

/// A message sent after the cancellation is meant for the model.
#[tokio::test(flavor = "multi_thread")]
async fn a_message_after_ctrl_c_is_answered() {
    let env = Env::new(vec![bash_call(STUBBORN), say("done")], json!({})).await;
    let term = env.spawn();
    term.prompt(1).await;
    term.keys("run\r");
    wait_until("the command", &term, || env.path("work/on").exists()).await;
    term.keys("before\r");
    term.shows("1 queued").await;
    term.keys(CTRL_C);
    tokio::time::sleep(Duration::from_millis(500)).await;
    term.keys("after\r");
    term.shows("2 queued").await;
    std::fs::write(env.path("work/end"), "").unwrap();
    term.shows("interrupted; the session can be resumed").await;
    term.shows("done").await;
    let texts = user_texts(&env, 1);
    assert!(
        texts.ends_with(&["before".into(), "after".into()]),
        "{texts:?}"
    );
    term.prompt(2).await;
    term.keys(CTRL_D);
    assert_eq!(env.finish(&term).await, 0);
}

/// The order of the keys counts, however fast they come.
#[tokio::test(flavor = "multi_thread")]
async fn a_message_right_before_ctrl_c_is_not_answered_and_one_right_after_is() {
    for (keys, answered) in [("text\r\x03", false), ("\x03text\r", true)] {
        let env = Env::new(vec![sleep_call(), say("done")], json!({})).await;
        let term = env.spawn();
        term.prompt(1).await;
        term.keys("run\r");
        term.turn_prompt_after("$ sleep 60").await;
        term.keys(keys);
        term.shows("interrupted; the session can be resumed").await;
        term.prompt(2).await;
        assert_eq!(env.server.request_count(), 1 + usize::from(answered));
        let saved = std::fs::read_to_string(session_dir(&env).join("transcript.json")).unwrap();
        assert!(
            saved.contains(r#""text""#) && saved.contains("text"),
            "{saved}"
        );
        assert_eq!(term.output().contains("was not answered"), !answered);
        term.keys(CTRL_D);
        assert_eq!(env.finish(&term).await, 0);
    }
}

/// Messages that cannot be saved after a turn are saved when that works again.
#[tokio::test(flavor = "multi_thread")]
async fn unsaved_messages_are_saved_before_the_session_is_left() {
    // Without a queued message, those of the turn are unsaved.
    for (queued, repaired) in [(true, true), (true, false), (false, true), (false, false)] {
        let env = Env::new(vec![sleep_call()], json!({})).await;
        let term = env.spawn();
        term.prompt(1).await;
        term.keys("run\r");
        term.turn_prompt_after("$ sleep 60").await;
        if queued {
            term.keys("queued one\r");
            term.shows("1 queued").await;
        }
        let path = session_dir(&env).join("transcript.json");
        let good = std::fs::read(&path).unwrap();
        std::fs::write(&path, "{oops").unwrap();
        term.keys(CTRL_C);
        if queued {
            term.shows("messages could not be saved").await;
        }
        term.prompt(2).await;
        if repaired {
            std::fs::write(&path, good).unwrap();
        }
        term.keys("/exit\r");
        assert_eq!(env.finish(&term).await, i32::from(!repaired));
        let reported = term.output().contains("messages could not be saved");
        assert_eq!(reported, queued || !repaired);
        let saved = std::fs::read_to_string(&path).unwrap();
        assert_eq!(saved.contains("queued one"), queued && repaired, "{saved}");
        assert_eq!(
            saved.contains("interrupted by the user"),
            repaired,
            "{saved}"
        );
    }
}

/// The shell that started the process is in the same group.
#[tokio::test(flavor = "multi_thread")]
async fn ctrl_c_on_a_terminal_that_is_not_the_controlling_one_reaches_only_barehand() {
    let env = Env::new(vec![sleep_call()], json!({})).await;
    let term = env.spawn_on(r#"trap 'touch "$OUT/hit"' INT; run "$@"; code=$?"#, false);
    term.prompt(1).await;
    term.keys("run\r");
    term.turn_prompt_after("$ sleep 60").await;
    term.keys(CTRL_C);
    term.shows("interrupted; the session can be resumed").await;
    term.prompt(2).await;
    term.keys(CTRL_D);
    assert_eq!(env.finish(&term).await, 0);
    assert!(!env.path("hit").exists());
}

/// Another process holds the history file, which `barehand` waits a second for.
#[tokio::test(flavor = "multi_thread")]
async fn a_locked_history_does_not_delay_a_message() {
    let env = Env::new(vec![bash_call(&wait_for("go")), say("done")], json!({})).await;
    let term = env.spawn();
    term.prompt(1).await;
    term.keys("run\r");
    term.turn_prompt_after("[1]").await;
    let history = std::fs::File::open(env.path("home/history")).unwrap();
    history.lock().unwrap();
    let start = Instant::now();
    term.keys("in time\r");
    tokio::time::sleep(Duration::from_millis(300)).await;
    std::fs::write(env.path("work/go"), "").unwrap();
    wait_until("the request", &term, || env.server.request_count() == 2).await;
    assert_eq!(env.user_text(1), "in time", "after {:?}", start.elapsed());
}

/// Nothing reads the output any more, so every write to the terminal blocks.
#[tokio::test(flavor = "multi_thread")]
async fn a_terminal_that_takes_no_output_does_not_keep_the_session_from_ending() {
    end_without_output(&[libc::SIGTERM], "143\n").await;
}

/// The turn is over when they come, but the editor has not stopped.
#[tokio::test(flavor = "multi_thread")]
async fn a_second_interrupt_while_the_editor_stops_ends_the_process() {
    end_without_output(&[libc::SIGINT, libc::SIGINT], "130\n").await;
}

/// Output after which the test's terminal takes no more.
const STOP_READING: &str = "stop reading";

/// Sends the signals when the turn is over, but the editor is still stuck in a write.
async fn end_without_output(signals: &[libc::c_int], code: &str) {
    let mut call = json!({"type": "function_call", "status": "completed", "call_id": "c2",
                          "name": "bash"});
    call["arguments"] = json!({"command": wait_for("end")}).to_string().into();
    let text = format!("{STOP_READING}\n{}", "word word\n".repeat(20_000));
    let message = json!({"type": "message", "role": "assistant", "status": "completed",
                         "content": [{"type": "output_text", "text": text}]});
    let env = Env::new(
        vec![completed(json!([message, call])), say("done")],
        json!({}),
    )
    .await;
    let term = env.spawn();
    term.prompt(1).await;
    term.keys("run\r");
    wait_until("the output", &term, || term.paused.load(Ordering::SeqCst)).await;
    std::fs::write(env.path("work/end"), "").unwrap();
    // Saved at the very end of the turn. A signal that still comes before the editor is told to stop
    // counts just the same.
    wait_until("the end of the turn", &term, || {
        let mut sessions = std::fs::read_dir(env.path("home/sessions")).unwrap();
        let meta = sessions.next().unwrap().unwrap().path();
        let meta = std::fs::read_to_string(meta.join(".state/meta.json")).unwrap();
        serde_json::from_str::<Value>(&meta).unwrap()["status"] == "replied"
    })
    .await;
    for (i, signal) in signals.iter().enumerate() {
        if i > 0 {
            env.signal_taken(&term, signals[i - 1]).await;
            // Only now, because the same signal soon after it was taken counts as a copy. Also time
            // in which the first one could wrongly end the process.
            tokio::time::sleep(Duration::from_millis(500)).await;
            assert_eq!(env.read("code"), "");
        }
        env.kill(*signal);
    }
    wait_until("the exit code", &term, || env.read("code").ends_with('\n')).await;
    assert_eq!(env.read("code"), code);
    assert_eq!(env.read("after"), env.read("before"), "terminal settings");
}

/// The second `Ctrl-C` ends the process while the editor is on the screen.
#[tokio::test(flavor = "multi_thread")]
async fn a_second_ctrl_c_restores_the_terminal() {
    let env = Env::with_keyboard(vec![bash_call(STUBBORN)], json!({})).await;
    let term = env.spawn();
    term.prompt(1).await;
    term.keys("run\r");
    wait_until("the command", &term, || env.path("work/on").exists()).await;
    term.turn_prompt_after("[1]").await;
    term.keys("draft");
    term.shows("draft").await;
    term.keys(CTRL_C);
    tokio::time::sleep(Duration::from_millis(500)).await;
    assert!(env.read("code").is_empty());
    term.keys(CTRL_C);
    assert_eq!(env.finish(&term).await, 130);
}

#[tokio::test(flavor = "multi_thread")]
async fn a_turn_can_be_suspended_and_goes_on() {
    let env = Env::with_keyboard(vec![bash_call(&wait_for("go")), say("done")], json!({})).await;
    let term = env.spawn_as(r#"run "$@"; echo STOPPED; fg %1; code=$?"#);
    term.prompt(1).await;
    term.keys("run\r");
    term.turn_prompt_after("[1]").await;
    term.keys("dra");
    term.shows("dra").await;
    term.keys("\x1a");
    term.shows("STOPPED").await;
    term.keyboard_off_at("STOPPED");
    term.turn_prompt_after("STOPPED").await;
    std::fs::write(env.path("work/go"), "").unwrap();
    term.prompt(2).await;
    term.shows_prompt(&["> dra"]).await;
    assert!(term.lines().iter().any(|l| l == "done"));
    term.keys(CTRL_C);
    term.prompt(3).await;
    term.keys(CTRL_D);
    assert_eq!(env.finish(&term).await, 0);
}

/// The search shows fewer rows than the draft has.
#[tokio::test(flavor = "multi_thread")]
async fn suspending_a_history_search_during_a_turn_erases_only_the_prompt() {
    let env = Env::new(vec![bash_call(&wait_for("go")), say("done")], json!({})).await;
    let term = env.spawn_as(r#"run "$@"; echo STOPPED; fg %1; code=$?"#);
    term.prompt(1).await;
    term.keys("run\r");
    term.turn_prompt_after("[1]").await;
    term.keys("one\ntwo\nthree");
    term.shows("three").await;
    term.keys(&format!("{CTRL_R}ru"));
    term.shows("(history: ru)").await;
    term.keys("\x1a");
    term.shows("STOPPED").await;
    term.turn_prompt_after("STOPPED").await;
    std::fs::write(env.path("work/go"), "").unwrap();
    term.prompt(2).await;
    term.shows_prompt(&["> one", "  two", "  three"]).await;
    let lines = term.lines();
    assert!(lines.iter().any(|l| l == "> run"), "{lines:#?}");
    assert_eq!(term.separators('─'), [79, 79], "{lines:#?}");
    assert!(!lines.iter().any(|l| l.contains("history:")), "{lines:#?}");
}

/// Using the terminal would stop a process in the background.
#[tokio::test(flavor = "multi_thread")]
async fn a_turn_started_in_the_background_runs_without_the_prompt() {
    let env = Env::new(vec![say("the reply")], json!({})).await;
    let term = env
        .spawn_as(r#"run "$@" -- hello & while [ ! -e go ]; do sleep 0.1; done; fg %1; code=$?"#);
    term.shows("the reply").await;
    assert!(!has_label(&term.output()));
    std::fs::write(env.path("work/go"), "").unwrap();
    term.prompt(1).await;
    term.keys(CTRL_D);
    assert_eq!(env.finish(&term).await, 0);
}

// ----- the list of /resume -----

const DOWN: &str = "\x1b[B";
const OTHER_SCREEN: &str = "\x1b[?1049h";
const FIRST_SCREEN: &str = "\x1b[?1049l";

/// Writes the files of a session that `/resume` reads. `age_h` hours have passed since its last use.
fn add_session(env: &Env, id: &str, title: Option<&str>, message: &str, age_h: u64) {
    let dir = env.path("home/sessions").join(id);
    std::fs::create_dir_all(dir.join(".state")).unwrap();
    let write = |name: &str, value: Value| {
        std::fs::write(dir.join(name), value.to_string()).unwrap();
    };
    let context = "<context>\n<environment>\ncwd: /\n</environment>\n</context>";
    write(
        "transcript.json",
        json!({"items": [{"type": "message", "role": "user", "content": [
            {"type": "input_text", "text": context}, {"type": "input_text", "text": message}]}]}),
    );
    write("config.json", json!({"workdir": format!("/projects/{id}")}));
    if let Some(title) = title {
        write("session.json", json!({"title": title}));
    }
    write(
        ".state/meta.json",
        json!({"status": "idle", "turn": 3, "cost_usd": 1.25, "cost_known": true}),
    );
    let then = std::time::SystemTime::now() - Duration::from_secs(age_h * 3_600);
    let meta = std::fs::File::options()
        .write(true)
        .open(dir.join(".state/meta.json"))
        .unwrap();
    meta.set_modified(then).unwrap();
}

/// Waits until the screen, without the scrollback, has `text`.
async fn on_screen(term: &Term, text: &str) {
    wait_until(&format!("{text:?} on the screen"), term, || {
        let screen = term.screen.lock().unwrap();
        screen.screen().contents().contains(text)
    })
    .await;
}

fn screen_text(term: &Term) -> String {
    term.screen.lock().unwrap().screen().contents()
}

#[tokio::test(flavor = "multi_thread")]
async fn the_list_of_sessions_is_filtered_and_left() {
    let env = Env::new(vec![], json!({})).await;
    add_session(&env, "s-one", Some("Fix\x1b[2J the\nparser"), "x", 2);
    add_session(
        &env,
        "s-two",
        None,
        "please\x1b]0;evil\x07 update\nthe docs",
        72,
    );
    // Sessions that cannot be read, or only in part.
    let sessions = env.path("home/sessions");
    std::fs::create_dir_all(sessions.join("s-empty")).unwrap();
    std::fs::write(sessions.join("a-file"), "x").unwrap();
    for (id, meta) in [
        ("s-bad", "{"),
        ("s-odd", r#"{"turn": "x", "cost_usd": []}"#),
    ] {
        std::fs::create_dir_all(sessions.join(id).join(".state")).unwrap();
        std::fs::write(sessions.join(id).join(".state/meta.json"), meta).unwrap();
        for name in ["transcript.json", "session.json", "config.json"] {
            std::fs::write(sessions.join(id).join(name), b"\xff[").unwrap();
        }
    }
    let term = env.spawn();
    term.prompt(1).await;
    term.keys("/resume\r");
    on_screen(&term, "Resume a session:").await;
    on_screen(&term, "3/3").await;
    let screen = screen_text(&term);
    let line = |text: &str| {
        let line = screen.lines().find(|l| l.contains(text));
        line.unwrap_or_else(|| panic!("{text:?} in {screen}"))
            .to_string()
    };
    let first = line("Fix the parser");
    for part in ["2h", "$1.25", "/projects/s-one"] {
        assert!(first.contains(part), "{first}");
    }
    assert!(line("please update the docs").contains("3d"));
    // The open session is not on disk yet, so it is not in the list.
    let unknown = |l: &&str| l.contains("?  ") && l.contains("(no message)");
    assert_eq!(screen.lines().filter(unknown).count(), 1, "{screen}");
    assert!(!screen.contains("s-bad"));

    // Enter does nothing when no session matches.
    term.keys("parsr");
    on_screen(&term, "1/3").await;
    term.keys("qq\r");
    on_screen(&term, "no session matches").await;
    let before = term.output().matches(PASTE_ON).count();
    term.keys("\x1b");
    wait_until("the prompt", &term, || {
        term.output().matches(PASTE_ON).count() > before
    })
    .await;
    term.keys("/resume\r");
    wait_until("the list again", &term, || {
        term.output().matches(OTHER_SCREEN).count() == 2
    })
    .await;
    on_screen(&term, "3/3").await;
    term.keys(CTRL_C);
    wait_until("the end of the list", &term, || {
        term.output().matches(FIRST_SCREEN).count() == 2
    })
    .await;
    term.prompt_after(FIRST_SCREEN).await;
    term.keys("/session\r");
    term.shows("cache    ").await;
    // The list left nothing behind, and no other session was opened.
    assert!(!screen_text(&term).contains("Resume a session"));
    assert_eq!(term.output().matches("barehand: session ").count(), 1);
    assert!(!term.output().contains("evil"));
    term.prompt_after("cache    ").await;
    term.keys(CTRL_D);
    assert_eq!(env.finish(&term).await, 0);
}

#[tokio::test(flavor = "multi_thread")]
async fn enter_opens_the_selected_session_unless_it_is_busy() {
    let env = Env::new(vec![say("first"), say("second")], json!({})).await;
    // Two real sessions, of which another process holds the first.
    let term = env.spawn();
    term.prompt(1).await;
    term.keys("alpha topic\r");
    term.prompt_after("first").await;
    term.keys("/new\r");
    term.next_session(2).await;
    term.keys("beta topic\r");
    term.prompt_after("second").await;
    let id_with = |text: &str| {
        let dirs = std::fs::read_dir(env.path("home/sessions")).unwrap();
        let has = |d: &PathBuf| {
            let raw = std::fs::read_to_string(d.join("transcript.json"));
            raw.unwrap().contains(text)
        };
        dirs.map(|d| d.unwrap().path()).find(has).unwrap()
    };
    let alpha = id_with("alpha topic");
    let lock = barehand::SessionLock::acquire(&alpha).unwrap();
    term.keys("/resume\r");
    on_screen(&term, "2/2").await;
    term.keys("alpha\r");
    term.prompt_after("locked by another barehand process")
        .await;
    term.keys("/session\r");
    let beta = id_with("beta topic");
    let report = format!("dir      {}", beta.display());
    wait_until("the same session", &term, || {
        term.output().replace("\r\n", "").contains(&report)
            || term.lines().concat().contains(&report)
    })
    .await;
    drop(lock);

    term.prompt_after("cache    ").await;
    term.keys("/resume\r");
    wait_until("the list again", &term, || {
        term.output().matches(OTHER_SCREEN).count() == 2
    })
    .await;
    on_screen(&term, "2/2").await;
    // The open session is the latest, so the other one is selected already.
    term.keys(DOWN);
    term.keys("\r");
    term.next_session(3).await;
    term.keys(CTRL_D);
    assert_eq!(env.finish(&term).await, 0);
}

/// Holds `barehand` up between two prompts: it reads its configuration before it opens a session.
struct HeldUp {
    config: Vec<u8>,
    path: PathBuf,
}

impl HeldUp {
    /// The next session waits for its configuration.
    fn new(env: &Env) -> Self {
        let path = env.path("home/config.json");
        let config = std::fs::read(&path).unwrap();
        let pipe = env.path("pipe");
        let name = std::ffi::CString::new(pipe.to_str().unwrap()).unwrap();
        // SAFETY: a valid C string.
        assert_eq!(unsafe { libc::mkfifo(name.as_ptr(), 0o600) }, 0);
        std::fs::rename(&pipe, &path).unwrap();
        Self { config, path }
    }

    /// Runs `meanwhile` once `barehand` waits, and lets it go on then.
    async fn during(self, term: &Term, meanwhile: impl FnOnce()) {
        let writer = std::cell::RefCell::new(None);
        wait_until("the configuration to be read", term, || {
            // Fails for as long as nothing reads.
            let mut open = std::fs::OpenOptions::new();
            open.write(true).custom_flags(libc::O_NONBLOCK);
            *writer.borrow_mut() = open.open(&self.path).ok();
            writer.borrow().is_some()
        })
        .await;
        // With it, `Ctrl-C` would not send its signal now.
        wait_until("the keyboard protocol to be off", term, || {
            !keyboard_on(&term.output())
        })
        .await;
        meanwhile();
        // For whatever reads it again.
        std::fs::remove_file(&self.path).unwrap();
        std::fs::write(&self.path, &self.config).unwrap();
        // The process may be gone.
        let _ = writer.take().unwrap().write_all(&self.config);
    }
}

#[tokio::test(flavor = "multi_thread")]
async fn ctrl_d_typed_after_the_list_has_closed_is_not_lost() {
    let env = Env::new(vec![say("first")], json!({})).await;
    let term = env.spawn();
    term.prompt(1).await;
    term.keys("alpha topic\r");
    term.prompt_after("first").await;
    term.keys("/new\r");
    term.next_session(2).await;
    term.keys("/resume\r");
    on_screen(&term, "1/1").await;
    let held_up = HeldUp::new(&env);
    term.keys("\r");
    held_up.during(&term, || term.keys(CTRL_D)).await;
    assert_eq!(env.finish(&term).await, 0);
}

#[tokio::test(flavor = "multi_thread")]
async fn a_message_typed_before_the_prompt_opens_is_sent() {
    let env = Env::new(vec![say("first")], json!({})).await;
    let term = env.spawn();
    term.prompt(1).await;
    let held_up = HeldUp::new(&env);
    term.keys("/new\r");
    held_up.during(&term, || term.keys("typed early\r")).await;
    term.prompt_after("first").await;
    assert!(env.user_text(0).ends_with("typed early"));
    term.keys(CTRL_D);
    assert_eq!(env.finish(&term).await, 0);
}

#[tokio::test(flavor = "multi_thread")]
async fn text_typed_before_the_trust_question_does_not_answer_it() {
    let env = Env::new(vec![], json!({"projects": {}})).await;
    let term = env.spawn();
    term.prompt(1).await;
    // No answer, so the next session asks again.
    term.keys("\r");
    term.prompt(2).await;
    let held_up = HeldUp::new(&env);
    term.keys("/new\r");
    held_up.during(&term, || term.keys("yes\r")).await;
    // The second question.
    term.prompt(3).await;
    // Nothing is left in front of this.
    term.keys("n\r");
    term.prompt(4).await;
    let cfg: Value = serde_json::from_str(&env.read("home/config.json")).unwrap();
    let work = std::fs::canonicalize(env.path("work")).unwrap();
    assert_eq!(cfg["projects"][work.to_str().unwrap()], json!(false));
    term.keys(CTRL_D);
    assert_eq!(env.finish(&term).await, 0);
    assert_eq!(env.server.request_count(), 0);
}

#[tokio::test(flavor = "multi_thread")]
async fn lines_pasted_before_the_prompt_opens_stay_one_draft() {
    let env = Env::new(vec![], json!({})).await;
    let term = env.spawn();
    term.prompt(1).await;
    let held_up = HeldUp::new(&env);
    term.keys("/new\r");
    let paste = || term.paste_if_marked("!touch ran\rnotes\r");
    held_up.during(&term, paste).await;
    term.shows_prompt(&["> !touch ran", "  notes"]).await;
    term.keys(CTRL_C);
    term.prompt(3).await;
    term.keys(CTRL_D);
    assert_eq!(env.finish(&term).await, 0);
    assert!(!env.path("work/ran").exists());
    assert_eq!(env.server.request_count(), 0);
}

/// Neither what was typed before it, nor the rest of a pasted text that has it, is entered.
#[tokio::test(flavor = "multi_thread")]
async fn ctrl_c_before_the_prompt_opens_drops_what_was_typed() {
    for pasted in [false, true] {
        let env = Env::new(vec![], json!({})).await;
        let term = env.spawn();
        term.prompt(1).await;
        let held_up = HeldUp::new(&env);
        term.keys("/new\r");
        let type_it = || {
            if pasted {
                term.paste_if_marked(&format!("notes{CTRL_C}\r!touch ran\r"));
            } else {
                term.keys(&format!("!touch ran\r{CTRL_C}"));
            }
        };
        held_up.during(&term, type_it).await;
        // The second one is abandoned.
        term.prompt(3).await;
        term.keys(CTRL_D);
        assert_eq!(env.finish(&term).await, 0);
        assert!(!env.path("work/ran").exists(), "pasted: {pasted}");
        assert_eq!(env.server.request_count(), 0);
    }
}

#[tokio::test(flavor = "multi_thread")]
async fn a_signal_before_the_prompt_opens_gives_the_terminal_back() {
    for (sig, code) in [(libc::SIGTERM, 143), (libc::SIGQUIT, 128 + libc::SIGQUIT)] {
        let env = Env::with_keyboard(vec![], json!({})).await;
        let term = env.spawn();
        term.prompt(1).await;
        let held_up = HeldUp::new(&env);
        term.keys("/new\r");
        held_up.during(&term, || env.kill(sig)).await;
        assert_eq!(env.finish(&term).await, code);
    }
}

#[tokio::test(flavor = "multi_thread")]
async fn a_signal_in_the_list_gives_the_terminal_back() {
    for (sig, code) in [(libc::SIGTERM, 143), (libc::SIGQUIT, 128 + libc::SIGQUIT)] {
        let env = Env::with_keyboard(vec![], json!({})).await;
        let term = env.spawn();
        term.prompt(1).await;
        // So that there is a session.
        term.keys("!true\r");
        term.prompt(2).await;
        term.keys("/resume\r");
        on_screen(&term, "1/1").await;
        env.kill(sig);
        assert_eq!(env.finish(&term).await, code);
        assert!(term.output().contains(FIRST_SCREEN));
    }
}

#[tokio::test(flavor = "multi_thread")]
async fn closing_the_terminal_in_the_list_ends_the_session() {
    let env = Env::new(vec![], json!({})).await;
    let term = env.spawn();
    term.prompt(1).await;
    // So that there is a session.
    term.keys("!true\r");
    term.prompt(2).await;
    term.keys("/resume\r");
    on_screen(&term, "1/1").await;
    let pid: i32 = env.read("pid").trim().parse().unwrap();
    term.close();
    wait_until("the process to end", &term, || {
        // SAFETY: signal 0 only asks whether the process exists.
        unsafe { libc::kill(pid, 0) != 0 }
    })
    .await;
}

#[tokio::test(flavor = "multi_thread")]
async fn the_list_can_be_suspended() {
    let env = Env::new(vec![], json!({})).await;
    add_session(&env, "s-one", Some("Fix the parser"), "x", 2);
    add_session(&env, "s-two", Some("Update the docs"), "x", 3);
    let term = env.spawn_as(r#"run "$@"; stty -a > "$OUT/stopped"; echo STOPPED; fg %1; code=$?"#);
    term.prompt(1).await;
    term.keys("/resume\r");
    on_screen(&term, "2/2").await;
    term.keys("docs");
    on_screen(&term, "1/2").await;
    term.keys("\x1a");
    term.shows("STOPPED").await;
    assert_eq!(env.read("stopped"), env.read("before"));
    let out = term.output();
    assert!(out.find(FIRST_SCREEN).unwrap() < out.find("STOPPED").unwrap());
    // It is back with the same filter.
    wait_until("the list again", &term, || {
        term.output().matches(OTHER_SCREEN).count() == 2
    })
    .await;
    on_screen(&term, "Resume a session: docs  1/2").await;
    term.keys(CTRL_C);
    wait_until("the end of the list", &term, || {
        let out = term.output();
        out.matches(FIRST_SCREEN).count() == 2
            && out
                .rfind(FIRST_SCREEN)
                .is_some_and(|at| out[at..].contains(PASTE_ON))
    })
    .await;
    term.keys(CTRL_D);
    assert_eq!(env.finish(&term).await, 0);
}

// ----- images -----

fn png(name: &str) -> Vec<u8> {
    let header = b"\x89PNG\r\n\x1a\n\0\0\0\rIHDR\0\0\0\x01\0\0\0\x01";
    [header, name.as_bytes()].concat()
}

/// How many images request `n` has.
fn images(env: &Env, n: usize) -> usize {
    let body = env.server.requests()[n].json().to_string();
    body.matches("data:image/png;base64,").count()
}

#[tokio::test(flavor = "multi_thread")]
async fn images_are_attached_at_the_prompt_and_during_a_turn() {
    let env = Env::new(
        vec![say("first"), bash_call(&wait_for("go")), say("done")],
        json!({}),
    )
    .await;
    std::fs::write(env.path("work/a.png"), png("a")).unwrap();
    std::fs::write(env.path("work/b c.png"), png("b")).unwrap();
    let term = env.spawn();
    term.prompt(1).await;
    // The message comes back to be corrected.
    term.keys("@typo.png @bob\r");
    term.shows("the message was not sent: cannot read typo.png")
        .await;
    term.prompt(2).await;
    term.shows_prompt(&["> @typo.png @bob"]).await;
    assert_eq!(env.server.request_count(), 0);
    term.keys("\x01\x0b@a.png @bob\r");
    term.shows("barehand: attached a.png").await;
    term.prompt(3).await;
    assert!(env.user_text(0).ends_with("@a.png @bob"));
    assert_eq!(images(&env, 0), 1);

    // A dropped file is no command.
    let dropped = env.path("work/b c.png").to_str().unwrap().to_string();
    term.paste(&format!("{} ", dropped.replace(' ', "\\ ")));
    term.keys("\r");
    term.turn_prompt_after("$ while").await;
    assert_eq!(images(&env, 1), 2);

    // The same during a turn.
    term.keys("@typo.png two\r");
    term.shows("the message was not sent: cannot read typo.png")
        .await;
    let line = "─".repeat(79);
    let label = working("> @typo.png two", "running");
    term.ends_with(&[&line, &label]).await;
    std::fs::write(env.path("work/typo.png"), png("typo")).unwrap();
    term.keys("\r");
    term.shows("barehand: attached typo.png").await;
    std::fs::remove_file(env.path("work/typo.png")).unwrap();
    std::fs::write(env.path("work/go"), "").unwrap();
    term.prompt(4).await;
    assert_eq!(env.user_text(2), "@typo.png two");
    assert_eq!(images(&env, 2), 3);
    term.keys(CTRL_D);
    assert_eq!(env.finish(&term).await, 0);
}

/// Puts tools in front of the real ones that act as if `png` were on the clipboard, or nothing.
fn fake_clipboard(env: &Env, png: Option<&[u8]>) {
    let bin = env.path("bin");
    std::fs::create_dir_all(&bin).unwrap();
    std::fs::write(env.path("image"), png.unwrap_or_default()).unwrap();
    let hex: String = png
        .unwrap_or_default()
        .iter()
        .map(|b| format!("{b:02X}"))
        .collect();
    let (mac, linux) = match png {
        Some(_) => (
            format!("echo '«data PNGf{hex}»'"),
            r#"case "$*" in --list-types) echo image/png;; *image/png) cat "$OUT/image";; *) exit 1; esac"#
                .to_string(),
        ),
        None => ("exit 1".to_string(), "exit 1".to_string()),
    };
    for (name, does) in [("osascript", mac), ("wl-paste", linux)] {
        let path = bin.join(name);
        std::fs::write(&path, format!("#!/bin/sh\n{does}\n")).unwrap();
        std::fs::set_permissions(path, std::fs::Permissions::from_mode(0o755)).unwrap();
    }
}

#[tokio::test(flavor = "multi_thread")]
async fn the_image_on_the_clipboard_is_attached() {
    const CTRL_V: &str = "\x16";
    let env = Env::new(
        vec![
            say("first"),
            say("second"),
            bash_call(&wait_for("go")),
            say("done"),
        ],
        json!({}),
    )
    .await;
    fake_clipboard(&env, None);
    let term = env.spawn_as(
        r#"export PATH="$OUT/bin:$PATH" WAYLAND_DISPLAY=w TMPDIR="$OUT"; run "$@"; code=$?"#,
    );
    term.prompt(1).await;
    term.keys("dra");
    term.shows("dra").await;
    term.keys(CTRL_V);
    term.shows("barehand: there is no image on the clipboard")
        .await;
    // The draft is still there.
    term.shows_prompt(&["> dra"]).await;
    fake_clipboard(&env, Some(&png("one")));
    term.keys(&format!("ft{CTRL_V}"));
    term.shows("barehand-clipboard-").await;
    term.keys("end\r");
    term.prompt(3).await;
    let text = env.user_text(0);
    assert!(
        text.contains("draft @/") && text.ends_with(".png end"),
        "{text}"
    );
    assert_eq!(images(&env, 0), 1);

    term.keys("/paste what is this?\r");
    term.prompt(4).await;
    assert!(env.user_text(1).ends_with(".png what is this?"));
    assert_eq!(images(&env, 1), 2);

    // Without a message, it waits in the prompt.
    term.keys("/paste\r");
    term.prompt(5).await;
    assert_eq!(env.server.request_count(), 2);
    term.keys("go\r");
    term.turn_prompt_after("$ while").await;
    assert_eq!(images(&env, 2), 3);

    fake_clipboard(&env, None);
    term.keys(&format!("x{CTRL_V}"));
    let line = "─".repeat(79);
    let none = "barehand: there is no image on the clipboard";
    let call = "[1] $ while [ ! -e go ]; do sleep 0.05; done";
    term.ends_with(&[none, call, &line, &working("> x", "running")])
        .await;
    fake_clipboard(&env, Some(&png("two")));
    term.keys(&format!("{CTRL_V}\r"));
    term.shows("| 1 queued").await;
    std::fs::write(env.path("work/go"), "").unwrap();
    term.prompt(6).await;
    assert_eq!(images(&env, 3), 4);
    term.keys(CTRL_D);
    assert_eq!(env.finish(&term).await, 0);
}

#[tokio::test(flavor = "multi_thread")]
async fn a_clipboard_that_fails_as_the_turn_ends_does_not_block_the_prompt() {
    let env = Env::new(vec![bash_call(&wait_for("go")), say("done")], json!({})).await;
    fake_clipboard(&env, None);
    for name in ["osascript", "wl-paste"] {
        // Longer than `barehand` waits.
        let script = "#!/bin/sh\ntouch \"$OUT/asked\"; exec sleep 20\n";
        std::fs::write(env.path("bin").join(name), script).unwrap();
    }
    let term = env.spawn_as(r#"export PATH="$OUT/bin:$PATH" WAYLAND_DISPLAY=w; run "$@"; code=$?"#);
    term.prompt(1).await;
    term.keys("run\r");
    term.turn_prompt_after("$ while").await;
    term.keys("dra\x16");
    wait_until("the clipboard tool", &term, || env.path("asked").exists()).await;
    std::fs::write(env.path("work/go"), "").unwrap();
    term.prompt(2).await;
    term.shows_prompt(&["> dra"]).await;
    let out = term.output();
    assert!(out.contains("does not answer"), "{out:?}");
    // A message for `/paste` is not lost either.
    fake_clipboard(&env, None);
    term.keys("\x01\x0b/paste look\r");
    term.prompt(3).await;
    term.shows_prompt(&["> /paste look"]).await;
    assert_eq!(env.server.request_count(), 2);
    term.keys(&format!("\x01\x0b{CTRL_D}"));
    assert_eq!(env.finish(&term).await, 0);
}

#[tokio::test(flavor = "multi_thread")]
async fn a_rejected_message_is_printed_without_the_editor() {
    let env = Env::new(vec![], json!({})).await;
    let term = env.spawn_as(r#"export TERM=dumb; run "$@"; code=$?"#);
    term.shows("> ").await;
    term.keys("@typo.png look\r");
    term.shows("not sent, enter it again: @typo.png look").await;
    term.keys("/exit\r");
    assert_eq!(env.finish(&term).await, 0);
    assert_eq!(env.server.request_count(), 0);
}

#[tokio::test(flavor = "multi_thread")]
async fn a_message_is_back_in_the_prompt_if_the_session_cannot_be_created() {
    let env = Env::new(vec![say("ok")], json!({})).await;
    std::fs::write(env.path("home/sessions"), "").unwrap();
    let term = env.spawn();
    term.prompt(1).await;
    term.keys("hello\r");
    term.prompt(2).await;
    term.ends_with(&["> hello"]).await;
    std::fs::remove_file(env.path("home/sessions")).unwrap();
    term.keys("\r");
    term.prompt(3).await;
    assert!(env.user_text(0).ends_with("hello"));
    term.keys(CTRL_D);
    assert_eq!(env.finish(&term).await, 0);
}

/// An image whose copy cannot be stored is refused before its message is queued.
#[tokio::test(flavor = "multi_thread")]
async fn a_message_during_a_turn_comes_back_if_its_image_cannot_be_stored() {
    let env = Env::new(vec![bash_call(&wait_for("go")), say("done")], json!({})).await;
    std::fs::write(env.path("work/a.png"), png("a")).unwrap();
    let term = env.spawn();
    term.prompt(1).await;
    term.keys("run\r");
    term.turn_prompt_after("$ while").await;
    let images_dir = session_dir(&env).join(".state/images");
    std::fs::remove_dir(&images_dir).unwrap();
    std::fs::write(&images_dir, "").unwrap();
    term.keys("@a.png look\r");
    term.shows("the message was not sent: cannot attach a.png")
        .await;
    let line = "─".repeat(79);
    term.ends_with(&[&line, &working("> @a.png look", "running")])
        .await;
    std::fs::remove_file(&images_dir).unwrap();
    std::fs::create_dir(&images_dir).unwrap();
    term.keys("\r");
    term.shows("| 1 queued").await;
    std::fs::write(env.path("work/go"), "").unwrap();
    term.prompt(2).await;
    assert_eq!(images(&env, 1), 1);
    term.keys(CTRL_D);
    assert_eq!(env.finish(&term).await, 0);
}

// ----- !cmd and /edit -----

#[tokio::test(flavor = "multi_thread")]
async fn ctrl_c_stops_a_shell_command_and_the_prompt_works_again() {
    let env = Env::with_keyboard(vec![say("a reply")], json!({})).await;
    let term = env.spawn();
    term.prompt(1).await;
    // It has no terminal, so it cannot wait there for a password.
    term.keys("!(: < /dev/tty) || echo no terminal; sleep 60; echo not reached\r");
    term.shows("\nno terminal").await;
    term.keyboard_off_at("\nno terminal");
    term.keys(CTRL_C);
    term.shows("barehand: stopped").await;
    term.prompt(2).await;
    term.keys("hello\r");
    term.prompt(3).await;
    assert!(env.user_text(0).ends_with("hello"));
    assert!(!term.output().contains("\nnot reached"));
    term.keys(CTRL_D);
    assert_eq!(env.finish(&term).await, 0);
}

#[tokio::test(flavor = "multi_thread")]
async fn a_shell_command_during_a_turn_is_not_sent() {
    let env = Env::new(vec![sleep_call()], json!({})).await;
    let term = env.spawn();
    term.prompt(1).await;
    term.keys("run\r");
    term.turn_prompt_after("sleep 60").await;
    term.keys("!touch ran\r");
    term.shows("the ! command was not run: a turn is running")
        .await;
    term.keys(CTRL_C);
    term.prompt(2).await;
    term.keys(CTRL_D);
    assert_eq!(env.finish(&term).await, 0);
    assert!(!env.path("work/ran").exists());
    assert_eq!(env.server.request_count(), 1);
}

/// A reply that calls `command` after a request with `input` tokens.
fn bash_call_with(input: u64, command: &str) -> Reply {
    completed_with(
        input,
        json!([{"type": "function_call", "status": "completed", "call_id": "c1",
                      "name": "bash", "arguments": json!({"command": command}).to_string()}]),
    )
}

const AS_OF_LAST_CALL: &str = "(as of the last model call; a turn is running)";

/// Opens a session and sends `go`.
async fn start_turn(env: &Env) -> Term {
    let term = env.spawn();
    term.prompt(1).await;
    term.keys("go\r");
    term
}

#[tokio::test(flavor = "multi_thread")]
async fn commands_that_only_read_work_during_a_turn() {
    let first = format!("echo from-first; {}", wait_for("one"));
    let gate = Arc::new(tokio::sync::Notify::new());
    let env = Env::new(
        vec![
            bash_call_with(30_000, &first).hold(&gate),
            bash_call_with(50_000, &wait_for("two")),
            say("done"),
        ],
        json!({"context_window": 200_000}),
    )
    .await;
    let term = start_turn(&env).await;
    // Before the first call has returned, there are no values and no note.
    wait_until("the request", &term, || env.server.request_count() == 1).await;
    term.keys("/context\r");
    term.ends_with(&[
        "no model calls yet",
        &"─".repeat(79),
        &working(">", "waiting for model"),
    ])
    .await;
    term.keys("/cost\r");
    term.shows("| no model calls yet").await;
    assert!(!term.output().contains(AS_OF_LAST_CALL));
    gate.notify_one();

    term.turn_prompt_after("$ echo from-first").await;
    term.keys("/session\r");
    term.shows("cache    ").await;
    term.keys("/context\r");
    term.shows("30k of 200k tokens (15%)").await;
    term.shows(AS_OF_LAST_CALL).await;
    term.keys("/cost\r");
    term.shows("1 call | 30k tokens in").await;
    wait_until("the note of /cost", &term, || {
        term.output().matches(AS_OF_LAST_CALL).count() >= 2
    })
    .await;
    for keys in ["/output\r", "/output 1\r"] {
        term.keys(keys);
    }
    let running = "tool call 1 is still running";
    wait_until("both notices", &term, || {
        term.output().matches(running).count() >= 2
    })
    .await;
    term.keys("/output 7\r");
    term.shows("no tool call 7; the only one is 1").await;

    std::fs::write(env.path("work/one"), "").unwrap();
    term.turn_prompt_after("$ while [ ! -e two ]").await;
    term.keys("/context\r");
    term.shows("50k of 200k tokens (25%)").await;
    term.keys("/cost\r");
    term.shows("2 calls | 80k tokens in").await;
    // The last finished call, not the one that runs.
    term.keys("/output\r");
    wait_until("the output of the first call", &term, || {
        let lines = term.lines();
        let at = lines
            .iter()
            .position(|l| l.starts_with("$ echo from-first"));
        at.is_some_and(|at| lines[at + 1] == "from-first" && lines[at + 2].starts_with("(exit 0"))
    })
    .await;
    // What is typed next, after a command, is a draft that stays.
    term.keys("/session\rmy draft");
    wait_until("the draft", &term, || {
        let lines = term.lines_without_time();
        lines.contains(&working("> my draft", "running"))
    })
    .await;
    assert_eq!(env.server.request_count(), 2);
    std::fs::write(env.path("work/two"), "").unwrap();
    term.shows("done").await;
    term.prompt(2).await;
    term.shows_prompt(&[&with_label("> my draft", "1 (0%) | $0.20")])
        .await;
    for n in 1..3 {
        let body = env.server.requests()[n].json();
        // The first message has the environment in front of its text.
        let texts: Vec<&str> = body["input"]
            .as_array()
            .unwrap()
            .iter()
            .filter(|item| item["role"] == "user")
            .flat_map(|item| item["content"].as_array().unwrap())
            .filter_map(|part| part["text"].as_str())
            .collect();
        assert!(texts.contains(&"go"), "{texts:?}");
        assert!(!texts.iter().any(|text| text.starts_with('/')), "{texts:?}");
    }
    term.keys(CTRL_C);
    term.prompt(3).await;
    term.keys(CTRL_D);
    assert_eq!(env.finish(&term).await, 0);
}

#[tokio::test(flavor = "multi_thread")]
async fn a_long_output_is_cut_during_a_turn_and_ctrl_c_still_stops_the_turn() {
    let env = Env::new(
        vec![
            bash_call("seq 1000 | sed s/^/row-/"),
            bash_call("head -c 300000 /dev/zero | tr '\\0' z"),
            sleep_call(),
        ],
        json!({}),
    )
    .await;
    let term = start_turn(&env).await;
    term.turn_prompt_after("$ sleep 60").await;
    term.keys("/output 1\r");
    term.shows("/output 1 shows it after the turn").await;
    let cut = term.output();
    assert!(cut.contains("row-801\r\n") && cut.contains("row-1000\r\n"));
    assert!(!cut.contains("row-800\r\n"));
    assert!(cut.contains("t001_c1.txt, and /output 1"), "{cut}");
    let before = term.output().len();
    term.keys("/output 2\r");
    term.shows("/output 2 shows it after the turn").await;
    let shown = term.output()[before..].matches('z').count();
    assert!((30_000..34_000).contains(&shown), "{shown}");
    term.keys("/output 1\r");
    term.keys(CTRL_C);
    term.shows("interrupted; the session can be resumed").await;
    term.prompt(2).await;
    // Between turns, everything is shown.
    term.keys("/output 1\r");
    term.shows("row-800\r\n").await;
    term.prompt(3).await;
    term.keys(CTRL_D);
    assert_eq!(env.finish(&term).await, 0);
    assert_eq!(env.server.request_count(), 3);
}

#[tokio::test(flavor = "multi_thread")]
async fn other_commands_are_refused_during_a_turn() {
    let env = Env::new(vec![sleep_call()], json!({})).await;
    let term = start_turn(&env).await;
    term.turn_prompt_after("sleep 60").await;
    for name in ["model", "undo", "nonsense"] {
        term.keys(&format!("/{name}\r"));
        term.shows(&format!(
            "/{name} was not run: it does not work during a turn; wait"
        ))
        .await;
    }
    term.keys("/output 1 2\r");
    term.shows("usage: /output [number of a tool call]").await;
    term.keys(CTRL_C);
    term.prompt(2).await;
    term.keys(CTRL_D);
    assert_eq!(env.finish(&term).await, 0);
    assert_eq!(env.server.request_count(), 1);
}

/// What the editor leaves behind, and what is printed then.
#[tokio::test(flavor = "multi_thread")]
async fn the_terminal_works_after_an_editor() {
    const LEAVE_SCREEN: &str = "\x1b[?1049l";
    for (editor, printed) in [
        // Reads a line from the terminal, as an editor does.
        (
            "read line; echo got $line; :",
            "the transcript is unchanged",
        ),
        ("stty raw -echo; false", "failed (exit status: 1)"),
        (
            r#"stty raw -echo; printf "\\033[?1049h\\033[?25l"; kill -9 $$; :"#,
            "failed (signal: 9",
        ),
        // 126 or 127, depending on the shell.
        ("/nonexistent/editor", "failed (exit status: 12"),
        ("", "no editor is set"),
    ] {
        let env = Env::new(vec![say("one"), say("two")], json!({})).await;
        std::fs::write(env.path("editor"), editor).unwrap();
        let term = env
            .spawn_as(r#"unset VISUAL; export EDITOR="$(cat "$OUT/editor")"; run "$@"; code=$?"#);
        term.prompt(1).await;
        term.keys("first\r");
        term.prompt(2).await;
        term.keys("/edit\r");
        if editor.starts_with("read") {
            wait_until("the editor", &term, || {
                term.output().matches("/edit").count() > 0
                    && term.output().rfind(PASTE_OFF) > term.output().rfind(PASTE_ON)
            })
            .await;
            term.keys("typed\r");
            term.shows("got typed").await;
        }
        term.shows(printed).await;
        term.prompt(3).await;
        let out = term.output();
        assert_eq!(
            out.contains(LEAVE_SCREEN),
            editor.contains("1049"),
            "{editor}"
        );
        assert!(!term.screen.lock().unwrap().screen().alternate_screen());
        term.keys("second\r");
        term.prompt(4).await;
        assert!(env.user_text(1).ends_with("second"), "{editor}");
        term.keys(CTRL_D);
        assert_eq!(env.finish(&term).await, 0, "{editor}");
    }
}

/// `Ctrl-C` belongs to the editor.
#[tokio::test(flavor = "multi_thread")]
async fn ctrl_c_in_an_editor_does_not_end_the_session() {
    let env = Env::with_keyboard(vec![say("one")], json!({})).await;
    let term =
        env.spawn_as(r#"unset VISUAL; export EDITOR="echo open; sleep 60; :"; run "$@"; code=$?"#);
    term.prompt(1).await;
    term.keys("first\r");
    term.prompt(2).await;
    term.keys("/edit\r");
    term.shows("open").await;
    term.keyboard_off_at("open");
    term.keys(CTRL_C);
    term.shows("the transcript is unchanged").await;
    term.prompt(3).await;
    term.keys("/exit\r");
    assert_eq!(env.finish(&term).await, 0);
}

#[tokio::test(flavor = "multi_thread")]
async fn a_signal_that_ends_the_session_ends_the_editor() {
    // Also with a shell that waits for its last command instead of being replaced by it.
    for path in ["$PATH", "$OUT/bin:$PATH"] {
        let env = Env::new(vec![say("one")], json!({})).await;
        let shell = env.path("bin/sh");
        std::fs::create_dir_all(env.path("bin")).unwrap();
        std::fs::write(
            &shell,
            "#!/bin/sh\nscript=$2; shift 3\neval \"$script\"\nexit $?\n",
        )
        .unwrap();
        std::fs::set_permissions(&shell, std::fs::Permissions::from_mode(0o755)).unwrap();
        std::fs::write(
            env.path("editor.sh"),
            "stty raw -echo; echo $$ > \"$OUT/editor.pid\"; echo open; exec sleep 60",
        )
        .unwrap();
        let term =
        env.spawn_as(&format!(
            r#"unset VISUAL; export EDITOR="/bin/sh $OUT/editor.sh"; run env PATH="{path}" "$@"; code=$?"#
        ));
        term.prompt(1).await;
        term.keys("first\r");
        term.prompt(2).await;
        term.keys("/edit\r");
        term.shows("open").await;
        env.kill(libc::SIGTERM);
        assert_eq!(env.finish(&term).await, 143);
        let editor: i32 = env.read("editor.pid").trim().parse().unwrap();
        wait_until("the editor to end", &term, || {
            // SAFETY: signal 0 only looks whether the process is there.
            unsafe { libc::kill(editor, 0) != 0 }
        })
        .await;
    }
}

#[tokio::test(flavor = "multi_thread")]
async fn pasted_lines_after_a_mark_are_neither_run_nor_sent() {
    let env = Env::new(vec![say("one")], json!({})).await;
    let term = env.spawn();
    term.prompt(1).await;
    term.paste("!!! note\rtouch ran");
    term.keys("\r");
    term.shows("a ! command has to be on one line").await;
    term.prompt(2).await;
    // The text is back in the prompt.
    term.keys(CTRL_C);
    term.prompt(3).await;
    // Also with nothing else on the line with the mark.
    for (mark, prompts) in [("!", 4), ("!!", 6)] {
        term.paste(&format!("{mark}\rtouch ran"));
        term.keys("\r");
        term.prompt(prompts).await;
        term.keys(CTRL_C);
        term.prompt(prompts + 1).await;
    }
    assert_eq!(term.output().matches("has to be on one line").count(), 3);
    term.keys("![a shot](a.png)\r");
    term.prompt(8).await;
    assert!(env.user_text(0).ends_with("![a shot](a.png)"));
    term.keys(CTRL_D);
    assert_eq!(env.finish(&term).await, 0);
    assert!(!env.path("work/ran").exists());
    assert_eq!(env.server.request_count(), 1);
}

// ----- completion -----

fn write_skill(dir: PathBuf, name: &str) {
    std::fs::create_dir_all(dir.join(name)).unwrap();
    let text = format!("---\nname: {name}\ndescription: d\n---\nbody\n");
    std::fs::write(dir.join(name).join("SKILL.md"), text).unwrap();
}

/// `~` has no skills of the person who runs the tests.
const OWN_HOME: &str = r#"mkdir -p "$OUT/user"; export HOME="$OUT/user"; run "$@"; code=$?"#;

/// Types `typed` and presses `Tab` until it gives `text`. The skills of a project can only be
/// completed once its Git root is known, which nothing on the screen tells.
async fn completes_in_the_end(term: &Term, typed: &str, text: &str) {
    term.keys(typed);
    let line = format!("> {text}");
    let is_there = || term.lines_without_time().iter().rfind(|l| !l.is_empty()) == Some(&line);
    let pressed = std::cell::Cell::new(None::<Instant>);
    wait_until(&line, term, || {
        // Longer than a press can take, or they pile up.
        let is_due = |at: Instant| at.elapsed() > Duration::from_millis(2_500);
        if !is_there() && pressed.get().is_none_or(is_due) {
            pressed.set(Some(Instant::now()));
            term.keys("\t");
        }
        is_there()
    })
    .await;
}

fn write_program(env: &Env, name: &str, script: &str) {
    let path = env.path(name);
    std::fs::create_dir_all(path.parent().unwrap()).unwrap();
    std::fs::write(&path, format!("#!/bin/sh\n{script}\n")).unwrap();
    std::fs::set_permissions(&path, std::fs::Permissions::from_mode(0o755)).unwrap();
}

/// Puts a `git` in front of the real one. It writes its arguments to `git.log`, and then waits
/// while there is a file `hang`.
fn log_git(env: &Env) -> String {
    let script = r#"case "$*" in *core.hooksPath=*) ;; *) echo $$ > "$OUT/git.pid" ;; esac
echo "$*" >> "$OUT/git.log"
while [ -e "$OUT/hang" ]; do sleep 0.05; done
PATH="${PATH#"$OUT/bin:"}"
exec git "$@""#;
    write_program(env, "bin/git", script);
    format!(r#"export PATH="$OUT/bin:$PATH"; {OWN_HOME}"#)
}

/// How often `git` was started, without the snapshots for undo, which are made in the background.
fn git_calls(env: &Env) -> usize {
    let log = env.read("git.log");
    log.lines()
        .filter(|l| !l.contains("core.hooksPath="))
        .count()
}

fn git_init(env: &Env, folder: &str) {
    let mut git = Command::new("git");
    let done = git.args(["init", "-q"]).current_dir(env.path(folder));
    assert!(done.status().unwrap().success());
}

#[tokio::test(flavor = "multi_thread")]
async fn completing_a_command_starts_no_git() {
    let env = Env::new(vec![say("one")], json!({})).await;
    git_init(&env, "work");
    std::fs::create_dir_all(env.path("work/sub")).unwrap();
    write_skill(env.path("work/.agents/skills"), "zdeploy");
    let run = log_git(&env);
    let term = env.spawn_as(&format!("cd sub; {run}"));
    term.prompt(1).await;
    completes_in_the_end(&term, "/zd", "/zdeploy").await;
    let calls = git_calls(&env);
    assert!(calls > 0);
    term.keys("\x15/cont\t");
    term.ends_with(&["> /context"]).await;
    // Another one is seen at once.
    write_skill(env.path("work/.agents/skills"), "zship");
    term.keys("\x15/zs\t");
    term.ends_with(&["> /zship"]).await;
    assert_eq!(git_calls(&env), calls, "{}", env.read("git.log"));
    // The root is not looked up again for the next prompts, only once for the first message.
    term.keys("\x15hello\r");
    term.prompt(2).await;
    term.keys("/zs\t");
    term.ends_with(&["> /zship"]).await;
    assert_eq!(git_calls(&env), calls + 1, "{}", env.read("git.log"));
    term.keys(CTRL_C);
    term.prompt(3).await;
    term.keys(CTRL_D);
    assert_eq!(env.finish(&term).await, 0);
}

/// Also after a switch to a session in another folder.
#[tokio::test(flavor = "multi_thread")]
async fn completion_does_not_wait_for_the_git_root() {
    let env = Env::new(vec![say("one")], json!({})).await;
    std::fs::create_dir_all(env.path("other")).unwrap();
    // The trusted folder has several repositories, and only the skills of the open one count.
    git_init(&env, "work");
    git_init(&env, "other");
    write_skill(env.path(".agents/skills"), "zparent");
    let trusted = std::fs::canonicalize(env.path("")).unwrap();
    let mut cfg: Value = serde_json::from_str(&env.read("home/config.json")).unwrap();
    cfg["projects"] = json!({ trusted.to_string_lossy(): true });
    std::fs::write(env.path("home/config.json"), cfg.to_string()).unwrap();
    let term = env.spawn_as(&format!(r#"cd "$OUT/other"; {OWN_HOME}"#));
    term.prompt(1).await;
    term.keys("hello\r");
    term.prompt(2).await;
    term.keys(CTRL_D);
    assert_eq!(env.finish(&term).await, 0);
    let session = session_dir(&env);
    let session = session.file_name().unwrap().to_string_lossy();
    write_skill(env.path("work/.agents/skills"), "zwork");
    write_skill(env.path("other/.agents/skills"), "zother");
    write_skill(env.path("home/skills"), "own");
    let term = env.spawn_as(&log_git(&env));
    term.prompt(1).await;
    completes_in_the_end(&term, "/zw", "/zwork").await;
    let calls = git_calls(&env);
    std::fs::write(env.path("hang"), "").unwrap();
    term.keys(&format!("\x15/resume {session}\r"));
    term.next_session(2).await;
    wait_until("the lookup", &term, || git_calls(&env) > calls).await;
    // `Ctrl-C` during a turn goes to the whole process group, and must not end the lookup.
    let group = |file: &str| {
        let pid = env.read(file).trim().parse().unwrap();
        // SAFETY: takes no pointers.
        unsafe { libc::getpgid(pid) }
    };
    assert!(group("git.pid") > 0 && group("pid") > 0);
    assert_ne!(group("git.pid"), group("pid"));
    term.keys("/cont\t");
    term.ends_with(&["> /context"]).await;
    term.keys("\x15/ow\t");
    term.ends_with(&["> /own"]).await;
    // Not known yet.
    term.keys("\x15/zo\tx");
    term.ends_with(&["> /zox"]).await;
    std::fs::remove_file(env.path("hang")).unwrap();
    term.keys("\x15");
    completes_in_the_end(&term, "/zo", "/zother").await;
    term.keys("\x15/zw\tx");
    term.ends_with(&["> /zwx"]).await;
    term.keys("\x15/zp\tx");
    term.ends_with(&["> /zpx"]).await;
    term.keys(CTRL_C);
    term.prompt(3).await;
    term.keys(CTRL_D);
    assert_eq!(env.finish(&term).await, 0);
}

/// Waits until the process whose id is in `file` is gone.
async fn is_gone(env: &Env, term: &Term, file: &str) {
    let pid: i32 = env.read(file).trim().parse().unwrap();
    // SAFETY: signal 0 only asks whether there is such a process.
    wait_until(file, term, || unsafe { libc::kill(pid, 0) } != 0).await;
}

#[tokio::test(flavor = "multi_thread")]
async fn a_git_that_hangs_ends_with_the_session() {
    let env = Env::new(vec![say("one"), say("two")], json!({})).await;
    let run = log_git(&env);
    let term = env.spawn_as(&run);
    term.prompt(1).await;
    term.keys("hello\r");
    term.prompt(2).await;
    let session = session_dir(&env);
    let session = session.file_name().unwrap().to_string_lossy();
    term.keys("/new\r");
    term.next_session(2).await;
    // Both sessions have to be on disk.
    term.keys("hello\r");
    term.prompt(4).await;
    let calls = git_calls(&env);
    std::fs::write(env.path("hang"), "").unwrap();
    term.keys(&format!("/resume {session}\r"));
    term.next_session(3).await;
    wait_until("the lookup", &term, || git_calls(&env) > calls).await;
    std::fs::rename(env.path("git.pid"), env.path("first.pid")).unwrap();
    // Back to the other one, which has a lookup of its own.
    let dirs = std::fs::read_dir(env.path("home/sessions")).unwrap();
    let names = dirs.map(|d| d.unwrap().file_name().to_string_lossy().into_owned());
    let other = { names }.find(|name| *name != session).unwrap();
    term.keys(&format!("/resume {other}\r"));
    term.next_session(4).await;
    is_gone(&env, &term, "first.pid").await;
    wait_until("the second lookup", &term, || env.path("git.pid").exists()).await;
    wait_until("its log", &term, || git_calls(&env) > calls + 1).await;
    term.keys(CTRL_D);
    assert_eq!(env.finish(&term).await, 0);
    is_gone(&env, &term, "git.pid").await;
    assert!(env.path("hang").exists());
}

#[cfg(target_os = "macos")]
#[tokio::test(flavor = "multi_thread")]
async fn an_xcrun_that_hangs_ends_with_barehand() {
    let env = Env::new(vec![], json!({})).await;
    let script = r#"echo $$ > "$OUT/xcrun.tmp"; mv "$OUT/xcrun.tmp" "$OUT/xcrun.pid"
while [ -e "$OUT/work" ]; do sleep 0.05; done"#;
    write_program(&env, "bin/xcrun", script);
    let path = r#"export PATH="$OUT/bin:/usr/bin:/bin""#;
    let term = env.spawn_as(&format!("{path}; {OWN_HOME}"));
    term.prompt(1).await;
    wait_until("xcrun", &term, || env.path("xcrun.pid").exists()).await;
    term.keys(CTRL_D);
    assert_eq!(env.finish(&term).await, 0);
    is_gone(&env, &term, "xcrun.pid").await;
}

/// `/usr/bin/git` of macOS is replaced by what `xcrun` finds, if it finds something.
#[cfg(target_os = "macos")]
#[tokio::test(flavor = "multi_thread")]
async fn paths_are_completed_with_the_git_that_xcrun_finds() {
    let real = "echo x >> \"$OUT/real.log\"\nexec /usr/bin/git \"$@\"";
    for (xcrun, is_used) in [
        (
            r#"echo "$*" >> "$OUT/xcrun.log"; echo "$OUT/real/git""#,
            true,
        ),
        (
            r#"echo "$*" >> "$OUT/xcrun.log"; echo "$OUT/real/git"; exit 1"#,
            false,
        ),
        (
            r#"echo "$*" >> "$OUT/xcrun.log"; echo "$OUT/none/git""#,
            false,
        ),
    ] {
        let env = Env::new(vec![], json!({})).await;
        git_init(&env, "work");
        for (name, text) in [("aa.log", ""), ("aa.txt", ""), (".gitignore", "*.log\n")] {
            std::fs::write(env.path("work").join(name), text).unwrap();
        }
        write_program(&env, "bin/xcrun", xcrun);
        write_program(&env, "real/git", real);
        let path = r#"export PATH="$OUT/bin:/usr/bin:/bin""#;
        let term = env.spawn_as(&format!("{path}; {OWN_HOME}"));
        term.prompt(1).await;
        wait_until("xcrun", &term, || env.read("xcrun.log") == "-f git\n").await;
        completes_in_the_end(&term, "@a", "@aa.txt").await;
        if is_used {
            // It may not have been known yet.
            let deadline = Instant::now() + Duration::from_secs(30);
            while env.read("real.log").is_empty() {
                assert!(Instant::now() < deadline, "the real git is not used");
                term.keys("\x15");
                term.ends_with(&[">"]).await;
                completes_in_the_end(&term, "@a", "@aa.txt").await;
            }
            // Gone, as after an update of Xcode: the one in `PATH` still leaves out `aa.log`.
            std::fs::remove_file(env.path("real/git")).unwrap();
            term.keys("\x15");
            term.ends_with(&[">"]).await;
            completes_in_the_end(&term, "@a", "@aa.txt").await;
        }
        assert_eq!(!env.read("real.log").is_empty(), is_used, "{xcrun}");
        assert_eq!(env.read("xcrun.log"), "-f git\n");
        term.keys(CTRL_C);
        term.prompt(2).await;
        term.keys(CTRL_D);
        assert_eq!(env.finish(&term).await, 0);
    }
}

#[tokio::test(flavor = "multi_thread")]
async fn tab_completes_commands_skills_and_paths() {
    let env = Env::new(vec![say("one"), say("two"), say("three")], json!({})).await;
    write_skill(env.path("work/.agents/skills"), "deploy");
    write_skill(env.path("home/skills"), "review");
    std::fs::create_dir_all(env.path("work/my notes")).unwrap();
    std::fs::write(env.path("work/my notes/to do.txt"), "").unwrap();
    let term = env.spawn_as(OWN_HOME);
    term.prompt(1).await;
    // The keys arrive together, and none of them gets lost.
    term.keys("/ses\t\r");
    term.shows("cache    ").await;
    term.prompt(2).await;
    completes_in_the_end(&term, "/dep", "/deploy").await;
    // From the middle of the name, and typing goes on after it.
    term.keys("\x15/depxy\x1b[D\x1b[D\tnow\r");
    term.prompt(3).await;
    assert!(env.user_text(0).contains("Use the skill `deploy`"));
    assert!(env.user_text(0).ends_with("Arguments: now"));
    term.keys("/rev\t\r");
    term.prompt(4).await;
    assert!(env.user_text(1).contains("Use the skill `review`"));
    term.keys("read @my\t\tand @\"my\t\tplease\r");
    term.prompt(5).await;
    assert_eq!(
        env.user_text(2),
        "read @my\\ notes/to\\ do.txt and @\"my notes/to do.txt\" please"
    );
    term.keys(CTRL_D);
    assert_eq!(env.finish(&term).await, 0);
}

#[tokio::test(flavor = "multi_thread")]
async fn skills_of_an_untrusted_folder_are_not_completed() {
    let env = Env::new(vec![], json!({"projects": {}})).await;
    write_skill(env.path("work/.agents/skills"), "zdeploy");
    write_skill(env.path("work/.barehand/skills"), "zship");
    write_skill(env.path("home/skills"), "zown");
    let term = env.spawn_as(OWN_HOME);
    term.prompt(1).await;
    // `Tab` does nothing at the question.
    term.keys("\tn\r");
    term.prompt(2).await;
    term.keys("/z\t");
    term.ends_with(&["> /zown"]).await;
    term.keys("\x15/\t");
    term.shows("/session").await;
    let out = term.output();
    assert!(!out.contains("zdeploy") && !out.contains("zship"));
    term.keys(CTRL_C);
    term.prompt(3).await;
    term.keys(CTRL_D);
    assert_eq!(env.finish(&term).await, 0);
}

#[tokio::test(flavor = "multi_thread")]
async fn the_list_of_completions_closes_with_the_next_key() {
    let env = Env::new(vec![say("one"), say("two")], json!({})).await;
    for name in ["aa1", "aa2"] {
        std::fs::write(env.path("work").join(name), "").unwrap();
    }
    let term = env.spawn_as(OWN_HOME);
    term.prompt(1).await;
    let list = "aa1  aa2";
    term.keys("@a\t");
    term.ends_with(&["> @aa", list]).await;
    // Again, and typing goes on.
    term.keys("\t");
    term.ends_with(&["> @aa", list]).await;
    term.keys("1 b");
    term.ends_with(&["> @aa1 b"]).await;
    term.keys(" @a\t");
    term.ends_with(&["> @aa1 b @aa", list]).await;
    // `Enter` sends the message, with the list on the screen.
    term.keys("\r");
    term.prompt(2).await;
    assert!(env.user_text(0).ends_with("@aa1 b @aa"));
    // Nothing of the list is left by these keys.
    term.keys("@a\t");
    term.ends_with(&["> @aa", list]).await;
    term.keys(CTRL_C);
    term.prompt(3).await;
    term.keys("@a\t");
    term.ends_with(&["> @aa", list]).await;
    // Up leaves the list, and brings back the last message.
    term.keys(&format!("\x15{UP}"));
    term.ends_with(&["> @aa1 b @aa"]).await;
    // In a history search, `Tab` does nothing, and `Enter` still takes the match.
    term.keys(&format!("\x15{CTRL_R}b\t\r"));
    term.ends_with(&["> @aa1 b @aa"]).await;
    term.keys("\r");
    term.prompt(4).await;
    assert_eq!(env.user_text(1), "@aa1 b @aa");
    assert!(
        !term.lines().iter().any(|l| l == list),
        "{:#?}",
        term.lines()
    );
    term.keys(CTRL_D);
    assert_eq!(env.finish(&term).await, 0);
}

#[tokio::test(flavor = "multi_thread")]
async fn completion_works_during_a_turn_and_its_list_survives_output() {
    let command = format!("{}; echo ready", wait_for("go"));
    let env = Env::new(
        vec![
            bash_call(&command),
            bash_call(&wait_for("on")),
            say("done"),
            say("answer"),
        ],
        json!({}),
    )
    .await;
    for name in ["aa1", "aa2"] {
        std::fs::write(env.path("work").join(name), "").unwrap();
    }
    let term = env.spawn_as(OWN_HOME);
    term.prompt(1).await;
    term.keys("run\r");
    term.turn_prompt_after("echo re").await;
    term.keys("@a\t");
    let prompt = working("> @aa", "running");
    let line = "─".repeat(79);
    term.ends_with(&[&line, &prompt, "aa1  aa2"]).await;
    std::fs::write(env.path("work/go"), "").unwrap();
    let second = "[2] $ while [ ! -e on ]; do sleep 0.05; done";
    term.ends_with(&[second, &line, &prompt, "aa1  aa2"]).await;
    let lines = term.lines();
    assert!(lines.iter().any(|l| l.contains("ready")), "{lines:#?}");
    assert_eq!(lines.iter().filter(|l| *l == "aa1  aa2").count(), 1);
    term.keys("2\r");
    term.shows("| 1 queued").await;
    std::fs::write(env.path("work/on"), "").unwrap();
    term.prompt(2).await;
    assert_eq!(env.user_text(2), "@aa2");
    let lines = term.lines();
    assert!(!lines.iter().any(|l| l == "aa1  aa2"), "{lines:#?}");
    term.keys(CTRL_D);
    assert_eq!(env.finish(&term).await, 0);
}

#[tokio::test(flavor = "multi_thread")]
async fn a_long_list_leaves_the_output_above_alone() {
    let env = Env::new(vec![say("the reply")], json!({})).await;
    for n in 0..400 {
        std::fs::write(env.path("work").join(format!("file{n:03}")), "").unwrap();
    }
    let term = env.spawn_as(OWN_HOME);
    term.prompt(1).await;
    term.keys("one\r");
    term.prompt(2).await;
    let before = term.lines();
    let before: Vec<_> = before.iter().filter(|l| !l.is_empty()).collect();
    let above_is_there = || {
        let lines = term.lines();
        // All but the prompt that was replaced.
        for line in &before[..before.len() - 1] {
            assert!(lines.contains(line), "{line:?} is gone: {lines:#?}");
        }
    };
    // The second draft leaves little room for the list. The third leaves none, and takes the whole
    // screen, as it does without a list.
    for rows in [1, 15, 30] {
        term.paste(&format!("{}@f", "x\r".repeat(rows - 1)));
        term.shows_end("@f").await;
        term.keys("\t");
        if rows < 20 {
            term.shows_end(" more").await;
            above_is_there();
        }
        term.keys("0");
        term.shows_end("@file0").await;
        if rows < 20 {
            above_is_there();
        }
        term.keys(CTRL_C);
        term.shows_end(">").await;
    }
    term.keys(CTRL_D);
    assert_eq!(env.finish(&term).await, 0);
}

#[tokio::test(flavor = "multi_thread")]
async fn pasted_tabs_stay() {
    let env = Env::new(vec![say("one")], json!({})).await;
    std::fs::write(env.path("work/aa1"), "").unwrap();
    let term = env.spawn_as(OWN_HOME);
    term.prompt(1).await;
    term.paste("x\t/hel\t@a\t\r\tb\t");
    term.keys("c\r");
    term.prompt(2).await;
    assert!(env.user_text(0).ends_with("x\t/hel\t@a\t\n\tb\tc"));
    term.keys(CTRL_D);
    assert_eq!(env.finish(&term).await, 0);
}

// ----- notifications -----

const BELL: &str = "\x07";
const OSC_9: &str = "\x1b]9;barehand: the turn is over\x07";

/// The output of a session with one turn that takes more than a second. `run` is
/// [`Env::spawn_as`]'s.
async fn turn_with(config: Value, run: &str) -> String {
    let env = Env::new(
        vec![say("reply").delay(Duration::from_millis(1200))],
        config,
    )
    .await;
    let term = env.spawn_as(run);
    if run.contains("-p") {
        assert_eq!(env.finish(&term).await, 0);
        return term.output();
    }
    term.shows("> ").await;
    term.keys("one\r");
    term.shows("reply").await;
    if run.contains("cat") {
        term.ends_with(&["reply", ">"]).await;
    } else {
        term.prompt_after("reply").await;
    }
    term.keys("/exit\r");
    assert_eq!(env.finish(&term).await, 0);
    term.output()
}

#[tokio::test(flavor = "multi_thread")]
async fn a_long_turn_notifies_once_if_configured() {
    const RUN: &str = r#"run "$@"; code=$?"#;
    let on = |how: &str, min: u64| json!({"notify": how, "notify_min_s": min});
    let (bell, osc, default, short) = tokio::join!(
        turn_with(on("bell", 1), RUN),
        turn_with(on("osc9", 1), RUN),
        turn_with(json!({"notify_min_s": 0}), RUN),
        turn_with(on("bell", 20), RUN),
    );
    assert_eq!(bell.matches(BELL).count(), 1);
    assert!(!bell.contains("\x1b]9"));
    // After the reply, and before the prompt is back.
    let at = bell.find(BELL).unwrap();
    assert!(bell[..at].contains("reply") && !bell[..at].contains("/exit"));
    assert_eq!(osc.matches(OSC_9).count(), 1);
    assert_eq!(osc.matches(BELL).count(), 1);
    for quiet in [default, short] {
        assert!(!quiet.contains(BELL) && !quiet.contains("\x1b]9"));
    }
}

#[tokio::test(flavor = "multi_thread")]
async fn headless_runs_and_pipes_get_no_notification() {
    let config = json!({"notify": "bell", "notify_min_s": 0});
    let (headless, piped) = tokio::join!(
        turn_with(config.clone(), r#"run "$@" -p hi; code=$?"#),
        turn_with(config, r#"run "$@" | cat -v; code=0"#),
    );
    assert!(headless.contains("reply") && !headless.contains(BELL));
    // `cat` shows a bell as `^G`.
    assert!(piped.contains("reply") && !piped.contains("^G") && !piped.contains(BELL));
}

#[tokio::test(flavor = "multi_thread")]
async fn a_cancelled_turn_does_not_notify() {
    let config = json!({"notify": "bell", "notify_min_s": 0});
    let env = Env::new(vec![sleep_call(), say("after")], config).await;
    let term = env.spawn();
    term.prompt(1).await;
    term.keys("run\r");
    term.turn_prompt_after("$ sleep 60").await;
    term.keys(CTRL_C);
    term.prompt(2).await;
    assert!(!term.output().contains(BELL));
    // The next one does.
    term.keys("again\r");
    term.prompt(3).await;
    assert_eq!(term.output().matches(BELL).count(), 1);
    term.keys(CTRL_D);
    assert_eq!(env.finish(&term).await, 0);
}

// ----- the certificates of the system -----

/// The second load would wait forever.
#[tokio::test(flavor = "multi_thread")]
async fn the_first_request_waits_for_the_certificates_and_the_prompt_does_not() {
    let replies = vec![
        say("first reply"),
        say("second reply"),
        Reply::sse("anthropic_text.sse"),
    ];
    let env = Env::new(replies, json!({})).await;
    env.hold_certificates();
    let term = env.spawn();
    term.prompt(1).await;
    term.keys("hello");
    term.shows("hello").await;
    term.keys("\r");
    term.phase("waiting for model", 0).await;
    // The turn does not block anything else.
    term.keys("a draft");
    term.shows("a draft").await;
    assert_eq!(env.server.request_count(), 0);
    env.release_certificates().await;
    term.shows("first reply").await;
    assert!(env.user_text(0).ends_with("hello"));
    term.prompt(2).await;
    term.keys(CTRL_C);

    term.prompt(3).await;
    term.keys("/new\r");
    term.next_session(2).await;
    term.keys("again\r");
    term.prompt(5).await;
    term.shows("second reply").await;
    let switch = "/model anthropic claude-opus-5-6 --api-key-env BH_TEST_API_KEY --api-base";
    term.keys(&format!("{switch} {}\r", env.server.root()));
    term.prompt_after("claude-opus-5-6 (anthropic)").await;
    term.keys("to another provider\r");
    term.prompt(7).await;
    term.shows("Hello, world.").await;
    let requests = env.server.requests();
    assert_eq!(requests.len(), 3);
    assert!(requests[2].header("anthropic-version").is_some());
    term.keys("/new\r");
    term.next_session(3).await;
    term.keys(CTRL_D);
    assert_eq!(env.finish(&term).await, 0);
}

#[tokio::test(flavor = "multi_thread")]
async fn ctrl_c_and_ctrl_d_do_not_wait_for_the_certificates() {
    let env = Env::new(vec![], json!({})).await;
    env.hold_certificates();
    let term = env.spawn();
    term.prompt(1).await;
    term.keys("hello\r");
    term.phase("waiting for model", 0).await;
    term.keys(CTRL_C);
    term.shows("interrupted; the session can be resumed").await;
    term.prompt(2).await;
    term.keys(CTRL_D);
    assert_eq!(env.finish(&term).await, 0);
    assert_eq!(env.server.request_count(), 0);
    assert_usage_is_complete(&only_meta(&env));
}

fn only_session(env: &Env) -> PathBuf {
    let sessions = std::fs::read_dir(env.path("home/sessions")).unwrap();
    let mut dirs: Vec<PathBuf> = sessions.map(|e| e.unwrap().path()).collect();
    assert_eq!(dirs.len(), 1);
    dirs.remove(0)
}

/// The `meta.json` of the only session.
fn only_meta(env: &Env) -> Value {
    let meta = std::fs::read(only_session(env).join(".state/meta.json")).unwrap();
    serde_json::from_slice(&meta).unwrap()
}

/// Nothing was sent, so nothing may be missing from the cost.
fn assert_usage_is_complete(meta: &Value) {
    assert_eq!(meta["usage_complete"], true, "{meta}");
    assert_ne!(meta["usage_pending"], true, "{meta}");
}

/// The summary is a request of its own.
#[tokio::test(flavor = "multi_thread")]
async fn ctrl_c_during_compact_does_not_wait_for_the_certificates() {
    let replies = vec![say(&"word ".repeat(4_000)), say("short")];
    let config = json!({"compaction": {"keep_recent_tokens": 100}});
    let env = Env::new(replies, config).await;
    let term = env.spawn();
    term.prompt(1).await;
    term.keys("one\r");
    term.prompt(2).await;
    term.keys("two\r");
    term.prompt(3).await;
    term.keys(CTRL_D);
    assert_eq!(env.finish(&term).await, 0);

    env.hold_certificates();
    let term = env.spawn_as(r#"run "$@" --continue; code=$?"#);
    term.prompt(1).await;
    term.keys("/compact\r");
    term.shows("writing a summary; Ctrl-C stops it").await;
    term.keys(CTRL_C);
    term.shows("stopped; the conversation is unchanged").await;
    term.prompt(2).await;
    term.keys(CTRL_D);
    assert_eq!(env.finish(&term).await, 0);
    assert_eq!(env.server.request_count(), 2);
    assert_usage_is_complete(&only_meta(&env));
}

#[tokio::test(flavor = "multi_thread")]
async fn a_signal_ends_a_headless_run_that_waits_for_the_certificates() {
    let env = Env::new(vec![], json!({})).await;
    env.hold_certificates();
    let term = env.spawn_as(r#"run "$@" -p hi --json; code=$?"#);
    // From then on, signals are handled.
    term.shows("session_start").await;
    env.kill(libc::SIGTERM);
    wait_until("the exit code", &term, || env.read("code").ends_with('\n')).await;
    assert_eq!(env.read("code"), "143\n");
    assert_eq!(env.server.request_count(), 0);
    let meta = only_meta(&env);
    assert_eq!(meta["status"], "interrupted");
    assert_usage_is_complete(&meta);
}

#[tokio::test(flavor = "multi_thread")]
async fn a_missing_key_is_reported_without_the_certificates() {
    for args in [r#""$@""#, r#""$@" -p hi"#] {
        let env = Env::new(vec![], json!({})).await;
        env.hold_certificates();
        let term = env.spawn_as(&format!("unset BH_TEST_API_KEY; run {args}; code=$?"));
        wait_until("the exit code", &term, || env.read("code").ends_with('\n')).await;
        assert_eq!(env.read("code"), "1\n");
        assert!(term.output().contains("BH_TEST_API_KEY"));
    }
}

/// The request has what is there when the wait is over.
#[tokio::test(flavor = "multi_thread")]
async fn an_edit_and_a_message_during_the_wait_for_the_certificates_are_sent() {
    let env = Env::new(vec![say("done")], json!({})).await;
    env.hold_certificates();
    let term = env.spawn();
    term.prompt(1).await;
    term.keys("REMOVED\r");
    term.phase("waiting for model", 0).await;
    let transcript = only_session(&env).join("transcript.json");
    let text = std::fs::read_to_string(&transcript).unwrap();
    assert!(text.contains("REMOVED"));
    std::fs::write(&transcript, text.replace("REMOVED", "EDITED")).unwrap();
    term.keys("typed later\r");
    term.shows("1 queued").await;
    env.release_certificates().await;
    term.shows("done").await;
    let sent = env.server.requests()[0].json().to_string();
    assert!(!sent.contains("REMOVED"), "{sent}");
    assert!(
        sent.contains("EDITED") && sent.contains("typed later"),
        "{sent}"
    );
    term.prompt(2).await;
    assert_eq!(env.server.request_count(), 1);
    term.keys(CTRL_D);
    assert_eq!(env.finish(&term).await, 0);
}

#[tokio::test(flavor = "multi_thread")]
async fn no_savepoint_is_asked_for_if_the_cache_expires_before_the_certificates_are_there() {
    let env = Env::new(
        vec![say_with(10, "first"), say_with(10, "never")],
        json!({
            "prompt_cache_retention": "24h",
            "resume_fresh_tokens": 5,
            "resume_fresh_tokens_with_savepoint": 5,
            "auto_savepoint": true,
            "savepoint_lead": 60,
        }),
    )
    .await;
    let term = env.spawn();
    term.prompt(1).await;
    term.keys("hello\r");
    term.prompt(2).await;
    term.keys(CTRL_D);
    assert_eq!(env.finish(&term).await, 0);

    env.hold_certificates();
    let now = || {
        let since = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH);
        since.unwrap().as_secs_f64()
    };
    // The savepoint is due at once. It takes 15 s, which are left for the first part of this.
    let too_late = now() + 15.0;
    let mut meta = only_meta(&env);
    let turn = meta["turn"].clone();
    meta["last_call_ts"] = json!(too_late + 15.0 - 86_400.0);
    let session = only_session(&env);
    std::fs::write(session.join(".state/meta.json"), meta.to_string()).unwrap();
    let term = env.spawn_as(r#"run "$@" -c; code=$?"#);
    term.shows("writing a savepoint").await;
    while now() < too_late {
        tokio::time::sleep(Duration::from_millis(50)).await;
    }
    env.release_certificates().await;
    let journal = session.join("log/journal.jsonl");
    wait_until("the check", &term, || {
        let journal = std::fs::read_to_string(&journal).unwrap();
        journal.contains(r#""stopped_by":"cache_not_warm""#)
    })
    .await;
    assert_eq!(env.server.request_count(), 1);
    assert_eq!(only_meta(&env)["turn"], turn);
    term.keys(CTRL_D);
    assert_eq!(env.finish(&term).await, 0);
}

/// In a session whose cache is warm, the wait comes before the choice between it and a fresh one.
#[tokio::test(flavor = "multi_thread")]
async fn ctrl_c_during_the_wait_for_the_certificates_gives_the_message_back() {
    let config = json!({"prompt_cache_retention": "24h", "resume_fresh_tokens": 5});
    let env = Env::new(vec![say_with(10, "first"), say("second")], config).await;
    let term = env.spawn();
    term.prompt(1).await;
    term.keys("hello\r");
    term.prompt(2).await;
    term.keys(CTRL_D);
    assert_eq!(env.finish(&term).await, 0);

    env.hold_certificates();
    let term = env.spawn_as(r#"run "$@" -c; code=$?"#);
    term.prompt(1).await;
    term.keys("again\r");
    term.shows("loading the certificates of the system").await;
    term.keys(CTRL_C);
    term.prompt_after("stopped; the message was not sent").await;
    // The label about the cache is on the same line.
    wait_until("the message at the prompt", &term, || {
        let lines = term.lines();
        let last = lines.iter().rfind(|l| !l.is_empty());
        last.is_some_and(|l| l.starts_with("> again"))
    })
    .await;
    assert_eq!(env.server.request_count(), 1);
    // The next try works.
    env.release_certificates().await;
    term.keys("\r");
    term.prompt(3).await;
    assert!(env.user_text(1).ends_with("again"));
    term.keys(CTRL_D);
    assert_eq!(env.finish(&term).await, 0);
}
