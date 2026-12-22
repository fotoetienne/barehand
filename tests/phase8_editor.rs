//! Phase 8: the prompt editor (`src/input.rs`) driven through the real binary on a
//! pseudo-terminal: multiline input, history, signals, and the terminal state afterwards.
#![cfg(unix)]

#[path = "support/mock_server.rs"]
mod mock_server;

use std::io::{Read, Write};
use std::num::NonZeroU16;
use std::os::fd::{AsRawFd, FromRawFd, OwnedFd};
use std::os::unix::fs::PermissionsExt;
use std::os::unix::process::CommandExt;
use std::path::PathBuf;
use std::process::{Child, Command};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use mock_server::{MockServer, Reply};
use serde_json::{Value, json};
use tempfile::TempDir;

const CTRL_C: &str = "\x03";
const CTRL_D: &str = "\x04";
const CTRL_L: &str = "\x0c";
const CTRL_R: &str = "\x12";
const UP: &str = "\x1b[A";
const PASTE_ON: &str = "\x1b[?2004h";
const PASTE_OFF: &str = "\x1b[?2004l";
const COLUMNS: u16 = 80;
const ROWS: u16 = 24;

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
}

impl Env {
    /// `extra` goes into the user's `config.json`. The work folder is trusted.
    async fn new(replies: Vec<Reply>, extra: Value) -> Self {
        let env = Self {
            root: TempDir::new().unwrap(),
            server: MockServer::start(replies).await,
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
            .env("BH_TEST_API_KEY", "sk-test")
            .env_remove("BAREHAND_SESSION")
            // Tests of plain output set it themselves.
            .env_remove("NO_COLOR")
            .stdin(slave.try_clone().unwrap())
            .stdout(slave.try_clone().unwrap())
            .stderr(slave);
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
        answer_queries(writer.clone(), out.clone(), screen.clone(), closed.clone());
        Term {
            closed,
            child,
            writer,
            out,
            screen,
        }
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
        self.read("code").trim().parse().unwrap()
    }

    fn kill(&self, sig: i32) {
        let pid: i32 = self.read("pid").trim().parse().unwrap();
        // SAFETY: the pid is our own live child.
        assert_eq!(unsafe { libc::kill(pid, sig) }, 0);
    }
}

/// Collects the terminal output, draws it on `screen`, and answers what a terminal answers: the
/// cursor position, and the device attributes without the kitty keyboard protocol.
fn answer_queries(
    tty: Arc<Mutex<std::fs::File>>,
    out: Arc<Mutex<String>>,
    screen: Arc<Mutex<vt100::Parser>>,
    closed: Arc<AtomicBool>,
) {
    let mut reader = tty.lock().unwrap().try_clone().unwrap();
    std::thread::spawn(move || {
        let mut buf = [0u8; 4096];
        let mut answered = 0;
        let mut drawn = 0;
        // The start of a character that a read cut off.
        let mut cut: Vec<u8> = Vec::new();
        while !closed.load(Ordering::SeqCst) {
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
            while let Some((at, query)) = ["\x1b[6n", "\x1b[c"]
                .iter()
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
                    _ => format!("\x1b[{};{}R", row + 1, column + 1),
                };
                drop(screen);
                let _ = tty.lock().unwrap().write_all(reply.as_bytes());
            }
            screen.lock().unwrap().process(&text.as_bytes()[drawn..]);
            drawn = text.len();
        }
    });
}

fn nonzero(size: u16) -> NonZeroU16 {
    NonZeroU16::new(size).unwrap()
}

struct Term {
    closed: Arc<AtomicBool>,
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

    fn output(&self) -> String {
        self.out.lock().unwrap().clone()
    }

    /// Waits until the editor has been opened `count` times, trust questions included.
    async fn prompt(&self, count: usize) {
        wait_until("the prompt", self, || {
            self.output().matches(PASTE_ON).count() >= count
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

    /// The width of each separator, made of `dash`.
    fn separators(&self, dash: char) -> Vec<usize> {
        self.lines()
            .iter()
            .filter(|l| !l.is_empty() && l.chars().all(|c| c == dash))
            .map(|l| l.chars().count())
            .collect()
    }

    /// Waits until these lines follow each other, with a separator in front of them.
    async fn shows_prompt(&self, prompt: &[&str]) {
        wait_until(&format!("{prompt:?} below a separator"), self, || {
            self.lines().windows(prompt.len() + 1).any(|lines| {
                lines[0].chars().count() == usize::from(COLUMNS) - 1
                    && lines[0].chars().all(|c| c == '─')
                    && lines[1..] == *prompt
            })
        })
        .await;
    }

    /// Waits until the editor has been opened again after it printed `text`. A key sent before
    /// that may reach the terminal while it is not in raw mode, where `Ctrl-D` gets lost.
    async fn prompt_after(&self, text: &str) {
        wait_until("the next prompt", self, || {
            let out = self.output();
            out.rfind(text)
                .is_some_and(|at| out[at..].contains(PASTE_ON))
        })
        .await;
    }

    async fn shows(&self, text: &str) {
        wait_until(text, self, || self.output().contains(text)).await;
    }
}

impl Drop for Term {
    fn drop(&mut self) {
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

/// Sends `sig` while a draft is being typed, at the trust question or at the prompt.
async fn killed_at_the_prompt(sig: i32, config: Value) -> i32 {
    let env = Env::new(vec![], config).await;
    let term = env.spawn();
    term.prompt(1).await;
    term.keys("draft");
    term.shows("draft").await;
    env.kill(sig);
    let code = env.finish(&term).await;
    // Without a trust decision there is no session yet. `SIGQUIT` ends the process at once.
    if sig != libc::SIGQUIT && !env.read("home/config.json").contains(r#""projects":{}"#) {
        let sessions = std::fs::read_dir(env.path("home/sessions")).unwrap();
        let dirs: Vec<PathBuf> = sessions.map(|e| e.unwrap().path()).collect();
        assert_eq!(dirs.len(), 1);
        let result = std::fs::read_to_string(dirs[0].join("log/result.md")).unwrap();
        assert!(result.starts_with("# interrupted"), "{result}");
    }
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
        let env = Env::new(vec![], json!({})).await;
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
    let env = Env::new(vec![say("ok")], json!({})).await;
    let term = env.spawn_as(r#"run "$@"; echo STOPPED; fg %1; code=$?"#);
    term.prompt(1).await;
    term.keys("dra");
    term.shows("dra").await;
    term.keys("\x1a");
    term.shows("STOPPED").await;
    term.prompt(2).await;
    term.keys("ft\r");
    term.prompt(3).await;
    assert!(env.user_text(0).ends_with("draft"));
    term.keys(CTRL_D);
    assert_eq!(env.finish(&term).await, 0);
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
    let env = Env::new(vec![say("ok").delay(Duration::from_secs(1))], json!({})).await;
    let term = env.spawn();
    term.prompt(1).await;
    term.keys("hello\r");
    wait_until("the turn", &term, || env.server.request_count() == 1).await;
    // As `stty -echo` would during the turn.
    let fd = term.writer.lock().unwrap().as_raw_fd();
    // SAFETY: the calls get a valid fd and termios.
    unsafe {
        let mut t: libc::termios = std::mem::zeroed();
        assert_eq!(libc::tcgetattr(fd, &mut t), 0);
        assert_ne!(t.c_lflag & libc::ICANON, 0, "not raw during a turn");
        t.c_lflag &= !libc::ECHO;
        assert_eq!(libc::tcsetattr(fd, libc::TCSANOW, &t), 0);
    }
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
    assert!(
        out.contains("first \x1b[3mpart\x1b[0m\r\n\r\n\x1b[2m[retrying]\x1b[0m\r\nwhole reply\r\n"),
        "{out:?}"
    );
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
    term.shows("cache warm 23h | context 1").await;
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
    let prompts = out.matches(PASTE_ON).count();
    term.keys(CTRL_C);
    term.prompt(prompts + 1).await;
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
    let env = Env::new(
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
    // Only once, after the first message.
    assert_eq!(term.output().matches(PASTE_OFF).count(), 1);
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
            term.lines().windows(start.len()).any(|l| l == start)
        })
        .await;
        term.keys("hello\r");
        wait_until("the third separator", &term, || {
            term.separators('-') == [79, 79, 79]
        })
        .await;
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
    // Before each prompt, `barehand` waits a second for the lock. It warns only the first time.
    let history = std::fs::File::create(env.path("home/history")).unwrap();
    history.lock().unwrap();
    let term = env.spawn();
    term.prompt(1).await;
    term.keys("go\r");
    term.shows("ok\r\n").await;
    // The terminal echoes this, and the editor reads it later.
    term.keys("typed");
    term.prompt(2).await;
    term.shows_prompt(&["> typed"]).await;
    term.keys(CTRL_C);
    term.prompt(3).await;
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

const LABEL: &str = "cache warm 23h | context 10";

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
    // The label does not fit next to the input at 20 columns, and comes back with the width.
    for (columns, line) in [
        (40, labelled("> draft", 40)),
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
