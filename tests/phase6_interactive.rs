//! Phase 6: the interactive CLI (`src/cli.rs`) driven through the real binary against the
//! mock Responses server: signals, slash commands, the folder trust prompt, cross-process
//! sync, and credential non-leakage.
#![cfg(unix)]

#[path = "support/mock_server.rs"]
mod mock_server;

use std::io::{Read, Write};
use std::os::unix::fs::PermissionsExt;
use std::os::unix::process::CommandExt;
use std::path::{Path, PathBuf};
use std::process::{Child, ChildStdin, Command, Stdio};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use barehand::agent::Agent;
use barehand::config::Config;
use barehand::session::{sha256_hex, write_bytes_atomic};
use barehand::transcript::TranscriptStore;
use mock_server::{MockServer, Reply};
use serde_json::{Value, json};
use tempfile::TempDir;

const API_KEY: &str = "sk-test-SECRET-0123456789abcdef";

// ----- scripted replies -----

fn completed(output: Value) -> Reply {
    let data = json!({"type": "response.completed", "response": {
        "id": "r", "status": "completed", "model": "gpt-5.4", "output": output,
        "usage": {
            "input_tokens": 100,
            "input_tokens_details": {"cached_tokens": 40},
            "output_tokens": 10,
            "output_tokens_details": {"reasoning_tokens": 0},
        },
    }});
    Reply::sse_bytes(format!("event: response.completed\ndata: {data}\n\n").as_bytes())
}

fn say(text: &str) -> Reply {
    completed(
        json!([{"type": "message", "role": "assistant", "status": "completed",
                      "content": [{"type": "output_text", "text": text}]}]),
    )
}

fn call(call_id: &str, command: &str) -> Reply {
    completed(
        json!([{"type": "function_call", "status": "completed", "call_id": call_id,
                      "name": "bash", "arguments": json!({"command": command}).to_string()}]),
    )
}

// ----- harness -----

struct Env {
    root: TempDir,
    server: MockServer,
}

impl Env {
    async fn new(replies: Vec<Reply>) -> Self {
        let env = Self {
            root: TempDir::new().unwrap(),
            server: MockServer::start(replies).await,
        };
        std::fs::create_dir_all(env.work()).unwrap();
        env
    }

    fn work(&self) -> PathBuf {
        self.root.path().join("work")
    }

    fn home(&self) -> PathBuf {
        self.root.path().join("home")
    }

    fn sessions(&self) -> PathBuf {
        self.home().join("sessions")
    }

    /// `$BAREHAND_HOME/config.json` without retries, optionally trusting the work folder.
    fn write_home_config(&self, trusted: bool) {
        std::fs::create_dir_all(self.home()).unwrap();
        let mut cfg = json!({
            "request_max_retries": 0,
            "stream_max_retries": 0,
            "unbounded_connection_retries": false,
        });
        if trusted {
            let work = std::fs::canonicalize(self.work()).unwrap();
            cfg["projects"] = json!({ work.to_string_lossy(): true });
        }
        std::fs::write(self.home().join("config.json"), cfg.to_string()).unwrap();
    }

    fn spawn(&self, extra: &[&str]) -> Interactive {
        self.spawn_in(&self.work(), extra)
    }

    fn spawn_in(&self, cwd: &Path, extra: &[&str]) -> Interactive {
        self.spawn_with_home(cwd, &self.home(), extra)
    }

    /// `home` is passed as given, so a relative one is resolved against `cwd`.
    fn spawn_with_home(&self, cwd: &Path, home: &Path, extra: &[&str]) -> Interactive {
        let mut p = self.spawn_unread_with_home(cwd, home, extra);
        p.read_stdout();
        p
    }

    /// Like [`Env::spawn_in`], but nobody reads stdout until [`Interactive::read_stdout`].
    fn spawn_unread(&self, cwd: &Path, extra: &[&str]) -> Interactive {
        self.spawn_unread_with_home(cwd, &self.home(), extra)
    }

    fn spawn_unread_with_home(&self, cwd: &Path, home: &Path, extra: &[&str]) -> Interactive {
        Interactive::start(self.command(cwd, home, extra))
    }

    fn command(&self, cwd: &Path, home: &Path, extra: &[&str]) -> Command {
        Self::command_for(&self.server.api_base(), cwd, home, extra)
    }

    fn command_for(api_base: &str, cwd: &Path, home: &Path, extra: &[&str]) -> Command {
        let mut cmd = Command::new(env!("CARGO_BIN_EXE_barehand"));
        cmd.args(["--api-base", api_base])
            .args(["--api-key-env", "BH_TEST_API_KEY"])
            .args(extra)
            .current_dir(cwd)
            .env("BAREHAND_HOME", home)
            // `~`, next to it.
            .env("HOME", home.with_file_name("user"))
            .env("BH_TEST_API_KEY", API_KEY)
            .env_remove("BAREHAND_SESSION")
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped());
        // The test runner may have inherited it as ignored (`nohup`).
        // SAFETY: `signal` is async-signal-safe.
        unsafe {
            cmd.pre_exec(|| {
                libc::signal(libc::SIGHUP, libc::SIG_DFL);
                Ok(())
            });
        }
        cmd
    }

    /// Session directories, oldest id first.
    fn session_dirs(&self) -> Vec<PathBuf> {
        let mut dirs: Vec<PathBuf> = std::fs::read_dir(self.sessions())
            .map(|r| r.flatten().map(|e| e.path()).collect())
            .unwrap_or_default();
        dirs.sort();
        dirs
    }

    async fn wait_for_request(&self, count: usize) {
        for _ in 0..400 {
            if self.server.request_count() >= count {
                return;
            }
            tokio::time::sleep(Duration::from_millis(25)).await;
        }
        panic!("the server never saw request {count}");
    }
}

fn pump(mut stream: impl Read + Send + 'static, into: Arc<Mutex<String>>) {
    std::thread::spawn(move || {
        let mut buf = [0u8; 4096];
        while let Ok(n) = stream.read(&mut buf) {
            if n == 0 {
                break;
            }
            into.lock()
                .unwrap()
                .push_str(&String::from_utf8_lossy(&buf[..n]));
        }
    });
}

struct Interactive {
    child: Child,
    stdin: Option<ChildStdin>,
    out: Arc<Mutex<String>>,
    err: Arc<Mutex<String>>,
}

impl Interactive {
    fn start(mut cmd: Command) -> Self {
        let mut child = cmd.spawn().unwrap();
        let err = Arc::new(Mutex::new(String::new()));
        if let Some(stderr) = child.stderr.take() {
            pump(stderr, err.clone());
        }
        Self {
            stdin: child.stdin.take(),
            child,
            out: Arc::default(),
            err,
        }
    }

    fn read_stdout(&mut self) {
        pump(self.child.stdout.take().unwrap(), self.out.clone());
    }

    fn send(&mut self, line: &str) {
        let stdin = self.stdin.as_mut().expect("stdin is open");
        writeln!(stdin, "{line}").unwrap();
        stdin.flush().unwrap();
    }

    fn close_stdin(&mut self) {
        self.stdin = None;
    }

    fn stdout(&self) -> String {
        self.out.lock().unwrap().clone()
    }

    fn stderr(&self) -> String {
        self.err.lock().unwrap().clone()
    }

    fn signal(&self, sig: i32) {
        // SAFETY: the pid is our own live child.
        assert_eq!(unsafe { libc::kill(self.child.id() as i32, sig) }, 0);
    }

    /// Waits until `needle` has appeared `count` times in stdout plus stderr.
    async fn wait_for(&self, needle: &str, count: usize) {
        let deadline = Instant::now() + Duration::from_secs(30);
        loop {
            let both = format!("{}{}", self.stdout(), self.stderr());
            if both.matches(needle).count() >= count {
                return;
            }
            assert!(
                Instant::now() < deadline,
                "timed out waiting for {needle:?} x{count}\nstdout: {}\nstderr: {}",
                self.stdout(),
                self.stderr()
            );
            tokio::time::sleep(Duration::from_millis(25)).await;
        }
    }

    async fn exit_code(&mut self) -> Option<i32> {
        let deadline = Instant::now() + Duration::from_secs(30);
        loop {
            if let Some(status) = self.child.try_wait().unwrap() {
                return status.code();
            }
            assert!(Instant::now() < deadline, "the process did not exit");
            tokio::time::sleep(Duration::from_millis(25)).await;
        }
    }

    fn is_running(&mut self) -> bool {
        self.child.try_wait().unwrap().is_none()
    }
}

impl Drop for Interactive {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

fn read_json(path: &Path) -> Value {
    serde_json::from_slice(&std::fs::read(path).unwrap()).unwrap()
}

fn meta(dir: &Path) -> Value {
    read_json(&dir.join(".state/meta.json"))
}

fn transcript_text(dir: &Path) -> String {
    std::fs::read_to_string(dir.join("transcript.json")).unwrap()
}

/// Undoing a provider switch moved an edit out of `transcript.json`.
#[tokio::test(flavor = "multi_thread")]
async fn an_edit_that_was_set_aside_is_reported() {
    let env = Env::new(vec![say("first reply")]).await;
    env.write_home_config(true);
    let mut p = env.spawn(&["--", "hello"]);
    p.wait_for("first reply", 1).await;
    p.close_stdin();
    assert_eq!(p.exit_code().await, Some(0));

    let state = env.session_dirs().remove(0).join(".state");
    std::fs::write(state.join("switch_edit.abc.json"), "{edit").unwrap();
    let list = state.join("switch_edits.unreported");
    std::fs::write(&list, "switch_edit.abc.json\n").unwrap();
    // Also when no message is sent.
    let mut p = env.spawn(&["-c"]);
    p.wait_for("> ", 1).await;
    p.close_stdin();
    assert_eq!(p.exit_code().await, Some(0));
    let stderr = p.stderr();
    assert_eq!(
        stderr.matches("switch_edit.abc.json").count(),
        1,
        "{stderr}"
    );
    assert!(!list.exists());
}

// ----- signals -----

#[tokio::test(flavor = "multi_thread")]
async fn sigint_closes_open_calls_returns_to_the_prompt_and_stays_resumable() {
    let env = Env::new(vec![call("c1", "sleep 60"), say("second reply")]).await;
    env.write_home_config(true);
    let mut p = env.spawn(&[]);
    p.wait_for("> ", 1).await;
    p.send("start a long command");
    env.wait_for_request(1).await;
    let dir = env.session_dirs().remove(0);
    for _ in 0..400 {
        if dir.join(".state/inflight.json").exists() {
            break;
        }
        tokio::time::sleep(Duration::from_millis(25)).await;
    }
    assert!(
        dir.join(".state/inflight.json").exists(),
        "bash never started"
    );

    p.signal(libc::SIGINT);
    p.wait_for("the session can be resumed", 1).await;
    assert!(p.is_running(), "Ctrl-C must not end the process");

    // Saved as idle, the open call closed, the note queued.
    assert_eq!(meta(&dir)["status"], "idle");
    let saved = transcript_text(&dir);
    assert!(
        saved.contains("[interrupted by the user before this finished]"),
        "{saved}"
    );
    assert!(
        saved.contains("the user interrupted your previous turn"),
        "{saved}"
    );

    // The prompt works again and the next turn reaches the model.
    p.send("/cost");
    p.wait_for("$0.01 | 1 call | ", 1).await;
    p.send("carry on");
    p.wait_for("second reply", 1).await;
    assert_eq!(env.server.request_count(), 2);
    let second = env.server.requests()[1].json().to_string();
    assert!(
        second.contains("the user interrupted your previous turn"),
        "{second}"
    );
    assert!(second.contains("carry on"));

    p.close_stdin();
    assert_eq!(p.exit_code().await, Some(0));
    // Reopening the directory works: the session is resumable.
    let mut cfg = Config::defaults(true);
    cfg.auth = "none".into();
    cfg.workdir = env.work();
    let mut again = Agent::open(&dir)
        .barehand_home(env.home())
        .config(cfg)
        .interactive(true)
        .build()
        .expect("reopen after Ctrl-C");
    again.start().unwrap();
    assert!(again.items().len() >= 4, "{:?}", again.items());
}

#[tokio::test(flavor = "multi_thread")]
async fn sigterm_and_sighup_interrupt_persist_and_exit() {
    // A closed terminal can send `SIGHUP` twice.
    for (signals, code) in [
        (&[libc::SIGTERM][..], 143),
        (&[libc::SIGHUP], 129),
        (&[libc::SIGHUP, libc::SIGHUP], 129),
        // `Ctrl-C` while it closes.
        (&[libc::SIGHUP, libc::SIGINT], 129),
    ] {
        let env = Env::new(vec![say("never arrives").delay(Duration::from_secs(120))]).await;
        env.write_home_config(true);
        let mut p = env.spawn(&[]);
        p.wait_for("> ", 1).await;
        p.send("wait for the signal");
        env.wait_for_request(1).await;
        let dir = env.session_dirs().remove(0);

        for sig in signals {
            p.signal(*sig);
            std::thread::sleep(Duration::from_millis(1));
        }
        assert_eq!(p.exit_code().await, Some(code), "stderr: {}", p.stderr());
        assert_eq!(meta(&dir)["status"], "interrupted");
        let result = std::fs::read_to_string(dir.join("log/result.md")).unwrap();
        assert!(result.starts_with("# interrupted"), "{result}");
        assert!(transcript_text(&dir).contains("the user interrupted your previous turn"));
    }
}

#[tokio::test(flavor = "multi_thread")]
async fn an_ignored_sighup_stays_ignored() {
    let env = Env::new(vec![say("a reply").delay(Duration::from_secs(1))]).await;
    env.write_home_config(true);
    let mut cmd = env.command(&env.work(), &env.home(), &["--", "hello"]);
    // SAFETY: `signal` is async-signal-safe.
    unsafe {
        cmd.pre_exec(|| {
            libc::signal(libc::SIGHUP, libc::SIG_IGN);
            Ok(())
        });
    }
    let mut p = Interactive::start(cmd);
    p.read_stdout();
    env.wait_for_request(1).await;
    p.signal(libc::SIGHUP);
    p.wait_for("a reply", 1).await;
    p.wait_for("> ", 2).await;
    p.signal(libc::SIGHUP);
    p.close_stdin();
    assert_eq!(p.exit_code().await, Some(0));
}

/// A reply that nobody reads blocks its write while the turn runs.
#[tokio::test(flavor = "multi_thread")]
async fn signals_end_a_turn_whose_output_nobody_reads() {
    for sig in [libc::SIGTERM, libc::SIGHUP] {
        // More than a pipe holds.
        let env = Env::new(vec![say(&"x".repeat(300_000))]).await;
        env.write_home_config(true);
        let mut p = env.spawn_unread(&env.work(), &["--", "hello"]);
        env.wait_for_request(1).await;
        // Long enough for the pipe to fill up.
        tokio::time::sleep(Duration::from_secs(1)).await;
        let dir = env.session_dirs().remove(0);
        assert_eq!(meta(&dir)["status"], "running");
        p.signal(sig);
        assert_eq!(p.exit_code().await, Some(128 + sig));
        assert_eq!(meta(&dir)["status"], "interrupted");
        assert!(dir.join("log/result.md").exists());
    }
}

/// When the terminal is gone, the prompt cannot be written. That must not end the process with
/// a panic before the session is saved.
#[tokio::test(flavor = "multi_thread")]
async fn sighup_saves_the_session_when_stderr_is_gone() {
    let slow = say("a reply").delay(Duration::from_millis(500));
    let env = Env::new(vec![slow]).await;
    env.write_home_config(true);
    let (reader, writer) = std::io::pipe().unwrap();
    let mut cmd = env.command(&env.work(), &env.home(), &["--", "hello"]);
    cmd.stderr(writer);
    let mut p = Interactive::start(cmd);
    p.read_stdout();
    env.wait_for_request(1).await;
    drop(reader);
    p.wait_for("a reply", 1).await;
    // Long enough to get to the prompt.
    tokio::time::sleep(Duration::from_millis(500)).await;
    p.signal(libc::SIGHUP);
    assert_eq!(p.exit_code().await, Some(129));
    let dir = env.session_dirs().remove(0);
    assert_eq!(meta(&dir)["status"], "interrupted");
}

/// `/model` warns when the new model cannot turn thinking off as `reasoning_effort` asks.
#[tokio::test(flavor = "multi_thread")]
async fn the_effort_warning_of_model_does_not_end_a_session_whose_stderr_is_gone() {
    for gone in [false, true] {
        let env = Env::new(vec![]).await;
        env.write_home_config(true);
        let path = env.home().join("config.json");
        let mut cfg = read_json(&path);
        cfg["reasoning_effort"] = json!("none");
        std::fs::write(&path, cfg.to_string()).unwrap();

        let mut cmd = env.command(&env.work(), &env.home(), &[]);
        if gone {
            let (_, writer) = std::io::pipe().unwrap();
            cmd.stderr(writer);
        }
        let mut p = Interactive::start(cmd);
        p.read_stdout();
        p.send(&format!(
            "/model anthropic claude-opus-5-5 --api-base {} --api-key-env BH_TEST_API_KEY",
            env.server.api_base()
        ));
        if !gone {
            p.wait_for("cannot turn thinking off", 1).await;
        }
        // The session goes on.
        p.send("/model");
        p.close_stdin();
        assert_eq!(p.exit_code().await, Some(0), "stderr: {}", p.stderr());
        p.wait_for("claude-opus-5-5 (anthropic)", 2).await;
        assert_eq!(meta(&env.session_dirs().remove(0))["status"], "idle");
    }
}

#[tokio::test(flavor = "multi_thread")]
async fn sigterm_and_sighup_at_an_idle_prompt_also_save_and_exit() {
    for (sig, code) in [(libc::SIGTERM, 143), (libc::SIGHUP, 129)] {
        let env = Env::new(vec![say("hello back")]).await;
        env.write_home_config(true);
        let mut p = env.spawn(&[]);
        p.wait_for("> ", 1).await;
        p.send("hi");
        p.wait_for("hello back", 1).await;
        p.wait_for("> ", 2).await;
        let dir = env.session_dirs().remove(0);

        p.signal(sig);
        assert_eq!(p.exit_code().await, Some(code));
        assert_eq!(meta(&dir)["status"], "interrupted");
        assert!(dir.join("log/result.md").exists());
    }
}

#[tokio::test(flavor = "multi_thread")]
async fn sigint_at_an_idle_prompt_keeps_the_process_alive() {
    let env = Env::new(vec![say("fine")]).await;
    env.write_home_config(true);
    let mut p = env.spawn(&[]);
    p.wait_for("> ", 1).await;
    p.signal(libc::SIGINT);
    p.wait_for("> ", 2).await;
    assert!(p.is_running());
    p.close_stdin();
    assert_eq!(p.exit_code().await, Some(0));
}

// ----- slash commands -----

#[tokio::test(flavor = "multi_thread")]
async fn slash_commands_work_end_to_end() {
    let env = Env::new(vec![
        say("first reply"),
        say("second reply"),
        say("third reply"),
    ])
    .await;
    env.write_home_config(true);
    let mut p = env.spawn(&[]);
    p.wait_for("session ", 1).await;

    p.send("hi");
    p.wait_for("first reply", 1).await;
    p.send("/context");
    p.wait_for("100 tokens | 40% cached, warm for ", 1).await;
    p.send("/cost");
    p.wait_for("$0.01 | 1 call | 100 tokens in (40% cached), 10 out", 1)
        .await;

    // /model changes the model of the next request.
    p.send("/model gpt-5.5");
    p.wait_for("model is now gpt-5.5", 1).await;
    p.send("again");
    p.wait_for("second reply", 1).await;
    assert_eq!(env.server.requests()[1].json()["model"], "gpt-5.5");
    // Without a key another provider is refused and nothing changes.
    p.send("/model anthropic claude-sonnet-4-6 --api-key-env BH_TEST_UNSET_KEY");
    p.wait_for("missing API key (set BH_TEST_UNSET_KEY", 1)
        .await;
    p.send("/model");
    p.wait_for("gpt-5.5 (openai-responses)", 1).await;
    p.send("/model anthropic claude-sonnet-4-6 --api-base");
    p.wait_for("usage: /model", 1).await;
    // A provider without a model is not a model of that name.
    p.send("/model anthropic");
    p.wait_for("usage: /model", 2).await;
    p.send("/model anthropic --api-base http://localhost:1");
    p.wait_for("usage: /model", 3).await;
    p.send("/model bogus nothing");
    p.wait_for("unknown provider bogus", 1).await;

    // /new starts a second session. Capture the first session before /new so
    // same-second session IDs cannot invert alphabetical ordering.
    let first = env.session_dirs().remove(0);
    let first_id = first.file_name().unwrap().to_string_lossy().into_owned();
    p.send("/new");
    p.wait_for("barehand: session ", 2).await;
    let dirs = env.session_dirs();
    assert_eq!(dirs, std::slice::from_ref(&first), "nothing needs it yet");

    // /resume lists (after the loop has marked the prior session idle), then
    // returns to the first session with its history.
    p.send("/resume");
    p.wait_for(&first_id, 3).await;
    assert_eq!(meta(&first)["status"], "idle");
    p.send(&format!("/resume {first_id}"));
    p.wait_for("barehand: session ", 3).await;

    // /fork copies the current session into another directory.
    p.send("/fork");
    p.wait_for("barehand: session ", 4).await;
    let dirs = env.session_dirs();
    assert_eq!(dirs.len(), 2, "{dirs:?}");
    let forked = dirs
        .iter()
        .find(|d| **d != first && transcript_text(d).contains("first reply"))
        .expect("a fork that carries the parent's history");
    assert_eq!(
        meta(forked)["cache_key"],
        meta(&first)["cache_key"],
        "a fork shares the cache key"
    );

    // The fork keeps working on its own history.
    p.send("in the fork");
    p.wait_for("third reply", 1).await;
    assert!(transcript_text(forked).contains("in the fork"));
    assert!(!transcript_text(&first).contains("in the fork"));

    p.send("/bogus");
    p.wait_for("unknown command /bogus", 1).await;
    p.send("/exit");
    assert_eq!(p.exit_code().await, Some(0));
}

/// What `/session` prints for the session in `dir`.
fn session_report(dir: &Path) -> String {
    format!(
        "session  {}\ndir      {}\ncache    {}\n",
        id_of(dir),
        dir.display(),
        meta(dir)["cache_key"].as_str().unwrap()
    )
}

#[tokio::test(flavor = "multi_thread")]
async fn session_command_and_resume_marker_follow_the_open_session() {
    /// The directory that is not in `known`. IDs made in the same second sort in any
    /// order, so the new session is found by exclusion.
    fn added(env: &Env, known: &[&PathBuf]) -> PathBuf {
        let mut dirs = env.session_dirs();
        dirs.retain(|d| !known.contains(&d));
        assert_eq!(dirs.len(), 1, "{dirs:?}");
        dirs.remove(0)
    }

    let env = Env::new(vec![]).await;
    env.write_home_config(true);
    let mut p = env.spawn(&[]);
    p.wait_for("barehand: session ", 1).await;
    p.send("/help");
    p.wait_for("\n/session ", 1).await;
    p.send("/session");
    p.wait_for("\ncache    ", 1).await;
    // It is what the session has once it is on disk.
    p.send("!true");
    p.wait_for("(exit 0, ", 1).await;
    let first = added(&env, &[]);
    p.wait_for(&session_report(&first), 1).await;

    p.send("/new");
    p.wait_for("barehand: session ", 2).await;
    p.send("/session");
    p.wait_for("\ncache    ", 2).await;
    p.send("!true");
    p.wait_for("(exit 0, ", 2).await;
    let second = added(&env, &[&first]);
    p.wait_for(&session_report(&second), 1).await;

    // Only the open session is marked; the other row is indented to match.
    p.send("/resume");
    p.wait_for(&format!("* {}  ", id_of(&second)), 1).await;
    p.wait_for(&format!("  {}  idle", id_of(&first)), 1).await;
    assert!(!p.stdout().contains(&format!("* {}", id_of(&first))));

    p.send("/fork");
    p.wait_for("barehand: session ", 3).await;
    let fork = added(&env, &[&first, &second]);
    p.send("/session");
    p.wait_for(&session_report(&fork), 1).await;
    assert_eq!(meta(&fork)["cache_key"], meta(&second)["cache_key"]);

    p.send(&format!("/resume {}", id_of(&first)));
    p.wait_for("barehand: session ", 4).await;
    p.send("/session");
    p.wait_for(&session_report(&first), 2).await;
    p.send("/resume");
    p.wait_for(&format!("* {}  ", id_of(&first)), 1).await;

    // The open session is listed even when ten others are more recent.
    for i in 0..10 {
        let state = env.sessions().join(format!("newer-{i}")).join(".state");
        std::fs::create_dir_all(&state).unwrap();
        std::fs::write(state.join("meta.json"), r#"{"status": "idle", "turn": 0}"#).unwrap();
    }
    p.send("/resume");
    p.wait_for(&format!("* {}  ", id_of(&first)), 2).await;
    assert_eq!(p.stdout().matches("  newer-").count(), 10);

    // The reports go to stdout, and the loop is still running.
    assert_eq!(p.stdout().matches("\ncache    ").count(), 4);
    p.send("/exit");
    assert_eq!(p.exit_code().await, Some(0));
}

/// Listed paths are relative when `BAREHAND_HOME` is, while the open session's is absolute.
#[tokio::test(flavor = "multi_thread")]
async fn resume_recognizes_the_open_session_with_a_relative_home() {
    let env = Env::new(vec![]).await;
    env.write_home_config(true);
    let mut p = env.spawn_with_home(&env.work(), Path::new("../home"), &[]);
    p.send("!true");
    p.wait_for("(exit 0, ", 1).await;
    let dirs = env.session_dirs();
    assert_eq!(dirs.len(), 1, "{dirs:?}");
    let id = id_of(&dirs[0]);

    p.send("/resume");
    p.wait_for(&format!("* {id}  "), 1).await;
    p.send(&format!("/resume {id}"));
    p.wait_for(&format!("already in session {id}"), 1).await;
    p.send("/exit");
    assert_eq!(p.exit_code().await, Some(0));
}

#[tokio::test(flavor = "multi_thread")]
async fn continue_and_resume_flags_reopen_sessions() {
    let env = Env::new(vec![say("one"), say("two"), say("three")]).await;
    env.write_home_config(true);
    let mut p = env.spawn(&[]);
    p.wait_for("> ", 1).await;
    p.send("first");
    p.wait_for("one", 1).await;
    p.close_stdin();
    assert_eq!(p.exit_code().await, Some(0));
    let dir = env.session_dirs().remove(0);
    let id = dir.file_name().unwrap().to_string_lossy().into_owned();

    let mut c = env.spawn(&["-c"]);
    c.wait_for(&id, 1).await;
    c.send("second");
    c.wait_for("two", 1).await;
    c.close_stdin();
    assert_eq!(c.exit_code().await, Some(0));
    assert_eq!(env.session_dirs().len(), 1);
    assert!(transcript_text(&dir).contains("second"));

    let mut r = env.spawn(&["--resume", &id[..12], "--fork"]);
    r.wait_for("barehand: session ", 1).await;
    r.send("third");
    r.wait_for("three", 1).await;
    r.close_stdin();
    assert_eq!(r.exit_code().await, Some(0));
    assert_eq!(env.session_dirs().len(), 2);
    assert!(!transcript_text(&dir).contains("third"));
}

// ----- when a new session is saved -----

/// The directory in the `nth` session line.
fn shown_dir(p: &Interactive, nth: usize) -> PathBuf {
    let err = p.stderr();
    let line = err.split("barehand: session ").nth(nth + 1).unwrap();
    PathBuf::from(line.split(" (").next().unwrap())
}

/// The files below `dir`, relative to it.
fn files_in(dir: &Path) -> Vec<String> {
    let mut files = Vec::new();
    walk(dir, &mut files);
    let name = |f: &PathBuf| f.strip_prefix(dir).unwrap().display().to_string();
    let mut names: Vec<String> = files.iter().map(name).collect();
    names.sort();
    names
}

#[tokio::test(flavor = "multi_thread")]
async fn a_session_without_a_message_is_not_saved() {
    let env = Env::new(vec![]).await;
    env.write_home_config(true);
    let ways = [
        None,
        Some(libc::SIGINT),
        Some(libc::SIGTERM),
        Some(libc::SIGHUP),
    ];
    for commands in [false, true] {
        for way in ways {
            let mut p = spawn_with(&env, &[("EDITOR", "true")], &[]);
            p.wait_for("> ", 1).await;
            if commands {
                for command in ["/session", "/context", "/cost", "/help", "/model gpt-5.5"] {
                    p.send(command);
                }
                for command in ["/edit", "/compact", "/undo", "/resume", "!", "@none.png"] {
                    p.send(command);
                }
                p.wait_for("the message was not sent", 1).await;
                for said in [
                    "\ncache    ",
                    "no model calls yet",
                    "model is now gpt-5.5",
                    "this session has no messages yet",
                    "nothing to compact",
                    "there is no earlier turn in this session",
                    "no sessions yet",
                ] {
                    p.wait_for(said, 1).await;
                }
            }
            if let Some(sig) = way {
                p.signal(sig);
            }
            let code = match way {
                Some(libc::SIGTERM) => 143,
                Some(libc::SIGHUP) => 129,
                _ => {
                    p.close_stdin();
                    0
                }
            };
            assert_eq!(p.exit_code().await, Some(code), "{}", p.stderr());
            assert!(!env.sessions().exists(), "{way:?} {commands}");
            assert!(!env.home().join("trace").exists(), "{way:?} {commands}");
        }
    }
}

#[tokio::test(flavor = "multi_thread")]
async fn a_new_session_is_on_disk_before_the_first_request() {
    let env = Env::new(vec![say("one").delay(Duration::from_secs(60))]).await;
    env.write_home_config(true);
    let mut p = env.spawn(&["--effort", "high", "--append-system-prompt", "BE-BRIEF"]);
    p.wait_for("> ", 1).await;
    // Only for this run.
    p.send("/model gpt-5.5");
    p.wait_for("pass --model gpt-5.5 or set it", 1).await;
    p.send("hello");
    env.wait_for_request(1).await;
    let dir = env.session_dirs().remove(0);
    assert_eq!(dir, shown_dir(&p, 0));
    let files = files_in(&dir);
    for file in [
        ".state/meta.json",
        ".state/session.lock",
        ".state/transcript.last_good.json",
        "config.json",
        "log/journal.jsonl",
        "prompt.md",
        "transcript.json",
    ] {
        assert!(files.contains(&file.to_string()), "{file}: {files:?}");
    }
    assert!(transcript_text(&dir).contains("hello"));
    let config = read_json(&dir.join("config.json"));
    assert_eq!(config["reasoning_effort"], "high");
    assert_eq!(config["model"], Value::Null);
    let prompt = std::fs::read_to_string(dir.join("prompt.md")).unwrap();
    assert!(prompt.ends_with("\n\nBE-BRIEF\n"), "{prompt}");
    assert_eq!(instructions(&env, 0), prompt);
    assert_eq!(meta(&dir)["prompt_override"], json!({"append": "BE-BRIEF"}));
    assert_eq!(meta(&dir)["session_id"], id_of(&dir));
    assert_eq!(
        env.server.requests()[0].json()["prompt_cache_key"],
        meta(&dir)["cache_key"]
    );
}

#[tokio::test(flavor = "multi_thread")]
async fn a_shell_command_gets_a_session_that_exists() {
    for mark in ["!", "!!"] {
        let env = Env::new(vec![]).await;
        env.write_home_config(true);
        let mut p = env.spawn(&[]);
        p.wait_for("> ", 1).await;
        p.send(&format!(
            r#"{mark}cd "$BAREHAND_SESSION" && ls config.json prompt.md transcript.json .state/meta.json"#
        ));
        p.wait_for("(exit 0, ", 1).await;
        assert_eq!(env.session_dirs(), [shown_dir(&p, 0)]);
        p.close_stdin();
        assert_eq!(p.exit_code().await, Some(0));
    }
}

#[tokio::test(flavor = "multi_thread")]
async fn sessions_started_at_the_same_time_are_different_ones() {
    let env = Env::new(vec![say("a reply"), say("a reply")]).await;
    env.write_home_config(true);
    let (mut a, mut b) = (env.spawn(&[]), env.spawn(&[]));
    for (p, text) in [(&mut a, "from a"), (&mut b, "from b")] {
        p.wait_for("> ", 1).await;
        p.send(text);
    }
    for (p, own, other) in [(&mut a, "from a", "from b"), (&mut b, "from b", "from a")] {
        p.wait_for("a reply", 1).await;
        p.close_stdin();
        assert_eq!(p.exit_code().await, Some(0));
        let text = transcript_text(&shown_dir(p, 0));
        assert!(text.contains(own) && !text.contains(other), "{text}");
    }
    assert_eq!(env.session_dirs().len(), 2);
}

#[tokio::test(flavor = "multi_thread")]
async fn a_directory_taken_meanwhile_is_left_alone() {
    let env = Env::new(vec![say("one")]).await;
    env.write_home_config(true);
    let mut p = env.spawn(&[]);
    p.wait_for("> ", 1).await;
    let taken = shown_dir(&p, 0);
    std::fs::create_dir_all(&taken).unwrap();
    std::fs::write(taken.join("transcript.json"), "of another").unwrap();
    p.send("hello");
    p.wait_for("one", 1).await;
    // The new one is shown.
    p.wait_for("barehand: session ", 2).await;
    let dir = shown_dir(&p, 1);
    assert_ne!(dir, taken);
    assert_eq!(files_in(&taken), ["transcript.json"]);
    assert_eq!(transcript_text(&taken), "of another");
    assert!(transcript_text(&dir).contains("hello"));
    assert_eq!(meta(&dir)["session_id"], id_of(&dir));
    let prompt = std::fs::read_to_string(dir.join("prompt.md")).unwrap();
    assert!(prompt.contains(&id_of(&dir)) && !prompt.contains(&id_of(&taken)));
    assert_eq!(instructions(&env, 0), prompt);
    p.close_stdin();
    assert_eq!(p.exit_code().await, Some(0));
}

#[tokio::test(flavor = "multi_thread")]
async fn a_new_session_is_saved_when_the_provider_changes() {
    for taken in [false, true] {
        let env = Env::new(vec![]).await;
        env.write_home_config(true);
        let mut p = env.spawn(&[]);
        p.wait_for("> ", 1).await;
        let shown = shown_dir(&p, 0);
        if taken {
            std::fs::create_dir_all(&shown).unwrap();
        }
        p.send(&format!(
            "/model anthropic claude-new --api-base {} --api-key-env BH_TEST_API_KEY",
            env.server.api_base()
        ));
        p.wait_for("model is now claude-new (anthropic)", 1).await;
        let dir = if taken {
            // The new one is shown.
            p.wait_for("barehand: session ", 2).await;
            assert!(files_in(&shown).is_empty());
            shown_dir(&p, 1)
        } else {
            shown.clone()
        };
        assert_eq!(dir != shown, taken);
        assert_eq!(meta(&dir)["transcript_format"], "anthropic");
        p.close_stdin();
        assert_eq!(p.exit_code().await, Some(0));
    }
}

#[tokio::test(flavor = "multi_thread")]
async fn a_session_that_cannot_be_locked_leaves_no_directory() {
    // SAFETY: no preconditions.
    if unsafe { libc::geteuid() } == 0 {
        // Permissions do not stop root.
        return;
    }
    let env = Env::new(vec![]).await;
    env.write_home_config(true);
    std::fs::create_dir_all(env.sessions()).unwrap();
    let mut cmd = env.command(&env.work(), &env.home(), &[]);
    // SAFETY: `umask` is async-signal-safe.
    unsafe {
        cmd.pre_exec(|| {
            // Nothing can be created in a new directory.
            libc::umask(0o333);
            Ok(())
        });
    }
    let mut p = Interactive::start(cmd);
    p.read_stdout();
    p.wait_for("> ", 1).await;
    for _ in 0..2 {
        p.send("!true");
    }
    p.close_stdin();
    assert_eq!(p.exit_code().await, Some(0));
    let err = p.stderr();
    assert_eq!(err.matches("Permission denied").count(), 2, "{err}");
    assert!(!err.contains("taken meanwhile"), "{err}");
    assert!(env.session_dirs().is_empty());
}

#[tokio::test(flavor = "multi_thread")]
async fn new_without_a_message_leaves_no_session() {
    let env = Env::new(vec![say("one"), say("two"), say("three")]).await;
    env.write_home_config(true);
    let mut p = env.spawn(&["--", "hello"]);
    p.wait_for("one", 1).await;
    p.send("/new");
    p.send("/new");
    p.wait_for("barehand: session ", 3).await;
    let dir = env.session_dirs().remove(0);
    let id = id_of(&dir);
    p.send("/resume");
    p.wait_for(&format!("  {id}  idle"), 1).await;
    p.send(&format!("/resume {id}"));
    p.wait_for("barehand: session ", 4).await;
    p.send("again");
    p.wait_for("two", 1).await;
    p.send("/new");
    p.close_stdin();
    assert_eq!(p.exit_code().await, Some(0));

    let mut c = env.spawn(&["-c", "--", "and again"]);
    c.wait_for("three", 1).await;
    c.close_stdin();
    assert_eq!(c.exit_code().await, Some(0));
    assert_eq!(env.session_dirs(), std::slice::from_ref(&dir));
    assert!(transcript_text(&dir).contains("and again"));
}

#[tokio::test(flavor = "multi_thread")]
async fn a_session_not_saved_yet_is_none_of_those_on_disk() {
    let env = Env::new(vec![say("one"), say("two")]).await;
    env.write_home_config(true);
    let other = env.new_headless(&env.work(), "of another").await;
    let mut p = env.spawn(&[]);
    p.wait_for("> ", 1).await;
    // Another session gets the directory meanwhile.
    let shown = shown_dir(&p, 0);
    std::fs::rename(&other, &shown).unwrap();
    p.send(&format!("/resume {}", id_of(&shown)));
    p.wait_for("barehand: session ", 2).await;
    p.send("hello");
    p.wait_for("two", 1).await;
    let text = transcript_text(&shown);
    assert!(text.contains("of another") && text.contains("hello"));
    assert_eq!(env.session_dirs(), [shown]);
    p.close_stdin();
    assert_eq!(p.exit_code().await, Some(0));
}

#[tokio::test(flavor = "multi_thread")]
async fn a_first_message_that_looks_like_a_command_stays_one_when_entered_again() {
    for text in ["!echo ran", "/exit"] {
        let env = Env::new(vec![say("one")]).await;
        env.write_home_config(true);
        std::fs::write(env.sessions(), "").unwrap();
        let mut p = env.spawn(&["--", text]);
        for count in 1..=2 {
            p.wait_for(&format!("enter it again: {text}"), count).await;
            if count == 2 {
                std::fs::remove_file(env.sessions()).unwrap();
            }
            p.send(text);
        }
        p.wait_for("one", 1).await;
        assert!(user_text(&env, 0).ends_with(text));
        // Once it was sent, the same line is a command.
        p.send(text);
        if text == "/exit" {
            assert_eq!(p.exit_code().await, Some(0));
        } else {
            p.wait_for("(exit 0, ", 1).await;
            p.close_stdin();
            assert_eq!(p.exit_code().await, Some(0));
        }
        assert_eq!(env.server.request_count(), 1);
    }
}

#[tokio::test(flavor = "multi_thread")]
async fn input_is_given_back_if_the_session_cannot_be_created() {
    let env = Env::new(vec![say("one")]).await;
    env.write_home_config(true);
    // Not a folder. Unlike permissions, this also stops root.
    std::fs::write(env.sessions(), "").unwrap();
    let mut p = env.spawn(&[]);
    p.wait_for("> ", 1).await;
    let model = format!(
        "/model anthropic claude-new --api-base {} --api-key-env BH_TEST_API_KEY",
        env.server.api_base()
    );
    let inputs = ["hello", "!echo ran", "/fork", &model, "hello"];
    for (i, text) in inputs.into_iter().enumerate() {
        p.send(text);
        let back = format!("not sent, enter it again: {text}");
        let count = if i == 4 { 2 } else { 1 };
        p.wait_for(&back, count).await;
        p.wait_for("I/O error", i + 1).await;
    }
    assert!(p.stderr().contains("cannot fork: "));
    // The command itself is wrong, so it does not come back.
    p.send("/model anthropic claude-new --no-key --api-key-env BH_TEST_API_KEY");
    p.wait_for("cannot both be given", 1).await;
    p.send("/model");
    p.wait_for("(openai-responses)", 1).await;
    assert_eq!(p.stderr().matches("enter it again").count(), inputs.len());
    assert!(!p.stdout().contains("ran"), "{}", p.stdout());
    assert_eq!(env.server.request_count(), 0);

    std::fs::remove_file(env.sessions()).unwrap();
    p.send("hello");
    p.wait_for("one", 1).await;
    assert_eq!(env.session_dirs(), [shown_dir(&p, 0)]);
    p.close_stdin();
    assert_eq!(p.exit_code().await, Some(0));
}

// ----- headless resume -----

impl Env {
    /// Runs the binary to completion and returns `(exit code, stdout, stderr)`.
    async fn run_to_exit(&self, cwd: &Path, args: &[&str]) -> (Option<i32>, String, String) {
        self.run_with_stdin(cwd, args, Stdio::null()).await
    }

    async fn run_with_stdin(
        &self,
        cwd: &Path,
        args: &[&str],
        stdin: Stdio,
    ) -> (Option<i32>, String, String) {
        let mut cmd = Command::new(env!("CARGO_BIN_EXE_barehand"));
        cmd.args(["--api-base", &self.server.api_base()])
            .args(args)
            .current_dir(cwd)
            .env("BAREHAND_HOME", self.home())
            .env("HOME", self.root.path().join("user"))
            .env("BH_TEST_API_KEY", API_KEY)
            .env_remove("BAREHAND_SESSION")
            .stdin(stdin);
        if !args.contains(&"--api-key-env") {
            cmd.args(["--api-key-env", "BH_TEST_API_KEY"]);
        }
        let out = tokio::task::spawn_blocking(move || cmd.output().unwrap())
            .await
            .unwrap();
        (
            out.status.code(),
            String::from_utf8_lossy(&out.stdout).into_owned(),
            String::from_utf8_lossy(&out.stderr).into_owned(),
        )
    }

    /// Runs `-p prompt` in `cwd` as a new session and returns its directory.
    async fn new_headless(&self, cwd: &Path, prompt: &str) -> PathBuf {
        let before = self.session_dirs();
        let (code, _, err) = self.run_to_exit(cwd, &["-p", prompt]).await;
        assert_eq!(code, Some(0), "{err}");
        let mut new = self.session_dirs();
        new.retain(|d| !before.contains(d));
        assert_eq!(new.len(), 1);
        new.remove(0)
    }
}

fn id_of(dir: &Path) -> String {
    dir.file_name().unwrap().to_string_lossy().into_owned()
}

#[tokio::test(flavor = "multi_thread")]
async fn headless_resume_appends_to_the_session_from_any_cwd() {
    let env = Env::new(vec![say("one"), say("two")]).await;
    env.write_home_config(true);
    let dir = env.new_headless(&env.work(), "first prompt").await;

    let id = id_of(&dir);
    let (code, out, err) = env
        .run_to_exit(
            env.root.path(),
            &["--resume", &id[..id.len() - 1], "-p", "follow-up prompt"],
        )
        .await;
    assert_eq!(code, Some(0), "{err}");
    assert_eq!(out, "two\n");
    assert_eq!(env.session_dirs(), std::slice::from_ref(&dir));
    assert_eq!(meta(&dir)["status"], "done");
    let sent = env.server.requests()[1].json().to_string();
    for text in ["first prompt", "one", "follow-up prompt"] {
        assert!(sent.contains(text), "{text} missing from {sent}");
    }
    assert!(transcript_text(&dir).contains("follow-up prompt"));
}

#[tokio::test(flavor = "multi_thread")]
async fn headless_fork_leaves_the_parent_unchanged() {
    let env = Env::new(vec![say("one"), say("two")]).await;
    env.write_home_config(true);
    let parent = env.new_headless(&env.work(), "first prompt").await;
    let before = transcript_text(&parent);
    let id = id_of(&parent);

    // A setup error after the copy was made does not leave the copy behind.
    let (code, _, err) = env
        .run_to_exit(
            &env.work(),
            &[
                "--resume",
                &id,
                "--fork",
                "-p",
                "x",
                "--api-key-env",
                "BH_TEST_UNSET_KEY",
            ],
        )
        .await;
    assert_eq!(code, Some(1));
    assert!(err.contains("BH_TEST_UNSET_KEY"), "{err}");
    assert_eq!(env.session_dirs(), std::slice::from_ref(&parent));

    let (code, out, err) = env
        .run_to_exit(
            &env.work(),
            &["--resume", &id, "--fork", "-p", "follow-up prompt"],
        )
        .await;
    assert_eq!(code, Some(0), "{err}");
    assert_eq!(out, "two\n");
    assert_eq!(transcript_text(&parent), before);
    let mut dirs = env.session_dirs();
    dirs.retain(|d| *d != parent);
    assert_eq!(dirs.len(), 1);
    let child = transcript_text(&dirs[0]);
    assert!(child.contains("first prompt") && child.contains("follow-up prompt"));
}

#[tokio::test(flavor = "multi_thread")]
async fn headless_resume_refuses_another_provider_after_a_switch() {
    use barehand::config::ProviderKind::Anthropic;
    let env = Env::new(vec![say("one")]).await;
    env.write_home_config(true);
    let dir = env.new_headless(&env.work(), "first prompt").await;
    let client = barehand::providers::client::build_client(&env.server.api_base()).unwrap();
    let provider =
        barehand::AnyProvider::Anthropic(barehand::providers::AnthropicProvider::new(client, None));
    let mut cfg = Config::load(&env.home(), Some(&dir), false).unwrap().config;
    cfg.auth = "none".into();
    let mut agent = Agent::open(&dir)
        .barehand_home(env.home())
        .config(cfg)
        .build()
        .unwrap();
    agent.switch_api(Anthropic, provider).unwrap();
    drop(agent);
    let before = transcript_text(&dir);

    let id = id_of(&dir);
    for fork in [&[][..], &["--fork"]] {
        let args = [
            &["--resume", &id, "-p", "x", "--provider", "openai-responses"],
            fork,
        ]
        .concat();
        let (code, _, err) = env.run_to_exit(&env.work(), &args).await;
        assert_eq!(code, Some(1), "{err}");
        assert!(
            err.contains("in the format of the provider anthropic"),
            "{err}"
        );
        // The session's `api_base` was set for the old provider.
        assert!(err.contains("api_base, api_key_env"), "{err}");
        // The conflict is reported before a missing key.
        let no_key = [&args[..], &["--api-key-env", "BH_TEST_UNSET_KEY"]].concat();
        let (code, _, err) = env.run_to_exit(&env.work(), &no_key).await;
        assert_eq!(code, Some(1), "{err}");
        assert!(
            err.contains("in the format of the provider anthropic"),
            "{err}"
        );
        assert!(!err.contains("BH_TEST_UNSET_KEY"), "{err}");
        assert_eq!(env.session_dirs(), std::slice::from_ref(&dir));
        assert_eq!(transcript_text(&dir), before);
    }
    assert_eq!(env.server.requests().len(), 1);
}

#[tokio::test(flavor = "multi_thread")]
async fn headless_continue_picks_the_latest_session_of_the_cwd() {
    let env = Env::new(vec![say("one"), say("two"), say("three"), say("four")]).await;
    env.write_home_config(true);
    let other = env.root.path().join("elsewhere");
    let empty = env.root.path().join("empty");
    std::fs::create_dir_all(&other).unwrap();
    std::fs::create_dir_all(&empty).unwrap();
    let older = env.new_headless(&env.work(), "older").await;
    let latest = env.new_headless(&env.work(), "latest").await;
    let elsewhere = env.new_headless(&other, "elsewhere").await;

    let (code, out, err) = env
        .run_to_exit(&env.work(), &["-c", "-p", "follow-up prompt"])
        .await;
    assert_eq!(code, Some(0), "{err}");
    assert_eq!(out, "four\n");
    assert_eq!(env.session_dirs().len(), 3);
    assert!(transcript_text(&latest).contains("follow-up prompt"));
    assert!(!transcript_text(&older).contains("follow-up prompt"));
    assert!(!transcript_text(&elsewhere).contains("follow-up prompt"));

    let (code, _, err) = env.run_to_exit(&empty, &["-c", "-p", "x"]).await;
    assert_eq!(code, Some(1));
    assert!(err.contains("no session to continue in"), "{err}");
    assert_eq!(env.server.request_count(), 4);
}

#[tokio::test(flavor = "multi_thread")]
async fn json_on_a_resumed_session_counts_the_earlier_run() {
    let env = Env::new(vec![say("one"), say("two")]).await;
    env.write_home_config(true);
    let dir = env.new_headless(&env.work(), "first prompt").await;
    let first = meta(&dir)["input_tokens"].as_u64().unwrap();
    assert!(first > 0);

    let (code, out, err) = env
        .run_to_exit(&env.work(), &["-c", "-p", "follow-up", "--json"])
        .await;
    assert_eq!(code, Some(0), "{err}");
    let events: Vec<Value> = out
        .lines()
        .map(|l| serde_json::from_str(l).unwrap())
        .collect();
    assert_eq!(events[0]["type"], "session_start");
    assert_eq!(events[0]["session_id"], id_of(&dir));
    let end = events.last().unwrap();
    assert_eq!(end["type"], "session_end");
    assert_eq!(end["summary"], "two");
    assert_eq!(end["usage"]["model_calls"], 2);
    assert_eq!(end["usage"]["input_tokens"], 2 * first);

    // Failures before the session opens still end the stream.
    for args in [
        ["--resume", "nope", "-p", "x"],
        ["--resume", "x", "-p", " "],
    ] {
        let (code, out, _) = env
            .run_to_exit(&env.work(), &[&args[..], &["--json"]].concat())
            .await;
        assert_eq!(code, Some(1));
        let last: Value = serde_json::from_str(out.lines().last().unwrap()).unwrap();
        assert_eq!(last["type"], "session_end");
        assert_eq!(last["status"], "error");
    }
}

#[tokio::test(flavor = "multi_thread")]
async fn headless_continue_takes_the_prompt_from_stdin() {
    let env = Env::new(vec![say("one"), say("two")]).await;
    env.write_home_config(true);
    let dir = env.new_headless(&env.work(), "first prompt").await;
    let input = env.root.path().join("input");
    std::fs::write(&input, "piped follow-up").unwrap();
    let stdin = std::fs::File::open(&input).unwrap().into();
    let (code, out, err) = env
        .run_with_stdin(&env.work(), &["-c", "-p", "-"], stdin)
        .await;
    assert_eq!(code, Some(0), "{err}");
    assert_eq!(out, "two\n");
    assert!(transcript_text(&dir).contains("piped follow-up"));
}

#[tokio::test(flavor = "multi_thread")]
async fn no_tools_on_a_resume_sticks_to_the_session_but_not_to_a_fork_parent() {
    let env = Env::new(vec![say("ok")]).await;
    env.write_home_config(true);
    let dir = env.new_headless(&env.work(), "first").await;
    let id = id_of(&dir);
    let last_tools = || env.server.requests().last().unwrap().json()["tools"].clone();
    assert_ne!(last_tools(), json!([]));

    let fork = ["--resume", &id, "--fork", "-p", "x", "--no-tools"];
    let (code, _, err) = env.run_to_exit(&env.work(), &fork).await;
    assert_eq!(code, Some(0), "{err}");
    assert_eq!(last_tools(), json!([]));
    assert_eq!(read_json(&dir.join("config.json"))["no_tools"], false);

    // The second run leaves the flag out: the untrusted text is still in the history.
    for flags in [&["--no-tools"][..], &[]] {
        let args = [&["--resume", &id, "-p", "untrusted"], flags].concat();
        let (code, _, err) = env.run_to_exit(&env.work(), &args).await;
        assert_eq!(code, Some(0), "{err}");
        assert_eq!(last_tools(), json!([]), "{flags:?}");
    }
    let (code, _, err) = env
        .run_to_exit(&env.work(), &["-c", "-p", "x", "--no-tools"])
        .await;
    assert_eq!(code, Some(0), "{err}");
    assert_eq!(last_tools(), json!([]));
}

#[tokio::test(flavor = "multi_thread")]
async fn headless_resume_rejects_bad_prefixes_and_conflicting_flags() {
    let env = Env::new(vec![say("one"), say("two")]).await;
    env.write_home_config(true);
    let a = env.new_headless(&env.work(), "first").await;
    let b = env.new_headless(&env.work(), "second").await;
    let (id_a, id_b) = (id_of(&a), id_of(&b));
    let common: String = id_a
        .chars()
        .zip(id_b.chars())
        .take_while(|(x, y)| x == y)
        .map(|(x, _)| x)
        .collect();
    let dir = a.to_string_lossy().into_owned();

    let cases: [(&[&str], &str); 7] = [
        (&["--resume", "nope"], "no session starts with \"nope\""),
        (&["--resume", &common], "2 sessions start with"),
        (
            &["--session", &dir, "--resume", &id_a],
            "cannot be used with",
        ),
        (&["--session", &dir, "-c"], "cannot be used with"),
        (&["--resume", &id_a, "-c"], "cannot be used with"),
        (&["-c", "--fork"], "cannot be used with"),
        (&["--session", &dir, "--fork"], "cannot be used with"),
    ];
    for (flags, expected) in cases {
        let args = [flags, &["-p", "x"]].concat();
        let (code, out, err) = env.run_to_exit(&env.work(), &args).await;
        assert_eq!(code, Some(1), "{flags:?}: {err}");
        assert!(err.contains(expected), "{flags:?}: {err}");
        assert_eq!(out, "", "{flags:?}");
    }
    assert_eq!(env.server.request_count(), 2);
    assert_eq!(env.session_dirs().len(), 2);
}

#[tokio::test(flavor = "multi_thread")]
async fn a_blank_resume_prefix_does_not_select_the_only_session() {
    let env = Env::new(vec![say("one")]).await;
    env.write_home_config(true);
    let dir = env.new_headless(&env.work(), "first").await;
    let before = transcript_text(&dir);
    let cases: [&[&str]; 4] = [
        &["--resume", "", "-p", "x"],
        &["--resume", " ", "-p", "x"],
        &["--resume", "", "--fork", "-p", "x"],
        &["--resume", ""],
    ];
    for args in cases {
        let (code, _, err) = env.run_to_exit(&env.work(), args).await;
        assert_eq!(code, Some(1), "{args:?}: {err}");
        assert!(err.contains("prefix is empty"), "{args:?}: {err}");
    }
    assert_eq!(transcript_text(&dir), before);
    assert_eq!(env.session_dirs(), std::slice::from_ref(&dir));
    assert_eq!(env.server.request_count(), 1);
}

#[tokio::test(flavor = "multi_thread")]
async fn a_blank_headless_prompt_leaves_the_session_alone() {
    let env = Env::new(vec![say("one")]).await;
    env.write_home_config(true);
    let dir = env.new_headless(&env.work(), "first").await;
    let id = id_of(&dir);
    let before = meta(&dir);
    let cases: [&[&str]; 3] = [
        &["-c", "-p", ""],
        &["--resume", &id, "-p", " \n"],
        &["--resume", &id, "--fork", "-p", ""],
    ];
    for args in cases {
        let (code, _, err) = env.run_to_exit(&env.work(), args).await;
        assert_eq!(code, Some(1), "{args:?}: {err}");
        assert!(err.contains("the prompt is empty"), "{args:?}: {err}");
    }
    assert_eq!(meta(&dir), before);
    assert_eq!(
        std::fs::read_to_string(dir.join("log/result.md")).unwrap(),
        "# done\n\none\n"
    );
    assert_eq!(env.session_dirs(), std::slice::from_ref(&dir));
}

#[tokio::test(flavor = "multi_thread")]
async fn a_prompt_may_start_with_a_hyphen_but_not_be_a_flag() {
    let env = Env::new(vec![say("one")]).await;
    env.write_home_config(true);
    for args in [
        &["-p", "--json"][..],
        &["-p", "-c"],
        &["--prompt", "--help"],
        &["-p", "--"],
        &["-p", "--max-cost=1", "--json"],
    ] {
        let (code, out, err) = env.run_to_exit(&env.work(), args).await;
        assert_eq!(code, Some(1), "{args:?}: {err}");
        assert!(err.contains("not a prompt"), "{args:?}: {err}");
        assert!(out.is_empty(), "{args:?}: {out}");
    }
    assert!(env.session_dirs().is_empty());
    assert_eq!(env.server.request_count(), 0);

    let dir = env.new_headless(&env.work(), "- fix the bug").await;
    assert!(first_request_text(&env).contains("- fix the bug"));
    assert!(transcript_text(&dir).contains("- fix the bug"));
}

#[tokio::test(flavor = "multi_thread")]
async fn headless_resume_of_an_interactive_session_has_a_turn_cap() {
    // The last reply repeats, so without a cap this run would not end.
    let env = Env::new(vec![say("one"), call("c1", "true")]).await;
    env.write_home_config(true);
    let mut p = env.spawn(&[]);
    p.wait_for("> ", 1).await;
    p.send("first");
    p.wait_for("one", 1).await;
    p.close_stdin();
    assert_eq!(p.exit_code().await, Some(0));
    let dir = env.session_dirs().remove(0);
    assert_eq!(
        read_json(&dir.join("config.json"))["max_turns"],
        Value::Null
    );

    let home_config = env.home().join("config.json");
    let mut cfg = read_json(&home_config);
    cfg["max_turns"] = json!(2);
    std::fs::write(&home_config, cfg.to_string()).unwrap();
    let (code, _, err) = env.run_to_exit(&env.work(), &["-c", "-p", "loop"]).await;
    assert_eq!(code, Some(2), "{err}");
    assert!(err.contains("reached max_turns (2)"), "{err}");
}

/// The session id a caller reads from the `barehand: session <dir>` line on stderr. `None`
/// until the whole line is there.
fn id_on_stderr(err: &str) -> Option<String> {
    err.split_inclusive('\n')
        .filter_map(|l| l.strip_suffix('\n'))
        .find_map(|l| l.strip_prefix("barehand: session "))
        .map(|dir| id_of(Path::new(dir)))
}

#[tokio::test(flavor = "multi_thread")]
async fn a_headless_run_in_an_undecided_folder_neither_asks_nor_waits() {
    let env = Env::new(vec![say("ok")]).await;
    env.write_home_config(false);
    let config = std::fs::read(env.home().join("config.json")).unwrap();
    std::fs::write(env.work().join("AGENTS.md"), "FOLDER RULES").unwrap();
    // `spawn` keeps stdin open, so a question would block the run.
    let mut p = env.spawn(&["-p", "go"]);
    assert_eq!(p.exit_code().await, Some(0));
    p.wait_for("barehand: done", 1).await;
    p.wait_for("ok\n", 1).await;
    assert_eq!(p.stdout(), "ok\n");
    assert!(!p.stderr().contains("[y/N]"), "{}", p.stderr());
    assert!(!first_request_text(&env).contains("FOLDER RULES"));
    assert_eq!(
        std::fs::read(env.home().join("config.json")).unwrap(),
        config
    );
}

#[tokio::test(flavor = "multi_thread")]
async fn a_headless_run_says_once_that_it_waits_for_the_network() {
    const WAITING: &str = "barehand: warning: cannot reach the API host";
    let env = Env::new(vec![]).await;
    // A label of more than 63 characters never resolves, and no name server is asked.
    let host = format!("{}.invalid", "x".repeat(64));
    let base = format!("http://user:hunter2@{host}/v1");
    let start = |args: &[&str]| {
        let mut cmd = Env::command_for(&base, &env.work(), &env.home(), args);
        // A proxy would resolve the name itself.
        cmd.env("no_proxy", "*").env("NO_PROXY", "*");
        let mut p = Interactive::start(cmd);
        p.read_stdout();
        p
    };
    let mut text = start(&["-p", "go"]);
    text.wait_for(WAITING, 1).await;
    // Started later, so that its second retry comes after the one of the other run.
    let mut json = start(&["--json", "-p", "go"]);
    json.wait_for(r#""type":"retry""#, 2).await;

    assert!(text.is_running() && json.is_running());
    let err = text.stderr();
    assert_eq!(err.matches(WAITING).count(), 1, "{err}");
    assert!(err.contains(&format!("{WAITING} {host:?}: ")), "{err}");
    assert!(!err.contains("hunter2"), "{err}");
    assert!(err.contains("\"retry_budget_s\""), "{err}");
    assert!(
        err.contains("\"unbounded_connection_retries\": false"),
        "{err}"
    );
    assert_eq!(text.stdout(), "");
    let err = json.stderr();
    assert!(!err.contains(WAITING), "{err}");
    for p in [&mut text, &mut json] {
        p.signal(libc::SIGTERM);
        assert_eq!(p.exit_code().await, Some(143));
    }
}

impl Env {
    /// [`Env::write_home_config`] with `keys` added.
    fn write_home_config_with(&self, keys: &Value) {
        self.write_home_config(true);
        let path = self.home().join("config.json");
        let mut cfg = read_json(&path);
        for (k, v) in keys.as_object().unwrap() {
            cfg[k] = v.clone();
        }
        std::fs::write(&path, cfg.to_string()).unwrap();
    }
}

#[tokio::test(flavor = "multi_thread")]
async fn the_first_message_names_the_mcp_servers_unless_there_are_no_tools() {
    const NAMES: &str = "<mcp_servers>\\nConfigured servers: demo-srv, other\\nInvoke via: ";
    let servers = json!({"mcp_servers": {
        "other": {"url": "https://hunter2@h"},
        "demo-srv": {"command": "x", "env": {"K": "hunter2"}},
    }});
    let cases: [(&[&str], bool); 2] = [(&[], true), (&["--no-tools"], false)];
    for (flags, named) in cases {
        let env = Env::new(vec![say("ok"), say("fine")]).await;
        env.write_home_config_with(&servers);
        let args = [flags, &["-p", "go"]].concat();
        let (code, _, headless) = env.run_to_exit(&env.work(), &args).await;
        assert_eq!(code, Some(0), "{headless}");
        let mut p = env.spawn(flags);
        p.wait_for("barehand: session ", 1).await;
        p.send("hello");
        p.wait_for("fine", 1).await;
        p.close_stdin();
        assert_eq!(p.exit_code().await, Some(0));
        for request in env.server.requests() {
            let sent = request.json();
            let text = sent.to_string();
            assert_eq!(text.contains(NAMES), named, "{flags:?}: {text}");
            assert_eq!(text.contains("mcp"), named, "{text}");
            // It is not on the `PATH`.
            assert_eq!(
                text.contains(env!("CARGO_BIN_EXE_barehand")),
                named,
                "{text}"
            );
            assert!(!text.contains("hunter2"), "{text}");
            // They are used through `bash`.
            let tools = sent["tools"].as_array().map_or(0, Vec::len);
            assert_eq!(tools, usize::from(flags.is_empty()), "{sent}");
        }
        for err in [headless, p.stderr()] {
            assert!(!err.contains("warning"), "{err}");
        }
    }
}

#[tokio::test(flavor = "multi_thread")]
async fn compact_replaces_the_older_part_of_the_conversation() {
    let hang = say("never").hang_after_frames(0);
    let env = Env::new(vec![
        say("first answer"),
        say("second answer"),
        hang,
        say("THE-SUMMARY"),
        say("third answer"),
    ])
    .await;
    env.write_home_config_with(&json!({"compaction": {"keep_recent_tokens": 1}}));
    let mut p = env.spawn(&[]);
    p.send(&"long prompt ".repeat(200));
    p.wait_for("first answer", 1).await;
    p.send("/compact");
    p.wait_for("nothing to compact", 1).await;
    p.send(&"another long prompt ".repeat(200));
    p.wait_for("second answer", 1).await;

    p.send("/compact now");
    p.wait_for("usage: /compact", 1).await;
    p.send("/compact");
    p.wait_for("writing a summary", 2).await;
    while env.server.request_count() < 3 {
        tokio::time::sleep(Duration::from_millis(5)).await;
    }
    p.signal(libc::SIGINT);
    p.wait_for("the conversation is unchanged", 1).await;

    p.send("/compact");
    p.wait_for("was replaced with a summary: about", 1).await;
    p.send("and now?");
    p.wait_for("third answer", 1).await;
    p.close_stdin();
    assert_eq!(p.exit_code().await, Some(0));
    let last = env.server.requests()[4].json()["input"].to_string();
    assert!(
        last.contains("THE-SUMMARY") && last.contains("and now?"),
        "{last}"
    );
    assert!(!last.contains("another long prompt"), "{last}");
}

/// git reads the default file only if nothing else is set, and so do the snapshots.
#[tokio::test(flavor = "multi_thread")]
async fn undo_uses_the_excludes_file_that_git_uses() {
    for (is_set, covered, left_out) in [(true, "a.default", "a.set"), (false, "a.set", "a.default")]
    {
        let command = "echo 2 > a.default; echo 2 > a.set";
        let env = Env::new(vec![call("c1", command), say("answer")]).await;
        env.write_home_config(true);
        let work = env.work();
        let user = env.home().with_file_name("user");
        let config = user.join("config");
        std::fs::create_dir_all(config.join("git")).unwrap();
        std::fs::write(config.join("git/ignore"), "*.default\n").unwrap();
        std::fs::write(user.join("set"), "*.set\n").unwrap();
        let settings = if is_set {
            "[core]\nexcludesFile = ~/set\n"
        } else {
            ""
        };
        std::fs::write(user.join(".gitconfig"), settings).unwrap();
        for name in [covered, left_out] {
            std::fs::write(work.join(name), "1\n").unwrap();
        }
        let mut cmd = env.command(&work, &env.home(), &[]);
        cmd.env("XDG_CONFIG_HOME", &config);
        let mut p = Interactive::start(cmd);
        p.read_stdout();
        p.send("go on");
        p.wait_for("> ", 2).await;
        p.send("/undo");
        p.wait_for("1 file is as before it", 1).await;
        p.close_stdin();
        assert_eq!(p.exit_code().await, Some(0));
        let read = |name: &str| std::fs::read_to_string(work.join(name)).unwrap();
        assert_eq!([read(covered), read(left_out)], ["1\n", "2\n"]);
    }
}

#[tokio::test(flavor = "multi_thread")]
async fn undo_restores_the_files_and_tells_the_model() {
    let env = Env::new(vec![
        call("c1", "echo 2 >a; echo 2 >b"),
        say("first answer"),
        say("second answer"),
    ])
    .await;
    env.write_home_config(true);
    let work = env.work();
    std::fs::write(work.join("a"), "1\n").unwrap();
    let project = work.join(".git");
    let git = |args: &[&str]| {
        let mut git = Command::new("git");
        git.args(args).current_dir(&work);
        assert!(git.status().unwrap().success(), "{args:?}");
    };
    git(&["init", "--quiet"]);
    git(&["add", "a"]);
    let index = std::fs::read(project.join("index")).unwrap();
    let mut cmd = env.command(&work, &env.home(), &[]);
    // As if a git hook had started it.
    cmd.env("GIT_DIR", &project)
        .env("GIT_WORK_TREE", &work)
        .env("GIT_INDEX_FILE", project.join("index"));
    let mut p = Interactive::start(cmd);
    p.read_stdout();
    p.send("/undo");
    p.wait_for("cannot undo: there is no earlier turn", 1).await;
    p.send("/undo it");
    p.wait_for("usage: /undo [--force]", 1).await;
    p.send("go on");
    // Until the prompt is back, changes count as those of the turn.
    p.wait_for("> ", 4).await;

    std::fs::write(work.join("b"), "mine\n").unwrap();
    p.send("/undo");
    p.wait_for("/undo --force restores them anyway", 1).await;
    assert_eq!(std::fs::read_to_string(work.join("a")).unwrap(), "2\n");
    p.send("/undo --force");
    p.wait_for("  b (removed: it was not there before)", 1)
        .await;
    p.wait_for("outside this folder", 1).await;
    assert_eq!(std::fs::read_to_string(work.join("a")).unwrap(), "1\n");
    assert!(!work.join("b").exists());
    p.send("/undo");
    p.wait_for("as before /undo --force again:", 1).await;
    assert_eq!(std::fs::read_to_string(work.join("b")).unwrap(), "mine\n");

    p.send("and now?");
    p.wait_for("second answer", 1).await;
    p.close_stdin();
    assert_eq!(p.exit_code().await, Some(0));
    let last = env.server.requests()[2].json()["input"].to_string();
    assert_eq!(last.matches("[harness] the user ran /undo").count(), 2);
    assert_eq!(std::fs::read(project.join("index")).unwrap(), index);
    assert_eq!(p.stderr().matches("snapshot").count(), 0, "{}", p.stderr());
}

#[tokio::test(flavor = "multi_thread")]
async fn a_git_that_fails_to_take_a_snapshot_is_reported_once() {
    let env = Env::new(vec![
        call("c1", "echo 2 > a"),
        say("first answer"),
        call("c2", "echo 3 > a"),
        say("second answer"),
    ])
    .await;
    env.write_home_config(true);
    let bin = env.root.path().join("bin");
    std::fs::create_dir_all(&bin).unwrap();
    let path = std::env::var("PATH").unwrap();
    let script = format!(
        "#!/bin/sh\ncase \"$*\" in *write-tree*) echo 'fatal: disk full' >&2; exit 128;; esac\n\
         PATH='{path}' exec git \"$@\"\n"
    );
    std::fs::write(bin.join("git"), script).unwrap();
    std::fs::set_permissions(bin.join("git"), PermissionsExt::from_mode(0o755)).unwrap();
    let mut cmd = env.command(&env.work(), &env.home(), &[]);
    cmd.env("PATH", format!("{}:{path}", bin.display()));
    let mut p = Interactive::start(cmd);
    p.read_stdout();
    p.send("go on");
    p.wait_for("first answer", 1).await;
    p.send("go on");
    p.wait_for("second answer", 1).await;
    p.send("/undo");
    p.wait_for(
        "cannot undo: the last turn has no snapshot from before it",
        1,
    )
    .await;
    let written = std::fs::read_to_string(env.work().join("a")).unwrap();
    assert_eq!(written, "3\n");
    let err = p.stderr();
    assert_eq!(err.matches("/undo will not work").count(), 1, "{err}");
    assert!(err.contains("git write-tree failed: fatal: disk full"));
    p.close_stdin();
    assert_eq!(p.exit_code().await, Some(0));
}

#[tokio::test(flavor = "multi_thread")]
async fn a_signal_stops_an_undo_that_still_waits() {
    let env = Env::new(vec![call("c1", "echo 2 >a"), say("first answer")]).await;
    env.write_home_config(true);
    let mut p = env.spawn(&[]);
    p.send("go on");
    p.wait_for("> ", 2).await;
    // Another session uses the snapshots.
    let stores = std::fs::read_dir(env.home().join("snapshots")).unwrap();
    let mut files = stores.map(|e| e.unwrap().path());
    let lock = files.find(|p| p.extension().is_some_and(|e| e == "lock"));
    let lock = std::fs::OpenOptions::new()
        .write(true)
        .open(lock.unwrap())
        .unwrap();
    lock.lock().unwrap();
    p.send("/undo");
    tokio::time::sleep(Duration::from_millis(300)).await;
    p.signal(libc::SIGINT);
    p.wait_for("stopped; nothing was undone", 1).await;
    assert!(env.work().join("a").exists());

    lock.unlock().unwrap();
    p.send("/undo");
    p.wait_for("undid the last turn", 1).await;
    assert!(!env.work().join("a").exists());
    lock.lock().unwrap();
    p.send("/undo");
    tokio::time::sleep(Duration::from_millis(300)).await;
    p.signal(libc::SIGTERM);
    assert_eq!(p.exit_code().await, Some(143));
}

const SKIPPED: &str = "barehand: warning: not loaded, because the folder has no trust decision: ";

#[tokio::test(flavor = "multi_thread")]
async fn a_headless_run_warns_about_skipped_instructions_of_an_undecided_folder() {
    let env = Env::new((0..7).map(|_| say("ok")).collect()).await;
    env.write_home_config(false);
    let work = std::fs::canonicalize(env.work()).unwrap();

    // Nothing to load, nothing to say.
    let (code, _, err) = env.run_to_exit(&env.work(), &["-p", "go"]).await;
    assert_eq!(code, Some(0), "{err}");
    assert!(!err.contains(SKIPPED), "{err}");

    let rules = work.join("AGENTS.md");
    std::fs::write(&rules, "FOLDER RULES").unwrap();
    let (code, out, err) = env.run_to_exit(&env.work(), &["-p", "go"]).await;
    assert_eq!((code, out.as_str()), (Some(0), "ok\n"), "{err}");
    let warning = format!("{SKIPPED}{rules:?}. ");
    assert_eq!(err.matches(&warning).count(), 1, "{err}");
    let entry = format!("run `barehand trust` in {work:?}, or");
    assert!(err.contains(&entry), "{err}");
    assert!(
        err.contains("Trust also covers every folder below it"),
        "{err}"
    );
    let id = id_on_stderr(&err).unwrap();

    let (code, out, err) = env.run_to_exit(&env.work(), &["--json", "-p", "go"]).await;
    assert_eq!(code, Some(0), "{err}");
    assert!(err.contains(&warning), "{err}");
    assert!(!out.contains("trust decision"), "{out}");

    // The first message is written already, so there is nothing to load any more.
    let (code, _, err) = env
        .run_to_exit(&env.work(), &["--resume", &id, "-p", "more"])
        .await;
    assert_eq!(code, Some(0), "{err}");
    assert!(!err.contains(SKIPPED), "{err}");

    // A container run never loads them from `task.md`, so trust would change nothing.
    let session = env.root.path().join("container");
    std::fs::create_dir_all(&session).unwrap();
    std::fs::write(session.join("task.md"), "go").unwrap();
    let (code, _, err) = env
        .run_to_exit(&env.work(), &["--session", session.to_str().unwrap()])
        .await;
    assert_eq!(code, Some(0), "{err}");
    assert!(!err.contains(SKIPPED), "{err}");

    // A decision, either way, ends the warning.
    for trusted in [true, false] {
        env.write_home_config(false);
        let path = env.home().join("config.json");
        let mut cfg = read_json(&path);
        cfg["projects"] = json!({ work.to_string_lossy(): trusted });
        std::fs::write(&path, cfg.to_string()).unwrap();
        let (code, _, err) = env.run_to_exit(&env.work(), &["-p", "go"]).await;
        assert_eq!(code, Some(0), "{err}");
        assert!(!err.contains(SKIPPED), "{err}");
        let sent = env.server.requests().last().unwrap().json().to_string();
        assert_eq!(sent.contains("FOLDER RULES"), trusted);
    }
}

#[tokio::test(flavor = "multi_thread")]
async fn the_skipped_instructions_warning_names_the_repository_to_trust() {
    let env = Env::new(vec![say("ok"), say("ok")]).await;
    env.write_home_config(false);
    let work = std::fs::canonicalize(env.work()).unwrap();
    let git = Command::new("git")
        .args(["init", "-q"])
        .current_dir(&work)
        .status()
        .unwrap();
    assert!(git.success());
    let sub = work.join("sub");
    std::fs::create_dir(&sub).unwrap();
    let rules = work.join("AGENTS.md");
    std::fs::write(&rules, "REPO RULES").unwrap();

    let (code, _, err) = env.run_to_exit(&sub, &["-p", "go"]).await;
    assert_eq!(code, Some(0), "{err}");
    assert!(err.contains(&format!("{SKIPPED}{rules:?}. ")), "{err}");
    assert!(
        err.contains(&format!("run `barehand trust` in {work:?}, or")),
        "{err}"
    );
    assert!(!first_request_text(&env).contains("REPO RULES"));

    // Doing what it says loads them.
    let args = ["--api-key-env", "BH_TEST_API_KEY", "trust"];
    let (code, _, err) = env.run_to_exit(&work, &args).await;
    assert_eq!(code, Some(0), "{err}");
    let (code, _, err) = env.run_to_exit(&sub, &["-p", "go"]).await;
    assert_eq!(code, Some(0), "{err}");
    assert!(!err.contains(SKIPPED), "{err}");
    let sent = env.server.requests()[1].json().to_string();
    assert!(sent.contains("REPO RULES"));
}

#[tokio::test(flavor = "multi_thread")]
async fn headless_runs_lock_the_session_but_not_the_directory() {
    let env = Env::new(vec![
        say("never arrives").delay(Duration::from_secs(120)),
        say("parallel"),
        say("forked"),
        say("continued"),
    ])
    .await;
    env.write_home_config(true);
    let mut running = env.spawn(&["-p", "first task"]);
    env.wait_for_request(1).await;
    let deadline = Instant::now() + Duration::from_secs(30);
    let id = loop {
        if let Some(id) = id_on_stderr(&running.stderr()) {
            break id;
        }
        assert!(Instant::now() < deadline, "no session line");
        tokio::time::sleep(Duration::from_millis(25)).await;
    };

    // It is the only session here, so `-c` picks it as well.
    for select in [&["--resume", &id][..], &["-c"]] {
        let args = [select, &["-p", "second task"]].concat();
        let (code, out, err) = env.run_to_exit(&env.work(), &args).await;
        assert_eq!((code, out.as_str()), (Some(1), ""), "{err}");
        assert!(err.contains("locked by another barehand process"), "{err}");
    }
    assert_eq!(env.server.request_count(), 1);

    let (code, out, err) = env.run_to_exit(&env.work(), &["-p", "other task"]).await;
    assert_eq!((code, out.as_str()), (Some(0), "parallel\n"), "{err}");
    let parallel = id_on_stderr(&err).unwrap();
    assert_ne!(parallel, id);

    let (code, out, err) = env
        .run_to_exit(&env.work(), &["--resume", &id, "--fork", "-p", "variant"])
        .await;
    assert_eq!((code, out.as_str()), (Some(0), "forked\n"), "{err}");
    let fork = id_on_stderr(&err).unwrap();
    assert!(fork != id && fork != parallel);

    // The first session started first but is saved last.
    running.signal(libc::SIGTERM);
    assert_eq!(running.exit_code().await, Some(143));
    let (code, out, err) = env.run_to_exit(&env.work(), &["-c", "-p", "go on"]).await;
    assert_eq!((code, out.as_str()), (Some(0), "continued\n"), "{err}");
    assert_eq!(id_on_stderr(&err), Some(id.clone()));
    let kept = transcript_text(&env.sessions().join(&id));
    assert!(kept.contains("go on") && !kept.contains("second task"));
}

// ----- folder trust -----

fn first_request_text(env: &Env) -> String {
    env.server.requests()[0].json().to_string()
}

#[tokio::test(flavor = "multi_thread")]
async fn trusting_a_folder_loads_its_instructions_and_is_remembered() {
    let env = Env::new(vec![say("ok"), say("ok")]).await;
    env.write_home_config(false);
    std::fs::write(env.work().join("AGENTS.md"), "PROJECT-MARKER-1234").unwrap();
    let mut p = env.spawn(&[]);
    p.wait_for("trust ", 1).await;
    p.send("y");
    p.wait_for("barehand: session ", 1).await;
    p.send("hi");
    p.wait_for("> ", 2).await;
    p.close_stdin();
    assert_eq!(p.exit_code().await, Some(0));
    assert!(first_request_text(&env).contains("PROJECT-MARKER-1234"));
    let cfg = read_json(&env.home().join("config.json"));
    let work = std::fs::canonicalize(env.work()).unwrap();
    assert_eq!(cfg["projects"][work.to_string_lossy().as_ref()], true);
    // Other keys survive the update.
    assert_eq!(cfg["request_max_retries"], 0);

    // The next start does not ask again.
    let mut q = env.spawn(&[]);
    q.wait_for("barehand: session ", 1).await;
    q.close_stdin();
    assert_eq!(q.exit_code().await, Some(0));
    assert!(!q.stderr().contains("trust "), "{}", q.stderr());
}

#[tokio::test(flavor = "multi_thread")]
async fn declining_trust_keeps_instructions_out_and_is_remembered() {
    let env = Env::new(vec![say("ok")]).await;
    env.write_home_config(false);
    std::fs::write(env.work().join("AGENTS.md"), "PROJECT-MARKER-1234").unwrap();
    let mut p = env.spawn(&[]);
    p.wait_for("trust ", 1).await;
    p.send("n");
    p.wait_for("barehand: session ", 1).await;
    p.send("hi");
    p.wait_for("> ", 2).await;
    p.close_stdin();
    assert_eq!(p.exit_code().await, Some(0));
    assert!(!first_request_text(&env).contains("PROJECT-MARKER-1234"));
    let cfg = read_json(&env.home().join("config.json"));
    let work = std::fs::canonicalize(env.work()).unwrap();
    assert_eq!(cfg["projects"][work.to_string_lossy().as_ref()], false);

    let mut q = env.spawn(&[]);
    q.wait_for("barehand: session ", 1).await;
    q.close_stdin();
    assert_eq!(q.exit_code().await, Some(0));
    assert!(!q.stderr().contains("trust "), "{}", q.stderr());
}

#[tokio::test(flavor = "multi_thread")]
async fn a_piped_message_is_not_taken_as_a_trust_answer() {
    let env = Env::new(vec![say("answered")]).await;
    env.write_home_config(false);
    std::fs::write(env.work().join("AGENTS.md"), "PROJECT-MARKER-1234").unwrap();
    let mut p = env.spawn(&[]);
    p.wait_for("trust ", 1).await;
    p.send("fix the bug");
    p.wait_for("answered", 1).await;
    p.close_stdin();
    assert_eq!(p.exit_code().await, Some(0));
    let first = first_request_text(&env);
    assert!(
        first.contains("fix the bug"),
        "the message reached the model"
    );
    assert!(!first.contains("PROJECT-MARKER-1234"));
    let cfg = read_json(&env.home().join("config.json"));
    assert!(
        cfg.get("projects").is_none(),
        "no decision was recorded: {cfg}"
    );
}

#[tokio::test(flavor = "multi_thread")]
async fn sigterm_at_the_trust_prompt_exits_143() {
    let env = Env::new(vec![say("unused")]).await;
    env.write_home_config(false);
    let mut p = env.spawn(&[]);
    p.wait_for("trust ", 1).await;
    p.signal(libc::SIGTERM);
    assert_eq!(p.exit_code().await, Some(143));
    assert!(env.session_dirs().is_empty());
}

#[tokio::test(flavor = "multi_thread")]
async fn resuming_asks_about_the_sessions_workdir_not_the_cwd() {
    let env = Env::new(vec![say("one")]).await;
    env.write_home_config(true);
    let mut p = env.spawn(&[]);
    p.wait_for("> ", 1).await;
    p.send("first");
    p.wait_for("one", 1).await;
    p.close_stdin();
    assert_eq!(p.exit_code().await, Some(0));
    let id = env
        .session_dirs()
        .remove(0)
        .file_name()
        .unwrap()
        .to_string_lossy()
        .into_owned();

    // The session's folder loses its trust; the cwd of the resuming process is another one.
    env.write_home_config(false);
    let other = env.root.path().join("elsewhere");
    std::fs::create_dir_all(&other).unwrap();
    let work = std::fs::canonicalize(env.work()).unwrap();
    let mut r = env.spawn_in(&other, &["--resume", &id]);
    r.wait_for("trust ", 1).await;
    assert!(
        r.stderr().contains(work.to_string_lossy().as_ref()),
        "{}",
        r.stderr()
    );
    r.send("n");
    r.wait_for("barehand: session ", 1).await;
    r.close_stdin();
    assert_eq!(r.exit_code().await, Some(0));
    let cfg = read_json(&env.home().join("config.json"));
    assert_eq!(cfg["projects"][work.to_string_lossy().as_ref()], false);
}

// ----- cross-process sync -----

#[tokio::test(flavor = "multi_thread")]
async fn sync_reloads_another_process_commit_without_a_false_edit() {
    let env = Env::new(vec![say("seen it")]).await;
    env.write_home_config(false);
    let mut cfg = Config::defaults(true);
    cfg.api_base = Some(env.server.api_base());
    cfg.auth = "none".into();
    cfg.workdir = env.work();
    cfg.request_max_retries = 0;
    cfg.stream_max_retries = 0;
    cfg.unbounded_connection_retries = false;
    let mut agent = Agent::create(env.sessions(), cfg)
        .barehand_home(env.home())
        .interactive(true)
        .build()
        .unwrap();
    agent.start().unwrap();
    let dir = agent.session().dir.clone();
    assert!(!agent.sync_with_disk().unwrap(), "nothing to reload yet");

    // Another process committed a turn: transcript first, then the meta that describes it.
    let item = json!({"type": "message", "role": "user",
                      "content": [{"type": "input_text", "text": "typed in another process"}]});
    let bytes = TranscriptStore::serialize_items(&[item]).unwrap();
    write_bytes_atomic(&dir.join("transcript.json"), &bytes).unwrap();
    write_bytes_atomic(&dir.join(".state/transcript.last_good.json"), &bytes).unwrap();
    let mut disk = meta(&dir);
    disk["turn"] = json!(1);
    disk["transcript_sha"] = json!(sha256_hex(&bytes));
    std::fs::write(dir.join(".state/meta.json"), disk.to_string()).unwrap();

    assert!(agent.sync_with_disk().unwrap());
    assert_eq!(agent.items().len(), 1);
    assert_eq!(agent.meta().turn, 1);
    assert_eq!(agent.meta().transcript_edits, 0);
    assert!(!agent.meta().transcript_edit_pending);

    let outcome = agent.run_turn(true).await.unwrap();
    assert_eq!(outcome.text, "seen it");
    assert!(
        env.server.requests()[0]
            .json()
            .to_string()
            .contains("typed in another process")
    );
    assert_eq!(agent.meta().transcript_edits, 0);
    let journal = std::fs::read_to_string(dir.join("log/journal.jsonl")).unwrap();
    assert!(!journal.contains("transcript_edit"), "{journal}");
    assert!(!transcript_text(&dir).contains("transcript.json was edited"));
}

// ----- credentials -----

fn walk(dir: &Path, out: &mut Vec<PathBuf>) {
    let Ok(read) = std::fs::read_dir(dir) else {
        return;
    };
    for entry in read.flatten() {
        let path = entry.path();
        if path.is_dir() {
            walk(&path, out);
        } else {
            out.push(path);
        }
    }
}

#[tokio::test(flavor = "multi_thread")]
async fn api_keys_never_reach_session_files_logs_or_traces() {
    let env = Env::new(vec![call("c1", "echo working"), say("done")]).await;
    env.write_home_config(true);
    let mut p = env.spawn(&[]);
    p.wait_for("> ", 1).await;
    p.send("run a command, then answer");
    p.wait_for("done", 1).await;
    p.wait_for("> ", 2).await;
    p.send("/new");
    p.wait_for("barehand: session ", 2).await;
    p.close_stdin();
    assert_eq!(p.exit_code().await, Some(0));
    // The provider really sent the key, so the absence below means something.
    let auth = env.server.requests()[0]
        .header("authorization")
        .unwrap()
        .to_string();
    assert!(auth.contains(API_KEY), "the request carries the key");

    let mut files = Vec::new();
    walk(&env.home(), &mut files);
    walk(&env.work(), &mut files);
    let names: Vec<String> = files
        .iter()
        .map(|f| f.file_name().unwrap().to_string_lossy().into_owned())
        .collect();
    for expected in ["config.json", "transcript.json", "journal.jsonl"] {
        assert!(
            names.iter().any(|n| n == expected),
            "{expected} in {names:?}"
        );
    }
    assert!(
        files
            .iter()
            .any(|f| f.components().any(|c| c.as_os_str() == "trace")),
        "an external trace directory exists: {files:?}"
    );
    for file in files {
        let bytes = std::fs::read(&file).unwrap();
        let text = String::from_utf8_lossy(&bytes);
        assert!(
            !text.contains(API_KEY),
            "{} contains the API key",
            file.display()
        );
    }
    assert!(!p.stdout().contains(API_KEY) && !p.stderr().contains(API_KEY));
}

// ----- system prompt and first message -----

fn instructions(env: &Env, request: usize) -> String {
    env.server.requests()[request].json()["instructions"]
        .as_str()
        .unwrap()
        .to_string()
}

#[tokio::test(flavor = "multi_thread")]
async fn an_initial_prompt_runs_first_and_the_loop_goes_on() {
    let env = Env::new(vec![say("reply one"), say("reply two"), say("reply three")]).await;
    env.write_home_config(true);
    // A leading slash does not make the first message a command.
    let mut p = env.spawn(&["--append-system-prompt", "ROLE", "--", "/exit is a word"]);
    p.wait_for("reply one", 1).await;
    p.wait_for("> ", 2).await;
    assert!(p.is_running());
    p.send("second message");
    p.wait_for("reply two", 1).await;
    // A new session gets the flag's prompt, but not the first message again.
    p.send("/new");
    p.wait_for("barehand: session ", 2).await;
    p.send("third message");
    p.wait_for("reply three", 1).await;
    p.close_stdin();
    assert_eq!(p.exit_code().await, Some(0));

    assert_eq!(env.server.request_count(), 3);
    assert!(first_request_text(&env).contains("/exit is a word"));
    for i in 0..3 {
        assert!(instructions(&env, i).ends_with("\n\nROLE\n"), "{i}");
    }
    let third = env.server.requests()[2].json().to_string();
    assert!(!third.contains("/exit is a word"), "{third}");
}

#[tokio::test(flavor = "multi_thread")]
async fn the_initial_prompt_goes_before_a_line_typed_at_the_trust_prompt() {
    let env = Env::new(vec![say("reply one"), say("reply two")]).await;
    env.write_home_config(false);
    std::fs::write(env.work().join("AGENTS.md"), "PROJECT-MARKER-1234").unwrap();
    let mut p = env.spawn(&["--", "from the flag"]);
    p.wait_for("trust ", 1).await;
    p.send("from stdin");
    p.wait_for("reply two", 1).await;
    p.close_stdin();
    assert_eq!(p.exit_code().await, Some(0));
    let first = first_request_text(&env);
    assert!(first.contains("from the flag"), "{first}");
    assert!(!first.contains("from stdin"), "{first}");
    let second = env.server.requests()[1].json().to_string();
    assert!(second.contains("from stdin"), "{second}");
}

#[tokio::test(flavor = "multi_thread")]
async fn resumed_and_forked_sessions_keep_their_system_prompt() {
    let env = Env::new(vec![say("one"), say("two"), say("three"), say("four")]).await;
    env.write_home_config(true);
    let run = async |args: &[&str], reply: &str| {
        let mut p = env.spawn(args);
        p.wait_for(reply, 1).await;
        p.close_stdin();
        assert_eq!(p.exit_code().await, Some(0));
    };
    run(&["--system-prompt", "You are a PM.", "--", "a"], "one").await;
    let dir = env.session_dirs().remove(0);
    let id = dir.file_name().unwrap().to_string_lossy().into_owned();
    let key = meta(&dir)["cache_key"].clone();
    run(&["-c", "--", "b"], "two").await;
    run(&["--resume", &id, "--fork", "--", "c"], "three").await;
    for i in 0..3 {
        assert!(instructions(&env, i).starts_with("You are a PM.\n"), "{i}");
        assert_eq!(env.server.requests()[i].json()["prompt_cache_key"], key);
    }
    let args = [
        "--resume",
        &id,
        "--system-prompt",
        "You are a TPM.",
        "--",
        "d",
    ];
    run(&args, "four").await;
    assert!(instructions(&env, 3).starts_with("You are a TPM.\n"));
    assert_ne!(env.server.requests()[3].json()["prompt_cache_key"], key);
}

#[tokio::test(flavor = "multi_thread")]
async fn ctrl_c_at_the_trust_prompt_drops_the_initial_prompt() {
    let env = Env::new(vec![say("reply one")]).await;
    env.write_home_config(false);
    let mut p = env.spawn(&["--", "from the flag"]);
    p.wait_for("trust ", 1).await;
    p.signal(libc::SIGINT);
    p.wait_for("> ", 1).await;
    p.send("typed later");
    p.wait_for("reply one", 1).await;
    p.close_stdin();
    assert_eq!(p.exit_code().await, Some(0));
    assert_eq!(env.server.request_count(), 1);
    let first = first_request_text(&env);
    assert!(first.contains("typed later"), "{first}");
    assert!(!first.contains("from the flag"), "{first}");
}

#[tokio::test(flavor = "multi_thread")]
async fn slash_resume_and_fork_keep_that_sessions_own_prompt() {
    let env = Env::new(vec![say("one"), say("two"), say("three")]).await;
    env.write_home_config(true);
    let mut p = env.spawn(&["--append-system-prompt", "FIRST-ROLE", "--", "a"]);
    p.wait_for("one", 1).await;
    p.close_stdin();
    assert_eq!(p.exit_code().await, Some(0));
    let dir = env.session_dirs().remove(0);
    let id = dir.file_name().unwrap().to_string_lossy().into_owned();

    let mut p = env.spawn(&["--append-system-prompt", "OTHER-ROLE"]);
    p.wait_for("barehand: session ", 1).await;
    p.send(&format!("/resume {id}"));
    p.wait_for("barehand: session ", 2).await;
    p.send("b");
    p.wait_for("two", 1).await;
    p.send("/fork");
    p.wait_for("barehand: session ", 3).await;
    p.send("c");
    p.wait_for("three", 1).await;
    p.close_stdin();
    assert_eq!(p.exit_code().await, Some(0));
    for i in 0..3 {
        assert!(instructions(&env, i).ends_with("\n\nFIRST-ROLE\n"), "{i}");
    }
}

#[tokio::test(flavor = "multi_thread")]
async fn the_initial_prompt_keeps_its_indentation() {
    let env = Env::new(vec![say("reply one")]).await;
    env.write_home_config(true);
    let message = "    let x = 1;\n    let y = 2;\nexplain this\n";
    let mut p = env.spawn(&["--", message]);
    p.wait_for("reply one", 1).await;
    p.close_stdin();
    assert_eq!(p.exit_code().await, Some(0));
    let body = env.server.requests()[0].json();
    let sent = body["input"]
        .as_array()
        .unwrap()
        .iter()
        .filter_map(|item| item["content"].as_array())
        .flatten()
        .any(|part| part["text"] == message);
    assert!(sent, "{body}");
}

#[tokio::test(flavor = "multi_thread")]
async fn headless_resumes_keep_or_change_the_system_prompt() {
    let env = Env::new(vec![say("one"), say("two"), say("three"), say("four")]).await;
    env.write_home_config(true);
    let run = async |args: &[&str]| {
        let mut p = env.spawn(args);
        assert_eq!(p.exit_code().await, Some(0), "{}", p.stderr());
    };
    run(&["--append-system-prompt", "ROLE", "-p", "a"]).await;
    let dir = env.session_dirs().remove(0);
    let id = dir.file_name().unwrap().to_string_lossy().into_owned();
    let key = meta(&dir)["cache_key"].clone();
    run(&["-c", "-p", "b"]).await;
    run(&["--resume", &id, "--append-system-prompt", "ROLE", "-p", "c"]).await;
    for i in 0..3 {
        assert!(instructions(&env, i).ends_with("\n\nROLE\n"), "{i}");
        assert_eq!(env.server.requests()[i].json()["prompt_cache_key"], key);
    }

    // A fork with another prompt leaves the parent alone.
    let args = [
        "--resume",
        &id,
        "--fork",
        "--system-prompt",
        "NEW",
        "-p",
        "d",
    ];
    run(&args).await;
    assert_eq!(instructions(&env, 3), "NEW");
    assert_ne!(env.server.requests()[3].json()["prompt_cache_key"], key);
    assert_eq!(meta(&dir)["cache_key"], key);
    let parent = std::fs::read_to_string(dir.join("prompt.md")).unwrap();
    assert!(parent.ends_with("\n\nROLE\n"), "{parent}");
}

// ----- tool output -----

#[tokio::test(flavor = "multi_thread")]
async fn tool_output_is_collapsed_and_output_shows_all_of_it() {
    let env = Env::new(vec![
        call("c1", "seq 100 120; printf '\\033[31mred\\033[0m'"),
        call("c2", "echo second; echo \u{1b}]0;title\u{7}"),
        say("# all\u{1b}[2J **done**"),
    ])
    .await;
    env.write_home_config(true);
    let mut p = env.spawn(&[]);
    p.wait_for("> ", 1).await;
    p.send("/output");
    p.wait_for("no tool call has run yet", 1).await;
    p.send("go");
    p.wait_for("# all **done**\n", 1).await;
    let turn = p.stdout();
    assert!(
        turn.contains("    100\n    101\n    … /output 1 shows everything\n    120\n    red\n[2] $ echo second"),
        "{turn}"
    );
    assert!(!turn.contains("110"), "{turn}");

    p.send("/output");
    p.wait_for("second\n", 2).await;
    assert!(!p.stdout().contains("110"));
    p.send("/output 1");
    p.wait_for("\n110\n", 1).await;
    p.wait_for("120\nred\n(exit 0, ", 1).await;
    for (command, error) in [
        ("/output 3", "no tool call 3; they go from 1 to 2"),
        ("/output 1 2", "usage: /output"),
        ("/output x", "usage: /output"),
    ] {
        let before = p.stderr().matches(error).count();
        p.send(command);
        p.wait_for(error, before + 1).await;
    }
    p.close_stdin();
    assert_eq!(p.exit_code().await, Some(0));
    for text in [p.stdout(), p.stderr()] {
        assert!(!text.contains(['\u{1b}', '\u{7}']), "{text:?}");
    }
}

#[tokio::test(flavor = "multi_thread")]
async fn headless_output_shows_no_tool_lines_and_keeps_the_reply_verbatim() {
    let env = Env::new(vec![call("c1", "echo hi"), say("**done**\u{1b}[0m")]).await;
    env.write_home_config(true);
    let mut p = env.spawn(&["-p", "go"]);
    assert_eq!(p.exit_code().await, Some(0));
    p.wait_for("done", 1).await;
    assert_eq!(p.stdout(), "**done**\u{1b}[0m\n");
}

#[tokio::test(flavor = "multi_thread")]
async fn signals_stop_output_that_nobody_reads() {
    for sig in [libc::SIGINT, libc::SIGTERM, libc::SIGHUP] {
        // One line, far longer than a pipe holds.
        let env = Env::new(vec![
            call("c1", "seq 100000 | tr '\\n' ' '"),
            say("turn over"),
        ])
        .await;
        env.write_home_config(true);
        let mut p = env.spawn_unread(&env.work(), &[]);
        p.wait_for("> ", 1).await;
        p.send("go");
        p.wait_for("> ", 2).await;
        p.send("/output");
        // Long enough for the pipe to fill up.
        tokio::time::sleep(Duration::from_secs(1)).await;
        assert_eq!(p.stderr().matches("> ").count(), 2, "it is blocked");
        p.signal(sig);
        if sig != libc::SIGINT {
            assert_eq!(p.exit_code().await, Some(128 + sig));
            continue;
        }
        p.wait_for("> ", 3).await;
        p.read_stdout();
        p.send("/cost");
        p.wait_for("$0.01 | ", 1).await;
        let out = p.stdout();
        // What follows starts on a line of its own, and the output was cut short.
        assert!(out.contains("\n<$0.01 | "), "{}", &out[out.len() - 200..]);
        assert_eq!(out.matches("(exit 0, ").count(), 1);
        p.close_stdin();
        assert_eq!(p.exit_code().await, Some(0));
    }
}

// ----- switching the provider -----

fn say_anthropic(text: &str) -> Reply {
    Reply::json(&json!({
        "id": "m", "type": "message", "role": "assistant", "model": "claude",
        "content": [{"type": "text", "text": text}], "stop_reason": "end_turn",
        "usage": {"input_tokens": 100, "output_tokens": 10},
    }))
}

#[tokio::test(flavor = "multi_thread")]
async fn model_switches_the_provider_and_the_session_can_be_resumed() {
    let env = Env::new(vec![
        call("c1", "echo ran-it"),
        say("first reply"),
        say_anthropic("second reply"),
        say_anthropic("third reply"),
        say_anthropic("fourth reply"),
        say_anthropic("fifth reply"),
        say_anthropic("sixth reply"),
        say_anthropic("seventh reply"),
        say_anthropic("eighth reply"),
        say_anthropic("ninth reply"),
    ])
    .await;
    env.write_home_config(true);
    let mut p = env.spawn(&["--model", "gpt-first", "-H", "x-gate: HEADER-SECRET"]);
    p.send("the question");
    p.wait_for("first reply", 1).await;

    let command = format!(
        "/model anthropic claude-new --api-base {} --api-key-env BH_TEST_API_KEY",
        env.server.root()
    );
    p.send(&command);
    p.wait_for("anthropic would also get the custom headers now in use", 1)
        .await;
    p.wait_for("x-gate. Add --send-headers", 1).await;
    p.send("/model");
    p.wait_for("gpt-first (openai-responses)", 1).await;
    p.send(&format!("{command} --send-headers"));
    p.wait_for("model is now claude-new (anthropic); requests go to", 1)
        .await;
    p.send("next");
    p.wait_for("second reply", 1).await;

    // The flags of the command line were for the first provider: a fork does not get them.
    p.send("/fork");
    p.wait_for("claude-new, ", 1).await;
    p.send("in the fork");
    p.wait_for("third reply", 1).await;
    p.send("/exit");
    assert_eq!(p.exit_code().await, Some(0));
    assert!(!format!("{}{}", p.stdout(), p.stderr()).contains("SECRET"));

    // Without any flags for the provider.
    let id = env.session_dirs()[0].file_name().unwrap().to_owned();
    let resume = |flags: &[&str]| {
        let out = Command::new(env!("CARGO_BIN_EXE_barehand"))
            .args(["--resume", id.to_str().unwrap(), "-p", "again"])
            .args(flags)
            .current_dir(env.work())
            .env("BAREHAND_HOME", env.home())
            .env("HOME", env.root.path().join("user"))
            .env("BH_TEST_API_KEY", API_KEY)
            .env("BH_TEST_OTHER_KEY", API_KEY)
            .env_remove("BAREHAND_SESSION")
            .output()
            .unwrap();
        assert_eq!(out.status.code(), Some(0), "{out:?}");
        let stderr = String::from_utf8(out.stderr).unwrap();
        assert!(!stderr.contains("SECRET"), "{stderr}");
        (String::from_utf8(out.stdout).unwrap(), stderr)
    };
    let (stdout, stderr) = resume(&[]);
    assert_eq!(stdout, "fourth reply\n");
    assert!(!stderr.contains("was switched"), "{stderr}");
    // Flags that may still be the ones for the old provider are named, and a confirmed header
    // is not.
    let flags = [
        "-H",
        "X-Gate: HEADER-SECRET",
        "-H",
        "x-new: HEADER-SECRET",
        "--api-key-env",
        "BH_TEST_OTHER_KEY",
        "--model",
        "claude-new",
    ];
    let (_, stderr) = resume(&flags);
    assert!(
        stderr.contains("which is used with --api-key-env, --header x-new ("),
        "{stderr}"
    );
    let (_, stderr) = resume(&[&flags[..], &["--provider", "anthropic"]].concat());
    assert!(!stderr.contains("was switched"), "{stderr}");
    // The value was confirmed, not just the name.
    let (_, stderr) = resume(&["-H", "x-gate: OTHER-SECRET"]);
    assert!(
        stderr.contains("which is used with --header x-gate ("),
        "{stderr}"
    );
    let (_, stderr) = resume(&["--model", "gpt-first"]);
    assert!(stderr.contains("which is used with --model ("), "{stderr}");
    // Together they may be the old provider's gateway and its key just as well.
    let gateway = format!("{}/", env.server.root());
    let (_, stderr) = resume(&["--api-base", &gateway, "--api-key-env", "BH_TEST_OTHER_KEY"]);
    assert!(
        stderr.contains("which is used with --api-base, --api-key-env ("),
        "{stderr}"
    );

    let requests = env.server.requests();
    assert_eq!(requests.len(), 10);
    assert_eq!(requests[8].json()["model"], "gpt-first");
    for (i, request) in requests.iter().enumerate().take(7).skip(2) {
        let body = request.json();
        assert_eq!(body["model"], "claude-new", "request {i}");
        assert_eq!(request.header("x-api-key"), Some(API_KEY));
        let messages = body["messages"].to_string();
        for part in ["the question", "tool_use", "tool_result", "ran-it"] {
            assert!(messages.contains(part), "request {i}: {part} in {messages}");
        }
        let header = (i != 4).then_some("HEADER-SECRET");
        assert_eq!(request.header("x-gate"), header, "request {i}");
    }
}

#[tokio::test(flavor = "multi_thread")]
async fn a_fork_after_switching_back_keeps_confirmed_headers() {
    let env = Env::new(vec![say("first reply"), say("second reply")]).await;
    env.write_home_config(true);
    let mut p = env.spawn(&["-H", "x-gate: HEADER-SECRET"]);
    p.send("the question");
    p.wait_for("first reply", 1).await;
    let id = env.session_dirs()[0].file_name().unwrap().to_owned();
    let command = format!(
        "/model anthropic claude --api-base {} --api-key-env BH_TEST_API_KEY --send-headers",
        env.server.root()
    );
    p.send(&command);
    p.wait_for("model is now claude (anthropic)", 1).await;
    p.send("/model claude-other");
    p.wait_for(
        "claude-other for this run; pass --provider anthropic --model claude-other to keep it",
        1,
    )
    .await;
    p.send("/exit");
    assert_eq!(p.exit_code().await, Some(0));

    // The flags of this process are for Anthropic, the first provider it uses.
    let mut p = env.spawn(&[
        "--resume",
        id.to_str().unwrap(),
        "-H",
        "x-gate: HEADER-SECRET",
    ]);
    // Back to the provider the header was sent to before, with the same value.
    p.send("/model openai-responses gpt-back");
    p.wait_for("model is now gpt-back (openai-responses)", 1)
        .await;
    p.wait_for("a resumed session or a fork uses the model", 1)
        .await;
    p.send("/fork");
    p.send("in the fork");
    p.wait_for("second reply", 1).await;
    p.send("/exit");
    assert_eq!(p.exit_code().await, Some(0));
    let requests = env.server.requests();
    assert_eq!(requests[1].header("x-gate"), Some("HEADER-SECRET"));
}

#[tokio::test(flavor = "multi_thread")]
async fn a_fork_keeps_the_provider_flag_its_parent_needs() {
    let say_chat = |text: &str| {
        Reply::json(&json!({
            "id": "c", "model": "gpt",
            "choices": [{"index": 0, "finish_reason": "stop",
                         "message": {"role": "assistant", "content": text}}],
            "usage": {"prompt_tokens": 100, "completion_tokens": 10},
        }))
    };
    let env = Env::new(vec![say_chat("first reply"), say_chat("second reply")]).await;
    env.write_home_config(true);
    let mut p = env.spawn(&["--provider", "openai-chat", "--model", "gpt-chat"]);
    p.send("the question");
    p.wait_for("first reply", 1).await;
    p.send("/exit");
    assert_eq!(p.exit_code().await, Some(0));

    // As left by a version that did not record a switch: only the flag names the right one.
    let dir = env.session_dirs()[0].clone();
    let path = dir.join("config.json");
    let mut cfg: Value = serde_json::from_slice(&std::fs::read(&path).unwrap()).unwrap();
    cfg["provider"] = "openai-responses".into();
    cfg["model"] = "gpt-old".into();
    std::fs::write(&path, cfg.to_string()).unwrap();
    let id = dir.file_name().unwrap().to_str().unwrap();
    let flags = ["--provider", "openai-chat", "--model", "gpt-chat"];
    let mut p = env.spawn(&[&["--resume", id], &flags[..]].concat());
    p.send("/fork");
    p.send("in the fork");
    p.wait_for("second reply", 1).await;
    p.send("/exit");
    assert_eq!(p.exit_code().await, Some(0));
    assert_eq!(env.session_dirs().len(), 2);
    let body = env.server.requests()[1].json();
    assert_eq!(body["model"], "gpt-chat");
    assert!(
        body["messages"].to_string().contains("the question"),
        "{body}"
    );
}

// ----- skills, shell commands, and /edit -----

fn write_skill(dir: &Path, name: &str, frontmatter: &str) -> PathBuf {
    let path = dir.join(name).join("SKILL.md");
    std::fs::create_dir_all(path.parent().unwrap()).unwrap();
    std::fs::write(
        &path,
        format!("---\nname: {name}\n{frontmatter}---\nbody\n"),
    )
    .unwrap();
    path
}

/// Text of the last user message in request `n`.
fn user_text(env: &Env, n: usize) -> String {
    let body = env.server.requests()[n].json();
    let input = body["input"].as_array().unwrap();
    let last = input.iter().rfind(|i| i["role"] == "user").unwrap();
    let parts = last["content"].as_array().unwrap().iter();
    parts.filter_map(|c| c["text"].as_str()).collect()
}

/// Starts the interactive mode with these variables.
fn spawn_with(env: &Env, vars: &[(&str, &str)], extra: &[&str]) -> Interactive {
    let mut cmd = env.command(&env.work(), &env.home(), extra);
    cmd.env_remove("VISUAL")
        .env_remove("EDITOR")
        .envs(vars.iter().copied());
    let mut p = Interactive::start(cmd);
    p.read_stdout();
    p
}

#[tokio::test(flavor = "multi_thread")]
async fn a_skill_command_tells_the_model_to_use_the_skill() {
    let env = Env::new((0..5).map(|i| say(&format!("reply {i}"))).collect()).await;
    env.write_home_config(true);
    let project = env.work().join(".agents/skills");
    let own = env.home().join("skills");
    let shared = env.root.path().join("user/.agents/skills");
    let deploy = write_skill(&project, "deploy", "description: d\n");
    // A project skill goes before one of the user, and a command before any skill.
    write_skill(&own, "deploy", "");
    write_skill(&project, "cost", "");
    let hidden = write_skill(&own, "hidden", "disable-model-invocation: true\n");
    let common = write_skill(&shared, "common", "");
    let mut p = spawn_with(&env, &[], &[]);
    p.wait_for("> ", 1).await;
    p.send("/cost");
    p.wait_for("$0.00 | no model calls yet", 1).await;
    p.send("/deploy  to  staging ");
    p.wait_for("reply 0", 1).await;
    let text = user_text(&env, 0);
    let deploy = std::fs::canonicalize(deploy).unwrap();
    assert!(
        text.ends_with(&format!(
            "Use the skill `deploy`: read {} and follow it.\n\nArguments: to  staging",
            deploy.display()
        )),
        "{text}"
    );
    assert!(!text.contains("hidden"), "{text}");
    let listed = format!("- common ({})", common.display());
    assert!(text.contains(&listed), "{text}");
    // Only the user starts this one.
    p.send("/hidden");
    p.wait_for("reply 1", 1).await;
    let text = user_text(&env, 1);
    assert!(text.contains(hidden.to_str().unwrap()), "{text}");
    assert!(text.ends_with("follow it."), "{text}");
    p.send("/common");
    p.wait_for("reply 2", 1).await;
    assert!(user_text(&env, 2).contains(common.to_str().unwrap()));
    p.send("/bogus skill");
    p.wait_for("unknown command /bogus; /help lists them", 1)
        .await;
    p.send("/exit");
    assert_eq!(p.exit_code().await, Some(0));
    assert_eq!(env.server.request_count(), 3);
}

#[tokio::test(flavor = "multi_thread")]
async fn a_project_skill_needs_trust_and_tools() {
    for (trusted, args) in [(false, &[][..]), (true, &["--no-tools"])] {
        let env = Env::new(vec![]).await;
        env.write_home_config(trusted);
        write_skill(&env.work().join(".agents/skills"), "deploy", "");
        write_skill(&env.work().join(".barehand/skills"), "ship", "");
        let mut p = spawn_with(&env, &[], args);
        if !trusted {
            p.wait_for("[y/N]", 1).await;
            p.send("n");
        }
        p.wait_for("barehand: session ", 1).await;
        p.send("/deploy");
        p.wait_for("unknown command /deploy", 1).await;
        p.send("/ship");
        p.wait_for("unknown command /ship", 1).await;
        p.send("/exit");
        assert_eq!(p.exit_code().await, Some(0));
        assert_eq!(env.server.request_count(), 0);
    }
}

#[tokio::test(flavor = "multi_thread")]
async fn a_shell_command_prints_its_output_and_stays_out_of_the_transcript() {
    let env = Env::new(vec![say("first reply"), say("second reply")]).await;
    env.write_home_config(true);
    let mut cfg = read_json(&env.home().join("config.json"));
    cfg["shell_environment_policy"] = json!({"set": {"ADDED": "by-policy"}});
    std::fs::write(env.home().join("config.json"), cfg.to_string()).unwrap();
    let mut p = spawn_with(&env, &[("MY_TOKEN", "hunter2")], &[]);
    p.wait_for("> ", 1).await;
    p.send("hello");
    p.wait_for("first reply", 1).await;
    // The turn is over and saved when this is answered.
    p.send("/cost");
    p.wait_for("$0.01 | 1 call | ", 1).await;
    let dir = env.session_dirs().remove(0);
    let before = transcript_text(&dir);

    p.send(r#"!pwd; echo "$ADDED [$MY_TOKEN]"; printf '\033[2Jno newline' >&2; exit 3"#);
    p.wait_for("(exit 3, ", 1).await;
    let work = std::fs::canonicalize(env.work()).unwrap();
    let shown = format!("{}\nby-policy []\nno newline\n(exit 3, ", work.display());
    assert!(p.stdout().contains(&shown), "{}", p.stdout());
    // What it leaves in the background does not hold up the prompt.
    p.send("!sleep 60 & echo started");
    p.wait_for("started\n(exit 0, ", 1).await;
    p.send("!");
    p.wait_for("usage: !<command>", 1).await;
    assert_eq!(transcript_text(&dir), before);
    assert_eq!(env.server.request_count(), 1);
    let outputs = std::fs::read_dir(dir.join("log/outputs")).unwrap();
    assert_eq!(outputs.count(), 0, "the model could find it there");

    p.send("next");
    p.wait_for("second reply", 1).await;
    assert_eq!(user_text(&env, 1), "next");
    assert!(!transcript_text(&dir).contains("by-policy"));
    p.send("/exit");
    assert_eq!(p.exit_code().await, Some(0));
}

/// Writes the dotfile of the login shell. It counts its runs in `~/count`.
fn write_profile(env: &Env, profile: &str) -> PathBuf {
    let user = env.root.path().join("user");
    std::fs::create_dir_all(&user).unwrap();
    let profile = format!("echo >> ~/count\n{profile}\n");
    std::fs::write(user.join(".bash_profile"), profile).unwrap();
    user
}

#[tokio::test(flavor = "multi_thread")]
async fn the_prompt_does_not_wait_for_the_login_shell_but_commands_do() {
    let env = Env::new(vec![call("c1", "greet model"), say("done")]).await;
    env.write_home_config(true);
    let user = write_profile(
        &env,
        "while [ ! -e ~/go ]; do sleep 0.02; done\ngreet() { echo \"hello $1\"; }",
    );
    let mut p = spawn_with(&env, &[], &[]);
    p.wait_for("> ", 1).await;
    p.send("!greet user");
    // Ctrl-C ends the wait, and only that.
    tokio::time::sleep(Duration::from_millis(200)).await;
    assert!(!p.stdout().contains("hello user"), "{}", p.stdout());
    p.signal(libc::SIGINT);
    p.wait_for("barehand: stopped", 1).await;
    p.send("!greet user");
    std::fs::write(user.join("go"), "").unwrap();
    p.wait_for("hello user\n(exit 0, ", 1).await;
    // The model has the same shell.
    p.send("go on");
    p.wait_for("done", 1).await;
    let dir = env.session_dirs().remove(0);
    assert!(transcript_text(&dir).contains("hello model"));
    p.send("/exit");
    assert_eq!(p.exit_code().await, Some(0));
    let runs = std::fs::read_to_string(user.join("count")).unwrap();
    assert_eq!(runs.lines().count(), 1);
}

#[tokio::test(flavor = "multi_thread")]
async fn commands_run_without_dotfiles_that_end_the_shell() {
    let env = Env::new(vec![]).await;
    env.write_home_config(true);
    write_profile(&env, "exit 1");
    let mut p = spawn_with(&env, &[], &[]);
    p.wait_for("> ", 1).await;
    for n in 1..3 {
        p.send("!echo ran");
        p.wait_for("ran\n(exit 0, ", n).await;
    }
    let told = "the dotfiles of bash end the login shell";
    p.wait_for(told, 1).await;
    p.send("/exit");
    assert_eq!(p.exit_code().await, Some(0));
    assert_eq!(p.stderr().matches(told).count(), 1, "{}", p.stderr());
    let dir = env.session_dirs().remove(0);
    let journal = std::fs::read_to_string(dir.join("log/journal.jsonl")).unwrap();
    assert_eq!(journal.matches("shell_snapshot_failed").count(), 1);
}

#[tokio::test(flavor = "multi_thread")]
async fn a_headless_run_says_once_that_commands_run_without_the_dotfiles() {
    let env = Env::new(vec![
        call("c1", "echo a"),
        call("c2", "echo b"),
        say("done"),
    ])
    .await;
    env.write_home_config(true);
    write_profile(&env, "exit 1");
    let mut command = env.command(&env.work(), &env.home(), &["-p", "go"]);
    let out = tokio::task::spawn_blocking(move || command.stdin(Stdio::null()).output().unwrap());
    let out = out.await.unwrap();
    assert!(out.status.success(), "{out:?}");
    assert_eq!(String::from_utf8_lossy(&out.stdout), "done\n");
    let err = String::from_utf8_lossy(&out.stderr);
    let told = "barehand: the dotfiles of bash end the login shell";
    assert_eq!(err.matches(told).count(), 1, "{err}");
}

/// Dotfiles that hang, waiting for a program.
const HANGS: &str = "sleep 600 & echo $$ $! > ~/pids.tmp; mv ~/pids.tmp ~/pids; wait";

/// The login shell that runs [`HANGS`], and the program it waits for.
struct Hanging(Vec<i32>);

impl Hanging {
    async fn started(user: &Path) -> Self {
        let file = user.join("pids");
        let deadline = Instant::now() + Duration::from_secs(30);
        while !file.exists() {
            assert!(Instant::now() < deadline, "the login shell did not start");
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
        let pids = std::fs::read_to_string(file).unwrap();
        let pids: Vec<i32> = pids
            .split_whitespace()
            .map(|p| p.parse().unwrap())
            .collect();
        assert_eq!(pids.len(), 2);
        let this = Self(pids);
        assert_eq!(this.running(), 2);
        this
    }

    fn running(&self) -> usize {
        // SAFETY: signal 0 only looks whether the process is there.
        let runs = |pid: &&i32| unsafe { libc::kill(**pid, 0) } == 0;
        self.0.iter().filter(runs).count()
    }

    /// Soon, because whoever inherits them has to notice that they are dead.
    async fn are_gone(&self, when: &str) {
        let deadline = Instant::now() + Duration::from_secs(5);
        while self.running() > 0 {
            assert!(Instant::now() < deadline, "{when}: it still runs");
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
    }
}

impl Drop for Hanging {
    fn drop(&mut self) {
        if std::thread::panicking() && self.running() > 0 {
            // SAFETY: the login shell leads this group, and something in it still runs.
            unsafe { libc::kill(-self.0[0], libc::SIGKILL) };
        }
    }
}

/// The turn waits for this hook, which leaves its process group, also once it is cancelled.
const SLOW_HOOK: &str = r#"exec perl -e 'setpgrp(0, getpgrp(getppid())) or die; open(F, ">started"); for (1..600) { last if -e "go"; select(undef, undef, undef, 0.05) } open(F, ">ended")'"#;

#[tokio::test(flavor = "multi_thread")]
async fn a_second_signal_kills_the_login_shell() {
    async fn round(args: &[&str]) {
        let env = Env::new(vec![call("c1", "true")]).await;
        env.write_home_config(true);
        let mut cfg = read_json(&env.home().join("config.json"));
        cfg["hooks"] = json!({"pre_bash": [{"command": SLOW_HOOK, "timeout_s": 60}]});
        std::fs::write(env.home().join("config.json"), cfg.to_string()).unwrap();
        let user = write_profile(&env, HANGS);
        let wait_for = async |name: &str| {
            let deadline = Instant::now() + Duration::from_secs(40);
            while !env.work().join(name).exists() {
                assert!(Instant::now() < deadline, "the hook has not {name}");
                tokio::time::sleep(Duration::from_millis(10)).await;
            }
        };
        let mut p = spawn_with(&env, &[], args);
        let shell = Hanging::started(&user).await;
        wait_for("started").await;
        p.signal(libc::SIGINT);
        tokio::time::sleep(Duration::from_millis(300)).await;
        assert!(p.is_running(), "{args:?}: the turn has to be slow to end");
        assert_eq!(shell.running(), 2);
        p.signal(libc::SIGTERM);
        assert_eq!(p.exit_code().await, Some(143), "{args:?}");
        std::fs::write(env.work().join("go"), "").unwrap();
        shell.are_gone(&format!("{args:?}")).await;
        // Nobody else ends it, and it needs the directory.
        wait_for("ended").await;
    }
    tokio::join!(round(&["--", "go"]), round(&["-p", "go"]));
}

/// The signal handler that is there then drops nothing, so the shell is killed before.
#[tokio::test(flavor = "multi_thread")]
async fn a_signal_while_the_last_output_waits_kills_the_login_shell() {
    let gate = Arc::new(tokio::sync::Notify::new());
    // More than a pipe holds.
    let env = Env::new(vec![say(&"x".repeat(1 << 20)).hold(&gate)]).await;
    env.write_home_config(true);
    let user = write_profile(&env, HANGS);
    let mut p = env.spawn_unread(&env.work(), &["-p", "go", "--json"]);
    let shell = Hanging::started(&user).await;
    gate.notify_one();
    p.wait_for("barehand: done", 1).await;
    assert!(p.is_running(), "nobody has read its output");
    p.signal(libc::SIGTERM);
    assert_eq!(p.exit_code().await, Some(143));
    shell.are_gone("the last output").await;
}

#[tokio::test(flavor = "multi_thread")]
async fn two_marks_add_the_output_to_the_next_message_only() {
    let env = Env::new((0..3).map(|i| say(&format!("reply {i}"))).collect()).await;
    env.write_home_config(true);
    let mut cfg = read_json(&env.home().join("config.json"));
    cfg["tool_output_max_chars"] = json!(100);
    std::fs::write(env.home().join("config.json"), cfg.to_string()).unwrap();
    let mut p = spawn_with(&env, &[], &[]);
    p.wait_for("> ", 1).await;
    p.send("!!echo dropped");
    p.wait_for("your next message will have this", 1).await;
    p.send("!!");
    p.wait_for("goes out without command output", 1).await;
    // The model could find it there.
    let dir = env.session_dirs().remove(0);
    let files = || std::fs::read_dir(dir.join("log/outputs")).unwrap().count();
    assert_eq!(files(), 0);
    p.send("!!echo one");
    p.wait_for("your next message will have this", 2).await;
    p.send("!!echo '</command_run_by_user>'");
    p.wait_for("your next message will have this", 3).await;
    p.send("!!seq 1000");
    p.wait_for("your next message will have this", 4).await;
    assert!(p.stdout().contains("\n500\n"), "all of it is printed");
    assert_eq!(env.server.request_count(), 0);
    // A message that is not sent does not use them up.
    p.send("look at @missing.png");
    p.wait_for("the message was not sent", 1).await;
    p.send("why?");
    p.wait_for("reply 0", 1).await;
    let text = user_text(&env, 0);
    let (_, text) = text.split_once("why?").unwrap();
    assert!(
        text.starts_with("\n\n<command_run_by_user>\n$ echo one\none\n[exit 0, "),
        "{text}"
    );
    assert!(text.contains("$ seq 1000\n1\n2\n"), "{text}");
    assert!(text.contains("chars truncated; full output: "), "{text}");
    assert!(!text.contains("\n500\n"), "{text}");
    assert!(!text.contains("dropped"), "{text}");
    assert!(text.contains("\n<\\/command_run_by_user>\n"), "{text}");
    let path = text.split("full output: ").nth(1).unwrap();
    let path = path.split(']').next().unwrap();
    let whole = std::fs::read_to_string(path).unwrap();
    assert!(whole.contains("\n500\n"));

    p.send("again");
    p.wait_for("reply 1", 1).await;
    assert_eq!(user_text(&env, 1), "again");
    assert_eq!(files(), 3);
    p.send("!!echo never sent");
    p.wait_for("your next message will have this", 5).await;
    assert_eq!(files(), 4);
    p.send("/exit");
    assert_eq!(p.exit_code().await, Some(0));
    assert_eq!(files(), 3);
}

#[tokio::test(flavor = "multi_thread")]
async fn a_signal_stops_a_shell_command_and_its_children() {
    for (sig, code) in [(libc::SIGINT, None), (libc::SIGTERM, Some(143))] {
        let env = Env::new(vec![say("a reply")]).await;
        env.write_home_config(true);
        let mut p = spawn_with(&env, &[], &[]);
        p.wait_for("> ", 1).await;
        p.send("!!(sleep 60 & echo child $!; wait); echo not reached");
        p.wait_for("child ", 1).await;
        p.wait_for("\n", 1).await;
        let out = p.stdout();
        let child: i32 = out.split("child ").nth(1).unwrap().trim().parse().unwrap();
        p.signal(sig);
        if code.is_none() {
            p.wait_for("barehand: stopped", 1).await;
            let outputs = env.session_dirs().remove(0).join("log/outputs");
            assert_eq!(std::fs::read_dir(outputs).unwrap().count(), 0);
            p.send("still here?");
            p.wait_for("a reply", 1).await;
            assert!(user_text(&env, 0).ends_with("still here?"));
            p.send("/exit");
        }
        assert_eq!(p.exit_code().await, Some(code.unwrap_or(0)));
        assert!(!p.stdout().contains("not reached"));
        let deadline = Instant::now() + Duration::from_secs(10);
        // SAFETY: signal 0 only looks whether the process is there.
        while unsafe { libc::kill(child, 0) } == 0 {
            assert!(Instant::now() < deadline, "the child is still running");
            tokio::time::sleep(Duration::from_millis(25)).await;
        }
    }
}

#[tokio::test(flavor = "multi_thread")]
async fn shell_commands_are_refused_without_tools() {
    let env = Env::new(vec![]).await;
    env.write_home_config(true);
    let mut p = spawn_with(&env, &[], &["--no-tools"]);
    p.wait_for("> ", 1).await;
    p.send("!touch ran");
    p.wait_for("not run: this session has no tools", 1).await;
    p.send("!!touch ran");
    p.wait_for("not run: this session has no tools", 2).await;
    p.send("/exit");
    assert_eq!(p.exit_code().await, Some(0));
    assert!(!env.work().join("ran").exists());
    assert_eq!(env.server.request_count(), 0);
}

#[tokio::test(flavor = "multi_thread")]
async fn a_valid_edit_is_in_the_next_request_and_an_invalid_one_is_reported() {
    let env = Env::new(vec![say("first reply"), say("second reply")]).await;
    env.write_home_config(true);
    // Runs what the test has put there, with the path of the transcript as the last argument.
    let script = env.root.path().join("editor.sh");
    let vars = [
        ("VISUAL", format!("sh '{}' --wait", script.display())),
        ("EDITOR", "false".to_string()),
    ];
    let vars = vars.each_ref().map(|(k, v)| (*k, v.as_str()));
    let mut p = spawn_with(&env, &vars, &[]);
    p.wait_for("> ", 1).await;
    p.send("/edit");
    p.wait_for("nothing to edit", 1).await;
    p.send("remember the number 4711");
    p.wait_for("first reply", 1).await;
    let dir = env.session_dirs().remove(0);

    std::fs::write(&script, r#"[ "$1" = --wait ]"#).unwrap();
    p.send("/edit");
    p.wait_for("the transcript is unchanged", 1).await;

    let good = transcript_text(&dir);
    std::fs::write(&script, r#"printf '{broken' > "$2""#).unwrap();
    p.send("/edit");
    p.wait_for("the edited transcript cannot be used", 1).await;
    assert_eq!(transcript_text(&dir), "{broken");
    // Still, if the user does not repair it.
    std::fs::write(&script, "exit 1").unwrap();
    p.send("/edit");
    p.wait_for("failed (exit status: 1)", 1).await;
    p.wait_for("the edited transcript cannot be used", 2).await;
    assert_eq!(transcript_text(&dir), "{broken");

    std::fs::write(&script, r#"rm "$2""#).unwrap();
    p.send("/edit");
    p.wait_for("transcript.json was gone", 1).await;
    assert_eq!(transcript_text(&dir), good);

    std::fs::write(env.root.path().join("new"), good.replace("4711", "1234")).unwrap();
    std::fs::write(
        &script,
        format!(r#"cat '{}/new' > "$2""#, env.root.path().display()),
    )
    .unwrap();
    p.send("/edit");
    p.wait_for("the transcript was edited (3 items before, 3 after)", 1)
        .await;
    assert_eq!(env.server.request_count(), 1);
    p.send("which one?");
    p.wait_for("second reply", 1).await;
    let request = env.server.requests()[1].json().to_string();
    assert!(request.contains("the number 1234"), "{request}");
    assert!(!request.contains("4711"), "{request}");
    assert!(
        !request.contains("cannot be used"),
        "it was repaired: {request}"
    );
    p.send("/exit");
    assert_eq!(p.exit_code().await, Some(0));
}

/// Nothing is saved while the edit is unusable, so the repair has to make up for that.
#[tokio::test(flavor = "multi_thread")]
async fn undoing_an_invalid_edit_saves_what_was_said_meanwhile() {
    let env = Env::new(vec![say("first reply"), say("second reply"), say("third")]).await;
    env.write_home_config(true);
    let script = env.root.path().join("editor.sh");
    let editor = format!("sh '{}'", script.display());
    let vars = [("EDITOR", editor.as_str())];
    let mut p = spawn_with(&env, &vars, &[]);
    p.wait_for("> ", 1).await;
    p.send("first message");
    p.wait_for("first reply", 1).await;
    // The file is broken, and later has exactly the old content again.
    let backup = env.root.path().join("backup").display().to_string();
    std::fs::write(
        &script,
        format!(r#"cp "$1" '{backup}'; printf '{{broken' > "$1""#),
    )
    .unwrap();
    p.send("/edit");
    p.wait_for("the edited transcript cannot be used", 1).await;
    p.send("second message");
    p.wait_for("second reply", 1).await;
    std::fs::write(&script, format!(r#"cat '{backup}' > "$1""#)).unwrap();
    p.send("/edit");
    p.wait_for("the transcript was repaired", 1).await;
    p.send("/exit");
    assert_eq!(p.exit_code().await, Some(0));
    let saved = transcript_text(&env.session_dirs().remove(0));
    for text in ["first message", "second message", "second reply"] {
        assert!(saved.contains(text), "{text} missing from {saved}");
    }

    let mut p = spawn_with(&env, &vars, &["-c"]);
    p.wait_for("> ", 1).await;
    p.send("third message");
    p.wait_for("third", 1).await;
    let request = env.server.requests()[2].json().to_string();
    assert!(request.contains("second reply"), "{request}");
    p.send("/exit");
    assert_eq!(p.exit_code().await, Some(0));
}

/// The edit is saved, also if no message follows.
#[tokio::test(flavor = "multi_thread")]
async fn an_edit_lasts_when_the_session_is_left() {
    let env = Env::new(vec![say("first reply"), say("second reply")]).await;
    env.write_home_config(true);
    let vars = [("EDITOR", "sed -i.bak s/4711/1234/")];
    let mut p = spawn_with(&env, &vars, &[]);
    p.wait_for("> ", 1).await;
    p.send("remember the number 4711");
    p.wait_for("first reply", 1).await;
    p.send("/edit");
    p.wait_for("the transcript was edited", 1).await;
    p.send("/exit");
    assert_eq!(p.exit_code().await, Some(0));

    let mut p = spawn_with(&env, &[], &["-c"]);
    p.wait_for("> ", 1).await;
    p.send("/edit");
    p.wait_for("no editor is set", 1).await;
    p.send("which one?");
    p.wait_for("second reply", 1).await;
    let request = env.server.requests()[1].json().to_string();
    assert!(request.contains("the number 1234"), "{request}");
    p.send("/exit");
    assert_eq!(p.exit_code().await, Some(0));
}

#[tokio::test(flavor = "multi_thread")]
async fn output_can_be_dropped_in_a_session_without_tools() {
    let env = Env::new(vec![say("first reply"), say("second reply")]).await;
    env.write_home_config(true);
    let mut p = spawn_with(&env, &[], &["--no-tools", "--", "hello"]);
    p.wait_for("first reply", 1).await;
    p.send("/exit");
    assert_eq!(p.exit_code().await, Some(0));
    let id = id_of(&env.session_dirs().remove(0));

    let mut p = spawn_with(&env, &[], &[]);
    p.wait_for("> ", 1).await;
    p.send("!!echo secret");
    p.wait_for("your next message will have this", 1).await;
    p.send(&format!("/resume {id}"));
    p.wait_for("barehand: session ", 2).await;
    p.send("!!echo refused");
    p.wait_for("this session has no tools", 1).await;
    p.send("!!");
    p.wait_for("goes out without command output", 1).await;
    p.send("next");
    p.wait_for("second reply", 1).await;
    assert_eq!(user_text(&env, 1), "next");
    p.send("/exit");
    assert_eq!(p.exit_code().await, Some(0));
}

/// `SSL_CERT_FILE` and `SSL_CERT_DIR` take the place of the certificates of the system, and the
/// built-in ones are used if there are none.
#[tokio::test(flavor = "multi_thread")]
async fn the_environment_chooses_the_trust_roots() {
    let dir = tempfile::tempdir().unwrap();
    let (file, empty) = (dir.path().join("root.pem"), dir.path().join("empty.pem"));
    std::fs::write(&file, include_bytes!("fixtures/test_root.pem")).unwrap();
    std::fs::write(&empty, "").unwrap();
    let missing = dir.path().join("missing.pem");
    let (native, built_in) = ("roots=native", "roots=webpki-roots");
    for (name, value, expected) in [
        (
            "SSL_CERT_FILE",
            file.as_path(),
            format!("{native} native_errors=0"),
        ),
        (
            "SSL_CERT_DIR",
            dir.path(),
            format!("{native} native_errors=0"),
        ),
        (
            "SSL_CERT_FILE",
            &empty,
            format!("{built_in} native_errors=0"),
        ),
        (
            "SSL_CERT_FILE",
            &missing,
            format!("{built_in} native_errors=1"),
        ),
    ] {
        let mut cmd = Command::new(env!("CARGO_BIN_EXE_barehand"));
        // Nothing listens there, and the roots are printed before that shows.
        cmd.args(["__tls-check", "https://127.0.0.1:1"])
            .env_remove("SSL_CERT_FILE")
            .env_remove("SSL_CERT_DIR")
            .env(name, value);
        let out = cmd.output().unwrap();
        let out = String::from_utf8_lossy(&out.stdout);
        assert_eq!(out.lines().next(), Some(expected.as_str()), "{name}");
    }
}
