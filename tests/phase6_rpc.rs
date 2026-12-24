//! `barehand --rpc` driven through the real binary against the mock Responses server.
#![cfg(unix)]

#[path = "support/mock_server.rs"]
mod mock_server;

use std::io::{BufRead, BufReader, Write};
use std::os::fd::AsRawFd;
use std::os::unix::process::CommandExt;
use std::path::{Path, PathBuf};
use std::process::{Child, ChildStdin, ChildStdout, Command, Stdio};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use mock_server::{MockServer, Reply};
use serde_json::{Value, json};
use tempfile::TempDir;

const API_KEY: &str = "sk-test-SECRET-0123456789abcdef";
const LIMIT: Duration = Duration::from_secs(40);
const TICK: Duration = Duration::from_millis(20);

/// Runs until the test creates the file `go` in the working directory.
const WAIT_FOR_GO: &str = "touch started; while [ ! -e go ]; do sleep 0.05; done; echo went";

// ----- scripted replies -----

fn response(output: Value) -> Value {
    json!({
        "id": "r", "status": "completed", "model": "gpt-5.4", "output": output,
        "usage": {
            "input_tokens": 100,
            "input_tokens_details": {"cached_tokens": 40},
            "output_tokens": 10,
            "output_tokens_details": {"reasoning_tokens": 0},
        },
    })
}

fn message(text: &str) -> Value {
    json!({"type": "message", "role": "assistant", "status": "completed",
           "content": [{"type": "output_text", "text": text}]})
}

fn bash(call_id: &str, command: &str) -> Value {
    json!({"type": "function_call", "status": "completed", "call_id": call_id,
           "name": "bash", "arguments": json!({"command": command}).to_string()})
}

fn frame(event: Value) -> String {
    format!(
        "event: {}\ndata: {event}\n\n",
        event["type"].as_str().unwrap()
    )
}

fn completed(output: Value) -> Reply {
    let event = json!({"type": "response.completed", "response": response(output)});
    Reply::sse_bytes(frame(event).as_bytes())
}

/// A reply streamed as one delta.
fn say(text: &str) -> Reply {
    let delta = json!({"type": "response.output_text.delta", "delta": text});
    let done = json!({"type": "response.completed", "response": response(json!([message(text)]))});
    Reply::sse_bytes((frame(delta) + &frame(done)).as_bytes())
}

fn call(command: &str) -> Reply {
    completed(json!([bash("c1", command)]))
}

// ----- harness -----

struct Env {
    root: TempDir,
    server: MockServer,
}

impl Env {
    async fn new(replies: Vec<Reply>) -> Self {
        let env = Self::untrusted(replies).await;
        let work = std::fs::canonicalize(env.work()).unwrap();
        env.configure(json!({"projects": { work.to_string_lossy(): true }}));
        env
    }

    async fn untrusted(replies: Vec<Reply>) -> Self {
        let env = Self {
            root: TempDir::new().unwrap(),
            server: MockServer::start(replies).await,
        };
        std::fs::create_dir_all(env.work()).unwrap();
        std::fs::create_dir_all(env.home()).unwrap();
        std::fs::write(env.home().join("config.json"), "{}").unwrap();
        env.configure(json!({
            "request_max_retries": 0,
            "stream_max_retries": 0,
            "unbounded_connection_retries": false,
        }));
        env
    }

    /// Sets keys of `$BAREHAND_HOME/config.json`.
    fn configure(&self, keys: Value) {
        let path = self.home().join("config.json");
        let mut cfg = read_json(&path);
        for (k, v) in keys.as_object().unwrap() {
            cfg[k] = v.clone();
        }
        std::fs::write(path, cfg.to_string()).unwrap();
    }

    fn work(&self) -> PathBuf {
        self.root.path().join("work")
    }

    fn home(&self) -> PathBuf {
        self.root.path().join("home")
    }

    fn command(&self, args: &[&str]) -> Command {
        let mut cmd = Command::new(env!("CARGO_BIN_EXE_barehand"));
        cmd.args(["--api-base", &self.server.api_base()])
            .args(["--api-key-env", "BH_TEST_API_KEY"])
            .args(args)
            .current_dir(self.work())
            .env("BAREHAND_HOME", self.home())
            .env("HOME", self.root.path().join("user"))
            .env("BH_TEST_API_KEY", API_KEY)
            .env_remove("BAREHAND_SESSION")
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped());
        set_sighup(&mut cmd, libc::SIG_DFL);
        cmd
    }

    /// Starts `--rpc`; its stdout is not read before [`Rpc::read`].
    fn spawn_unread(&self, args: &[&str]) -> Rpc {
        Self::start(self.command(&[&["--rpc"], args].concat()))
    }

    fn start(mut cmd: Command) -> Rpc {
        let mut child = cmd.spawn().unwrap();
        Rpc {
            stdin: child.stdin.take(),
            stdout: child.stdout.take(),
            child,
            events: Arc::default(),
        }
    }

    fn spawn(&self, args: &[&str]) -> Rpc {
        let mut p = self.spawn_unread(args);
        p.read();
        p
    }

    /// Starts `--rpc` and waits for `ready`.
    async fn ready(&self, args: &[&str]) -> Rpc {
        let p = self.spawn(args);
        p.wait("ready").await;
        p
    }

    fn sessions(&self) -> Vec<PathBuf> {
        std::fs::read_dir(self.home().join("sessions"))
            .map(|r| r.flatten().map(|e| e.path()).collect())
            .unwrap_or_default()
    }

    /// The only session.
    fn session(&self) -> PathBuf {
        let dirs = self.sessions();
        assert_eq!(dirs.len(), 1);
        dirs[0].clone()
    }

    /// Waits until [`WAIT_FOR_GO`] runs.
    async fn bash_started(&self) {
        let file = self.work().join("started");
        until("bash to start", || file.exists()).await;
    }

    /// Lets [`HARD_TO_KILL`] end and waits for that: nobody else ends it once `barehand` is gone.
    async fn release(&self) {
        self.go();
        let file = self.work().join("ended");
        until("the command to end", || file.exists()).await;
    }

    fn go(&self) {
        std::fs::write(self.work().join("go"), "").unwrap();
    }

    async fn requests(&self, count: usize) {
        until("a request", || self.server.request_count() >= count).await;
    }
}

/// Sets what the child does on `SIGHUP`, whatever the test runner inherited (`nohup`).
fn set_sighup(cmd: &mut Command, action: libc::sighandler_t) {
    // SAFETY: `signal` is async-signal-safe.
    unsafe {
        cmd.pre_exec(move || {
            libc::signal(libc::SIGHUP, action);
            Ok(())
        });
    }
}

/// Stops the process and waits until it is stopped: `SIGCONT` would undo a `SIGSTOP` that is
/// still pending.
fn stop(pid: i32) {
    let mut status = 0;
    // SAFETY: `pid` is our own child, not reaped yet, and `status` outlives the call. A stopped
    // child is reported but not reaped.
    unsafe {
        assert_eq!(libc::kill(pid, libc::SIGSTOP), 0);
        assert_eq!(libc::waitpid(pid, &mut status, libc::WUNTRACED), pid);
    }
    assert!(libc::WIFSTOPPED(status), "{status}");
}

async fn until(what: &str, done: impl Fn() -> bool) {
    let deadline = Instant::now() + LIMIT;
    while !done() {
        assert!(Instant::now() < deadline, "timed out waiting for {what}");
        tokio::time::sleep(TICK).await;
    }
}

struct Rpc {
    child: Child,
    stdin: Option<ChildStdin>,
    stdout: Option<ChildStdout>,
    events: Arc<Mutex<Vec<Value>>>,
}

impl Rpc {
    /// Collects stdout, which must be JSON lines only.
    fn read(&mut self) {
        let events = self.events.clone();
        let stdout = BufReader::new(self.stdout.take().unwrap());
        std::thread::spawn(move || {
            for line in stdout.lines() {
                let line = line.unwrap();
                let event = serde_json::from_str(&line)
                    .unwrap_or_else(|_| json!({"type": "NOT JSON", "line": line}));
                events.lock().unwrap().push(event);
            }
        });
    }

    fn raw(&mut self, line: &[u8]) {
        let stdin = self.stdin.as_mut().unwrap();
        stdin.write_all(&[line, b"\n"].concat()).unwrap();
    }

    fn send(&mut self, command: Value) {
        self.raw(command.to_string().as_bytes());
    }

    fn submit(&mut self, text: &str) {
        self.send(json!({"type": "submit", "text": text}));
    }

    /// Sends a command with an `id` and returns its response.
    async fn ask(&mut self, id: &str, mut command: Value) -> Value {
        command["id"] = id.into();
        self.send(command);
        self.find(id, |e| e["type"] == "response" && e["id"] == id)
            .await
    }

    fn events(&self) -> Vec<Value> {
        self.events.lock().unwrap().clone()
    }

    fn types(&self) -> Vec<String> {
        self.events()
            .iter()
            .map(|e| e["type"].as_str().unwrap().to_string())
            .collect()
    }

    fn count(&self, kind: &str) -> usize {
        self.types().iter().filter(|t| *t == kind).count()
    }

    async fn find(&self, what: &str, matches: impl Fn(&Value) -> bool) -> Value {
        let deadline = Instant::now() + LIMIT;
        loop {
            if let Some(e) = self.events().into_iter().find(|e| matches(e)) {
                return e;
            }
            assert!(
                Instant::now() < deadline,
                "timed out waiting for {what}: {:#?}",
                self.events()
            );
            tokio::time::sleep(TICK).await;
        }
    }

    async fn wait(&self, kind: &str) -> Value {
        self.find(kind, |e| e["type"] == kind).await
    }

    /// The `n`th `idle`, counted from 1.
    async fn idle(&self, n: usize) -> Value {
        until(&format!("idle {n}"), || self.count("idle") >= n).await;
        let mut idles = self.events();
        idles.retain(|e| e["type"] == "idle");
        idles[n - 1].clone()
    }

    fn signal(&self, sig: i32) {
        // SAFETY: the pid is our own live child.
        assert_eq!(unsafe { libc::kill(self.child.id() as i32, sig) }, 0);
    }

    async fn exit_code(&mut self) -> Option<i32> {
        let deadline = Instant::now() + LIMIT;
        loop {
            if let Some(status) = self.child.try_wait().unwrap() {
                return status.code();
            }
            assert!(Instant::now() < deadline, "the process did not exit");
            tokio::time::sleep(TICK).await;
        }
    }

    /// Checks the exit code and that `session_end` came last, and returns it.
    async fn ended(&mut self, code: i32) -> Value {
        assert_eq!(self.exit_code().await, Some(code));
        let end = self.wait("session_end").await;
        assert_eq!(self.events().last(), Some(&end));
        assert_eq!(end["exit_code"], code);
        end
    }
}

impl Drop for Rpc {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

fn read_json(path: &Path) -> Value {
    serde_json::from_slice(&std::fs::read(path).unwrap()).unwrap()
}

fn status(dir: &Path) -> Value {
    read_json(&dir.join(".state/meta.json"))["status"].clone()
}

fn transcript(dir: &Path) -> String {
    std::fs::read_to_string(dir.join("transcript.json")).unwrap()
}

fn id_of(dir: &Path) -> String {
    dir.file_name().unwrap().to_string_lossy().into_owned()
}

// ----- commands -----

#[tokio::test(flavor = "multi_thread")]
async fn a_session_from_ready_to_shutdown() {
    let env = Env::new(vec![say("one"), say("two")]).await;
    let mut p = env.ready(&["--model", "gpt-5.4"]).await;
    let ready = p.wait("ready").await;
    assert_eq!(ready["protocol"], 1);
    assert_eq!(ready["status"], "idle");
    let work = std::fs::canonicalize(env.work()).unwrap();
    let workdir = PathBuf::from(ready["workdir"].as_str().unwrap());
    assert_eq!(std::fs::canonicalize(workdir).unwrap(), work);

    let r = p.ask("s1", json!({"type": "submit", "text": "hi"})).await;
    assert_eq!(r["ok"], true);
    assert_eq!(r["result"], json!({"queued": false}));
    let idle = p.idle(1).await;
    assert_eq!(idle["status"], "replied");
    assert_eq!(idle["text"], "one");

    let r = p
        .ask(
            "m1",
            json!({"type": "model", "model": "gpt-5.5", "effort": "low"}),
        )
        .await;
    assert_eq!(
        r["result"],
        json!({"provider": "openai-responses", "model": "gpt-5.5", "effort": "low"})
    );
    // Refused, and nothing changes.
    for (id, bad) in [
        (
            "m2",
            json!({"type": "model", "model": "x", "provider": "anthropic", "effort": "high",
                   "api_key_env": "BH_TEST_UNSET_KEY"}),
        ),
        ("m3", json!({"type": "model", "model": " "})),
        ("c1", json!({"type": "cancel"})),
        ("t1", json!({"type": "trust", "trusted": true})),
        ("s2", json!({"type": "submit", "text": " "})),
    ] {
        let r = p.ask(id, bad).await;
        assert_eq!(r["ok"], false, "{r}");
        assert!(!r["error"].as_str().unwrap().is_empty());
        assert!(r.get("result").is_none());
    }
    // Without an `id` success is silent.
    p.submit("again");
    p.idle(2).await;
    let second = env.server.requests()[1].json();
    assert_eq!(second["model"], "gpt-5.5");
    assert_eq!(second["reasoning"]["effort"], "low");

    let r = p.ask("bye", json!({"type": "shutdown"})).await;
    assert_eq!(r["ok"], true);
    let end = p.ended(0).await;
    assert_eq!(end["status"], "idle");
    assert_eq!(end["summary"], "two");
    assert_eq!(end["turns"], 2);
    assert_eq!(status(&env.session()), "idle");

    assert_eq!(
        p.types(),
        [
            "session_start",
            "ready",
            "response",
            "text_delta",
            "response_completed",
            "usage",
            "assistant_message",
            "idle",
            "response",
            "response",
            "response",
            "response",
            "response",
            "response",
            "text_delta",
            "response_completed",
            "usage",
            "assistant_message",
            "idle",
            "response",
            "session_end",
        ]
    );
    assert!(p.events().iter().all(|e| e["ts"].as_f64().unwrap() > 0.0));
}

#[tokio::test(flavor = "multi_thread")]
async fn state_has_the_history_but_no_credentials() {
    let env = Env::new(vec![say("the reply")]).await;
    env.configure(json!({
        "extra_headers": {"x-from-config": "HEADER-SECRET-1"},
        "request_extra": {"tools_auth": {"authorization": "BODY-SECRET"}, "user": "me"},
        "hooks": {"post_turn": [{"command": "true HOOK-SECRET"}]},
        "shell_environment_policy": {"set": {"TOKEN": "ENV-SECRET"}},
    }));
    let mut p = env.ready(&["-H", "x-from-flag: HEADER-SECRET-2"]).await;
    p.submit("the question");
    p.idle(1).await;
    let sent = &env.server.requests()[0];
    assert_eq!(sent.header("x-from-flag"), Some("HEADER-SECRET-2"));

    // Its response is the point of `state`, so it needs no `id`.
    p.send(json!({"type": "state"}));
    let r = p.wait("response").await;
    assert_eq!((&r["id"], &r["ok"]), (&Value::Null, &json!(true)));
    let state = &r["result"];
    let items = state["items"].to_string();
    assert!(items.contains("the question") && items.contains("the reply"));
    assert_eq!(state["meta"]["turn"], 1);
    assert_eq!(state["config"]["request_extra"]["user"], "me");
    assert_eq!(
        state["config"]["extra_headers"],
        json!({"x-from-config": "<redacted>", "x-from-flag": "<redacted>"})
    );
    assert!(!r.to_string().contains("SECRET"), "{r}");
}

#[tokio::test(flavor = "multi_thread")]
async fn model_changes_the_provider() {
    let env = Env::new(vec![
        say("one"),
        Reply::json(&json!({
            "id": "m", "type": "message", "role": "assistant", "model": "claude",
            "content": [{"type": "text", "text": "two"}], "stop_reason": "end_turn",
            "usage": {"input_tokens": 100, "output_tokens": 10},
        })),
    ])
    .await;
    env.configure(json!({"request_extra": {"authorization": "BODY-SECRET"}}));
    let mut p = env.ready(&["-H", "x-gate: HEADER-SECRET"]).await;
    p.submit("the question");
    p.idle(1).await;

    let mut command = json!({"type": "model", "model": "claude", "provider": "anthropic",
        "api_base": env.server.root(), "api_key_env": "BH_TEST_API_KEY"});
    let r = p.ask("m1", command.clone()).await;
    assert_eq!(r["ok"], false);
    let error = r["error"].as_str().unwrap();
    assert!(
        error.contains("x-gate") && error.contains("send_headers"),
        "{error}"
    );
    command["send_headers"] = true.into();
    let r = p.ask("m2", command).await;
    assert_eq!(
        (&r["result"]["provider"], &r["result"]["model"]),
        (&json!("anthropic"), &json!("claude")),
        "{r}"
    );
    p.submit("next");
    assert_eq!(p.idle(2).await["text"], "two");
    let body = env.server.requests()[1].json();
    assert!(body["messages"].to_string().contains("the question"));
    // The settings that are kept for the way back are not shown.
    let r = p.ask("s", json!({"type": "state"})).await;
    assert_eq!(r["result"]["meta"]["transcript_format"], "anthropic");
    assert!(!r.to_string().contains("SECRET"), "{r}");
}

#[tokio::test(flavor = "multi_thread")]
async fn invalid_lines_are_answered_and_the_session_goes_on() {
    let env = Env::new(vec![say("still here")]).await;
    let mut p = env.ready(&[]).await;
    p.raw(b"not json");
    p.raw(b"\xff\xfe");
    p.raw(b"");
    p.raw(br#"["submit"]"#);
    p.raw(br#"{"id":7,"type":"explode"}"#);
    p.raw(br#"{"id":8,"type":"submit"}"#);
    until("5 responses", || p.count("response") == 5).await;
    let mut responses = p.events();
    responses.retain(|e| e["type"] == "response");
    assert!(responses.iter().all(|r| r["ok"] == false));
    let ids: Vec<&Value> = responses.iter().map(|r| &r["id"]).collect();
    assert_eq!(json!(ids), json!([null, null, null, 7, 8]));

    p.submit("hi");
    assert_eq!(p.idle(1).await["text"], "still here");
    assert_eq!(p.count("response"), 5);
}

// ----- during a turn -----

#[tokio::test(flavor = "multi_thread")]
async fn a_submit_during_a_turn_goes_out_with_the_next_model_call() {
    let env = Env::new(vec![call(WAIT_FOR_GO), say("both")]).await;
    let mut p = env.ready(&[]).await;
    p.submit("first");
    env.bash_started().await;
    let r = p
        .ask("q", json!({"type": "submit", "text": "second"}))
        .await;
    assert_eq!(r["result"], json!({"queued": true}));
    for (id, refused) in [
        ("a", json!({"type": "state"})),
        ("b", json!({"type": "model", "model": "x"})),
        ("c", json!({"type": "submit", "text": ""})),
        ("d", json!({"type": "trust", "trusted": true})),
        ("e", json!({"type": "explode"})),
    ] {
        assert_eq!(p.ask(id, refused).await["ok"], false);
    }
    env.go();
    assert_eq!(p.idle(1).await["text"], "both");
    assert_eq!(env.server.request_count(), 2);
    let sent = env.server.requests()[1].json()["input"].to_string();
    let result = sent.find("went").unwrap();
    assert!(sent.find("second").unwrap() > result, "{sent}");
}

#[tokio::test(flavor = "multi_thread")]
async fn a_submit_during_the_last_reply_is_answered_before_idle() {
    let env = Env::new(vec![
        say("one").delay(Duration::from_millis(700)),
        say("two"),
    ])
    .await;
    let mut p = env.ready(&[]).await;
    p.submit("first");
    env.requests(1).await;
    p.submit("second");
    assert_eq!(p.idle(1).await["text"], "two");
    p.send(json!({"type": "shutdown"}));
    p.ended(0).await;
    assert_eq!(p.count("assistant_message"), 2);
    assert_eq!(p.count("idle"), 1);
}

#[tokio::test(flavor = "multi_thread")]
async fn cancel_ends_the_turn_and_keeps_queued_messages() {
    let env = Env::new(vec![call(WAIT_FOR_GO), say("next")]).await;
    let mut p = env.ready(&[]).await;
    p.submit("first");
    env.bash_started().await;
    p.submit("was waiting");
    assert_eq!(p.ask("c", json!({"type": "cancel"})).await["ok"], true);
    let idle = p.idle(1).await;
    assert_eq!(idle["status"], "interrupted");
    let dir = env.session();
    assert_eq!(status(&dir), "idle");
    assert!(transcript(&dir).contains("was waiting"), "saved at once");
    assert_eq!(env.server.request_count(), 1, "but not answered");

    p.submit("go on");
    assert_eq!(p.idle(2).await["text"], "next");
    let sent = env.server.requests()[1].json()["input"].to_string();
    assert!(sent.contains("was waiting") && sent.contains("go on"));
    assert!(sent.contains("the user interrupted your previous turn"));
}

#[tokio::test(flavor = "multi_thread")]
async fn a_submit_right_after_a_cancel_is_answered() {
    let env = Env::new(vec![
        say("never").delay(Duration::from_secs(120)),
        say("instead"),
    ])
    .await;
    let mut p = env.ready(&[]).await;
    p.submit("first");
    env.requests(1).await;
    // In one write, so the submit arrives while the cancellation is handled, or after it.
    p.raw(b"{\"type\":\"cancel\"}\n{\"type\":\"submit\",\"text\":\"do this\"}");
    let reply = p.find("the reply", |e| e["text"] == "instead").await;
    assert_eq!(reply["type"], "text_delta");
    // `SIGINT` does the same as `cancel`, and nothing between turns.
    p.find("idle", |e| e["type"] == "idle" && e["text"] == "instead")
        .await;
    p.signal(libc::SIGINT);
    let r = p.ask("st", json!({"type": "state"})).await;
    assert_eq!(r["ok"], true);
}

#[tokio::test(flavor = "multi_thread")]
async fn a_second_cancel_covers_the_message_before_it() {
    let env = Env::new(vec![
        call(WAIT_FOR_GO),
        say("answered").delay(Duration::from_secs(2)),
    ])
    .await;
    let mut p = env.ready(&[]).await;
    p.submit("first");
    env.bash_started().await;
    // In one write, so all of them arrive while the first cancellation is handled.
    p.raw(
        [
            r#"{"type":"cancel","id":"c1"}"#,
            r#"{"type":"submit","id":"s","text":"never mind"}"#,
            r#"{"type":"cancel","id":"c2"}"#,
        ]
        .join("\n")
        .as_bytes(),
    );
    let second = p.find("the second cancel", |e| e["id"] == "c2").await;
    assert_eq!(second["ok"], true);
    until("the last idle", || {
        p.types().last().is_some_and(|t| t == "idle")
    })
    .await;
    assert_eq!(p.events().last().unwrap()["status"], "interrupted");
    assert_eq!(p.count("assistant_message"), 0);
    assert!(transcript(&env.session()).contains("never mind"), "saved");
}

#[tokio::test(flavor = "multi_thread")]
async fn shutdown_and_signals_during_a_turn_save_it() {
    for (signal, code) in [
        (None, 143),
        (Some(libc::SIGTERM), 143),
        (Some(libc::SIGHUP), 129),
    ] {
        let env = Env::new(vec![call(WAIT_FOR_GO)]).await;
        let mut p = env.ready(&[]).await;
        p.submit("first");
        env.bash_started().await;
        p.submit("was waiting");
        if let Some(signal) = signal {
            // Once the submit is known to have arrived.
            p.ask("x", json!({"type": "state"})).await;
            p.signal(signal);
        } else {
            assert_eq!(p.ask("x", json!({"type": "shutdown"})).await["ok"], true);
        }
        let end = p.ended(code).await;
        assert_eq!(end["status"], "interrupted");
        assert_eq!(p.count("idle"), 0);
        let dir = env.session();
        assert_eq!(status(&dir), "interrupted");
        assert!(transcript(&dir).contains("was waiting"));
        let result = std::fs::read_to_string(dir.join("log/result.md")).unwrap();
        assert!(result.starts_with("# interrupted"), "{result}");
    }
}

#[tokio::test(flavor = "multi_thread")]
async fn sighup_kills_the_running_command() {
    let env = Env::new(vec![call("echo $$ > pid; touch started; exec sleep 60")]).await;
    let mut p = env.ready(&[]).await;
    p.submit("first");
    env.bash_started().await;
    let pid = std::fs::read_to_string(env.work().join("pid")).unwrap();
    let pid: i32 = pid.trim().parse().unwrap();
    p.signal(libc::SIGHUP);
    p.ended(129).await;
    // SAFETY: signal 0 only checks whether the process exists.
    until("the command to end", || unsafe { libc::kill(pid, 0) } != 0).await;
}

/// A closed terminal can send `SIGHUP` twice a few milliseconds apart. The second one must cut
/// off neither the cleanup nor `session_end`.
#[tokio::test(flavor = "multi_thread")]
async fn a_repeated_sighup_still_saves_the_session() {
    for gap in [0, 500, 1_000, 3_000, 6_000, 10_000] {
        let env = Env::new(vec![call(WAIT_FOR_GO)]).await;
        let mut p = env.ready(&[]).await;
        p.submit("first");
        env.bash_started().await;
        p.signal(libc::SIGHUP);
        std::thread::sleep(Duration::from_micros(gap));
        p.signal(libc::SIGHUP);
        assert_eq!(p.ended(129).await["status"], "interrupted", "{gap}");
        let dir = env.session();
        assert_eq!(status(&dir), "interrupted", "{gap}");
        assert!(dir.join("log/result.md").exists(), "{gap}");
    }
}

/// Also when only `session_end` is left, and a slow client holds it up.
#[tokio::test(flavor = "multi_thread")]
async fn a_repeated_sighup_does_not_cut_off_unread_output() {
    // More than a pipe holds.
    let env = Env::new(vec![say(&"x".repeat(300_000))]).await;
    let mut p = env.spawn_unread(&[]);
    p.submit("hi");
    env.requests(1).await;
    let dir = env.session();
    until("the reply", || status(&dir) == "replied").await;
    p.signal(libc::SIGHUP);
    until("the save", || status(&dir) == "interrupted").await;
    tokio::time::sleep(Duration::from_millis(300)).await;
    p.signal(libc::SIGHUP);
    tokio::time::sleep(Duration::from_millis(100)).await;
    p.read();
    p.ended(129).await;
}

/// After an ordinary end, the first `SIGHUP` ends the wait for a slow client.
#[tokio::test(flavor = "multi_thread")]
async fn a_first_sighup_ends_the_wait_for_unread_output() {
    let env = Env::new(vec![say(&"x".repeat(300_000))]).await;
    let mut p = env.spawn_unread(&[]);
    p.submit("hi");
    env.requests(1).await;
    let dir = env.session();
    until("the reply", || status(&dir) == "replied").await;
    p.send(json!({"type": "shutdown"}));
    until("the save", || status(&dir) == "idle").await;
    tokio::time::sleep(Duration::from_millis(300)).await;
    p.signal(libc::SIGHUP);
    assert_eq!(p.exit_code().await, Some(129));
    assert_eq!(status(&dir), "idle");
}

/// `Ctrl-C` while the terminal closes. The kernel may deliver the two in any order; `SIGINT`
/// alone would only cancel the turn.
#[tokio::test(flavor = "multi_thread")]
async fn sigint_and_sighup_together_save_and_end_the_session() {
    async fn round(stopped: bool, signals: [i32; 2]) {
        let env = Env::new(vec![call(WAIT_FOR_GO)]).await;
        let mut p = env.ready(&[]).await;
        p.submit("first");
        env.bash_started().await;
        if stopped {
            stop(p.child.id() as i32);
        }
        for sig in signals {
            p.signal(sig);
        }
        if stopped {
            p.signal(libc::SIGCONT);
        }
        assert_eq!(p.ended(129).await["status"], "interrupted", "{signals:?}");
        let dir = env.session();
        assert_eq!(status(&dir), "interrupted", "{signals:?}");
        assert!(dir.join("log/result.md").exists(), "{signals:?}");
    }
    for _ in 0..5 {
        tokio::join!(
            round(false, [libc::SIGINT, libc::SIGHUP]),
            round(false, [libc::SIGHUP, libc::SIGINT]),
            // Both are pending before either is delivered.
            round(true, [libc::SIGINT, libc::SIGHUP]),
            round(true, [libc::SIGHUP, libc::SIGINT]),
        );
    }
}

/// Moves to the process group of `barehand`, so the end of the turn waits for it.
const HARD_TO_KILL: &str = r#"exec perl -e 'setpgrp(0, getpgrp(getppid())) or die; open(F, ">started"); for (1..600) { last if -e "go"; select(undef, undef, undef, 0.05) } open(F, ">ended")'"#;

#[tokio::test(flavor = "multi_thread")]
async fn a_signal_right_after_sighup_does_not_cut_off_a_slow_cleanup() {
    for signal in [libc::SIGINT, libc::SIGTERM] {
        let mut attempts = 0;
        loop {
            attempts += 1;
            assert!(attempts <= 10, "too busy to send two signals within 50 ms");
            let env = Env::new(vec![call(HARD_TO_KILL)]).await;
            let mut p = env.ready(&[]).await;
            p.submit("first");
            env.bash_started().await;
            let start = Instant::now();
            p.signal(libc::SIGHUP);
            // Time for the turn to take the `SIGHUP` first.
            std::thread::sleep(Duration::from_millis(3));
            p.signal(signal);
            if start.elapsed() > Duration::from_millis(50) {
                // A busy machine held this thread up, so the two were not sent together.
                env.release().await;
                continue;
            }
            tokio::time::sleep(Duration::from_millis(300)).await;
            assert_eq!(p.child.try_wait().unwrap(), None);
            env.release().await;
            let code = p.exit_code().await.unwrap();
            // `SIGTERM` ends the session too, and may be the first to arrive.
            let term_first = signal == libc::SIGTERM && code == 143;
            assert!(code == 129 || term_first, "{signal}: {code}");
            assert_eq!(p.ended(code).await["status"], "interrupted");
            assert_eq!(status(&env.session()), "interrupted");
            break;
        }
    }
}

#[tokio::test(flavor = "multi_thread")]
async fn a_later_signal_still_ends_the_process_at_once() {
    for (first, second) in [
        (libc::SIGHUP, libc::SIGINT),
        (libc::SIGHUP, libc::SIGTERM),
        (libc::SIGINT, libc::SIGINT),
    ] {
        let env = Env::new(vec![call(HARD_TO_KILL)]).await;
        let mut p = env.ready(&[]).await;
        p.submit("first");
        env.bash_started().await;
        p.signal(first);
        tokio::time::sleep(Duration::from_millis(500)).await;
        assert_eq!(p.child.try_wait().unwrap(), None, "the cleanup is slow");
        p.signal(second);
        assert_eq!(p.exit_code().await, Some(128 + second));
        assert_eq!(status(&env.session()), "running", "nothing was awaited");
        env.release().await;
    }
}

/// Also when the session is saved and only unread output is left.
#[tokio::test(flavor = "multi_thread")]
async fn sigint_after_sighup_cuts_off_unread_output_only_later() {
    let env = Env::new(vec![say(&"x".repeat(300_000))]).await;
    let mut p = env.spawn_unread(&[]);
    p.submit("hi");
    env.requests(1).await;
    let dir = env.session();
    until("the reply", || status(&dir) == "replied").await;
    // Both are pending before either is delivered, however long this test is held up.
    stop(p.child.id() as i32);
    p.signal(libc::SIGHUP);
    p.signal(libc::SIGINT);
    p.signal(libc::SIGCONT);
    until("the save", || status(&dir) == "interrupted").await;
    // The `SIGHUP` arrived before the save, so what comes after this is late.
    tokio::time::sleep(Duration::from_millis(200)).await;
    assert_eq!(p.child.try_wait().unwrap(), None);
    p.signal(libc::SIGINT);
    assert_eq!(p.exit_code().await, Some(130));
    assert_eq!(status(&dir), "interrupted");
}

/// Nothing takes signals while the session is saved between turns, but a late one must count as
/// soon as that is done, although nobody reads the output.
#[tokio::test(flavor = "multi_thread")]
async fn a_signal_during_the_save_after_sighup_ends_the_process_once_saved() {
    async fn round(signal: i32) {
        use std::os::unix::fs::OpenOptionsExt;
        let env = Env::new(vec![say(&"x".repeat(300_000))]).await;
        let mut p = env.spawn_unread(&[]);
        p.submit("hi");
        env.requests(1).await;
        let dir = env.session();
        until("the reply", || status(&dir) == "replied").await;
        // The save first looks for edits, so it waits for what comes out of this pipe.
        let path = dir.join("transcript.json");
        let saved = std::fs::read(&path).unwrap();
        let fifo = dir.join("fifo");
        assert!(
            Command::new("mkfifo")
                .arg(&fifo)
                .status()
                .unwrap()
                .success()
        );
        std::fs::rename(&fifo, &path).unwrap();
        p.signal(libc::SIGHUP);
        // Opens only once the process reads it, which is after it got the `SIGHUP`.
        let deadline = Instant::now() + LIMIT;
        let mut pipe = loop {
            let mut open = std::fs::OpenOptions::new();
            match open.write(true).custom_flags(libc::O_NONBLOCK).open(&path) {
                Ok(pipe) => break pipe,
                Err(e) => assert_eq!(e.raw_os_error(), Some(libc::ENXIO), "{e}"),
            }
            assert!(Instant::now() < deadline, "the save did not start");
            tokio::time::sleep(TICK).await;
        };
        tokio::time::sleep(Duration::from_millis(200)).await;
        p.signal(signal);
        tokio::time::sleep(Duration::from_millis(200)).await;
        assert_eq!(p.child.try_wait().unwrap(), None, "not saved yet");
        // SAFETY: `pipe` is open.
        assert_eq!(
            unsafe { libc::fcntl(pipe.as_raw_fd(), libc::F_SETFL, 0) },
            0
        );
        pipe.write_all(&saved).unwrap();
        drop(pipe);
        assert_eq!(p.exit_code().await, Some(128 + signal));
        assert_eq!(status(&dir), "interrupted");
        assert!(dir.join("log/result.md").exists());
    }
    tokio::join!(round(libc::SIGINT), round(libc::SIGTERM));
}

#[tokio::test(flavor = "multi_thread")]
async fn an_ignored_sighup_stays_ignored() {
    let env = Env::new(vec![call(WAIT_FOR_GO), say("done")]).await;
    let mut cmd = env.command(&["--rpc"]);
    set_sighup(&mut cmd, libc::SIG_IGN);
    let mut p = Env::start(cmd);
    p.read();
    p.wait("ready").await;
    p.signal(libc::SIGHUP);
    p.submit("first");
    env.bash_started().await;
    p.signal(libc::SIGHUP);
    env.go();
    assert_eq!(p.idle(1).await["text"], "done");
    p.stdin = None;
    p.ended(0).await;
}

#[tokio::test(flavor = "multi_thread")]
async fn sigint_during_a_turn_cancels_it() {
    let env = Env::new(vec![call(WAIT_FOR_GO), say("next")]).await;
    let mut p = env.ready(&[]).await;
    p.submit("first");
    env.bash_started().await;
    p.signal(libc::SIGINT);
    assert_eq!(p.idle(1).await["status"], "interrupted");
    p.submit("go on");
    assert_eq!(p.idle(2).await["text"], "next");
}

#[tokio::test(flavor = "multi_thread")]
async fn a_config_warning_does_not_need_a_stderr_reader() {
    let env = Env::new(vec![]).await;
    env.configure(json!({"request_extra": {"tools": []}}));
    let mut cmd = env.command(&["--rpc", "--no-tools"]);
    // A pipe whose reader is gone before the process starts.
    let (reader, writer) = std::io::pipe().unwrap();
    drop(reader);
    let out = cmd.stdin(Stdio::null()).stderr(writer).output().unwrap();
    assert_eq!(out.status.code(), Some(0));
    assert!(String::from_utf8(out.stdout).unwrap().contains("\"ready\""));
}

#[tokio::test(flavor = "multi_thread")]
async fn signals_between_turns_end_the_session() {
    for (signal, code) in [(libc::SIGTERM, 143), (libc::SIGHUP, 129)] {
        let env = Env::new(vec![say("one")]).await;
        let mut p = env.ready(&[]).await;
        p.submit("hi");
        p.idle(1).await;
        p.signal(signal);
        assert_eq!(p.ended(code).await["status"], "interrupted");
        let dir = env.session();
        assert_eq!(status(&dir), "interrupted");
        assert!(dir.join("log/result.md").exists());
    }
}

#[tokio::test(flavor = "multi_thread")]
async fn a_turn_that_hits_its_limit_keeps_the_queued_message() {
    let env = Env::new(vec![call(WAIT_FOR_GO)]).await;
    let mut p = env.ready(&["--max-turns", "1"]).await;
    p.submit("first");
    env.bash_started().await;
    p.ask("q", json!({"type": "submit", "text": "was waiting"}))
        .await;
    env.go();
    assert_eq!(p.idle(1).await["status"], "stopped_max_turns");
    assert!(transcript(&env.session()).contains("was waiting"));
    assert_eq!(env.server.request_count(), 1);
}

#[tokio::test(flavor = "multi_thread")]
async fn messages_behind_an_unreadable_edit_are_reported_and_kept() {
    // Without a queued message, those of the turn are unsaved.
    for (queued, repaired) in [(true, true), (true, false), (false, true), (false, false)] {
        let env = Env::new(vec![call(WAIT_FOR_GO)]).await;
        let mut p = env.ready(&[]).await;
        p.submit("first");
        env.bash_started().await;
        if queued {
            p.ask("q", json!({"type": "submit", "text": "was waiting"}))
                .await;
        }
        let path = env.session().join("transcript.json");
        let good = std::fs::read(&path).unwrap();
        std::fs::write(&path, "{broken").unwrap();
        p.send(json!({"type": "cancel"}));
        assert_eq!(p.idle(1).await["status"], "interrupted");
        let error = p.wait("error").await["message"].to_string();
        assert!(error.contains("messages could not be saved"), "{error}");
        if repaired {
            std::fs::write(&path, good).unwrap();
        }
        p.stdin = None;
        let end = p.ended(if repaired { 0 } else { 1 }).await;
        assert_eq!(end["status"], if repaired { "idle" } else { "error" });
        let left = transcript(&env.session());
        assert_eq!(left.contains("was waiting"), queued && repaired);
        assert_eq!(left.contains("interrupted by the user"), repaired);
        assert_eq!(left == "{broken", !repaired, "the edit is not overwritten");
    }
}

#[tokio::test(flavor = "multi_thread")]
async fn a_first_submit_that_cannot_be_saved_can_be_sent_again() {
    use std::os::unix::fs::PermissionsExt;
    // Where `transcript.json` is, and where only `meta.json` is.
    for part in ["", ".state"] {
        let env = Env::new(vec![say("one")]).await;
        let mut p = env.ready(&[]).await;
        let dir = env.session().join(part);
        let mode = |bits| std::fs::set_permissions(&dir, PermissionsExt::from_mode(bits)).unwrap();
        let submit = json!({"type": "submit", "text": "only once"});
        mode(0o500);
        let refused = p.ask("a", submit.clone()).await;
        mode(0o700);
        assert_eq!(refused["ok"], false, "{part:?}");
        assert!(!transcript(&env.session()).contains("only once"));

        assert_eq!(p.ask("b", submit).await["ok"], true);
        assert_eq!(p.idle(1).await["status"], "replied");
        let sent = env.server.requests()[0].json()["input"].to_string();
        assert_eq!(sent.matches("only once").count(), 1, "{part:?}: {sent}");
    }
}

#[tokio::test(flavor = "multi_thread")]
async fn a_shutdown_that_cannot_save_queued_messages_exits_1() {
    use std::os::unix::fs::PermissionsExt;
    let env = Env::new(vec![call(WAIT_FOR_GO)]).await;
    let mut p = env.ready(&[]).await;
    p.submit("first");
    env.bash_started().await;
    p.ask("q", json!({"type": "submit", "text": "was waiting"}))
        .await;
    let dir = env.session();
    let mode = |bits| std::fs::set_permissions(&dir, PermissionsExt::from_mode(bits)).unwrap();
    // No file in it can be replaced.
    mode(0o500);
    p.send(json!({"type": "shutdown"}));
    let code = p.exit_code().await;
    mode(0o700);
    assert_eq!(code, Some(1));
    let end = p.ended(1).await;
    assert_eq!(end["status"], "error");
    assert!(
        end["summary"]
            .as_str()
            .unwrap()
            .contains("messages could not be saved")
    );
}

// ----- the same events as --json -----

/// The events of the turn, without what differs between any two runs.
fn comparable(events: Vec<Value>) -> Vec<Value> {
    const ADDED: [&str; 4] = ["ready", "idle", "trust_required", "response"];
    events
        .into_iter()
        .filter(|e| !ADDED.contains(&e["type"].as_str().unwrap()))
        .map(|mut e| {
            let map = e.as_object_mut().unwrap();
            for key in ["ts", "latency_s", "duration_s", "delay_ms", "output_path"] {
                map.remove(key);
            }
            // `[exit 0, 0.1s]`: the time differs.
            if let Some(output) = map.get_mut("output") {
                *output = output.as_str().unwrap().rsplit_once(", ").unwrap().0.into();
            }
            // How the process ends is not part of the turn.
            for key in ["session_id", "session_dir", "status"] {
                map.remove(key);
            }
            e
        })
        .collect()
}

#[tokio::test(flavor = "multi_thread")]
async fn a_turn_sends_the_same_events_as_json() {
    let script = || {
        vec![
            say("cut off").abort_after_frames(1),
            call("echo from bash; exit 3"),
            Reply::status(400, "bad request"),
        ]
    };
    let ok = || vec![call("echo hi"), say("done")];
    let env = Env::new([script(), script(), ok(), ok()].concat()).await;
    env.configure(json!({"stream_max_retries": 2}));
    for (code, wanted) in [(1, "retry"), (0, "assistant_message")] {
        let out = env.command(&["-p", "hi", "--json"]).output().unwrap();
        assert_eq!(out.status.code(), Some(code));
        let json: Vec<Value> = String::from_utf8(out.stdout)
            .unwrap()
            .lines()
            .map(|l| serde_json::from_str(l).unwrap())
            .collect();

        let mut p = env.ready(&[]).await;
        p.submit("hi");
        p.idle(1).await;
        p.stdin = None;
        p.ended(0).await;
        let mut rpc = p.events();
        // A client that leaves is no failure of the process.
        rpc.last_mut().unwrap()["exit_code"] = code.into();

        let json = comparable(json);
        assert_eq!(comparable(rpc), json);
        let has = |kind: &str| json.iter().any(|e| e["type"] == kind);
        assert!(has(wanted) && has("tool_result"), "{json:#?}");
        assert_eq!(has("stream_reset"), code == 1);
    }
}

// ----- folder trust -----

#[tokio::test(flavor = "multi_thread")]
async fn nothing_runs_in_an_undecided_folder_before_trust() {
    for trusted in [true, false] {
        let env = Env::untrusted(vec![say("ok"), say("ok")]).await;
        std::fs::write(env.work().join("AGENTS.md"), "FOLDER RULES").unwrap();
        let mut p = env.spawn(&[]);
        let asked = p.wait("trust_required").await;
        assert!(asked["workdir"].as_str().unwrap().ends_with("work"));
        for (id, early) in [
            ("a", json!({"type": "submit", "text": "hi"})),
            ("b", json!({"type": "state"})),
            ("c", json!({"type": "cancel"})),
            ("d", json!({"type": "model", "model": "x"})),
        ] {
            assert_eq!(p.ask(id, early).await["ok"], false);
        }
        assert!(env.sessions().is_empty());
        assert_eq!(p.count("session_start"), 0);

        let answer = json!({"type": "trust", "trusted": trusted});
        assert_eq!(p.ask("t", answer).await["ok"], true);
        p.wait("ready").await;
        p.submit("hi");
        p.idle(1).await;
        assert_eq!(env.server.request_count(), 1);
        let sent = env.server.requests()[0].json().to_string();
        assert_eq!(sent.contains("FOLDER RULES"), trusted);

        // Recorded: the next process does not ask.
        let next = env.ready(&[]).await;
        assert_eq!(next.count("trust_required"), 0);
    }
}

#[tokio::test(flavor = "multi_thread")]
async fn the_process_can_end_at_the_trust_question() {
    for (code, how) in [
        (0, "shutdown"),
        (0, "eof"),
        (143, "sigterm"),
        (129, "sighup"),
    ] {
        let env = Env::untrusted(vec![]).await;
        let mut p = env.spawn(&[]);
        p.wait("trust_required").await;
        match how {
            "shutdown" => p.send(json!({"type": "shutdown"})),
            "eof" => p.stdin = None,
            "sighup" => p.signal(libc::SIGHUP),
            _ => p.signal(libc::SIGTERM),
        }
        assert_eq!(p.ended(code).await["session_id"], Value::Null, "{how}");
        assert!(env.sessions().is_empty());
        let cfg = read_json(&env.home().join("config.json"));
        assert!(cfg.get("projects").is_none(), "nothing was decided");
    }
}

#[tokio::test(flavor = "multi_thread")]
async fn a_trust_decision_that_cannot_be_saved_can_be_sent_again() {
    let env = Env::untrusted(vec![]).await;
    let mut p = env.spawn(&[]);
    p.wait("trust_required").await;
    let path = env.home().join("config.json");
    let good = std::fs::read(&path).unwrap();
    std::fs::write(&path, "{broken").unwrap();
    let trust = json!({"type": "trust", "trusted": true});
    assert_eq!(p.ask("a", trust.clone()).await["ok"], false);
    assert_eq!(p.count("session_start"), 0);
    std::fs::write(&path, good).unwrap();
    assert_eq!(p.ask("b", trust).await["ok"], true);
    p.wait("ready").await;
}

// ----- disconnects, locking, and resuming -----

/// Opens the only session in a new process and returns its history.
async fn resumed_items(env: &Env) -> String {
    let mut p = env.ready(&["--resume", &id_of(&env.session())]).await;
    assert_eq!(p.wait("ready").await["status"], "idle");
    let r = p.ask("s", json!({"type": "state"})).await;
    r["result"]["items"].to_string()
}

/// Checks that another process cannot open the session now.
async fn refused(env: &Env) {
    let mut p = env.spawn(&["--resume", &id_of(&env.session())]);
    let end = p.ended(1).await;
    assert_eq!(p.types(), ["error", "session_end"]);
    assert_eq!(end["status"], "error");
    assert!(!end["summary"].as_str().unwrap().is_empty());
}

#[tokio::test(flavor = "multi_thread")]
async fn eof_during_a_turn_finishes_it_and_the_queued_message() {
    let env = Env::new(vec![
        call(WAIT_FOR_GO),
        say("one").delay(Duration::from_millis(500)),
        say("two"),
    ])
    .await;
    let mut p = env.ready(&[]).await;
    p.submit("first");
    env.bash_started().await;
    refused(&env).await;
    let r = p
        .ask("q", json!({"type": "submit", "text": "second"}))
        .await;
    assert_eq!(r["result"], json!({"queued": true}));
    p.stdin = None;
    env.go();
    let end = p.ended(0).await;
    assert_eq!(end["status"], "idle");
    assert_eq!(end["summary"], "one");
    assert_eq!(p.count("idle"), 0, "it accepts no commands any more");
    let items = resumed_items(&env).await;
    assert!(items.contains("second") && items.contains("went") && items.contains("one"));
}

#[tokio::test(flavor = "multi_thread")]
async fn commands_before_eof_are_still_carried_out() {
    let env = Env::new(vec![
        say("one").delay(Duration::from_millis(500)),
        say("two"),
    ])
    .await;
    let mut p = env.spawn(&[]);
    p.submit("first");
    p.submit("second");
    p.stdin = None;
    p.ended(0).await;
    // In one model call or two, depending on how early the second one was read.
    let sent = env.server.requests().last().unwrap().json()["input"].to_string();
    assert!(sent.contains("first") && sent.contains("second"), "{sent}");
}

#[tokio::test(flavor = "multi_thread")]
async fn a_closed_stdout_during_a_turn_finishes_it() {
    let env = Env::new(vec![call(WAIT_FOR_GO), say("one")]).await;
    let mut p = env.spawn_unread(&[]);
    p.submit("first");
    env.bash_started().await;
    // Like a client that died, but with stdin still open.
    p.stdout = None;
    p.child.stderr = None;
    env.go();
    assert_eq!(p.exit_code().await, Some(0));
    assert_eq!(status(&env.session()), "idle");
    assert!(resumed_items(&env).await.contains("one"));
}

#[tokio::test(flavor = "multi_thread")]
async fn a_reader_too_far_behind_does_not_keep_the_session() {
    // More than the 16 MiB of events that may wait. Only as deltas, to keep the history small.
    let delta = json!({"type": "response.output_text.delta", "delta": "x".repeat(3 << 20)});
    let done = json!({"type": "response.completed",
                      "response": response(json!([bash("c1", WAIT_FOR_GO)]))});
    let flood = frame(delta).repeat(7) + &frame(done);
    let env = Env::new(vec![Reply::sse_bytes(flood.as_bytes()), say("one")]).await;
    let mut p = env.spawn_unread(&[]);
    p.submit("first");
    env.bash_started().await;
    refused(&env).await;
    env.go();
    until("the turn to end", || status(&env.session()) == "idle").await;
    let ended = Instant::now();
    // The process still waits for its reader, but no longer holds the session.
    let dir = env.session();
    until("the lock", || barehand::SessionLock::acquire(&dir).is_ok()).await;
    assert!(ended.elapsed() < Duration::from_secs(8));
    assert!(p.child.try_wait().unwrap().is_none());
    assert_eq!(p.exit_code().await, Some(0));
    assert!(resumed_items(&env).await.contains("one"));
}

#[tokio::test(flavor = "multi_thread")]
async fn a_failed_turn_keeps_its_status_after_a_disconnect() {
    let env = Env::new(vec![Reply::status(400, "bad request")]).await;
    let mut p = env.ready(&[]).await;
    p.submit("first");
    assert_eq!(p.idle(1).await["status"], "error");
    p.stdin = None;
    assert_eq!(p.ended(0).await["status"], "error");
    assert_eq!(status(&env.session()), "error");
}

#[tokio::test(flavor = "multi_thread")]
async fn a_session_can_be_resumed_after_its_process_was_killed() {
    let env = Env::new(vec![call(WAIT_FOR_GO), say("back")]).await;
    let mut p = env.ready(&[]).await;
    p.submit("first");
    env.bash_started().await;
    p.child.kill().unwrap();
    p.child.wait().unwrap();
    env.go();
    assert_eq!(status(&env.session()), "running");

    let mut p = env.ready(&["--continue"]).await;
    assert_eq!(p.wait("ready").await["status"], "idle");
    let types = p.types();
    let recovery = types.iter().position(|t| t == "recovery").unwrap();
    assert!(types[0] == "session_start" && types[recovery + 1..].contains(&"ready".into()));
    let r = p.ask("s", json!({"type": "state"})).await;
    assert!(r["result"]["items"].to_string().contains("first"));
    p.submit("go on");
    assert_eq!(p.idle(1).await["text"], "back");
}

#[tokio::test(flavor = "multi_thread")]
async fn startup_failures_end_the_stream() {
    let env = Env::new(vec![]).await;
    for args in [&["--resume", "nope"][..], &["--continue"]] {
        let mut p = env.spawn(args);
        assert_eq!(p.ended(1).await["session_id"], Value::Null);
        assert_eq!(p.types(), ["error", "session_end"]);
    }
    for args in [
        &["--rpc", "-p", "x"][..],
        &["--rpc", "--json"],
        &["--rpc", "--", "x"],
        &["--rpc", "login", "openai"],
    ] {
        let out = env.command(args).output().unwrap();
        assert_eq!(out.status.code(), Some(1));
        assert!(out.stdout.is_empty());
    }
    assert!(env.sessions().is_empty());
}

#[tokio::test(flavor = "multi_thread")]
async fn images_can_be_submitted_between_and_during_turns() {
    let env = Env::new(vec![call(WAIT_FOR_GO), say("done"), say("bye")]).await;
    let png = |name: &str| {
        let header = b"\x89PNG\r\n\x1a\n\0\0\0\rIHDR\0\0\0\x01\0\0\0\x01";
        let path = env.work().join(name);
        std::fs::write(path, [header, name.as_bytes()].concat()).unwrap();
    };
    let images = |request: usize| {
        let body = env.server.requests()[request].json().to_string();
        body.matches("data:image/png;base64,").count()
    };
    png("one.png");
    png("two.png");
    let mut p = env.ready(&[]).await;
    let bad = json!({"type": "submit", "text": "look", "images": ["one.png", "none.png"]});
    let refused = p.ask("a", bad.clone()).await;
    assert_eq!(refused["ok"], false);
    let error = refused["error"].as_str().unwrap();
    assert!(error.contains("cannot read none.png"), "{error}");
    assert_eq!(env.server.request_count(), 0);

    let good = json!({"type": "submit", "text": "look", "images": ["one.png"]});
    let started = p.ask("b", good).await;
    assert_eq!(started["result"], json!({"queued": false}));
    env.bash_started().await;
    assert_eq!(p.ask("c", bad).await["ok"], false);
    // The text can be empty, but only with an image.
    let absolute = env.work().join("two.png");
    let only_image = json!({"type": "submit", "text": "", "images": [absolute]});
    assert_eq!(
        p.ask("d", only_image).await["result"],
        json!({"queued": true})
    );
    let empty = json!({"type": "submit", "text": " ", "images": []});
    assert_eq!(p.ask("e", empty).await["ok"], false);
    std::fs::remove_file(env.work().join("two.png")).unwrap();
    env.go();
    p.idle(1).await;
    assert_eq!((images(0), images(1)), (1, 2));
    p.send(json!({"type": "shutdown"}));
    assert_eq!(p.exit_code().await, Some(0));
}
