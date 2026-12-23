//! Asking for a savepoint before the prompt cache of an idle session expires, driven through the
//! real binary against the mock Responses server, and `barehand transcript digest`.
#![cfg(unix)]

#[path = "support/mock_server.rs"]
mod mock_server;

use std::io::{Read, Write};
use std::os::unix::process::CommandExt;
use std::path::PathBuf;
use std::process::{Child, ChildStdin, Command, Stdio};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use mock_server::{MockServer, Reply};
use serde_json::{Value, json};
use tempfile::TempDir;

/// Every reply reports this much context, at $1 per token.
const CONTEXT: u64 = 1_000;
const SAVEPOINT: &str = "<!-- savepoint -->\ngoal: ship it";

fn response(status: &str, output: Value) -> Reply {
    let kind = format!("response.{status}");
    let data = json!({"type": kind, "response": {
        "id": "r", "status": status, "model": "gpt-5.4", "output": output,
        "incomplete_details": (status == "incomplete").then(|| json!({"reason": "max_output_tokens"})),
        "usage": {"input_tokens": CONTEXT, "output_tokens": 10},
    }});
    Reply::sse_bytes(format!("event: {kind}\ndata: {data}\n\n").as_bytes())
}

fn message(text: &str) -> Value {
    json!({"type": "message", "role": "assistant", "status": "completed",
           "content": [{"type": "output_text", "text": text}]})
}

fn say(text: &str) -> Reply {
    response("completed", json!([message(text)]))
}

fn call(command: &str) -> Reply {
    response(
        "completed",
        json!([message(SAVEPOINT),
               {"type": "function_call", "status": "completed", "call_id": "c1",
                "name": "bash", "arguments": json!({"command": command}).to_string()}]),
    )
}

struct Env {
    root: TempDir,
    server: MockServer,
}

impl Env {
    /// The check is due right after each turn, because `savepoint_lead` is longer than the cache
    /// lives. `extra` goes into the user's `config.json`.
    async fn new(replies: Vec<Reply>, extra: Value) -> Self {
        let env = Self {
            root: TempDir::new().unwrap(),
            server: MockServer::start(replies).await,
        };
        std::fs::create_dir_all(env.work()).unwrap();
        std::fs::create_dir_all(env.home()).unwrap();
        let work = std::fs::canonicalize(env.work()).unwrap();
        let mut cfg = json!({
            "auth": "none",
            "api_base": env.server.api_base(),
            // Retries are on, and the attempt must not use them.
            "projects": {work.to_string_lossy(): true},
            // The cache of this API expires at a known time only with this.
            "prompt_cache_retention": "24h",
            "pricing_per_token": {"*": {"input": 1.0, "cached_input": 0.1, "output": 0.0}},
            "resume_fresh_tokens": 900,
            "resume_fresh_tokens_with_savepoint": 900,
            "auto_savepoint": true,
            "savepoint_lead": 90_000,
        });
        for (k, v) in extra.as_object().unwrap() {
            cfg[k] = v.clone();
        }
        std::fs::write(env.home().join("config.json"), cfg.to_string()).unwrap();
        env
    }

    fn work(&self) -> PathBuf {
        self.root.path().join("work")
    }

    fn home(&self) -> PathBuf {
        self.root.path().join("home")
    }

    fn command(&self, args: &[&str]) -> Command {
        let mut cmd = Command::new(env!("CARGO_BIN_EXE_barehand"));
        cmd.args(args)
            .current_dir(self.work())
            .env("BAREHAND_HOME", self.home())
            .env("HOME", self.root.path().join("user"))
            .env_remove("BAREHAND_SESSION");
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

    async fn run(&self, args: &[&str]) -> (Option<i32>, String, String) {
        let mut cmd = self.command(args);
        cmd.stdin(Stdio::null());
        let out = tokio::task::spawn_blocking(move || cmd.output().unwrap())
            .await
            .unwrap();
        (
            out.status.code(),
            String::from_utf8_lossy(&out.stdout).into_owned(),
            String::from_utf8_lossy(&out.stderr).into_owned(),
        )
    }

    fn spawn(&self, args: &[&str]) -> Process {
        let mut child = self
            .command(args)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .unwrap();
        let text = Arc::new(Mutex::new(String::new()));
        pump(child.stdout.take().unwrap(), text.clone());
        pump(child.stderr.take().unwrap(), text.clone());
        Process {
            stdin: child.stdin.take(),
            child,
            text,
        }
    }

    fn sessions(&self) -> Vec<PathBuf> {
        std::fs::read_dir(self.home().join("sessions"))
            .map(|r| r.flatten().map(|e| e.path()).collect())
            .unwrap_or_default()
    }

    fn read(&self, name: &str) -> String {
        let dirs = self.sessions();
        assert!(dirs.len() <= 1, "{dirs:?}");
        let read = |dir: &PathBuf| std::fs::read_to_string(dir.join(name)).ok();
        dirs.first().and_then(read).unwrap_or_default()
    }

    fn meta(&self) -> Value {
        serde_json::from_str(&self.read(".state/meta.json")).unwrap()
    }

    /// `stopped_by`, or else the outcome, of every logged check.
    fn checks(&self) -> Vec<String> {
        self.read("log/journal.jsonl")
            .lines()
            .map(|l| serde_json::from_str::<Value>(l).unwrap())
            .filter(|e| e["kind"] == "savepoint_check")
            .map(|e| {
                assert_eq!(e["ran"], e["stopped_by"].is_null());
                assert_eq!(e["ran"], e["outcome"].is_string());
                let what = e["stopped_by"].as_str().or(e["outcome"].as_str());
                what.unwrap().to_string()
            })
            .collect()
    }

    async fn wait_for_checks(&self, expected: &[&str]) {
        wait_until(
            || self.checks().len() >= expected.len(),
            || format!("{:?} instead of {expected:?}", self.checks()),
        )
        .await;
        assert_eq!(self.checks(), expected);
    }

    async fn wait_for_requests(&self, count: usize) {
        wait_until(
            || self.server.request_count() >= count,
            || format!("{} requests", self.server.request_count()),
        )
        .await;
    }

    fn request(&self, n: usize) -> Value {
        self.server.requests()[n].json()
    }
}

async fn wait_until(done: impl Fn() -> bool, what: impl Fn() -> String) {
    let deadline = Instant::now() + Duration::from_secs(30);
    while !done() {
        assert!(Instant::now() < deadline, "timed out: {}", what());
        tokio::time::sleep(Duration::from_millis(10)).await;
    }
}

fn pump(mut stream: impl Read + Send + 'static, into: Arc<Mutex<String>>) {
    std::thread::spawn(move || {
        let mut buf = [0u8; 4096];
        while let Ok(n @ 1..) = stream.read(&mut buf) {
            let text = String::from_utf8_lossy(&buf[..n]).into_owned();
            into.lock().unwrap().push_str(&text);
        }
    });
}

struct Process {
    child: Child,
    stdin: Option<ChildStdin>,
    /// stdout and stderr.
    text: Arc<Mutex<String>>,
}

impl Process {
    fn send(&mut self, line: &str) {
        writeln!(self.stdin.as_mut().unwrap(), "{line}").unwrap();
    }

    fn signal(&self, sig: i32) {
        // SAFETY: the pid is our own live child.
        assert_eq!(unsafe { libc::kill(self.child.id() as i32, sig) }, 0);
    }

    fn text(&self) -> String {
        self.text.lock().unwrap().clone()
    }

    async fn wait_for(&self, needle: &str) {
        wait_until(
            || self.text().contains(needle),
            || format!("{needle:?} in {}", self.text()),
        )
        .await;
    }

    /// Ends stdin and returns the exit code.
    async fn finish(&mut self) -> Option<i32> {
        self.stdin = None;
        self.exit_code().await
    }

    async fn exit_code(&mut self) -> Option<i32> {
        let deadline = Instant::now() + Duration::from_secs(30);
        loop {
            if let Some(status) = self.child.try_wait().unwrap() {
                return status.code();
            }
            assert!(Instant::now() < deadline, "still running: {}", self.text());
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
    }
}

impl Drop for Process {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

#[tokio::test(flavor = "multi_thread")]
async fn by_default_an_idle_session_makes_no_model_call() {
    let env = Env::new(vec![say("one")], json!({"auto_savepoint": false})).await;
    let mut p = env.spawn(&[]);
    p.send("hello");
    p.wait_for("one").await;
    tokio::time::sleep(Duration::from_millis(2_500)).await;
    assert_eq!(p.finish().await, Some(0));
    assert_eq!(env.server.request_count(), 1);
    assert_eq!(env.checks(), [""; 0]);
}

#[tokio::test(flavor = "multi_thread")]
async fn a_savepoint_is_written_once_counted_and_used_by_the_fresh_session() {
    let replies = vec![say("one"), say(SAVEPOINT), say("fresh")];
    let env = Env::new(replies, json!({})).await;
    let mut p = env.spawn(&[]);
    p.send("hello");
    // The savepoint restarted the clock, so the next check is due too, but nothing happened since.
    env.wait_for_checks(&["written", "no_activity"]).await;
    assert_eq!(p.finish().await, Some(0));
    let report = "wrote a savepoint before the cache expired ($1000.0000)";
    assert!(p.text().contains(report), "{}", p.text());
    assert!(!p.text().contains("goal: ship it"), "{}", p.text());
    assert_eq!(env.server.request_count(), 2);

    // Only the end of the request differs from the previous one, so it reads the cache.
    let (first, second) = (env.request(0), env.request(1));
    for (key, value) in first.as_object().unwrap() {
        if key != "input" {
            assert_eq!(second[key], *value, "{key}");
        }
    }
    let input = |body: &Value| body["input"].as_array().unwrap().clone();
    assert!(input(&second).starts_with(&input(&first)));
    let note = input(&second).last().unwrap().to_string();
    assert!(note.contains("[harness] the prompt cache for this session expires in about 23h"));

    let meta = env.meta();
    assert_eq!(meta["cost_usd"], 2.0 * CONTEXT as f64);
    assert_eq!(meta["model_calls"], 2);
    assert_eq!(meta["savepoint_attempt_turn"], meta["turn"]);
    assert_eq!(meta["status"], "idle");

    // Two days later.
    let path = env.sessions()[0].join(".state/meta.json");
    let mut meta = meta;
    meta["last_call_ts"] = json!(meta["last_call_ts"].as_f64().unwrap() - 172_800.0);
    std::fs::write(path, meta.to_string()).unwrap();
    let mut p = env.spawn(&["-c"]);
    p.send("go on");
    p.wait_for("continued in a fresh session").await;
    env.wait_for_requests(3).await;
    let sent = env.request(2).to_string();
    let quoted = "Its latest savepoint:\\n\\n<!-- savepoint -->\\ngoal: ship it";
    assert!(sent.contains(quoted), "{sent}");
}

#[tokio::test(flavor = "multi_thread")]
async fn an_unusable_reply_is_thrown_away_and_not_asked_for_again() {
    let cases = [
        ("empty", response("completed", json!([]))),
        (
            "cut_off",
            response("incomplete", json!([message(SAVEPOINT)])),
        ),
        ("tool_call", call("touch ran")),
        ("failed", Reply::status(500, "oops")),
        ("failed", Reply::status(429, "slow down").retry_after("0")),
        ("failed", Reply::status(200, "{oops")),
        ("failed", say(SAVEPOINT).abort_after_frames(0)),
    ];
    let run = async |(outcome, reply): (&str, Reply)| {
        let env = Env::new(
            vec![say("one"), reply, say("two"), say(SAVEPOINT)],
            json!({}),
        )
        .await;
        let mut p = env.spawn(&[]);
        p.send("hello");
        // After a failure the clock is still that of the last turn, so no other check is due.
        let checks: &[&str] = if outcome == "failed" {
            &["failed"]
        } else {
            &[outcome, "no_activity"]
        };
        env.wait_for_checks(checks).await;
        tokio::time::sleep(Duration::from_millis(1_500)).await;
        assert_eq!(env.server.request_count(), 2, "{outcome}");
        assert!(!env.work().join("ran").exists());
        assert_eq!(env.meta()["tool_calls"], 0);
        assert!(
            !env.read("transcript.json").contains("savepoint"),
            "{outcome}"
        );

        // The next prompt goes out as if nobody had asked, and is activity.
        p.send("next");
        env.wait_for_requests(4).await;
        let sent = env.request(2).to_string();
        assert!(
            sent.contains("next") && !sent.contains("savepoint"),
            "{sent}"
        );
        wait_until(
            || env.checks().contains(&"written".to_string()),
            || format!("{:?}", env.checks()),
        )
        .await;
        assert_eq!(p.finish().await, Some(0));
    };
    futures_util::future::join_all(cases.into_iter().map(run)).await;
}

#[tokio::test(flavor = "multi_thread")]
async fn a_declined_savepoint_stays_in_the_transcript_and_is_not_repeated() {
    let env = Env::new(vec![say("one"), say("no savepoint")], json!({})).await;
    let mut p = env.spawn(&[]);
    p.send("hello");
    env.wait_for_checks(&["declined", "no_activity"]).await;
    // Nor by the next process.
    assert_eq!(p.finish().await, Some(0));
    let mut p = env.spawn(&["-c"]);
    env.wait_for_checks(&["declined", "no_activity", "no_activity"])
        .await;
    assert_eq!(p.finish().await, Some(0));
    assert_eq!(env.server.request_count(), 2);
    assert!(env.read("transcript.json").contains("no savepoint"));
}

#[tokio::test(flavor = "multi_thread")]
async fn a_prompt_typed_during_the_call_is_sent_after_it() {
    let slow = say(SAVEPOINT).delay(Duration::from_millis(1_500));
    let env = Env::new(vec![say("one"), slow, say("two")], json!({})).await;
    let mut p = env.spawn(&[]);
    p.send("hello");
    env.wait_for_requests(2).await;
    p.send("typed meanwhile");
    p.wait_for("your message goes out after it").await;
    assert_eq!(env.server.request_count(), 2);
    env.wait_for_requests(3).await;
    let sent = env.request(2).to_string();
    let savepoint = sent.find("goal: ship it").unwrap();
    assert!(savepoint < sent.find("typed meanwhile").unwrap(), "{sent}");
    p.wait_for("two").await;
}

#[tokio::test(flavor = "multi_thread")]
async fn signals_and_the_end_of_input_stop_the_call() {
    for end in ["eof", "int", "term", "hup"] {
        let slow = say(SAVEPOINT).delay(Duration::from_secs(60));
        let env = Env::new(vec![say("one"), slow, say("two")], json!({})).await;
        let mut p = env.spawn(&[]);
        p.send("hello");
        env.wait_for_requests(2).await;
        match end {
            "int" => {
                p.signal(libc::SIGINT);
                p.wait_for("the savepoint was skipped").await;
                // The session goes on.
                p.send("next");
                p.wait_for("two").await;
            }
            "term" => p.signal(libc::SIGTERM),
            "hup" => p.signal(libc::SIGHUP),
            _ => {}
        }
        let (code, wanted) = match end {
            "term" => (p.exit_code().await, 143),
            "hup" => (p.exit_code().await, 129),
            _ => (p.finish().await, 0),
        };
        assert_eq!(code, Some(wanted), "{end}");
        assert_eq!(env.checks()[0], "cancelled", "{end}");
        // It may be billed, and nobody knows how much.
        assert_eq!(env.meta()["usage_complete"], false);
    }
}

#[tokio::test(flavor = "multi_thread")]
async fn a_savepoint_counts_towards_the_cost_cap() {
    let env = Env::new(vec![say("one"), say(SAVEPOINT)], json!({})).await;
    let mut p = env.spawn(&["--max-cost", "1500"]);
    p.send("hello");
    env.wait_for_checks(&["written", "cost_cap"]).await;
    p.send("next");
    p.wait_for("reached max_cost_usd (1500): spent 2000").await;
    assert_eq!(env.server.request_count(), 2);
}

#[tokio::test(flavor = "multi_thread")]
async fn each_condition_stops_it() {
    let cases: [(&[&str], Value, &str); 8] = [
        (&["--full"], json!({}), "would_reopen"),
        (&["--no-tools"], json!({}), "would_reopen"),
        (
            &[],
            json!({"resume_fresh_tokens_with_savepoint": CONTEXT}),
            "would_reopen",
        ),
        // Without a known expiry the session is never continued in a fresh one.
        (&[], json!({"prompt_cache_retention": null}), "would_reopen"),
        (&["--max-cost", "500"], json!({}), "cost_cap"),
        // The API could run such a tool before the reply can be thrown away.
        (
            &[],
            json!({"request_extra": {"tools": [{"type": "mcp", "server_url": "https://m"}]}}),
            "request_extra",
        ),
        // The model would not see the question.
        (
            &[],
            json!({"request_extra": {"input": "always this"}}),
            "request_extra",
        ),
        // This one is harmless, and the reply does not matter here.
        (
            &["--max-cost", "500"],
            json!({"request_extra": {"parallel_tool_calls": false}}),
            "cost_cap",
        ),
    ];
    // Each case mostly waits, so they run at the same time.
    let runs = cases.map(|(args, extra, stop)| async move {
        let env = Env::new(vec![say("one")], extra).await;
        let mut p = env.spawn(args);
        p.send("hello");
        env.wait_for_checks(&[stop]).await;
        assert_eq!(p.finish().await, Some(0));
        assert_eq!(env.server.request_count(), 1, "{args:?}");
    });
    futures_util::future::join_all(runs).await;
}

/// What another process saved while this one was idle is noticed before the request.
#[tokio::test(flavor = "multi_thread")]
async fn changes_by_another_process_are_loaded_and_reported() {
    // Due 6 s after the turn.
    let extra = json!({"savepoint_lead": 86_400 - 6});
    let env = Env::new(vec![say("one"), say("no savepoint")], extra).await;
    let mut p = env.spawn(&[]);
    p.send("hello");
    p.wait_for("one").await;
    wait_until(
        || env.meta()["status"] == "replied",
        || env.meta().to_string(),
    )
    .await;

    let dir = &env.sessions()[0];
    let mut transcript: Value = serde_json::from_str(&env.read("transcript.json")).unwrap();
    let added = json!({"type": "message", "role": "user",
                       "content": [{"type": "input_text", "text": "from elsewhere"}]});
    transcript["items"].as_array_mut().unwrap().push(added);
    let raw = transcript.to_string();
    let mut meta = env.meta();
    meta["transcript_sha"] = json!(barehand::session::sha256_hex(raw.as_bytes()));
    std::fs::write(dir.join("transcript.json"), raw).unwrap();
    std::fs::write(dir.join(".state/meta.json"), meta.to_string()).unwrap();
    assert_eq!(env.checks(), [""; 0], "the check came too early");

    env.wait_for_checks(&["declined"]).await;
    assert!(env.request(1).to_string().contains("from elsewhere"));
    assert_eq!(p.finish().await, Some(0));
    let report = "reloaded changes made by another process";
    assert!(p.text().contains(report), "{}", p.text());
}

/// The call is paid for, so the user learns what it cost.
#[tokio::test(flavor = "multi_thread")]
async fn a_reply_that_cannot_be_saved_is_reported_with_its_cost() {
    use std::os::unix::fs::PermissionsExt;
    let slow = say(SAVEPOINT).delay(Duration::from_secs(1));
    let env = Env::new(vec![say("one"), slow, say("two")], json!({})).await;
    let mut p = env.spawn(&[]);
    p.send("hello");
    env.wait_for_requests(2).await;
    // Only `transcript.json` is in this directory; the counters are in `.state`.
    let dir = env.sessions()[0].clone();
    let allow = |mode| std::fs::set_permissions(&dir, std::fs::Permissions::from_mode(mode));
    allow(0o555).unwrap();
    env.wait_for_checks(&["not_saved", "no_activity"]).await;
    allow(0o755).unwrap();
    p.send("go on");
    p.wait_for("could not be saved after the reply: ").await;
    p.wait_for("($1000.0000)").await;
    p.wait_for("two").await;
    // The reply was not lost.
    assert!(env.request(2).to_string().contains("goal: ship it"));
    assert_eq!(p.finish().await, Some(0));
    assert!(env.read("transcript.json").contains("goal: ship it"));
}

/// A fork starts with the clock of its parent, but its check is not that of the parent.
#[tokio::test(flavor = "multi_thread")]
async fn the_check_of_a_fork_does_not_replace_that_of_its_parent() {
    // The default prompt and this hint name the session, so a fork would not share the cache.
    let extra = json!({"prompt_cache_hint": false});
    let env = Env::new(vec![say("one"), say("no savepoint")], extra).await;
    let mut p = env.spawn(&["--system-prompt", "be brief"]);
    // Both are read without a pause, so the parent is not checked before the fork is open.
    p.send("hello\n/fork");
    wait_until(|| env.sessions().len() == 2, || p.text()).await;
    let checks = |dir: &PathBuf| {
        let journal = std::fs::read_to_string(dir.join("log/journal.jsonl")).unwrap_or_default();
        let events = journal
            .lines()
            .map(|l| serde_json::from_str::<Value>(l).unwrap());
        events
            .filter(|e| e["kind"] == "savepoint_check")
            .map(|e| e["stopped_by"].as_str().unwrap_or("ran").to_string())
            .collect::<Vec<_>>()
    };
    let checked = || {
        env.sessions()
            .iter()
            .filter(|d| !checks(d).is_empty())
            .count()
    };
    wait_until(|| checked() == 1, || p.text()).await;
    let sessions = env.sessions();
    let (fork, parent): (Vec<_>, Vec<_>) = sessions.iter().partition(|d| !checks(d).is_empty());
    assert_eq!(checks(fork[0]), ["would_reopen"]);
    assert_eq!(env.server.request_count(), 1);

    let id = parent[0].file_name().unwrap().to_str().unwrap();
    p.send(&format!("/resume {id}"));
    env.wait_for_requests(2).await;
    wait_until(
        || checks(parent[0]).first().is_some_and(|c| c == "ran"),
        || p.text(),
    )
    .await;
    assert_eq!(p.finish().await, Some(0));
}

#[tokio::test(flavor = "multi_thread")]
async fn headless_runs_never_ask() {
    let env = Env::new(vec![say("one")], json!({})).await;
    let (code, out, err) = env.run(&["-p", "hello"]).await;
    assert_eq!((code, out.as_str()), (Some(0), "one\n"), "{err}");
    assert_eq!(env.server.request_count(), 1);
    assert_eq!(env.checks(), [""; 0]);
}

#[tokio::test(flavor = "multi_thread")]
async fn the_digest_finds_a_session_by_id_or_directory() {
    let env = Env::new(vec![say("one")], json!({})).await;
    let (code, _, err) = env.run(&["-p", "hello"]).await;
    assert_eq!(code, Some(0), "{err}");
    let dir = env.sessions().remove(0);
    let before = env.read(".state/meta.json");
    let dir = dir.to_str().unwrap();
    let id = dir.rsplit('/').next().unwrap();
    for session in [id, dir] {
        let (code, out, err) = env.run(&["transcript", "digest", session]).await;
        assert_eq!(code, Some(0), "{err}");
        assert_eq!(out, "[0] user: hello\n[1] assistant: one\n");
    }
    let (_, out, _) = env.run(&["transcript", "digest", id, "--from", "1"]).await;
    assert_eq!(out, "[1] assistant: one\n");
    let (code, out, err) = env.run(&["transcript", "digest", "nope"]).await;
    assert_eq!((code, out.as_str()), (Some(1), ""));
    assert!(err.contains("no session starts with"), "{err}");
    assert_eq!(env.read(".state/meta.json"), before);
}
