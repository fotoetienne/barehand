//! A prompt to a session whose prompt cache has expired, driven through the real binary against
//! the mock Responses server: the switch to a fresh session, `/reopen`, the flags, and the cost
//! that goes along.
#![cfg(unix)]

#[path = "support/mock_server.rs"]
mod mock_server;

use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::process::{Child, ChildStdin, Command, Stdio};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use mock_server::{MockServer, Reply};
use serde_json::{Value, json};
use tempfile::TempDir;

/// Every reply reports this much context, which is over the limit without a savepoint.
const CONTEXT: u64 = 1_000;
const LIMIT: u64 = 900;
/// What one call costs: 1,000 input tokens at $1 and 10 output tokens at $0.
const CALL_USD: f64 = 1_000.0;

fn completed(output: Value) -> Reply {
    let data = json!({"type": "response.completed", "response": {
        "id": "r", "status": "completed", "model": "gpt-5.4", "output": output,
        "usage": {"input_tokens": CONTEXT, "output_tokens": 10},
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

struct Env {
    root: TempDir,
    server: MockServer,
}

impl Env {
    async fn new(replies: Vec<Reply>) -> Self {
        Self::with_limits(replies, LIMIT, LIMIT).await
    }

    async fn with_limits(replies: Vec<Reply>, limit: u64, with_savepoint: u64) -> Self {
        let env = Self {
            root: TempDir::new().unwrap(),
            server: MockServer::start(replies).await,
        };
        std::fs::create_dir_all(env.work()).unwrap();
        std::fs::create_dir_all(env.home()).unwrap();
        let work = std::fs::canonicalize(env.work()).unwrap();
        let cfg = json!({
            "auth": "none",
            "api_base": env.server.api_base(),
            "request_max_retries": 0,
            "stream_max_retries": 0,
            "unbounded_connection_retries": false,
            "projects": {work.to_string_lossy(): true},
            // The cache of this API expires at a known time only with this.
            "prompt_cache_retention": "24h",
            "pricing_per_token": {"*": {"input": 1.0, "cached_input": 0.1, "output": 0.0}},
            "resume_fresh_tokens": limit,
            "resume_fresh_tokens_with_savepoint": with_savepoint,
        });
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
        cmd
    }

    /// Runs the binary to its end and returns `(exit code, stdout, stderr)`.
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
        self.spawn_command(self.command(args))
    }

    fn spawn_command(&self, mut cmd: Command) -> Process {
        let mut child = cmd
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

    /// The only session that is not in `known`.
    fn other_session(&self, known: &[&PathBuf]) -> PathBuf {
        let mut dirs = self.sessions();
        dirs.retain(|d| !known.contains(&d));
        assert_eq!(dirs.len(), 1, "{dirs:?}");
        dirs.remove(0)
    }

    /// A session with one answered prompt, `old prompt`, whose cache expired an hour ago.
    async fn cold_session(&self) -> PathBuf {
        let (code, _, err) = self.run(&["-p", "old prompt"]).await;
        assert_eq!(code, Some(0), "{err}");
        let dir = self.other_session(&[]);
        expire(&dir);
        dir
    }

    /// The body of the last request.
    fn last_request(&self) -> String {
        self.server.requests().last().unwrap().json().to_string()
    }
}

/// Moves the last call back in time.
fn expire(dir: &Path) {
    let path = dir.join(".state/meta.json");
    let mut meta = read_json(&path);
    let ts = meta["last_call_ts"].as_f64().unwrap();
    meta["last_call_ts"] = json!(ts - 86_400.0 - 3_700.0);
    std::fs::write(path, meta.to_string()).unwrap();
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

    fn text(&self) -> String {
        self.text.lock().unwrap().clone()
    }

    async fn wait_for(&self, needle: &str) {
        let deadline = Instant::now() + Duration::from_secs(30);
        while !self.text().contains(needle) {
            assert!(
                Instant::now() < deadline,
                "timed out waiting for {needle:?} in {}",
                self.text()
            );
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
    }

    /// Ends stdin and waits for the process.
    async fn finish(&mut self) {
        self.stdin = None;
        let deadline = Instant::now() + Duration::from_secs(30);
        loop {
            if let Some(status) = self.child.try_wait().unwrap() {
                assert_eq!(status.code(), Some(0), "{}", self.text());
                return;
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

fn read_json(path: &Path) -> Value {
    serde_json::from_slice(&std::fs::read(path).unwrap()).unwrap()
}

fn meta(dir: &Path) -> Value {
    read_json(&dir.join(".state/meta.json"))
}

fn link(dir: &Path, key: &str) -> Value {
    std::fs::read(dir.join("session.json")).map_or(Value::Null, |raw| {
        serde_json::from_slice::<Value>(&raw).unwrap()[key].clone()
    })
}

fn transcript(dir: &Path) -> String {
    std::fs::read_to_string(dir.join("transcript.json")).unwrap()
}

/// `choice` and `overridden` of every logged decision.
fn decisions(dir: &Path) -> Vec<(String, bool)> {
    std::fs::read_to_string(dir.join("log/journal.jsonl"))
        .unwrap()
        .lines()
        .map(|l| serde_json::from_str::<Value>(l).unwrap())
        .filter(|e| e["kind"] == "resume_decision")
        .map(|e| {
            assert_eq!(e["context_tokens"], CONTEXT);
            assert!(e["reopen_tokens"].is_u64() && e["fresh_tokens"].is_u64());
            (
                e["choice"].as_str().unwrap().to_string(),
                e["overridden"].as_bool().unwrap(),
            )
        })
        .collect()
}

fn id_of(dir: &Path) -> String {
    dir.file_name().unwrap().to_string_lossy().into_owned()
}

#[tokio::test(flavor = "multi_thread")]
async fn continue_and_resume_switch_and_continue_follows_the_chain() {
    for resume in [false, true] {
        let env = Env::new(vec![say("one"), say("two"), say("three")]).await;
        let skill = env.root.path().join("user/.agents/skills/common/SKILL.md");
        std::fs::create_dir_all(skill.parent().unwrap()).unwrap();
        std::fs::write(&skill, "---\nname: common\n---\n").unwrap();
        let old = env.cold_session().await;
        let id = id_of(&old);
        let args: &[&str] = if resume { &["--resume", &id] } else { &["-c"] };

        let mut p = env.spawn(args);
        p.wait_for(&id).await;
        p.send("new prompt");
        p.wait_for("two").await;
        assert!(p.text().contains("[harness] cache expired 1h ago; continued in a fresh session (reopen ~1k tok, fresh ~"), "{}", p.text());
        let fresh = env.other_session(&[&old]);
        p.send("/resume");
        p.wait_for(&format!("continued in {}", id_of(&fresh))).await;
        p.send("/cost");
        p.wait_for("$1000.00 (+ $1000.00 earlier) | 1 call | 1k tokens in (0% cached), 10 out")
            .await;
        p.finish().await;

        let sent = env.last_request();
        assert!(sent.contains("new prompt") && !sent.contains("old prompt"));
        for part in [
            format!("<prior_session id=\\\"{id}\\\""),
            old.join("transcript.json").display().to_string(),
            old.join("log/journal.jsonl").display().to_string(),
            env.home().join("trace").join(&id).display().to_string(),
            "context_tokens=\\\"1000\\\"".to_string(),
            format!("- common ({})", skill.display()),
        ] {
            assert!(sent.contains(&part), "{part} missing from {sent}");
        }
        // One message holds the context and the prompt.
        let items = read_json(&fresh.join("transcript.json"));
        assert_eq!(items["items"][0]["content"].as_array().unwrap().len(), 2);
        assert_eq!(link(&old, "continued_in"), id_of(&fresh));
        assert_eq!(link(&fresh, "resumed_from"), id);
        assert_eq!(meta(&fresh)["prior_cost_usd"], CALL_USD);
        assert_eq!(decisions(&old), [("fresh".to_string(), false)]);
        assert!(!transcript(&old).contains("new prompt"));

        // Also when the old session was saved last.
        std::thread::sleep(Duration::from_millis(20));
        expire(&old);
        let mut p = env.spawn(&["-c"]);
        p.wait_for(&id_of(&fresh)).await;
        p.send("third prompt");
        p.wait_for("three").await;
        p.finish().await;
        let sent = env.last_request();
        assert!(sent.contains("new prompt") && sent.contains("third prompt"));
        assert_eq!(env.sessions().len(), 2);
    }
}

/// `/model` makes the cache of the open session useless, as an expiry would.
#[tokio::test(flavor = "multi_thread")]
async fn an_open_session_switches_and_reopen_goes_back() {
    let env = Env::new(vec![say("one"), say("two"), say("three"), say("four")]).await;
    let mut p = env.spawn(&["--", "old prompt"]);
    p.wait_for("one").await;
    let old = env.other_session(&[]);
    p.send("/reopen");
    p.wait_for("nothing to go back to").await;
    p.send("/model other");
    p.wait_for("model is now other").await;
    p.send("new prompt");
    p.wait_for("cache cannot be reused; continued in a fresh session")
        .await;
    p.wait_for("two").await;
    let fresh = env.other_session(&[&old]);
    assert_eq!(
        env.server.requests()[1].json()["model"],
        "other",
        "the fresh session keeps the settings of the run"
    );

    p.send("/reopen");
    p.wait_for("three").await;
    let sent = env.last_request();
    assert!(sent.contains("old prompt") && sent.contains("new prompt"));
    assert!(!sent.contains("prior_session"), "{sent}");
    assert_eq!(env.server.requests()[2].json()["model"], "other");
    assert_eq!(link(&old, "continued_in"), Value::Null);
    let saved = meta(&old);
    assert_eq!(saved["prior_cost_usd"], CALL_USD, "of the fresh session");
    assert_eq!(saved["cost_usd"], 2.0 * CALL_USD);
    assert_eq!(
        decisions(&old),
        [("fresh".to_string(), false), ("reopen".to_string(), true)]
    );
    p.finish().await;

    let mut p = env.spawn(&["-c", "--model", "other"]);
    p.wait_for(&id_of(&old)).await;
    p.send("last prompt");
    p.wait_for("four").await;
    p.finish().await;
    assert!(transcript(&old).contains("last prompt"));
    assert!(!transcript(&fresh).contains("last prompt"));
}

#[tokio::test(flavor = "multi_thread")]
async fn reopen_works_after_an_interrupt() {
    let slow = say("never").delay(Duration::from_secs(120));
    let env = Env::new(vec![say("one"), slow, say("three")]).await;
    let old = env.cold_session().await;
    let mut p = env.spawn(&["-c", "--", "new prompt"]);
    for _ in 0..1_000 {
        if env.server.request_count() == 2 {
            break;
        }
        tokio::time::sleep(Duration::from_millis(10)).await;
    }
    // SAFETY: the pid is our own live child.
    assert_eq!(unsafe { libc::kill(p.child.id() as i32, libc::SIGINT) }, 0);
    p.wait_for("the session can be resumed").await;
    p.send("/reopen");
    p.wait_for("three").await;
    p.finish().await;
    assert!(transcript(&old).contains("new prompt"));
    assert_eq!(env.sessions().len(), 2);
}

#[tokio::test(flavor = "multi_thread")]
async fn undo_in_a_fresh_session_says_how_to_undo_the_turns_before_it() {
    let command = call("c1", "echo new > f");
    let env = Env::new(vec![
        command,
        say("one"),
        say("two"),
        call("c2", "true"),
        say("three"),
    ])
    .await;
    std::fs::write(env.work().join("f"), "old\n").unwrap();
    let mut p = env.spawn(&["--", "old prompt"]);
    p.wait_for("one").await;
    p.finish().await;
    let old = env.other_session(&[]);
    expire(&old);

    let mut p = env.spawn(&["-c", "--", "new prompt"]);
    p.wait_for("two").await;
    let advice = format!("--resume {} --full", id_of(&old));
    // The first one is about the new prompt.
    p.send("/undo");
    p.send("/undo");
    p.wait_for(&advice).await;
    p.wait_for("/reopen goes back to the session before this one")
        .await;
    // After a command, `/reopen` would refuse to.
    p.send("run it");
    p.wait_for("three").await;
    p.send("/undo");
    p.send("/undo");
    let count = |text: &str| p.text().matches(text).count();
    for _ in 0..3_000 {
        if count(&advice) == 2 {
            break;
        }
        tokio::time::sleep(Duration::from_millis(10)).await;
    }
    assert_eq!(count(&advice), 2, "{}", p.text());
    p.finish().await;
    let way_back = "/reopen goes back to the session before this one";
    assert_eq!(p.text().matches(way_back).count(), 1);

    // It works, and without a request.
    let requests = env.server.request_count();
    let mut p = env.spawn(&["--resume", &id_of(&old), "--full"]);
    p.send("/undo");
    p.wait_for("1 file is as before it").await;
    p.finish().await;
    let restored = std::fs::read_to_string(env.work().join("f")).unwrap();
    assert_eq!(restored, "old\n");
    assert_eq!(env.server.request_count(), requests);
}

#[tokio::test(flavor = "multi_thread")]
async fn reopen_is_refused_after_a_tool_call() {
    let env = Env::new(vec![say("one"), call("c1", "true"), say("two")]).await;
    let old = env.cold_session().await;
    let before = transcript(&old);
    let mut p = env.spawn(&["-c", "--", "new prompt"]);
    p.wait_for("two").await;
    p.send("/reopen");
    p.wait_for("cannot go back: this session has run a tool call")
        .await;
    p.wait_for(&format!("--resume {} --full", id_of(&old)))
        .await;
    p.finish().await;
    assert_eq!(transcript(&old), before);
    assert_eq!(env.server.request_count(), 3);
    assert_ne!(link(&old, "continued_in"), Value::Null);
}

#[tokio::test(flavor = "multi_thread")]
async fn a_savepoint_lowers_the_limit_and_is_passed_on() {
    let savepoint = "<!-- savepoint -->\ngoal: ship it";
    for (reply, switches) in [(savepoint, true), ("no savepoint", false)] {
        let env = Env::with_limits(vec![say(reply), say("two")], CONTEXT, LIMIT).await;
        env.cold_session().await;
        let (code, _, err) = env.run(&["-c", "-p", "new", "--on-cold", "fresh"]).await;
        assert_eq!(code, Some(0), "{err}");
        assert_eq!(env.sessions().len(), if switches { 2 } else { 1 }, "{err}");
        let sent = env.last_request();
        assert_eq!(
            sent.contains("Its latest savepoint:\\n\\n<!-- savepoint -->\\ngoal: ship it"),
            switches,
            "{sent}"
        );
    }
}

#[tokio::test(flavor = "multi_thread")]
async fn headless_runs_reopen_unless_told_otherwise() {
    for (flags, switches) in [
        (&[][..], false),
        (&["--full"], false),
        (&["--on-cold", "reopen"], false),
        (&["--on-cold", "fresh"], true),
        (&["--fresh"], true),
    ] {
        let env = Env::new(vec![say("one"), say("two")]).await;
        let old = env.cold_session().await;
        let args = [&["-c", "-p", "new prompt", "--json"], flags].concat();
        let (code, out, err) = env.run(&args).await;
        assert_eq!(code, Some(0), "{err}");
        assert_eq!(env.last_request().contains("old prompt"), !switches);
        assert_eq!(err.contains("continued in a fresh session"), switches);
        assert_eq!(decisions(&old).is_empty(), flags.is_empty());
        // Other programs learn from the first event which session runs.
        let ran = if switches {
            env.other_session(&[&old])
        } else {
            old
        };
        let events: Vec<Value> = out
            .lines()
            .map(|l| serde_json::from_str(l).unwrap())
            .collect();
        assert_eq!(events[0]["type"], "session_start");
        assert_eq!(events[0]["session_id"], id_of(&ran));
        let starts = events.iter().filter(|e| e["type"] == "session_start");
        assert_eq!(starts.count(), 1);
        assert_eq!(meta(&ran)["status"], "done");
    }
}

#[tokio::test(flavor = "multi_thread")]
async fn on_cold_fail_refuses_only_what_would_switch() {
    let env = Env::new(vec![say("one"), say("two")]).await;
    let old = env.cold_session().await;
    let args = ["-c", "-p", "new prompt", "--on-cold", "fail"];
    let (code, _, err) = env.run(&args).await;
    assert_eq!(code, Some(1));
    assert!(err.contains("cache expired 1h ago"), "{err}");
    assert!(err.contains("--full"), "{err}");
    assert_eq!(env.server.request_count(), 1);
    assert!(!transcript(&old).contains("new prompt"));
    assert_eq!(meta(&old)["status"], "done");

    // Resending it makes it warm again.
    let (code, _, err) = env.run(&["-c", "-p", "again", "--full"]).await;
    assert_eq!(code, Some(0), "{err}");
    let (code, _, err) = env.run(&args).await;
    assert_eq!(code, Some(0), "{err}");
    assert_eq!(env.sessions(), [old]);
}

#[tokio::test(flavor = "multi_thread")]
async fn fresh_ignores_the_cache_and_a_fork_is_never_replaced() {
    let env = Env::new(vec![say("one"), say("two"), say("three")]).await;
    let (code, ..) = env.run(&["-p", "old prompt"]).await;
    assert_eq!(code, Some(0));
    let old = env.other_session(&[]);
    // Warm, so without a reason in the report.
    let mut p = env.spawn(&["-c", "--fresh"]);
    p.send("new prompt");
    p.wait_for("[harness] continued in a fresh session (reopen ~100 tok")
        .await;
    p.wait_for("two").await;
    p.finish().await;
    let fresh = env.other_session(&[&old]);

    expire(&old);
    let mut p = env.spawn(&["--resume", &id_of(&old), "--fork"]);
    p.send("forked prompt");
    p.wait_for("three").await;
    p.finish().await;
    let fork = env.other_session(&[&old, &fresh]);
    assert!(transcript(&fork).contains("old prompt"));
}

#[tokio::test(flavor = "multi_thread")]
async fn a_switch_keeps_the_cost_budget() {
    let env = Env::new(vec![say("one"), call("c1", "true"), say("never")]).await;
    let old = env.cold_session().await;
    // Room for one more call.
    let cap = (1.5 * CALL_USD).to_string();
    let fresh_args = ["-c", "-p", "new", "--on-cold", "fresh", "--max-cost", &cap];
    let (code, _, err) = env.run(&fresh_args).await;
    assert_eq!(code, Some(2), "{err}");
    assert!(err.contains("stopped_max_cost"), "{err}");
    assert!(err.contains("spent 2000"), "{err}");
    assert_eq!(env.server.request_count(), 2);
    let fresh = env.other_session(&[&old]);

    // A session at the cap stays stopped, also when a fresh one is asked for.
    expire(&fresh);
    for flags in [&["--on-cold", "fresh"][..], &["--fresh"]] {
        let args = [&["-c", "-p", "more", "--max-cost", &cap], flags].concat();
        let (code, _, err) = env.run(&args).await;
        assert_eq!(code, Some(2), "{err}");
        assert_eq!(env.server.request_count(), 2);
        assert_eq!(env.sessions().len(), 2);
    }
}

/// A script that names the same session each time goes on with its continuation, and the budget
/// is that of the chain.
#[tokio::test(flavor = "multi_thread")]
async fn naming_a_continued_session_goes_on_with_the_chain() {
    let env = Env::new(vec![say("one"), say("two"), say("three"), say("four")]).await;
    let first = env.cold_session().await;
    let id = id_of(&first);
    let cap = (3.5 * CALL_USD).to_string();
    let args = ["--resume", &id, "-p", "x", "--on-cold", "fresh"];
    let args = [&args[..], &["--max-cost", &cap, "--max-turns", "7"]].concat();
    let (code, _, err) = env.run(&args).await;
    assert_eq!(code, Some(0), "{err}");
    let second = env.other_session(&[&first]);
    // The limits of one run are not saved.
    let saved = read_json(&second.join("config.json"));
    assert_eq!(saved["max_cost_usd"], Value::Null);
    assert_eq!(saved["max_turns"], 1_000);

    expire(&second);
    let (code, _, err) = env.run(&args).await;
    assert_eq!(code, Some(0), "{err}");
    assert!(
        err.contains(&format!("continued in {}", id_of(&second))),
        "{err}"
    );
    let third = env.other_session(&[&first, &second]);
    assert_eq!(meta(&third)["prior_cost_usd"], 2.0 * CALL_USD);

    expire(&third);
    let (code, _, err) = env.run(&args).await;
    assert_eq!(code, Some(0), "{err}");
    let (code, _, err) = env.run(&args).await;
    assert_eq!(code, Some(2), "{err}");
    assert_eq!(env.server.request_count(), 4);
}

#[tokio::test(flavor = "multi_thread")]
async fn using_the_old_session_again_unlinks_it_and_counts_the_chain() {
    let env = Env::new(vec![say("one"), say("two"), say("three"), say("four")]).await;
    let old = env.cold_session().await;
    let (code, ..) = env.run(&["-c", "-p", "new", "--on-cold", "fresh"]).await;
    assert_eq!(code, Some(0));
    let id = id_of(&old);
    let (code, ..) = env.run(&["--resume", &id, "-p", "back again"]).await;
    assert_eq!(code, Some(0));
    assert_eq!(link(&old, "continued_in"), Value::Null);
    assert_eq!(meta(&old)["cost_usd"], 2.0 * CALL_USD);
    assert_eq!(meta(&old)["prior_cost_usd"], CALL_USD);
    let (code, ..) = env.run(&["-c", "-p", "and on"]).await;
    assert_eq!(code, Some(0));
    assert!(transcript(&old).contains("and on"));
}

/// Every message is replayed, and none is lost when the old session is over its cap now.
#[tokio::test(flavor = "multi_thread")]
async fn reopen_keeps_all_prompts_also_at_the_cap() {
    let env = Env::new(vec![say("one"), say("two"), say("three")]).await;
    let old = env.cold_session().await;
    let cap = (2.5 * CALL_USD).to_string();
    let mut p = env.spawn(&["-c", "--max-cost", &cap]);
    p.send("prompt A");
    p.wait_for("two").await;
    p.send("prompt B");
    p.wait_for("three").await;
    p.send("/reopen");
    p.wait_for("stopped_max_cost").await;
    p.finish().await;
    assert_eq!(env.server.request_count(), 3);
    let saved = transcript(&old);
    let (a, b) = (saved.find("prompt A"), saved.find("prompt B"));
    assert!(a.is_some() && a < b, "{saved}");
    assert_eq!(meta(&old)["prior_cost_usd"], 2.0 * CALL_USD);
}

/// The history is only loaded with the first message.
#[tokio::test(flavor = "multi_thread")]
async fn context_after_a_resume_is_that_of_the_session() {
    let env = Env::new(vec![say("one")]).await;
    let old = env.cold_session().await;
    let args = ["--resume", &id_of(&old)];
    let mut p = env.spawn(&args);
    p.send("/context");
    p.wait_for("1k tokens | cache cold | turn 1").await;
    p.finish().await;

    // An edit that no request was sent with yet: the size of the last call is not that of the file.
    let mut saved = meta(&old);
    saved["transcript_edit_pending"] = json!(true);
    saved["last_context_tokens"] = json!(500_000);
    std::fs::write(old.join(".state/meta.json"), saved.to_string()).unwrap();
    let mut p = env.spawn(&args);
    p.send("/context");
    p.wait_for(" tokens | cache cold | turn 1").await;
    let text = p.text();
    let before = text.split(" tokens |").next().unwrap();
    let size = before.rsplit(['\n', ' ']).next().unwrap();
    // Four characters of JSON per token, in a history without images.
    let history: Value = serde_json::from_str(&transcript(&old)).unwrap();
    let expected = history["items"].to_string().chars().count() / 4;
    assert!((1..1_000).contains(&expected), "shown in full: {expected}");
    assert_eq!(size, expected.to_string(), "{text}");
    p.finish().await;

    let mut p = env.spawn(&[]);
    p.send("/context");
    p.wait_for("no model calls yet").await;
    p.finish().await;
    assert_eq!(env.server.request_count(), 1);
}

/// The price of a session stays unknown in the one that continues it.
#[tokio::test(flavor = "multi_thread")]
async fn an_unknown_cost_is_passed_on() {
    let env = Env::new(vec![say("one"), say("two")]).await;
    let old = env.cold_session().await;
    let path = old.join(".state/meta.json");
    let mut saved = meta(&old);
    saved["cost_known"] = json!(false);
    std::fs::write(path, saved.to_string()).unwrap();
    let mut p = env.spawn(&["-c"]);
    p.send("new prompt");
    p.wait_for("two").await;
    p.send("/cost");
    p.wait_for("$1000.00 (+ unknown earlier) | 1 call | ").await;
    p.finish().await;
    let args = ["-c", "-p", "x", "--max-cost", "9999999"];
    let (code, _, err) = env.run(&args).await;
    assert_eq!(code, Some(1));
    assert!(err.contains("no known price"), "{err}");
    assert_eq!(env.server.request_count(), 2);
}

/// Events from before the choice of the session follow `session_start`, and a report that must
/// not get lost is not repeated once it was delivered.
#[tokio::test(flavor = "multi_thread")]
async fn held_events_follow_the_start_and_are_confirmed() {
    let env = Env::new(vec![say("one"), say("two")]).await;
    let old = env.cold_session().await;
    let state = old.join(".state");
    std::fs::write(state.join("switch_edit.abc.json"), "{edit").unwrap();
    let list = state.join("switch_edits.unreported");
    std::fs::write(&list, "switch_edit.abc.json\n").unwrap();
    let (code, out, err) = env.run(&["-c", "-p", "x", "--json", "--full"]).await;
    assert_eq!(code, Some(0), "{err}");
    let start = out.find("\"session_start\"").unwrap();
    assert_eq!(out.matches("switch_edit.abc.json").count(), 1, "{out}");
    assert!(start < out.find("switch_edit.abc.json").unwrap(), "{out}");
    assert!(!list.exists());
}

#[tokio::test(flavor = "multi_thread")]
async fn a_refusal_is_reported_to_programs() {
    let env = Env::new(vec![say("one")]).await;
    let old = env.cold_session().await;
    let args = ["-c", "-p", "x", "--json", "--on-cold", "fail"];
    let (code, out, _) = env.run(&args).await;
    assert_eq!(code, Some(1));
    assert!(out.contains("\"error\"") && out.contains("\"session_end\""));
    let mut p = env.spawn(&["--rpc", "-c", "--on-cold", "fail"]);
    p.wait_for("\"ready\"").await;
    p.send(&json!({"type": "submit", "id": 1, "text": "x"}).to_string());
    p.wait_for("cache expired 1h ago").await;
    assert!(p.text().contains("\"ok\":false"), "{}", p.text());
    p.finish().await;
    assert_eq!(env.server.request_count(), 1);
    assert_eq!(env.sessions(), [old]);
}

#[tokio::test(flavor = "multi_thread")]
async fn a_session_without_tools_is_not_replaced() {
    let env = Env::new(vec![say("one"), say("two")]).await;
    env.cold_session().await;
    let (code, _, err) = env.run(&["-c", "-p", "x", "--fresh", "--no-tools"]).await;
    assert_eq!(code, Some(1));
    assert!(err.contains("a session without tools"), "{err}");
    // It cannot be continued elsewhere, but resending it can still be refused.
    let args = ["-c", "-p", "x", "--on-cold", "fail", "--no-tools"];
    let (code, _, err) = env.run(&args).await;
    assert_eq!(code, Some(1), "{err}");
    assert!(err.contains("--full") && !err.contains("--fresh"), "{err}");
    assert_eq!(env.server.request_count(), 1);
    let args = ["-c", "-p", "x", "--on-cold", "fresh", "--no-tools"];
    let (code, _, err) = env.run(&args).await;
    assert_eq!(code, Some(0), "{err}");
    assert_eq!(env.sessions().len(), 1);
}

#[tokio::test(flavor = "multi_thread")]
async fn rpc_reopens_by_default_and_announces_a_switch() {
    for (flags, switches) in [(&[][..], false), (&["--on-cold", "fresh"], true)] {
        let env = Env::new(vec![say("one"), say("two")]).await;
        let old = env.cold_session().await;
        let mut p = env.spawn(&[&["--rpc", "-c"], flags].concat());
        p.wait_for("\"ready\"").await;
        p.send(&json!({"type": "submit", "id": 1, "text": " "}).to_string());
        p.wait_for("the message is empty").await;
        assert_eq!(env.sessions().len(), 1);
        p.send(&json!({"type": "submit", "id": 2, "text": "new prompt"}).to_string());
        p.wait_for("\"idle\"").await;
        assert_eq!(
            p.text().matches("\"session_start\"").count(),
            1 + usize::from(switches)
        );
        if switches {
            let fresh = env.other_session(&[&old]);
            assert!(p.text().contains(&id_of(&fresh)));
            assert!(transcript(&fresh).contains("new prompt"));
        } else {
            assert!(transcript(&old).contains("new prompt"));
        }
        p.finish().await;
    }
}

#[tokio::test(flavor = "multi_thread")]
async fn flags_that_make_no_sense_together_are_refused() {
    let env = Env::new(vec![]).await;
    for args in [
        &["--fresh"][..],
        &["-p", "x", "--fresh"],
        &["-c", "--fresh", "--full"],
        &["--resume", "x", "--fork", "--fresh"],
        &["--resume", "x", "--fork", "-p", "x", "--on-cold", "fail"],
        &["-c", "--on-cold", "fresh"],
        &["-c", "-p", "x", "--on-cold", "never"],
        &["--session", ".", "--full"],
    ] {
        let (code, _, err) = env.run(args).await;
        assert_eq!(code, Some(1), "{args:?}: {err}");
        assert!(err.contains("--"), "{args:?}: {err}");
    }
    assert!(env.sessions().is_empty());
}

/// Before the first message is saved, the transcript does not have the section yet.
#[tokio::test(flavor = "multi_thread")]
async fn a_fork_copies_the_prior_session_section() {
    let env = Env::new(vec![say("one"), say("two")]).await;
    let old = env.cold_session().await;
    let (code, ..) = env.run(&["-c", "-p", "new", "--on-cold", "fresh"]).await;
    assert_eq!(code, Some(0));
    let fresh = env.other_session(&[&old]);
    let fork = barehand::Session::fork(&fresh, &env.home().join("sessions")).unwrap();
    let section = |dir: &Path| std::fs::read_to_string(dir.join(".state/prior_session.txt"));
    assert!(section(&fresh).unwrap().contains(&id_of(&old)));
    assert_eq!(section(&fork.dir).unwrap(), section(&fresh).unwrap());
}

/// A chain has one budget, so it is not used from two processes at once.
#[tokio::test(flavor = "multi_thread")]
async fn a_chain_in_use_elsewhere_is_not_spent_from() {
    let env = Env::new(vec![say("one"), say("two"), say("three"), say("four")]).await;
    let old = env.cold_session().await;
    let id = id_of(&old);
    let mut p = env.spawn(&["-c"]);
    p.send("new prompt");
    p.wait_for("two").await;
    let fresh = env.other_session(&[&old]);
    // The process may still hold the old session for `/reopen`; the next one holds only the
    // fresh session.
    p.finish().await;
    let mut p = env.spawn(&["-c"]);
    p.send("third prompt");
    p.wait_for("three").await;

    let before = transcript(&old);
    let args = ["--resume", &id, "-p", "back again", "--full"];
    let (code, _, err) = env.run(&args).await;
    assert_eq!(code, Some(1), "{err}");
    assert!(
        err.contains(&id_of(&fresh)) && err.contains("is in use"),
        "{err}"
    );
    assert_eq!(env.server.request_count(), 3);
    assert_eq!(transcript(&old), before);
    assert_eq!(link(&old, "continued_in"), id_of(&fresh));

    p.finish().await;
    let (code, _, err) = env.run(&args).await;
    assert_eq!(code, Some(0), "{err}");
    assert_eq!(meta(&old)["prior_cost_usd"], 2.0 * CALL_USD);
}

/// Whichever session of a chain is used, it counts what the others have cost until then.
#[tokio::test(flavor = "multi_thread")]
async fn sessions_used_in_turn_count_each_other() {
    let env = Env::new(["1", "2", "3", "4", "5"].map(say).to_vec()).await;
    let old = env.cold_session().await;
    let (code, ..) = env.run(&["-c", "-p", "new", "--on-cold", "fresh"]).await;
    assert_eq!(code, Some(0));
    let fresh = env.other_session(&[&old]);
    let total = |dir: &Path| {
        let meta = meta(dir);
        meta["cost_usd"].as_f64().unwrap() + meta["prior_cost_usd"].as_f64().unwrap()
    };
    for (n, dir, other) in [(3, &old, &fresh), (4, &fresh, &old), (5, &old, &fresh)] {
        let id = id_of(dir);
        let (code, _, err) = env.run(&["--resume", &id, "-p", "x", "--full"]).await;
        assert_eq!(code, Some(0), "{err}");
        assert_eq!(total(dir), f64::from(n) * CALL_USD);
        assert_eq!(link(other, "counted_in"), id);
        assert_eq!(link(dir, "counted_in"), Value::Null);
        assert_eq!(link(dir, "continued_in"), Value::Null);
    }
    // The other one is over the budget of the chain too.
    let cap = (4.5 * CALL_USD).to_string();
    let args = ["--resume", &id_of(&fresh), "-p", "x", "--max-cost", &cap];
    let (code, _, err) = env.run(&args).await;
    assert_eq!(code, Some(2), "{err}");
    assert_eq!(env.server.request_count(), 5);
}

/// `--session <dir>` goes on with what is there, which spends as a new prompt does.
#[tokio::test(flavor = "multi_thread")]
async fn a_run_without_a_prompt_counts_the_chain_too() {
    let env = Env::new(vec![say("one"), say("two"), say("three")]).await;
    let old = env.cold_session().await;
    let (code, ..) = env.run(&["-c", "-p", "new", "--on-cold", "fresh"]).await;
    assert_eq!(code, Some(0));
    let fresh = env.other_session(&[&old]);
    let (code, _, err) = env.run(&["--session", old.to_str().unwrap()]).await;
    assert_eq!(code, Some(0), "{err}");
    assert_eq!(meta(&old)["prior_cost_usd"], CALL_USD);
    assert_eq!(link(&old, "continued_in"), Value::Null);
    assert_eq!(link(&fresh, "counted_in"), id_of(&old));
}

/// Without the link, the cost of the fresh session would be lost for the old one.
#[tokio::test(flavor = "multi_thread")]
async fn a_switch_that_cannot_be_linked_is_undone() {
    let env = Env::new(vec![say("one"), say("never")]).await;
    let old = env.cold_session().await;
    // Not writable as a file.
    std::fs::create_dir(old.join("session.json")).unwrap();
    let args = ["--resume", &id_of(&old), "-p", "new", "--on-cold", "fresh"];
    let (code, _, err) = env.run(&args).await;
    assert_eq!(code, Some(1), "{err}");
    assert_eq!(env.server.request_count(), 1);
    assert_eq!(env.sessions(), [old]);
}

/// `--fresh` is about one prompt; the next one follows the default of the mode.
#[tokio::test(flavor = "multi_thread")]
async fn rpc_reopens_again_after_the_fresh_prompt() {
    let env = Env::new(vec![say("one"), say("two"), say("three")]).await;
    let old = env.cold_session().await;
    let mut p = env.spawn(&["--rpc", "-c", "--fresh"]);
    p.wait_for("\"ready\"").await;
    p.send(&json!({"type": "submit", "id": 1, "text": "new prompt"}).to_string());
    p.wait_for("\"idle\"").await;
    let fresh = env.other_session(&[&old]);
    // Makes the cache useless.
    p.send(&json!({"type": "model", "id": 2, "model": "gpt-5.5"}).to_string());
    p.wait_for("\"id\":2").await;
    assert!(!p.text().contains("\"ok\":false"), "{}", p.text());
    p.send(&json!({"type": "submit", "id": 3, "text": "third prompt"}).to_string());
    p.wait_for("three").await;
    p.finish().await;
    assert_eq!(env.sessions().len(), 2);
    assert!(transcript(&fresh).contains("third prompt"));
}

/// What opening the old session has found is reported, although another one runs.
#[tokio::test(flavor = "multi_thread")]
async fn a_switch_reports_the_recovery_of_the_old_session() {
    for (policy, code) in [("fresh", 0), ("fail", 1)] {
        let env = Env::new(vec![say("one"), say("two")]).await;
        let old = env.cold_session().await;
        let state = old.join(".state");
        std::fs::write(state.join("switch_edit.abc.json"), "{edit").unwrap();
        let list = state.join("switch_edits.unreported");
        std::fs::write(&list, "switch_edit.abc.json\n").unwrap();
        let args = ["-c", "-p", "x", "--json", "--on-cold", policy];
        let (got, out, err) = env.run(&args).await;
        assert_eq!(got, Some(code), "{err}");
        assert_eq!(out.matches("switch_edit.abc.json").count(), 1, "{out}");
        assert!(out.contains(&format!("session {}: ", id_of(&old))), "{out}");
        if code == 0 {
            let start = out.find("\"session_start\"").unwrap();
            assert!(start < out.find("switch_edit.abc.json").unwrap(), "{out}");
        }
        assert!(!list.exists());
    }
}

#[tokio::test(flavor = "multi_thread")]
async fn the_estimate_includes_the_savepoint() {
    let mut estimates = Vec::new();
    for size in [0, 40_000] {
        let savepoint = format!("<!-- savepoint -->\ngoal: ship it{}", "x".repeat(size));
        let env = Env::new(vec![say(&savepoint), say("two")]).await;
        let old = env.cold_session().await;
        let (code, _, err) = env.run(&["-c", "-p", "new", "--on-cold", "fresh"]).await;
        assert_eq!(code, Some(0), "{err}");
        let journal = std::fs::read_to_string(old.join("log/journal.jsonl")).unwrap();
        let line = journal.lines().find(|l| l.contains("resume_decision"));
        let entry: Value = serde_json::from_str(line.unwrap()).unwrap();
        estimates.push(entry["fresh_tokens"].as_u64().unwrap());
    }
    assert!(estimates[1] >= estimates[0] + 9_000, "{estimates:?}");
}

/// Also with limits given for one run, which a configuration without them does not get.
#[tokio::test(flavor = "multi_thread")]
async fn a_fresh_session_keeps_the_prompt_and_the_settings() {
    let env = Env::new(vec![say("one"), say("two")]).await;
    let old = env.cold_session().await;
    let prompt = std::fs::read_to_string(old.join("prompt.md")).unwrap();
    std::fs::write(old.join("prompt.md"), format!("EDITED BY HAND\n{prompt}")).unwrap();
    let mut config = read_json(&old.join("config.json"));
    let map = config.as_object_mut().unwrap();
    map.remove("max_cost_usd");
    map.remove("max_turns");
    std::fs::write(old.join("config.json"), config.to_string()).unwrap();

    let args = ["-c", "-p", "new", "--on-cold", "fresh"];
    let args = [&args[..], &["--max-cost", "9999999", "--max-turns", "7"]].concat();
    let (code, _, err) = env.run(&args).await;
    assert_eq!(code, Some(0), "{err}");
    let fresh = env.other_session(&[&old]);
    let kept = std::fs::read_to_string(fresh.join("prompt.md")).unwrap();
    assert!(kept.starts_with("EDITED BY HAND\n"), "{kept}");
    assert!(prompt.contains(&id_of(&old)), "{prompt}");
    assert!(
        kept.contains(&id_of(&fresh)) && !kept.contains(&id_of(&old)),
        "{kept}"
    );
    assert!(env.last_request().contains("EDITED BY HAND"));
    let config = read_json(&fresh.join("config.json"));
    let map = config.as_object().unwrap();
    assert!(!map.contains_key("max_cost_usd") && !map.contains_key("max_turns"));
}

/// Commands may run in another directory than the harness.
#[tokio::test(flavor = "multi_thread")]
async fn the_trace_path_is_absolute_with_a_relative_home() {
    let env = Env::new(vec![say("one"), say("two")]).await;
    let old = env.cold_session().await;
    let args = ["-c", "-p", "new", "--on-cold", "fresh"];
    let mut cmd = env.command(&args);
    cmd.env("BAREHAND_HOME", "../home").stdin(Stdio::null());
    let out = tokio::task::spawn_blocking(move || cmd.output().unwrap())
        .await
        .unwrap();
    assert_eq!(out.status.code(), Some(0), "{out:?}");
    let sent = env.last_request();
    let trace = format!("/trace/{}", id_of(&old));
    let end = sent.find(&trace).unwrap();
    let path = sent[..end].rsplit([' ', '\n', '`', '"']).next().unwrap();
    let path = path.rsplit("\\n").next().unwrap();
    assert!(path.starts_with('/'), "{path:?} in {sent}");
}

fn say_anthropic(text: &str) -> Reply {
    Reply::json(&json!({
        "id": "m", "type": "message", "role": "assistant", "model": "claude",
        "content": [{"type": "text", "text": text}], "stop_reason": "end_turn",
        "usage": {"input_tokens": CONTEXT, "output_tokens": 10},
    }))
}

/// `/model` with another provider converts the open session; the next prompt then goes to a fresh
/// session with that provider and its settings, after the headers were confirmed.
#[tokio::test(flavor = "multi_thread")]
async fn a_provider_switch_continues_in_a_fresh_session_with_the_new_provider() {
    let env = Env::new(vec![
        call("c1", "echo ran-it"),
        say("one"),
        say_anthropic("two"),
        say("three"),
    ])
    .await;
    let mut p = env.spawn(&["-H", "x-gate: HEADER-SECRET", "--", "old prompt"]);
    p.wait_for("one").await;
    let old = env.other_session(&[]);
    let command = format!(
        "/model anthropic claude-new --api-base {} --no-key",
        env.server.root()
    );
    // Refused before anything changes.
    p.send(&command);
    p.wait_for("Add --send-headers").await;
    assert_eq!(meta(&old)["transcript_format"], Value::Null);
    p.send(&format!("{command} --send-headers"));
    p.wait_for("model is now claude-new (anthropic)").await;
    assert_eq!(meta(&old)["transcript_format"], "anthropic");

    p.send("new prompt");
    p.wait_for("continued in a fresh session").await;
    p.wait_for("two").await;
    let fresh = env.other_session(&[&old]);
    let sent = &env.server.requests()[2];
    let body = sent.json();
    assert_eq!(body["model"], "claude-new");
    assert!(
        body["messages"].to_string().contains("prior_session"),
        "{body}"
    );
    assert_eq!(sent.header("x-gate"), Some("HEADER-SECRET"));
    let config = read_json(&fresh.join("config.json"));
    assert_eq!(config["provider"], "anthropic");
    assert_eq!(config["model"], "claude-new");
    assert_eq!(config["api_base"], env.server.root());
    assert_eq!(config["auth"], "none");
    // Going back to the first provider brings back the first model, also if the default changes.
    let first = barehand::config::ProviderKind::OpenaiResponses.default_model();
    assert_eq!(env.server.requests()[0].json()["model"], first);
    assert_eq!(config["default_models"]["openai-responses"], first);
    let saved = meta(&fresh);
    assert_eq!(
        saved["prior_cost_usd"],
        2.0 * CALL_USD,
        "the old session's cost"
    );
    assert_eq!(
        saved["provider_settings"]["openai-responses"]["api_base"],
        env.server.api_base()
    );

    // Back without naming the address or confirming the headers again: both are known.
    p.send("/model openai-responses gpt-back");
    p.wait_for("model is now gpt-back (openai-responses)").await;
    p.send("last prompt");
    p.wait_for("three").await;
    p.finish().await;
    let sent = env.server.requests()[3].json();
    assert_eq!(sent["model"], "gpt-back");
    assert!(sent["input"].is_array(), "{sent}");
    assert!(!p.text().contains("SECRET"));
}

/// A fresh session would not have the edit.
#[tokio::test(flavor = "multi_thread")]
async fn a_message_after_an_edit_stays_in_the_cold_session() {
    for restart in [false, true] {
        let env = Env::new(vec![say("one"), say("two")]).await;
        let old = env.cold_session().await;
        let mut cmd = env.command(&["-c"]);
        cmd.env_remove("VISUAL")
            .env("EDITOR", "sed -i.bak 's/old prompt/edited prompt/'");
        let mut p = env.spawn_command(cmd);
        p.wait_for("> ").await;
        p.send("/edit");
        p.wait_for("your next message goes out with it").await;
        if restart {
            p.finish().await;
            p = env.spawn(&["-c"]);
            p.wait_for("> ").await;
        }
        p.send("new prompt");
        p.wait_for("two").await;
        p.finish().await;
        let sent = env.last_request();
        assert!(sent.contains("edited prompt") && sent.contains("new prompt"));
        assert_eq!(env.sessions(), [old]);
    }
}

/// The user asks for a session without the history, edited or not.
#[tokio::test(flavor = "multi_thread")]
async fn fresh_goes_before_a_pending_edit() {
    let env = Env::new(vec![say("one"), say("two")]).await;
    let old = env.cold_session().await;
    let mut cmd = env.command(&["-c"]);
    cmd.env_remove("VISUAL")
        .env("EDITOR", "sed -i.bak 's/old prompt/edited prompt/'");
    let mut p = env.spawn_command(cmd);
    p.wait_for("> ").await;
    p.send("/edit");
    p.wait_for("your next message goes out with it").await;
    p.finish().await;
    let mut p = env.spawn(&["-c", "--fresh"]);
    p.wait_for("> ").await;
    p.send("new prompt");
    p.wait_for("two").await;
    p.finish().await;
    assert!(!env.last_request().contains("edited prompt"));
    env.other_session(&[&old]);
}

/// The cache expires while a process waits for the certificates of the system, which stand for
/// anything that takes long after the session was opened.
#[tokio::test(flavor = "multi_thread")]
async fn a_cache_that_expires_during_the_wait_for_the_certificates_is_cold() {
    let refused = "over the limit";
    let submit = json!({"type": "submit", "id": 1, "text": "new prompt"}).to_string();
    let cases = [
        (vec!["-p", "new prompt", "--on-cold", "fail"], None, refused),
        (vec!["--rpc", "--on-cold", "fail"], Some(submit), refused),
        (
            vec![],
            Some("new prompt".to_string()),
            "continued in a fresh session",
        ),
    ];
    let runs = cases.map(|(args, input, expected)| async move {
        let env = Env::new(vec![say("one"), say("two")]).await;
        let old = env.cold_session().await;
        // On a machine so slow that it is cold before the session is opened, nothing changes.
        let expiry = now() + 8.0;
        let mut meta = meta(&old);
        meta["last_call_ts"] = json!(expiry - 86_400.0);
        std::fs::write(old.join(".state/meta.json"), meta.to_string()).unwrap();

        let pipe = env.root.path().join("certificates");
        let name = std::ffi::CString::new(pipe.to_str().unwrap()).unwrap();
        // SAFETY: a valid path.
        assert_eq!(unsafe { libc::mkfifo(name.as_ptr(), 0o600) }, 0);
        let mut cmd = env.command(&[&["-c"], &args[..]].concat());
        cmd.env("SSL_CERT_FILE", &pipe).env_remove("SSL_CERT_DIR");
        let mut p = env.spawn_command(cmd);
        if let Some(input) = input {
            p.send(&input);
        }
        while now() < expiry + 1.0 {
            tokio::time::sleep(Duration::from_millis(50)).await;
        }
        // Blocks until the process opens it to read, so not on a thread the runtime waits for.
        let pem = include_bytes!("fixtures/test_root.pem");
        std::thread::spawn(move || std::fs::write(pipe, pem));
        p.wait_for(expected).await;
        if expected == refused {
            assert_eq!(env.server.request_count(), 1, "{}", p.text());
            assert_eq!(env.sessions(), [old]);
        } else {
            p.wait_for("two").await;
            assert!(!transcript(&old).contains("new prompt"));
        }
    });
    futures_util::future::join_all(runs).await;
}

fn now() -> f64 {
    let since = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH);
    since.unwrap().as_secs_f64()
}
