//! Generated session titles (`auto_title`), driven through the real binary against the mock server.
#![cfg(unix)]

#[path = "support/mock_server.rs"]
mod mock_server;

use std::io::{Read, Write};
use std::path::PathBuf;
use std::process::{Child, ChildStdin, Command, Stdio};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use mock_server::{MockServer, Reply};
use regex::Regex;
use serde_json::{Value, json};
use tempfile::TempDir;

/// Longer than an idle prompt takes to ask for a title.
const IDLE: Duration = Duration::from_millis(2_500);

/// A reply that costs $1 for each of `input_tokens`.
fn say(input_tokens: u64, text: &str) -> Reply {
    let data = json!({"type": "response.completed", "response": {
        "id": "r", "status": "completed", "model": "gpt-5.4",
        "output": [{"type": "message", "role": "assistant", "status": "completed",
                    "content": [{"type": "output_text", "text": text}]}],
        "usage": {"input_tokens": input_tokens, "output_tokens": 1},
    }});
    Reply::sse_bytes(format!("event: response.completed\ndata: {data}\n\n").as_bytes())
}

struct Env {
    root: TempDir,
    server: MockServer,
}

impl Env {
    /// `extra` goes into the user's `config.json`.
    async fn new(replies: Vec<Reply>, extra: Value) -> Self {
        let env = Self {
            root: TempDir::new().unwrap(),
            server: MockServer::start(replies).await,
        };
        std::fs::create_dir_all(env.path("work")).unwrap();
        std::fs::create_dir_all(env.path("home")).unwrap();
        let work = std::fs::canonicalize(env.path("work")).unwrap();
        let mut cfg = json!({
            "auth": "none",
            "api_base": env.server.api_base(),
            "projects": {work.to_string_lossy(): true},
            "pricing_per_token": {"*": {"input": 1.0, "cached_input": 0.1, "output": 0.0}},
        });
        for (k, v) in extra.as_object().unwrap() {
            cfg[k] = v.clone();
        }
        if cfg["provider"] == "anthropic" {
            cfg["api_base"] = env.server.root().into();
        }
        std::fs::write(env.path("home/config.json"), cfg.to_string()).unwrap();
        env
    }

    fn path(&self, name: &str) -> PathBuf {
        self.root.path().join(name)
    }

    fn spawn(&self, args: &[&str]) -> Process {
        let mut child = Command::new(env!("CARGO_BIN_EXE_barehand"))
            .args(args)
            .current_dir(self.path("work"))
            .env("BAREHAND_HOME", self.path("home"))
            .env("HOME", self.path("user"))
            .env_remove("BAREHAND_SESSION")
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
        std::fs::read_dir(self.path("home/sessions"))
            .map(|r| r.flatten().map(|e| e.path()).collect())
            .unwrap_or_default()
    }

    /// A file of the only session.
    fn read(&self, name: &str) -> String {
        let dirs = self.sessions();
        assert!(dirs.len() <= 1, "{dirs:?}");
        let read = |dir: &PathBuf| std::fs::read_to_string(dir.join(name)).ok();
        dirs.first().and_then(read).unwrap_or_default()
    }

    fn json(&self, name: &str) -> Value {
        serde_json::from_str(&self.read(name)).unwrap()
    }

    /// The logged requests for a title.
    fn asked(&self) -> Vec<Value> {
        self.read("log/journal.jsonl")
            .lines()
            .map(|l| serde_json::from_str::<Value>(l).unwrap())
            .filter(|e| e["kind"] == "title_request")
            .collect()
    }

    async fn wait_for_outcome(&self, outcome: &str) {
        wait_until(
            || !self.asked().is_empty(),
            || self.read("log/journal.jsonl"),
        )
        .await;
        let asked = self.asked();
        assert_eq!(asked.len(), 1);
        assert_eq!(asked[0]["outcome"], outcome, "{asked:?}");
    }

    /// Request `n` as text, without what differs between two runs.
    fn comparable_request(&self, n: usize) -> String {
        let meta = self.json(".state/meta.json");
        let mut text = self.server.requests()[n].json().to_string();
        let root = std::fs::canonicalize(self.root.path()).unwrap();
        for (part, name) in [
            (root.to_str().unwrap(), "ROOT"),
            (self.root.path().to_str().unwrap(), "ROOT"),
            (meta["session_id"].as_str().unwrap(), "ID"),
            (meta["cache_key"].as_str().unwrap(), "KEY"),
        ] {
            text = text.replace(part, name);
        }
        // The end of the meter line, see `meter::status_line`.
        let elapsed = Regex::new(r#"(\[harness\] turn [^"\\]* \| )\d+\.\d min elapsed"#).unwrap();
        assert!(elapsed.is_match(&text), "no elapsed time in {text}");
        elapsed
            .replace_all(&text, "${1}ELAPSED min elapsed")
            .into_owned()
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
async fn by_default_no_title_is_asked_for() {
    let env = Env::new(vec![say(1, "one")], json!({})).await;
    let mut p = env.spawn(&[]);
    p.send("hello");
    p.wait_for("one").await;
    tokio::time::sleep(IDLE).await;
    assert_eq!(p.finish().await, Some(0));
    assert_eq!(env.server.request_count(), 1);
    assert!(!env.read("session.json").contains("title"));
}

#[tokio::test(flavor = "multi_thread")]
async fn a_title_is_asked_for_once_with_a_request_of_its_own() {
    let title = "\x1b[31m\"Greet  the user\"\x1b[0m\nmore";
    let replies = vec![say(10, "one"), say(5, title), say(10, "two")];
    let extra = json!({
        "auto_title": true,
        "request_extra": {"previous_response_id": "r0", "tools": [], "user": "u1"},
    });
    let env = Env::new(replies, extra).await;
    let mut p = env.spawn(&[]);
    p.send("hello there");
    p.wait_for("one").await;
    wait_until(|| env.server.request_count() == 2, || p.text()).await;
    env.wait_for_outcome("written").await;
    assert_eq!(env.json("session.json")["title"], "Greet the user");
    assert_eq!(env.asked()[0]["cost_usd"], 5.0);

    let body = env.server.requests()[1].json();
    assert_eq!(body["input"].as_array().unwrap().len(), 1);
    let sent = "<message>\nhello there\n</message>";
    assert_eq!(body["input"][0]["content"][0]["text"], sent);
    assert_eq!(body["tools"], json!([]));
    assert_eq!(body["reasoning"]["effort"], "low");
    assert_eq!(body["user"], "u1");
    for key in ["prompt_cache_key", "previous_response_id"] {
        assert!(body.get(key).is_none(), "{key}");
    }

    let meta = env.json(".state/meta.json");
    assert_eq!(meta["cost_usd"], 15.0);
    assert_eq!(meta["model_calls"], 2);
    assert_eq!(meta["turn"], 1);
    assert_eq!(meta["last_context_tokens"], 10);
    assert_eq!(meta["usage_complete"], true);
    assert_eq!(meta["usage_pending"], false);
    assert!(!env.read("transcript.json").contains("Greet"));

    p.send("go on");
    p.wait_for("two").await;
    tokio::time::sleep(IDLE).await;
    p.send("/fork");
    wait_until(|| env.sessions().len() == 2, || p.text()).await;
    p.send("/session");
    p.wait_for("\ncache ").await;
    assert_eq!(p.finish().await, Some(0));
    assert_eq!(env.server.request_count(), 3);
    assert!(!p.text().contains("Greet"), "{}", p.text());
    for dir in env.sessions() {
        let raw = std::fs::read_to_string(dir.join("session.json")).unwrap();
        assert!(raw.contains("Greet the user"), "{raw}");
    }
}

/// The next turn sends the same bytes with and without a title, cache markers included.
#[tokio::test(flavor = "multi_thread")]
async fn a_title_does_not_change_the_next_request() {
    for provider in ["openai-responses", "anthropic", "openai-chat"] {
        let mut sent = Vec::new();
        let mut metas = Vec::new();
        for auto_title in [false, true] {
            let reply = |text| match provider {
                "anthropic" => Reply::sse("anthropic_text.sse"),
                "openai-chat" => Reply::sse("chat_text.sse"),
                _ => say(10, text),
            };
            let mut replies = vec![reply("one"), reply("two")];
            if auto_title {
                replies.insert(1, reply("A title"));
            }
            let last = replies.len();
            let extra = json!({"auto_title": auto_title, "provider": provider});
            let env = Env::new(replies, extra).await;
            let mut p = env.spawn(&[]);
            p.send("hello");
            if auto_title {
                env.wait_for_outcome("written").await;
            } else {
                wait_until(|| env.server.request_count() == 1, || p.text()).await;
                wait_until(
                    || {
                        env.read(".state/meta.json")
                            .contains(r#""status": "replied""#)
                    },
                    || env.read(".state/meta.json"),
                )
                .await;
            }
            let meta = env.json(".state/meta.json");
            metas.push(
                [
                    "last_context_tokens",
                    "last_cached_tokens",
                    "cache_anchors",
                    "prefix_changed",
                    "last_call_request",
                ]
                .map(|key| meta[key].clone()),
            );
            p.send("go on");
            wait_until(|| env.server.request_count() == last, || p.text()).await;
            sent.push(env.comparable_request(last - 1));
            assert_eq!(p.finish().await, Some(0));
        }
        assert_eq!(sent[0], sent[1], "{provider}");
        assert_eq!(metas[0], metas[1], "{provider}");
    }
}

#[tokio::test(flavor = "multi_thread")]
async fn a_failed_request_is_logged_and_not_repeated() {
    let replies = vec![say(1, "one"), Reply::status(500, "no"), say(1, "two")];
    let env = Env::new(replies, json!({"auto_title": true})).await;
    let mut p = env.spawn(&[]);
    p.send("hello");
    env.wait_for_outcome("failed").await;
    assert!(env.asked()[0]["error"].as_str().unwrap().contains("500"));
    p.send("go on");
    p.wait_for("two").await;
    tokio::time::sleep(IDLE).await;
    assert_eq!(p.finish().await, Some(0));
    assert_eq!(env.server.request_count(), 3);
    assert!(!p.text().contains("title"), "{}", p.text());
    assert!(!env.read("session.json").contains("title"));
}

#[tokio::test(flavor = "multi_thread")]
async fn a_message_waits_for_the_title() {
    let slow = say(1, "A title").delay(Duration::from_secs(2));
    let replies = vec![say(1, "one"), slow, say(1, "two")];
    let env = Env::new(replies, json!({"auto_title": true})).await;
    let mut p = env.spawn(&[]);
    p.send("hello");
    wait_until(|| env.server.request_count() == 2, || p.text()).await;
    p.send("go on");
    p.wait_for("a title is being written, and your message goes out after it")
        .await;
    p.wait_for("two").await;
    assert_eq!(p.finish().await, Some(0));
    assert_eq!(env.json("session.json")["title"], "A title");
}

#[tokio::test(flavor = "multi_thread")]
async fn titles_count_towards_the_cost_cap() {
    // The first turn has used it up.
    let extra = json!({"auto_title": true, "max_cost_usd": 10.0});
    let env = Env::new(vec![say(10, "one")], extra.clone()).await;
    let mut p = env.spawn(&[]);
    p.send("hello");
    p.wait_for("one").await;
    tokio::time::sleep(IDLE).await;
    assert_eq!(p.finish().await, Some(0));
    assert_eq!(env.server.request_count(), 1);

    // The title uses up the rest.
    let env = Env::new(vec![say(6, "one"), say(6, "A title")], extra).await;
    let mut p = env.spawn(&[]);
    p.send("hello");
    env.wait_for_outcome("written").await;
    p.send("go on");
    p.wait_for("reached max_cost_usd").await;
    assert_eq!(p.finish().await, Some(0));
    assert_eq!(env.server.request_count(), 2);
}

#[tokio::test(flavor = "multi_thread")]
async fn headless_and_rpc_runs_ask_for_no_title() {
    let env = Env::new(vec![say(1, "one")], json!({"auto_title": true})).await;
    let mut p = env.spawn(&["-p", "hello"]);
    assert_eq!(p.finish().await, Some(0));
    assert_eq!(env.server.request_count(), 1);

    let env = Env::new(vec![say(1, "one")], json!({"auto_title": true})).await;
    let mut p = env.spawn(&["--rpc"]);
    p.send(&json!({"type": "submit", "text": "hello"}).to_string());
    p.wait_for("one").await;
    tokio::time::sleep(IDLE).await;
    p.finish().await;
    assert_eq!(env.server.request_count(), 1);
}

#[tokio::test(flavor = "multi_thread")]
async fn ctrl_c_skips_the_title_and_the_next_turn_runs() {
    let slow = say(1, "A title").delay(Duration::from_secs(30));
    let replies = vec![say(1, "one"), slow, say(1, "two")];
    let env = Env::new(replies, json!({"auto_title": true})).await;
    let mut p = env.spawn(&[]);
    p.send("hello");
    wait_until(|| env.server.request_count() == 2, || p.text()).await;
    // SAFETY: the pid is our own live child.
    assert_eq!(unsafe { libc::kill(p.child.id() as i32, libc::SIGINT) }, 0);
    env.wait_for_outcome("cancelled").await;
    let meta = env.json(".state/meta.json");
    // It may be billed.
    assert_eq!(meta["usage_complete"], false);
    assert_eq!(meta["usage_pending"], false);
    p.send("go on");
    p.wait_for("two").await;
    assert_eq!(p.finish().await, Some(0));
    assert_eq!(env.server.request_count(), 3);
    assert!(!env.read("session.json").contains("title"));
}

/// Saving the cost would replace the file that cannot be read, and nobody would be told.
#[tokio::test(flavor = "multi_thread")]
async fn no_title_is_asked_for_when_the_session_cannot_be_read() {
    let env = Env::new(vec![say(1, "one")], json!({"auto_title": true})).await;
    let mut p = env.spawn(&[]);
    p.send("hello");
    wait_until(
        || {
            env.read(".state/meta.json")
                .contains(r#""status": "replied""#)
        },
        || p.text(),
    )
    .await;
    // The title is asked for a second later.
    let path = env.sessions()[0].join(".state/meta.json");
    std::fs::write(&path, "{").unwrap();
    tokio::time::sleep(IDLE).await;
    assert_eq!(env.server.request_count(), 1);
    assert_eq!(std::fs::read_to_string(&path).unwrap(), "{");
    p.send("go on");
    p.wait_for("cannot sync with disk").await;
}

#[tokio::test(flavor = "multi_thread")]
async fn a_fork_asks_for_the_title_its_parent_did_not_get() {
    let replies = vec![
        say(1, "one"),
        Reply::status(500, "no"),
        say(1, "two"),
        say(1, "A title"),
    ];
    let env = Env::new(replies, json!({"auto_title": true})).await;
    let mut p = env.spawn(&[]);
    p.send("hello");
    env.wait_for_outcome("failed").await;
    p.send("/fork");
    wait_until(|| env.sessions().len() == 2, || p.text()).await;
    p.send("go on");
    let titled = || {
        let files = env.sessions().into_iter().map(|d| d.join("session.json"));
        files
            .filter(|f| std::fs::read_to_string(f).is_ok_and(|s| s.contains("A title")))
            .count()
    };
    wait_until(|| titled() == 1, || p.text()).await;
    assert_eq!(p.finish().await, Some(0));
    assert_eq!(env.server.request_count(), 4);
}
