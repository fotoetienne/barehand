//! Phase 7: compaction and progress reminders, against the mock Responses server.

#[path = "support/mock_server.rs"]
mod mock_server;

use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, OnceLock};
use std::time::{Duration, Instant};

use barehand::agent::{Agent, HeadlessOutcome, MessageQueue};
use barehand::config::{Config, PricingRate, PromptOverride, ProviderKind, SessionStatus};
use barehand::events::AgentEvent;
use barehand::extensions::compaction::CompactionOutcome;
use mock_server::{MockServer, Reply};
use serde_json::{Value, json};
use tempfile::TempDir;

const SUMMARY: &str = "SUMMARY-OF-THE-WORK";
const MARKER: &str = "the older part of this conversation was replaced with a summary";
const OVERFLOW: &str =
    r#"{"error":{"code":"context_length_exceeded","message":"maximum context length exceeded"}}"#;

fn completed(output: Value) -> Reply {
    completed_with(100, output)
}

fn completed_with(input_tokens: u64, output: Value) -> Reply {
    let data = json!({"type": "response.completed", "response": {
        "id": "r", "status": "completed", "model": "gpt-5.4", "output": output,
        "usage": {"input_tokens": input_tokens, "output_tokens": 10},
    }});
    Reply::sse_bytes(format!("event: response.completed\ndata: {data}\n\n").as_bytes())
}

fn say(text: &str) -> Reply {
    completed(
        json!([{"type": "message", "role": "assistant", "status": "completed",
                      "content": [{"type": "output_text", "text": text}]}]),
    )
}

/// Has the model run a command whose output is about 2,000 tokens long.
fn long_output(call_id: &str) -> Reply {
    let args = json!({"command": format!("echo {call_id}; printf '%08000d' 0")}).to_string();
    completed(json!([
        {"type": "reasoning", "id": format!("rs_{call_id}"), "summary": []},
        {"type": "function_call", "status": "completed", "call_id": call_id, "name": "bash",
         "arguments": args},
    ]))
}

fn overflow() -> Reply {
    Reply::status(400, OVERFLOW)
}

struct Env {
    root: TempDir,
    server: MockServer,
}

impl Env {
    async fn new(replies: Vec<Reply>) -> Self {
        Self {
            root: TempDir::new().unwrap(),
            server: MockServer::start(replies).await,
        }
    }

    /// Automatic compaction is on, and the end of the history that stays is short.
    fn cfg(&self, threshold: Option<u64>) -> Config {
        let work = self.root.path().join("work");
        std::fs::create_dir_all(&work).unwrap();
        let mut c = Config::defaults(false);
        c.api_base = Some(self.server.api_base());
        c.auth = "none".into();
        c.workdir = work;
        c.request_max_retries = 0;
        c.stream_max_retries = 0;
        c.unbounded_connection_retries = false;
        c.compaction.enabled = true;
        c.compaction.threshold_tokens = threshold;
        c.compaction.keep_recent_tokens = Some(500);
        c
    }

    fn agent(&self, cfg: Config) -> Agent {
        Agent::create(self.root.path().join("sessions"), cfg)
            .barehand_home(self.root.path().join("home"))
            .task("do the task")
            .build()
            .unwrap()
    }

    /// A session that is over, with three long outputs, made without compaction.
    async fn finished(&self) -> Agent {
        let mut cfg = self.cfg(None);
        cfg.compaction.enabled = false;
        let mut agent = self.agent(cfg);
        assert_eq!(
            agent.run_headless().await.unwrap().status,
            SessionStatus::Done
        );
        agent
    }

    /// The input of request `n` as text.
    fn input(&self, n: usize) -> String {
        self.server.requests()[n].json()["input"].to_string()
    }

    /// Waits until the server has request `n`.
    async fn wait_for_request(&self, n: usize) {
        let deadline = Instant::now() + Duration::from_secs(30);
        while self.server.request_count() <= n {
            assert!(Instant::now() < deadline, "no request {n}");
            tokio::time::sleep(Duration::from_millis(5)).await;
        }
    }
}

/// What [`Env::finished`] needs.
fn session() -> Vec<Reply> {
    vec![
        long_output("c1"),
        long_output("c2"),
        long_output("c3"),
        say("done"),
    ]
}

fn session_and(more: Vec<Reply>) -> Vec<Reply> {
    [session(), more].concat()
}

async fn run(env: &Env, cfg: Config) -> (HeadlessOutcome, Agent) {
    let mut agent = env.agent(cfg);
    let outcome = agent.run_headless().await.unwrap();
    (outcome, agent)
}

fn disk_items(path: &Path) -> Vec<Value> {
    let v: Value = serde_json::from_slice(&std::fs::read(path).unwrap()).unwrap();
    v["items"].as_array().unwrap().clone()
}

fn transcript(agent: &Agent) -> PathBuf {
    agent.session().dir.join("transcript.json")
}

fn last_good(agent: &Agent) -> Vec<Value> {
    disk_items(&agent.session().dir.join(".state/transcript.last_good.json"))
}

fn archives(agent: &Agent) -> Vec<PathBuf> {
    let mut found: Vec<PathBuf> = std::fs::read_dir(agent.session().dir.join("log/outputs"))
        .unwrap()
        .map(|e| e.unwrap().path())
        .filter(|p| p.to_string_lossy().contains("compaction-"))
        .collect();
    found.sort();
    found
}

/// The journaled compactions as `(trigger, outcome)`.
fn compactions(agent: &Agent) -> Vec<(String, String)> {
    std::fs::read_to_string(agent.session().dir.join("log/journal.jsonl"))
        .unwrap()
        .lines()
        .map(|l| serde_json::from_str::<Value>(l).unwrap())
        .filter(|e| e["kind"] == "compaction")
        .map(|e| {
            let text = |key: &str| e[key].as_str().unwrap().to_string();
            (text("trigger"), text("outcome"))
        })
        .collect()
}

fn pair(trigger: &str, outcome: &str) -> (String, String) {
    (trigger.to_string(), outcome.to_string())
}

fn flat(items: &[Value]) -> String {
    serde_json::to_string(items).unwrap()
}

/// Every token costs one dollar.
fn priced(mut cfg: Config, max: f64) -> Config {
    cfg.pricing_per_token.insert(
        "*".into(),
        PricingRate {
            input: 1.0,
            cached_input: 1.0,
            cache_write: None,
            cache_write_1h: None,
            output: 1.0,
            long: None,
            long_above: None,
        },
    );
    cfg.max_cost_usd = Some(max);
    cfg
}

#[tokio::test]
async fn a_context_over_the_threshold_is_compacted_before_the_next_request() {
    let env = Env::new(vec![
        long_output("c1"),
        long_output("c2"),
        say(SUMMARY),
        say("all done"),
    ])
    .await;
    let (out, agent) = run(&env, env.cfg(Some(1_500))).await;
    assert_eq!(out.status, SessionStatus::Done);
    assert_eq!(out.summary, "all done");
    assert_eq!(env.server.request_count(), 4);
    assert_eq!(compactions(&agent), [pair("threshold", "compacted")]);

    // The request for the summary is one of its own, without tools.
    let request = env.server.requests()[2].json();
    assert!(request.get("tools").is_none_or(|t| t == &json!([])));
    assert_eq!(request["input"].as_array().unwrap().len(), 1);
    assert!(env.input(2).contains("echo c1"));

    // The first message and the last tool call stay, and the rest is in the summary.
    let next = env.input(3);
    for part in ["do the task", MARKER, SUMMARY, "echo c2"] {
        assert!(next.contains(part), "no {part}");
    }
    assert!(!next.contains("echo c1"));
    assert!(next.len() < env.input(1).len() + 2_000);

    // The archive has the history as it was.
    let [archive] = &archives(&agent)[..] else {
        panic!("{:?}", archives(&agent));
    };
    let archived = flat(&disk_items(archive));
    assert!(archived.contains("echo c1") && archived.contains("echo c2"));
    assert!(!archived.contains(SUMMARY));
    assert!(next.contains(archive.to_str().unwrap()));

    // The API accepted the shorter history. The summary counts as a call, not as a turn.
    assert!(!agent.meta().transcript_edit_pending);
    assert!(flat(&last_good(&agent)).contains(SUMMARY));
    assert_eq!(disk_items(&transcript(&agent)), agent.items());
    assert_eq!(agent.meta().model_calls, 4);
    assert_eq!(agent.meta().turn, 3);
    assert_eq!(agent.meta().input_tokens, 400);
}

/// The prompt alone takes about 10,000 of the 12,000 tokens, and compaction cannot shrink it.
#[tokio::test]
async fn a_large_prompt_does_not_make_every_turn_compact() {
    let run = |id: &str, tokens: u64, command: &str| {
        let args = json!({"command": command}).to_string();
        let call = json!([{"type": "function_call", "status": "completed", "call_id": id,
                           "name": "bash", "arguments": args}]);
        completed_with(tokens, call)
    };
    let long = "printf '%08000d' 0";
    let env = Env::new(vec![
        run("c1", 10_300, long),
        run("c2", 12_400, long),
        say(SUMMARY),
        // Over the limit again right away, and there is something to compact.
        run("c3", 12_600, "printf '%02400d' 0"),
        completed_with(
            13_300,
            json!([{"type": "message", "role": "assistant", "status": "completed",
                    "content": [{"type": "output_text", "text": "all done"}]}]),
        ),
    ])
    .await;
    let mut agent = Agent::create(env.root.path().join("sessions"), env.cfg(Some(12_000)))
        .barehand_home(env.root.path().join("home"))
        .prompt_override(PromptOverride::Replace("p ".repeat(20_000)))
        .task("do the task")
        .build()
        .unwrap();
    assert_eq!(agent.run_headless().await.unwrap().summary, "all done");
    assert_eq!(compactions(&agent), [pair("threshold", "compacted")]);
    let journal = std::fs::read_to_string(agent.session().dir.join("log/journal.jsonl")).unwrap();
    let entry = journal
        .lines()
        .map(|l| serde_json::from_str::<Value>(l).unwrap())
        .find(|e| e["kind"] == "compaction")
        .unwrap();
    // The real size is about 12,400.
    let after = entry["tokens_after"].as_u64().unwrap();
    assert!((11_500..13_500).contains(&after), "{entry}");
}

#[tokio::test]
async fn an_automatic_compaction_says_when_it_starts() {
    for (threshold, replies) in [
        (Some(1_500), vec![say(SUMMARY)]),
        (None, vec![overflow(), say(SUMMARY)]),
    ] {
        let mut all = vec![long_output("c1"), long_output("c2")];
        all.extend(replies);
        all.push(say("all done"));
        let env = Env::new(all).await;
        let seen = Arc::new(Mutex::new(Vec::new()));
        let events = seen.clone();
        let mut agent = Agent::create(env.root.path().join("sessions"), env.cfg(threshold))
            .barehand_home(env.root.path().join("home"))
            .task("do the task")
            .on_event(move |event| {
                if let AgentEvent::Recovery { action, .. } = event {
                    events.lock().unwrap().push(action);
                }
            })
            .build()
            .unwrap();
        agent.run_headless().await.unwrap();
        assert_eq!(*seen.lock().unwrap(), ["compact_start", "compact"]);
    }
}

#[tokio::test]
async fn a_chat_history_is_compacted() {
    let reply = |message: Value, finish: &str| {
        Reply::json(&json!({
            "model": "gpt-5.4",
            "choices": [{"index": 0, "message": message, "finish_reason": finish}],
            "usage": {"prompt_tokens": 100, "completion_tokens": 10, "total_tokens": 110},
        }))
    };
    let call = |id: &str| {
        let args = json!({"command": format!("echo {id}; printf '%08000d' 0")}).to_string();
        let calls = json!([{"id": id, "type": "function",
                            "function": {"name": "bash", "arguments": args}}]);
        reply(
            json!({"role": "assistant", "content": null, "tool_calls": calls}),
            "tool_calls",
        )
    };
    let text = |text: &str| reply(json!({"role": "assistant", "content": text}), "stop");
    let env = Env::new(vec![
        call("c1"),
        call("c2"),
        text(SUMMARY),
        text("all done"),
    ])
    .await;
    let mut cfg = env.cfg(Some(1_500));
    cfg.provider = ProviderKind::OpenaiChat;
    let (out, agent) = run(&env, cfg).await;
    assert_eq!(out.summary, "all done");
    assert_eq!(compactions(&agent), [pair("threshold", "compacted")]);

    let summary = env.server.requests()[2].json();
    assert!(summary.get("tools").is_none_or(|t| t == &json!([])));
    assert!(summary["messages"].to_string().contains("echo c1"));

    let next = env.server.requests()[3].json();
    let roles: Vec<&str> = next["messages"]
        .as_array()
        .unwrap()
        .iter()
        .map(|m| m["role"].as_str().unwrap())
        .filter(|role| *role != "system")
        .collect();
    // The task and the summary, then the last call with its result and the status line.
    assert_eq!(roles, ["user", "user", "assistant", "tool", "user"]);
    let next = next["messages"].to_string();
    assert!(next.contains(SUMMARY) && next.contains("echo c2") && !next.contains("echo c1"));
    assert!(!agent.meta().transcript_edit_pending);
}

#[tokio::test]
async fn the_context_window_gives_a_limit_too() {
    let replies = vec![
        long_output("c1"),
        long_output("c2"),
        say(SUMMARY),
        say("all done"),
    ];
    let env = Env::new(replies).await;
    let mut cfg = env.cfg(Some(1_000_000));
    cfg.context_window = Some(3_000);
    cfg.compaction.reserve_tokens = Some(1_500);
    let (_, agent) = run(&env, cfg).await;
    assert_eq!(compactions(&agent), [pair("threshold", "compacted")]);
}

#[tokio::test]
async fn nothing_is_compacted_while_it_is_off() {
    let env = Env::new(session()).await;
    let mut cfg = env.cfg(Some(1));
    cfg.compaction.enabled = false;
    let (out, agent) = run(&env, cfg).await;
    assert_eq!(out.status, SessionStatus::Done);
    assert_eq!(env.server.request_count(), 4);
    assert!(compactions(&agent).is_empty());
    // Each request extends the one before.
    for n in 1..4 {
        let (old, new) = (env.input(n - 1), env.input(n));
        assert!(new.starts_with(old.strip_suffix(']').unwrap()), "{n}");
    }

    let env = Env::new(vec![long_output("c1"), long_output("c2"), overflow()]).await;
    let mut cfg = env.cfg(None);
    cfg.compaction.enabled = false;
    let (out, agent) = run(&env, cfg).await;
    assert_eq!(out.status, SessionStatus::ContextFull);
    assert_eq!(env.server.request_count(), 3);
    assert!(compactions(&agent).is_empty());
}

#[tokio::test]
async fn an_overflow_is_compacted_and_the_turn_goes_on() {
    let env = Env::new(vec![
        long_output("c1"),
        long_output("c2"),
        overflow(),
        say(SUMMARY),
        say("all done"),
    ])
    .await;
    // No limit is known.
    let (out, agent) = run(&env, env.cfg(None)).await;
    assert_eq!(out.status, SessionStatus::Done);
    assert_eq!(compactions(&agent), [pair("overflow", "compacted")]);
    let next = env.input(4);
    assert!(next.contains(SUMMARY) && !next.contains("echo c1"));
    // The retry is part of the same turn.
    assert_eq!(agent.meta().turn, 3);
}

#[tokio::test]
async fn a_turn_compacts_once_and_then_stops_with_context_full() {
    let env = Env::new(vec![
        long_output("c1"),
        long_output("c2"),
        overflow(),
        say(SUMMARY),
        overflow(),
    ])
    .await;
    let (out, agent) = run(&env, env.cfg(None)).await;
    assert_eq!(out.status, SessionStatus::ContextFull);
    assert_eq!(env.server.request_count(), 5);
    assert_eq!(compactions(&agent).len(), 1);
    // The shorter history stays, still to be accepted.
    assert!(agent.meta().transcript_edit_pending);
    assert!(flat(&disk_items(&transcript(&agent))).contains(SUMMARY));
    assert!(!flat(&last_good(&agent)).contains(SUMMARY));
}

#[tokio::test]
async fn a_summary_that_is_too_long_is_rejected() {
    let long = "long ".repeat(4_000);
    // Over the threshold the turn goes on with the history as it is, and later turns do not pay
    // for another try right away.
    let env = Env::new(vec![
        long_output("c1"),
        long_output("c2"),
        say(&long),
        // Still over the threshold.
        completed_with(
            2_100,
            json!([{"type": "function_call", "status": "completed", "call_id": "c3",
                          "name": "bash", "arguments": "{\"command\":\"true\"}"}]),
        ),
        say("all done"),
    ])
    .await;
    let (out, agent) = run(&env, env.cfg(Some(1_500))).await;
    assert_eq!(out.summary, "all done");
    assert_eq!(env.server.request_count(), 5);
    assert_eq!(compactions(&agent), [pair("threshold", "failed")]);
    assert!(env.input(4).contains("echo c1"));
    assert!(!flat(agent.items()).contains("long long"));
    assert!(archives(&agent).is_empty());

    // After an overflow nothing else is left to try.
    let env = Env::new(vec![
        long_output("c1"),
        long_output("c2"),
        overflow(),
        say(&long),
    ])
    .await;
    let (out, agent) = run(&env, env.cfg(None)).await;
    assert_eq!(out.status, SessionStatus::ContextFull);
    assert!(out.summary.contains("not smaller"), "{}", out.summary);
    assert!(!agent.meta().transcript_edit_pending);
    assert!(flat(agent.items()).contains("echo c1"));
}

#[tokio::test]
async fn a_failed_request_for_a_summary_leaves_the_history_alone() {
    let env = Env::new(vec![
        long_output("c1"),
        long_output("c2"),
        Reply::status(400, "no"),
        say("all done"),
    ])
    .await;
    let (out, agent) = run(&env, env.cfg(Some(1_500))).await;
    assert_eq!(out.summary, "all done");
    assert_eq!(compactions(&agent), [pair("threshold", "failed")]);
    assert!(env.input(3).contains("echo c1"));
}

/// Adds a message to `transcript.json`, as another program would, once the server has request `n`.
async fn edit_during(env: &Env, n: usize, path: &Path) {
    env.wait_for_request(n).await;
    let mut items = disk_items(path);
    items.push(json!({"type": "message", "role": "user",
                      "content": [{"type": "input_text", "text": "EDITED-MEANWHILE"}]}));
    std::fs::write(path, json!({"items": items}).to_string()).unwrap();
}

#[tokio::test]
async fn an_edit_during_the_summary_wins() {
    let summary = || say(SUMMARY).delay(Duration::from_millis(600));
    // Over the threshold, after an overflow, and on demand.
    let replies = vec![
        long_output("c1"),
        long_output("c2"),
        summary(),
        say("all done"),
    ];
    let env = Env::new(replies).await;
    let mut agent = env.agent(env.cfg(Some(1_500)));
    let path = transcript(&agent);
    let (out, ()) = tokio::join!(agent.run_headless(), edit_during(&env, 2, &path));
    assert_eq!(out.unwrap().summary, "all done");
    assert_eq!(compactions(&agent), [pair("threshold", "edit_won")]);
    let next = env.input(3);
    assert!(next.contains("EDITED-MEANWHILE") && next.contains("echo c1"));
    assert!(!next.contains(SUMMARY));
    assert!(archives(&agent).is_empty());

    let env = Env::new(vec![
        long_output("c1"),
        long_output("c2"),
        overflow(),
        summary(),
        say("all done"),
    ])
    .await;
    let mut agent = env.agent(env.cfg(None));
    let path = transcript(&agent);
    let (out, ()) = tokio::join!(agent.run_headless(), edit_during(&env, 3, &path));
    assert_eq!(out.unwrap().summary, "all done");
    assert_eq!(compactions(&agent), [pair("overflow", "edit_won")]);
    assert!(env.input(4).contains("EDITED-MEANWHILE"));

    let env = Env::new(session_and(vec![summary()])).await;
    let mut agent = env.finished().await;
    let path = transcript(&agent);
    let (outcome, ()) = tokio::join!(agent.compact(), edit_during(&env, 4, &path));
    assert_eq!(outcome.unwrap(), CompactionOutcome::EditWon);
    assert!(agent.meta().transcript_edit_pending);
    let saved = flat(&disk_items(&path));
    assert!(saved.contains("EDITED-MEANWHILE") && !saved.contains(SUMMARY));
}

#[tokio::test]
async fn an_edit_during_a_summary_that_fails_wins_too() {
    let cut_off = || {
        let data = json!({"type": "response.incomplete", "response": {
            "id": "r", "status": "incomplete", "model": "gpt-5.4",
            "incomplete_details": {"reason": "max_output_tokens"},
            "output": [{"type": "message", "role": "assistant", "status": "incomplete",
                        "content": [{"type": "output_text", "text": "SUMM"}]}],
            "usage": {"input_tokens": 100, "output_tokens": 10},
        }});
        Reply::sse_bytes(format!("event: response.incomplete\ndata: {data}\n\n").as_bytes())
            .delay(Duration::from_millis(600))
    };
    let failed = || Reply::status(400, "no").delay(Duration::from_millis(600));
    for summary in [cut_off(), failed()] {
        let env = Env::new(vec![
            long_output("c1"),
            long_output("c2"),
            summary.clone(),
            say("all done"),
        ])
        .await;
        let mut agent = env.agent(env.cfg(Some(1_500)));
        let path = transcript(&agent);
        let (out, ()) = tokio::join!(agent.run_headless(), edit_during(&env, 2, &path));
        assert_eq!(out.unwrap().summary, "all done");
        assert_eq!(compactions(&agent), [pair("threshold", "edit_won")]);
        assert!(env.input(3).contains("EDITED-MEANWHILE"));

        // The edit may be what makes the context fit.
        let env = Env::new(vec![
            long_output("c1"),
            long_output("c2"),
            overflow(),
            summary,
            say("all done"),
        ])
        .await;
        let mut agent = env.agent(env.cfg(None));
        let path = transcript(&agent);
        let (out, ()) = tokio::join!(agent.run_headless(), edit_during(&env, 3, &path));
        assert_eq!(out.unwrap().summary, "all done");
        assert_eq!(compactions(&agent), [pair("overflow", "edit_won")]);
        assert!(env.input(4).contains("EDITED-MEANWHILE"));
    }

    // The summary reaches the cost limit, so the turn ends, and the edit is still there.
    let env = Env::new(vec![long_output("c1"), long_output("c2"), cut_off()]).await;
    let mut agent = env.agent(priced(env.cfg(Some(1_500)), 330.0));
    let path = transcript(&agent);
    let (out, ()) = tokio::join!(agent.run_headless(), edit_during(&env, 2, &path));
    assert_eq!(out.unwrap().status, SessionStatus::StoppedMaxCost);
    assert!(flat(&disk_items(&path)).contains("EDITED-MEANWHILE"));
}

#[tokio::test]
async fn a_summary_leaves_room_in_a_small_window() {
    let output = async |window: Option<u64>| {
        let env = Env::new(session_and(vec![say(SUMMARY)])).await;
        let mut cfg = env.cfg(None);
        cfg.compaction.enabled = false;
        cfg.context_window = window;
        let mut agent = env.agent(cfg);
        agent.run_headless().await.unwrap();
        agent.compact().await.unwrap();
        env.server.requests()[4].json()["max_output_tokens"].clone()
    };
    assert_eq!(output(None).await, 16_384);
    assert_eq!(output(Some(200_000)).await, 16_384);
    assert_eq!(output(Some(8_000)).await, 4_000);
}

/// The history has an edit that no request had yet, too.
#[tokio::test]
async fn an_anthropic_history_is_compacted_without_the_thinking_that_no_longer_fits() {
    let env = Env::new(vec![
        Reply::sse("anthropic_text.sse"),
        Reply::sse("anthropic_text.sse"),
    ])
    .await;
    let mut cfg = env.cfg(None);
    cfg.provider = ProviderKind::Anthropic;
    cfg.model = Some("claude-opus-5-6".into());
    cfg.api_base = Some(env.server.root());
    let mut agent = env.agent(cfg);
    let user = |text: &str| json!({"role": "user", "content": [{"type": "text", "text": text}]});
    let mut items = vec![user("ORIGINAL TASK")];
    for n in 1..4 {
        let id = format!("tu_{n}");
        items.push(json!({"role": "assistant", "content": [
            {"type": "thinking", "thinking": "plan", "signature": format!("SIG_{n}")},
            {"type": "tool_use", "id": id, "name": "bash",
             "input": {"command": format!("echo c{n}")}},
        ]}));
        items.push(json!({"role": "user", "content": [
            {"type": "tool_result", "tool_use_id": id, "content": "0".repeat(8_000)},
        ]}));
    }
    std::fs::write(transcript(&agent), json!({"items": items}).to_string()).unwrap();

    let CompactionOutcome::Compacted(done) = agent.compact().await.unwrap() else {
        panic!("not compacted");
    };
    assert!(flat(&disk_items(&done.archive)).contains("SIG_3"));
    assert!(agent.meta().transcript_edit_pending);
    let kept = flat(agent.items());
    for part in ["ORIGINAL TASK", MARKER, "echo c3", "tool_result"] {
        assert!(kept.contains(part), "no {part}");
    }
    assert!(!kept.contains("SIG_") && !kept.contains("echo c1"));

    agent.submit_user_message("go on").unwrap();
    agent.run_turn(true).await.unwrap();
    assert_eq!(env.server.request_count(), 2);
    assert!(!agent.meta().transcript_edit_pending);
}

#[tokio::test]
async fn an_unusable_edit_during_the_summary_stays() {
    let summary = say(SUMMARY).delay(Duration::from_millis(600));
    let env = Env::new(session_and(vec![summary])).await;
    let mut agent = env.finished().await;
    let before = agent.items().to_vec();
    let path = transcript(&agent);
    let (outcome, ()) = tokio::join!(agent.compact(), async {
        env.wait_for_request(4).await;
        std::fs::write(&path, "{broken").unwrap();
    });
    assert!(matches!(outcome.unwrap(), CompactionOutcome::Failed(_)));
    assert_eq!(std::fs::read_to_string(&path).unwrap(), "{broken");
    assert_eq!(agent.items(), before);
    // It does not ask again while the file is like that.
    assert!(matches!(
        agent.compact().await.unwrap(),
        CompactionOutcome::Failed(_)
    ));
    assert_eq!(env.server.request_count(), 5);
}

#[tokio::test]
async fn cancelling_the_summary_leaves_the_history_alone() {
    let env = Env::new(vec![
        long_output("c1"),
        long_output("c2"),
        say(SUMMARY).hang_after_frames(0),
    ])
    .await;
    let mut agent = env.agent(env.cfg(Some(1_500)));
    let cancel = agent.cancel_token();
    let (out, ()) = tokio::join!(agent.run_headless(), async {
        env.wait_for_request(2).await;
        cancel.cancel();
    });
    assert_eq!(out.unwrap().status, SessionStatus::Interrupted);
    assert_eq!(compactions(&agent), [pair("threshold", "cancelled")]);
    assert_eq!(env.server.request_count(), 3);
    let saved = flat(&disk_items(&transcript(&agent)));
    assert!(saved.contains("echo c1") && !saved.contains(MARKER));
    // What the cancelled request cost is not known.
    assert!(!agent.meta().usage_complete);

    let env = Env::new(session_and(vec![say(SUMMARY).hang_after_frames(0)])).await;
    let mut agent = env.finished().await;
    let before = std::fs::read(transcript(&agent)).unwrap();
    let cancel = agent.cancel_token();
    let (outcome, ()) = tokio::join!(agent.compact(), async {
        env.wait_for_request(4).await;
        cancel.cancel();
    });
    assert_eq!(outcome.unwrap(), CompactionOutcome::Cancelled);
    assert_eq!(std::fs::read(transcript(&agent)).unwrap(), before);
    assert!(!agent.meta().transcript_edit_pending);
}

#[tokio::test]
async fn a_summary_counts_toward_the_cost_limit() {
    // A call costs $110, so the summary, the third one, reaches the limit.
    let env = Env::new(vec![
        long_output("c1"),
        long_output("c2"),
        say(SUMMARY),
        say("too much"),
    ])
    .await;
    let (out, agent) = run(&env, priced(env.cfg(Some(1_500)), 330.0)).await;
    assert_eq!(out.status, SessionStatus::StoppedMaxCost);
    assert_eq!(env.server.request_count(), 3);
    assert!((agent.meta().cost_usd - 330.0).abs() < 1e-9);
    // It is paid for, so it is kept.
    assert!(flat(&disk_items(&transcript(&agent))).contains(SUMMARY));

    let env = Env::new(vec![
        long_output("c1"),
        long_output("c2"),
        overflow(),
        say(SUMMARY),
        say("too much"),
    ])
    .await;
    let (out, _) = run(&env, priced(env.cfg(None), 330.0)).await;
    assert_eq!(out.status, SessionStatus::StoppedMaxCost);
    assert_eq!(env.server.request_count(), 4);

    // At the limit, no summary is asked for.
    let env = Env::new(session()).await;
    let mut agent = env.agent(priced(env.cfg(None), 440.0));
    agent.run_headless().await.unwrap();
    assert!(matches!(
        agent.compact().await.unwrap(),
        CompactionOutcome::CostLimit(_)
    ));
    assert_eq!(env.server.request_count(), 4);
}

#[tokio::test]
async fn a_session_is_compacted_on_demand_also_when_it_is_off() {
    let env = Env::new(session_and(vec![say(SUMMARY), say("hello again")])).await;
    let mut agent = env.finished().await;
    let before = agent.items().to_vec();
    let CompactionOutcome::Compacted(done) = agent.compact().await.unwrap() else {
        panic!("not compacted");
    };
    assert!(done.tokens_after < done.tokens_before, "{done:?}");
    assert_eq!(done.items_before, before.len());
    assert_eq!(done.items_after, agent.items().len());
    assert_eq!(disk_items(&done.archive), before);
    assert_eq!(agent.items()[0], before[0]);
    assert_eq!(agent.items().last(), before.last());
    let (dir, items) = (agent.session().dir.clone(), agent.items().to_vec());
    drop(agent);

    // It lasts, and the next request goes out with it.
    let mut cfg = env.cfg(None);
    cfg.compaction.enabled = false;
    let mut agent = Agent::open(&dir)
        .barehand_home(env.root.path().join("home"))
        .config(cfg)
        .task("next task")
        .build()
        .unwrap();
    assert_eq!(agent.run_headless().await.unwrap().summary, "hello again");
    let next = env.input(5);
    assert!(next.contains(SUMMARY) && next.contains("next task"));
    assert!(agent.items().starts_with(&items));
    assert!(!agent.meta().transcript_edit_pending);
}

#[tokio::test]
async fn a_second_compaction_has_the_summary_of_the_first() {
    let env = Env::new(session_and(vec![
        say(SUMMARY),
        long_output("c4"),
        long_output("c5"),
        say("done"),
        say("SECOND-SUMMARY"),
    ]))
    .await;
    let mut agent = env.finished().await;
    agent.compact().await.unwrap();
    // Nothing was said since.
    assert_eq!(
        agent.compact().await.unwrap(),
        CompactionOutcome::NothingToCompact
    );
    assert_eq!(env.server.request_count(), 5);

    agent.submit_user_message("go on").unwrap();
    agent.run_turn(true).await.unwrap();
    agent.compact().await.unwrap();
    assert!(env.input(8).contains(SUMMARY));
    let items = flat(agent.items());
    assert!(items.contains("SECOND-SUMMARY") && !items.contains(SUMMARY));
    assert_eq!(items.matches(MARKER).count(), 1);
    assert_eq!(archives(&agent).len(), 2);
}

#[tokio::test]
async fn a_compacted_history_that_the_api_rejects_is_rolled_back() {
    let rejected = Reply::status(
        400,
        r#"{"error":{"message":"input[1] is invalid","param":"input[1].content"}}"#,
    );
    let env = Env::new(vec![
        long_output("c1"),
        long_output("c2"),
        overflow(),
        say(SUMMARY),
        rejected,
        say("all done"),
    ])
    .await;
    let (out, agent) = run(&env, env.cfg(None)).await;
    assert_eq!(out.summary, "all done");
    // Also the output that no request had when it was compacted.
    let next = env.input(5);
    assert!(next.contains("echo c1") && next.contains("echo c2"));
    assert!(!next.contains(MARKER));
    // The model did not make that change.
    assert!(next.contains("rejected the transcript with the summary"));
    assert!(!agent.meta().transcript_edit_pending);
}

/// The user edits an accepted message and compacts. The API does not like the compacted history.
#[tokio::test]
async fn a_rejected_compaction_keeps_the_edit_from_before() {
    let rejected = Reply::status(
        400,
        r#"{"error":{"message":"input[1] is invalid","param":"input[1].content"}}"#,
    );
    let env = Env::new(session_and(vec![say(SUMMARY), rejected, say("all done")])).await;
    let mut agent = env.finished().await;
    let path = transcript(&agent);
    let edited = std::fs::read_to_string(&path)
        .unwrap()
        .replace("do the task", "do the EDITED task");
    std::fs::write(&path, edited).unwrap();
    agent.compact().await.unwrap();
    assert!(!flat(agent.items()).contains("echo c1"));

    agent.submit_user_message("go on").unwrap();
    agent.run_turn(true).await.unwrap();
    let next = env.input(6);
    for part in ["do the EDITED task", "echo c1", "echo c3", "go on"] {
        assert!(next.contains(part), "no {part}");
    }
    assert!(!next.contains(MARKER));
    assert!(next.contains("rejected the transcript with the summary"));
    assert!(!agent.meta().transcript_edit_pending);
}

#[tokio::test]
async fn a_failed_summary_after_an_overflow_respects_the_cost_limit() {
    let long = "long ".repeat(4_000);
    let env = Env::new(vec![
        long_output("c1"),
        long_output("c2"),
        overflow(),
        say(&long),
    ])
    .await;
    let (out, agent) = run(&env, priced(env.cfg(None), 330.0)).await;
    assert_eq!(compactions(&agent), [pair("overflow", "failed")]);
    assert_eq!(out.status, SessionStatus::StoppedMaxCost, "{}", out.summary);
}

/// One long message is all there is between the first one and the end that stays.
#[tokio::test]
async fn a_single_long_item_is_compacted() {
    let env = Env::new(vec![say(SUMMARY)]).await;
    let mut agent = env.agent(env.cfg(None));
    let message = |role: &str, kind: &str, text: &str| json!({"type": "message", "role": role, "content": [{"type": kind, "text": text}]});
    let long = "word ".repeat(4_000);
    let items = [
        message("user", "input_text", "do the task"),
        message("assistant", "output_text", &long),
        message("user", "input_text", &"and now ".repeat(300)),
        message("assistant", "output_text", "short"),
    ];
    std::fs::write(transcript(&agent), json!({"items": items}).to_string()).unwrap();
    let outcome = agent.compact().await.unwrap();
    assert!(
        matches!(outcome, CompactionOutcome::Compacted(_)),
        "{outcome:?}"
    );
    assert_eq!(agent.items().len(), 4);
    let text = flat(agent.items());
    assert!(text.contains(SUMMARY) && !text.contains("word word") && text.contains("and now"));

    // A summary alone is not summarized again.
    assert_eq!(
        agent.compact().await.unwrap(),
        CompactionOutcome::NothingToCompact
    );
    assert_eq!(env.server.request_count(), 1);
}

#[tokio::test]
async fn a_summary_is_reported_as_usage() {
    for summary in [say(SUMMARY), say("")] {
        let env = Env::new(vec![
            long_output("c1"),
            long_output("c2"),
            summary,
            say("all done"),
        ])
        .await;
        let seen = Arc::new(Mutex::new(Vec::new()));
        let events = seen.clone();
        let mut agent = Agent::create(env.root.path().join("sessions"), env.cfg(Some(1_500)))
            .barehand_home(env.root.path().join("home"))
            .task("do the task")
            .on_event(move |event| {
                if let AgentEvent::Usage { turn, total, .. } = event {
                    events.lock().unwrap().push((turn, total.model_calls));
                }
            })
            .build()
            .unwrap();
        agent.run_headless().await.unwrap();
        // The summary, the third call, belongs to the third turn.
        assert_eq!(*seen.lock().unwrap(), [(1, 1), (2, 2), (3, 3), (3, 4)]);
    }
}

/// The API counted four times what the harness estimates, and the session was closed since.
#[tokio::test]
async fn a_reopened_session_counts_what_was_added_since_the_last_request() {
    let reply = json!([{"type": "message", "role": "assistant", "status": "completed",
                        "content": [{"type": "output_text", "text": "done"}]}]);
    let env = Env::new(vec![
        long_output("c1"),
        long_output("c2"),
        completed_with(20_000, reply),
        say(SUMMARY),
        say("all done"),
    ])
    .await;
    let cfg = env.cfg(Some(24_000));
    let mut agent = env.agent(cfg.clone());
    agent.run_headless().await.unwrap();
    assert!(compactions(&agent).is_empty());
    let dir = agent.session().dir.clone();
    drop(agent);
    let mut agent = Agent::open(&dir)
        .barehand_home(env.root.path().join("home"))
        .config(cfg)
        // About 5,000 tokens.
        .task("word ".repeat(4_000))
        .build()
        .unwrap();
    assert_eq!(agent.run_headless().await.unwrap().summary, "all done");
    assert_eq!(compactions(&agent), [pair("threshold", "compacted")]);
}

#[tokio::test]
async fn what_the_user_wants_to_keep_is_kept_at_the_threshold() {
    let run_long = |id: &str, tokens: u64| {
        let args = json!({"command": format!("echo {id}; printf '%08000d' 0")}).to_string();
        let call = json!([{"type": "function_call", "status": "completed", "call_id": id,
                           "name": "bash", "arguments": args}]);
        completed_with(tokens, call)
    };
    let kept = async |keep: Option<u64>| {
        let env = Env::new(vec![
            run_long("c1", 500),
            run_long("c2", 500),
            run_long("c3", 2_500),
            say(SUMMARY),
            say("all done"),
        ])
        .await;
        // The third output takes the context over it.
        let mut cfg = env.cfg(Some(4_000));
        cfg.compaction.keep_recent_tokens = keep;
        let (_, agent) = run(&env, cfg).await;
        assert_eq!(compactions(&agent), [pair("threshold", "compacted")]);
        let next = env.input(4);
        [next.contains("echo c1"), next.contains("echo c2")]
    };
    // The default of 20,000 is lowered to half of the limit, about one output.
    assert_eq!(kept(None).await, [false, false]);
    assert_eq!(kept(Some(3_000)).await, [false, true]);
}

/// `--resume` of the old session has to keep leading to the one that continues it.
#[tokio::test]
async fn a_compact_that_does_nothing_leaves_the_chain_alone() {
    let env = Env::new(vec![say("hi")]).await;
    let mut agent = env.finished().await;
    let dir = agent.session().dir.clone();
    // It exists, since a link that leads nowhere does not count.
    let next = env.agent(env.cfg(None)).session().dir.clone();
    let path = dir.join("session.json");
    let session = json!({"continued_in": next.file_name().unwrap().to_str().unwrap()});
    std::fs::write(&path, session.to_string()).unwrap();
    let before = std::fs::read(&path).unwrap();
    assert_eq!(
        agent.compact().await.unwrap(),
        CompactionOutcome::NothingToCompact
    );
    assert_eq!(std::fs::read(&path).unwrap(), before);
}

#[tokio::test]
async fn a_short_session_has_nothing_to_compact() {
    let env = Env::new(vec![say("hi")]).await;
    let mut agent = env.finished().await;
    assert_eq!(
        agent.compact().await.unwrap(),
        CompactionOutcome::NothingToCompact
    );
    let mut empty = env.agent(env.cfg(None));
    assert_eq!(
        empty.compact().await.unwrap(),
        CompactionOutcome::NothingToCompact
    );
    assert_eq!(env.server.request_count(), 1);
}

const REMINDER: &str = "you have not written anything to the user for a while";

/// A tool call, along with `text` if that is not empty. There is no such tool, which takes no time
/// and has the same result in every run.
fn step(call_id: usize, text: &str) -> Reply {
    let call = json!({"type": "function_call", "status": "completed",
                      "call_id": format!("c{call_id}"), "name": "nothing", "arguments": "{}"});
    let message = json!({"type": "message", "role": "assistant", "status": "completed",
                         "content": [{"type": "output_text", "text": text}]});
    completed(match text {
        "" => json!([call]),
        _ => json!([message, call]),
    })
}

/// `count` replies with only a tool call, then the answer.
fn silent_steps(count: usize) -> Vec<Reply> {
    let steps = (0..count).map(|n| step(n, ""));
    steps.chain([say("all done")]).collect()
}

impl Env {
    fn cfg_with_reminders(&self, on: bool) -> Config {
        let mut cfg = self.cfg(None);
        cfg.compaction.enabled = false;
        cfg.progress_updates = on;
        cfg
    }

    /// The requests that end with a reminder. Checks that no other request has a new one, and that
    /// each one starts with the bytes of the input before it.
    fn reminded(&self) -> Vec<usize> {
        let mut found = Vec::new();
        let mut before = String::from("[]");
        for n in 0..self.server.request_count() {
            let input = self.input(n);
            assert!(input.starts_with(before.strip_suffix(']').unwrap()), "{n}");
            let items = self.server.requests()[n].json()["input"].clone();
            let last = items.as_array().unwrap().last().unwrap();
            if last["role"] == "user" && last.to_string().contains(REMINDER) {
                found.push(n);
            }
            assert_eq!(input.matches(REMINDER).count(), found.len(), "{n}");
            before = input;
        }
        found
    }
}

/// Runs 21 silent steps and returns the input of the sixth request, without the reminder and what
/// differs between two runs: the paths and the times.
async fn sixth_input_of_a_silent_run(on: bool) -> Vec<Value> {
    let env = Env::new(silent_steps(21)).await;
    let (out, agent) = run(&env, env.cfg_with_reminders(on)).await;
    assert_eq!(out.status, SessionStatus::Done);
    assert_eq!(out.summary, "all done");
    // Reminders make no requests of their own.
    assert_eq!(env.server.request_count(), 22);
    assert_eq!(agent.meta().model_calls, 22);
    assert_eq!(agent.meta().turn, 22);
    let expected: &[usize] = if on { &[5, 10, 15] } else { &[] };
    assert_eq!(env.reminded(), expected);
    assert_eq!(disk_items(&transcript(&agent)), agent.items());
    assert!(!agent.meta().transcript_edit_pending);

    let request = env.server.requests()[5].json();
    let mut input = request["input"].as_array().unwrap().clone();
    if on {
        input.pop();
    }
    input.retain(|item| {
        let text = item.to_string();
        !text.contains("<environment>") && !text.contains("[harness] turn ")
    });
    input
}

#[tokio::test]
async fn a_silent_model_is_reminded_three_times_at_most() {
    let (with, without) = tokio::join!(
        sixth_input_of_a_silent_run(true),
        sixth_input_of_a_silent_run(false)
    );
    // The reminder is all that is added.
    assert_eq!(with.len(), 10);
    assert_eq!(with, without);
}

#[tokio::test]
async fn text_from_the_model_puts_a_reminder_off() {
    // The fourth reply has text, a later one only white space.
    let mut replies: Vec<Reply> = (0..10)
        .map(|n| match n {
            3 => step(n, "still looking"),
            6 => step(n, " \n"),
            _ => step(n, ""),
        })
        .collect();
    replies.push(say("all done"));
    let env = Env::new(replies).await;
    let (out, _) = run(&env, env.cfg_with_reminders(true)).await;
    assert_eq!(out.summary, "all done");
    assert_eq!(env.reminded(), [9]);
}

/// The first message uses up its reminders, and the second one gets its own.
#[tokio::test]
async fn each_message_of_the_user_has_three_reminders() {
    let run = async |on: bool| {
        let mut replies = silent_steps(16);
        replies.extend((20..26).map(|n| step(n, "")));
        replies.push(say("done again"));
        let env = Env::new(replies).await;
        let mut agent = env.agent(env.cfg_with_reminders(on));
        for text in ["first", "second"] {
            agent.submit_user_message(text).unwrap();
            let outcome = agent.run_turn(true).await.unwrap();
            assert_eq!(outcome.status, SessionStatus::Replied);
        }
        assert_eq!(env.server.request_count(), 24);
        env.reminded()
    };
    let (with, without) = tokio::join!(run(true), run(false));
    assert_eq!(with, [5, 10, 15, 22]);
    assert!(without.is_empty());
}

#[tokio::test]
async fn a_reminder_ends_an_anthropic_and_a_chat_request() {
    let anthropic = |n: usize| {
        let (content, stop) = match n {
            0..5 => (
                json!({"type": "tool_use", "id": format!("toolu_{n}"), "name": "nothing",
                       "input": {}}),
                "tool_use",
            ),
            _ => (json!({"type": "text", "text": "all done"}), "end_turn"),
        };
        Reply::json(&json!({
            "id": "msg", "type": "message", "role": "assistant", "model": "claude-sonnet-5-5",
            "content": [content], "stop_reason": stop,
            "usage": {"input_tokens": 100, "output_tokens": 10},
        }))
    };
    let chat = |n: usize| {
        let (message, finish) = match n {
            0..5 => (
                json!({"role": "assistant", "content": null, "tool_calls": [
                    {"id": format!("c{n}"), "type": "function",
                     "function": {"name": "nothing", "arguments": "{}"}}]}),
                "tool_calls",
            ),
            _ => (json!({"role": "assistant", "content": "all done"}), "stop"),
        };
        Reply::json(&json!({
            "model": "gpt-5.4",
            "choices": [{"index": 0, "message": message, "finish_reason": finish}],
            "usage": {"prompt_tokens": 100, "completion_tokens": 10, "total_tokens": 110},
        }))
    };
    for (provider, replies) in [
        (
            ProviderKind::Anthropic,
            (0..6).map(anthropic).collect::<Vec<_>>(),
        ),
        (ProviderKind::OpenaiChat, (0..6).map(chat).collect()),
    ] {
        let env = Env::new(replies).await;
        let mut cfg = env.cfg_with_reminders(true);
        if provider == ProviderKind::Anthropic {
            cfg.api_base = Some(env.server.root());
        }
        cfg.provider = provider;
        cfg.stream = false;
        let (out, _) = run(&env, cfg).await;
        assert_eq!(out.summary, "all done", "{provider:?}");
        assert_eq!(env.server.request_count(), 6);
        // The cache breakpoints move on with each request.
        let messages = |n: usize| {
            let mut body = env.server.requests()[n].json();
            remove_key(&mut body, "cache_control");
            body["messages"].as_array().unwrap().clone()
        };
        let (before, last) = (messages(4), messages(5));
        assert_eq!(last[..before.len()], before, "{provider:?}");
        assert!(!flat(&before).contains(REMINDER), "{provider:?}");
        let end = last.last().unwrap();
        assert_eq!(end["role"], "user", "{provider:?}");
        let text = match &end["content"] {
            Value::Array(parts) => parts.last().unwrap()["text"].clone(),
            text => text.clone(),
        };
        assert!(
            text.as_str().unwrap().contains(REMINDER),
            "{provider:?}: {end}"
        );
    }
}

fn remove_key(value: &mut Value, key: &str) {
    match value {
        Value::Object(map) => {
            map.remove(key);
            map.values_mut().for_each(|v| remove_key(v, key));
        }
        Value::Array(items) => items.iter_mut().for_each(|v| remove_key(v, key)),
        _ => {}
    }
}

#[tokio::test]
async fn a_reminder_comes_after_a_message_that_the_user_sent_meanwhile() {
    let env = Env::new(silent_steps(6)).await;
    let queue: Arc<Mutex<Option<MessageQueue>>> = Arc::default();
    let queued = queue.clone();
    let cfg = env.cfg_with_reminders(true);
    let mut agent = Agent::create(env.root.path().join("sessions"), cfg)
        .barehand_home(env.root.path().join("home"))
        .task("do the task")
        .on_event(move |event| {
            if let AgentEvent::ToolCall { turn: 5, .. } = event {
                queued.lock().unwrap().as_ref().unwrap().push("look here");
            }
        })
        .build()
        .unwrap();
    *queue.lock().unwrap() = Some(agent.message_queue());
    agent.run_headless().await.unwrap();
    assert_eq!(env.reminded(), [5]);
    let request = env.server.requests()[5].json();
    let [.., message, _] = &request["input"].as_array().unwrap()[..] else {
        panic!("{request}");
    };
    assert!(message.to_string().contains("look here"), "{message}");
}

/// The reminder is due in the same turn as a compaction.
#[tokio::test]
async fn a_reminder_is_added_after_a_compaction() {
    // Over the limit of 1,500 tokens.
    let long = json!({"type": "function_call", "status": "completed", "call_id": "c4",
                      "name": "nothing", "arguments": json!({"x": "0".repeat(8_000)}).to_string()});
    let mut replies: Vec<Reply> = (0..4).map(|n| step(n, "")).collect();
    replies.extend([completed(json!([long])), say(SUMMARY), say("all done")]);

    let env = Env::new(replies.clone()).await;
    let mut cfg = env.cfg(Some(1_500));
    cfg.progress_updates = true;
    let (out, agent) = run(&env, cfg).await;
    assert_eq!(out.summary, "all done");
    assert_eq!(compactions(&agent), [pair("threshold", "compacted")]);
    assert_eq!(env.server.request_count(), 7);
    assert!(!env.input(5).contains(REMINDER));
    let input = env.server.requests()[6].json()["input"].clone();
    let last = input.as_array().unwrap().last().unwrap();
    assert!(last.to_string().contains(REMINDER), "{last}");
    assert_eq!(input.to_string().matches(REMINDER).count(), 1);
    let saved = flat(&disk_items(&transcript(&agent)));
    assert_eq!(saved.matches(REMINDER).count(), 1);

    // A call costs $110, so the summary reaches the limit. No request follows, so there is
    // nothing to remind the model with.
    let env = Env::new(replies).await;
    let mut cfg = priced(env.cfg(Some(1_500)), 660.0);
    cfg.progress_updates = true;
    let (out, agent) = run(&env, cfg).await;
    assert_eq!(out.status, SessionStatus::StoppedMaxCost);
    assert_eq!(env.server.request_count(), 6);
    let saved = flat(&disk_items(&transcript(&agent)));
    assert!(
        saved.contains(SUMMARY) && !saved.contains(REMINDER),
        "{saved}"
    );
}

#[tokio::test]
async fn a_reminder_outlives_the_rollback_of_an_edit() {
    let error = r#"{"error":{"message":"input[0] is invalid","type":"invalid_request_error"}}"#;
    let mut replies = silent_steps(5);
    replies.insert(5, Reply::status(400, error));
    let env = Env::new(replies).await;
    let path: Arc<OnceLock<PathBuf>> = Arc::default();
    let edited = path.clone();
    let mut agent = Agent::create(
        env.root.path().join("sessions"),
        env.cfg_with_reminders(true),
    )
    .barehand_home(env.root.path().join("home"))
    .task("do the task")
    .on_event(move |event| {
        // The edit is adopted after this call, right before the reminder.
        if let AgentEvent::ToolCall { turn: 5, .. } = event {
            let path = edited.get().unwrap();
            let old = std::fs::read_to_string(path).unwrap();
            assert_eq!(old.matches("do the task").count(), 1);
            std::fs::write(path, old.replace("do the task", "do the EDITED task")).unwrap();
        }
    })
    .build()
    .unwrap();
    path.set(transcript(&agent)).unwrap();
    assert_eq!(agent.run_headless().await.unwrap().summary, "all done");
    assert_eq!(env.server.request_count(), 7);

    let (rejected, retried) = (env.input(5), env.input(6));
    assert!(rejected.contains("do the EDITED task"), "{rejected}");
    assert!(retried.contains("do the task"), "{retried}");
    assert!(retried.contains("The edit was reverted"), "{retried}");
    let saved = flat(&disk_items(&transcript(&agent)));
    for text in [rejected, retried, saved] {
        assert_eq!(text.matches(REMINDER).count(), 1, "{text}");
    }
}

#[tokio::test]
async fn a_request_that_is_sent_again_has_the_same_reminder() {
    let mut replies = silent_steps(6);
    replies.insert(5, completed(json!([])));
    let env = Env::new(replies).await;
    let (out, agent) = run(&env, env.cfg_with_reminders(true)).await;
    assert_eq!(out.summary, "all done");
    assert_eq!(env.server.request_count(), 8);
    assert_eq!(env.input(5), env.input(6));
    let saved = flat(&disk_items(&transcript(&agent)));
    assert_eq!(saved.matches(REMINDER).count(), 1);
}
