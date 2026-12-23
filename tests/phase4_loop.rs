//! Phase 4: the agent loop, headless exit codes, crash recovery, and signals, against the
//! mock Responses server.

#[path = "support/mock_server.rs"]
mod mock_server;

use std::path::{Path, PathBuf};
use std::time::Duration;

use barehand::agent::{Agent, HeadlessOutcome};
use barehand::config::{CacheState, Config, HookSpec, PricingRate, PromptOverride, SessionStatus};
use barehand::session::{sha256_hex, write_bytes_atomic};
use barehand::transcript::TranscriptStore;
use mock_server::{MockServer, Reply};
use serde_json::{Value, json};
use tempfile::TempDir;

// ----- scripted replies -----

fn sse(event: &str, response: Value) -> Reply {
    let data = json!({"type": event, "response": response});
    Reply::sse_bytes(format!("event: {event}\ndata: {data}\n\n").as_bytes())
}

fn usage() -> Value {
    json!({
        "input_tokens": 100,
        "input_tokens_details": {"cached_tokens": 40},
        "output_tokens": 10,
        "output_tokens_details": {"reasoning_tokens": 0},
    })
}

fn completed(output: Value) -> Reply {
    sse(
        "response.completed",
        json!({"id": "r", "status": "completed", "model": "gpt-5.4", "output": output, "usage": usage()}),
    )
}

fn incomplete(output: Value) -> Reply {
    sse(
        "response.incomplete",
        json!({
            "id": "r", "status": "incomplete", "model": "gpt-5.4", "output": output,
            "usage": usage(), "incomplete_details": {"reason": "max_output_tokens"},
        }),
    )
}

fn message(text: &str) -> Value {
    json!({"type": "message", "role": "assistant", "status": "completed",
           "content": [{"type": "output_text", "text": text}]})
}

fn say(text: &str) -> Reply {
    completed(json!([message(text)]))
}

fn bash_item(call_id: &str, command: &str, status: &str) -> Value {
    json!({"type": "function_call", "status": status, "call_id": call_id, "name": "bash",
           "arguments": json!({"command": command}).to_string()})
}

fn call(call_id: &str, command: &str) -> Reply {
    completed(json!([bash_item(call_id, command, "completed")]))
}

fn empty() -> Reply {
    completed(json!([]))
}

// ----- harness -----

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

    fn work(&self) -> PathBuf {
        let p = self.root.path().join("work");
        std::fs::create_dir_all(&p).unwrap();
        p
    }

    fn home(&self) -> PathBuf {
        self.root.path().join("home")
    }

    fn cfg(&self) -> Config {
        let mut c = Config::defaults(false);
        c.api_base = Some(self.server.api_base());
        c.auth = "none".into();
        c.workdir = self.work();
        c.request_max_retries = 0;
        c.stream_max_retries = 0;
        c.unbounded_connection_retries = false;
        c
    }

    fn agent(&self, cfg: Config) -> Agent {
        Agent::create(self.root.path().join("sessions"), cfg)
            .barehand_home(self.home())
            .task("do the task")
            .build()
            .unwrap()
    }

    /// Reopens an existing session directory.
    fn reopen(&self, dir: &Path, cfg: Config) -> Agent {
        Agent::open(dir)
            .barehand_home(self.home())
            .config(cfg)
            .build()
            .unwrap()
    }
}

async fn run(env: &Env, cfg: Config) -> (HeadlessOutcome, Agent) {
    let mut agent = env.agent(cfg);
    let outcome = agent.run_headless().await.unwrap();
    (outcome, agent)
}

fn item_types(items: &[Value]) -> Vec<String> {
    items
        .iter()
        .map(|i| i["type"].as_str().unwrap_or("?").to_string())
        .collect()
}

fn outputs(items: &[Value]) -> Vec<String> {
    items
        .iter()
        .filter(|i| i["type"] == "function_call_output")
        .map(|i| i["output"].as_str().unwrap().to_string())
        .collect()
}

fn journal(agent: &Agent) -> Vec<Value> {
    std::fs::read_to_string(agent.session().dir.join("log/journal.jsonl"))
        .unwrap()
        .lines()
        .map(|l| serde_json::from_str(l).unwrap())
        .collect()
}

/// `meta.json` without the `save_id` that differs in every save.
fn disk_meta(dir: &Path) -> Value {
    let mut meta: Value =
        serde_json::from_slice(&std::fs::read(dir.join(".state/meta.json")).unwrap()).unwrap();
    meta.as_object_mut().unwrap().remove("save_id");
    meta
}

fn disk_items(path: &Path) -> Vec<Value> {
    let v: Value = serde_json::from_slice(&std::fs::read(path).unwrap()).unwrap();
    v["items"].as_array().unwrap().clone()
}

fn user_text(text: &str) -> Value {
    json!({"type": "message", "role": "user", "content": [{"type": "input_text", "text": text}]})
}

fn flat(items: &[Value]) -> String {
    serde_json::to_string(items).unwrap()
}

// ----- the loop -----

#[tokio::test]
async fn multi_turn_loop_runs_bash_and_exits_zero() {
    let env = Env::new(vec![call("c1", "echo hi-from-bash"), say("all done")]).await;
    let (out, agent) = run(&env, env.cfg()).await;
    assert_eq!(out.status, SessionStatus::Done);
    assert_eq!(out.exit_code, 0);
    assert_eq!(out.summary, "all done");
    assert_eq!(env.server.request_count(), 2);
    assert_eq!(agent.meta().turn, 2);
    assert_eq!(agent.meta().model_calls, 2);
    assert_eq!(agent.meta().bash_calls, 1);

    let results = outputs(agent.items());
    assert_eq!(results.len(), 1);
    assert!(results[0].contains("hi-from-bash"), "{results:?}");
    assert!(flat(agent.items()).contains("[harness] turn 2"));

    // Saved state matches memory, last_good is promoted, inflight is gone.
    let dir = agent.session().dir.clone();
    assert_eq!(disk_items(&dir.join("transcript.json")), agent.items());
    assert!(!dir.join(".state/inflight.json").exists());
    let meta = disk_meta(&dir);
    assert_eq!(meta["status"], "done");
    assert_eq!(meta["finish_summary"], "all done");
    let result = std::fs::read_to_string(dir.join("log/result.md")).unwrap();
    assert_eq!(result, "# done\n\nall done\n");

    let events = journal(&agent);
    let kinds: Vec<&str> = events.iter().map(|e| e["kind"].as_str().unwrap()).collect();
    for k in [
        "user",
        "model_call",
        "tool_call",
        "tool_result",
        "assistant",
        "finish",
    ] {
        assert!(kinds.contains(&k), "missing {k}: {kinds:?}");
    }
    let call = events.iter().find(|e| e["kind"] == "model_call").unwrap();
    assert_eq!(call["input_tokens"], 100);
    assert_eq!(call["cached_tokens"], 40);
}

#[tokio::test]
async fn max_turns_stops_with_exit_two() {
    let env = Env::new(vec![call("c1", "true")]).await;
    let mut cfg = env.cfg();
    cfg.max_turns = Some(2);
    let (out, agent) = run(&env, cfg).await;
    assert_eq!(out.status, SessionStatus::StoppedMaxTurns);
    assert_eq!(out.exit_code, 2);
    assert_eq!(env.server.request_count(), 2);
    assert_eq!(agent.meta().turn, 2);
    let result = std::fs::read_to_string(agent.session().dir.join("log/result.md")).unwrap();
    assert!(result.starts_with("# stopped_max_turns"));
}

#[tokio::test]
async fn max_cost_stops_with_exit_two() {
    let env = Env::new(vec![call("c1", "true")]).await;
    let mut cfg = env.cfg();
    cfg.pricing_per_token.insert(
        "*".into(),
        PricingRate {
            input: 0.01,
            cached_input: 0.0,
            cache_write: None,
            cache_write_1h: None,
            output: 0.01,
            long: None,
            long_above: None,
        },
    );
    cfg.max_cost_usd = Some(0.5);
    let (out, agent) = run(&env, cfg).await;
    assert_eq!(out.status, SessionStatus::StoppedMaxCost);
    assert_eq!(out.exit_code, 2);
    assert_eq!(env.server.request_count(), 1);
    assert!(agent.meta().cost_known);
    // 60 uncached input tokens + 10 output tokens at 0.01 each, unrounded.
    assert!((agent.meta().cost_usd - 0.7).abs() < 1e-9);
}

#[tokio::test]
async fn refusal_stops_without_appending_or_running_tools() {
    let env = Env::new(vec![completed(json!([
        {"type": "message", "role": "assistant", "status": "completed",
         "content": [{"type": "refusal", "refusal": "I can't help with that."}]},
        bash_item("c1", "touch refused-marker", "completed"),
    ]))])
    .await;
    let (out, agent) = run(&env, env.cfg()).await;
    assert_eq!(out.status, SessionStatus::StoppedRefusal);
    assert_eq!(out.exit_code, 2);
    assert_eq!(env.server.request_count(), 1);
    assert!(!env.work().join("refused-marker").exists());
    assert_eq!(item_types(agent.items()), vec!["message"]);
}

#[tokio::test]
async fn context_overflow_stops_with_context_full() {
    let env = Env::new(vec![Reply::status(
        400,
        r#"{"error":{"code":"context_length_exceeded","message":"maximum context length exceeded"}}"#,
    )])
    .await;
    let (out, _agent) = run(&env, env.cfg()).await;
    assert_eq!(out.status, SessionStatus::ContextFull);
    assert_eq!(out.exit_code, 2);
}

#[tokio::test]
async fn other_model_errors_end_the_turn_with_exit_one_after_saving() {
    let env = Env::new(vec![Reply::status(400, "bad request")]).await;
    let (out, agent) = run(&env, env.cfg()).await;
    assert_eq!(out.status, SessionStatus::Error);
    assert_eq!(out.exit_code, 1);
    let dir = agent.session().dir.clone();
    assert_eq!(disk_meta(&dir)["status"], "error");
    assert_eq!(disk_items(&dir.join("transcript.json")), agent.items());
}

#[tokio::test]
async fn incomplete_responses_block_cut_off_calls_and_continue() {
    let env = Env::new(vec![
        incomplete(json!([bash_item("c1", "touch cut-marker", "incomplete")])),
        say("recovered"),
    ])
    .await;
    let (out, agent) = run(&env, env.cfg()).await;
    assert_eq!(out.status, SessionStatus::Done);
    assert!(!env.work().join("cut-marker").exists(), "cut-off call ran");
    let results = outputs(agent.items());
    assert_eq!(results.len(), 1);
    assert!(results[0].contains("cut off"), "{results:?}");
    assert!(flat(agent.items()).contains("[harness] the model response was cut off"));
    assert_eq!(agent.meta().bash_calls, 0);
}

#[tokio::test]
async fn five_cutoffs_without_a_tool_call_stop_incomplete() {
    let env = Env::new(vec![incomplete(json!([message("partial"),]))]).await;
    let (out, agent) = run(&env, env.cfg()).await;
    assert_eq!(out.status, SessionStatus::StoppedIncomplete);
    assert_eq!(out.exit_code, 2);
    // Four continuations, then the fifth cutoff stops.
    assert_eq!(env.server.request_count(), 5);
    let second = env.server.requests()[1].json();
    assert!(flat(second["input"].as_array().unwrap()).contains("the model response was cut off"));
    assert_eq!(agent.meta().turn, 5);
}

#[tokio::test]
async fn repeated_cut_off_tool_calls_still_stop_incomplete() {
    let env = Env::new(vec![incomplete(json!([bash_item(
        "c1",
        "touch cut-marker",
        "incomplete"
    )]))])
    .await;
    let (out, agent) = run(&env, env.cfg()).await;
    assert_eq!(out.status, SessionStatus::StoppedIncomplete);
    assert_eq!(env.server.request_count(), 5);
    assert!(!env.work().join("cut-marker").exists());
    assert_eq!(agent.meta().bash_calls, 0);
}

#[tokio::test]
async fn an_ordinary_reply_resets_the_incomplete_counter() {
    let mut replies = vec![incomplete(json!([message("partial")])); 4];
    replies.push(say("finished"));
    let env = Env::new(replies).await;
    let (out, _agent) = run(&env, env.cfg()).await;
    assert_eq!(out.status, SessionStatus::Done);
    assert_eq!(env.server.request_count(), 5);
}

#[tokio::test]
async fn empty_replies_retry_without_incrementing_the_turn_or_burning_max_turns() {
    let env = Env::new(vec![empty(), empty(), say("finally")]).await;
    let mut cfg = env.cfg();
    cfg.max_turns = Some(1);
    let (out, agent) = run(&env, cfg).await;
    assert_eq!(out.status, SessionStatus::Done);
    assert_eq!(out.summary, "finally");
    assert_eq!(env.server.request_count(), 3);
    assert_eq!(agent.meta().turn, 1);
    assert_eq!(agent.meta().model_calls, 3);
    // No empty assistant items: user message, reply, status line.
    assert_eq!(item_types(agent.items()), vec!["message"; 3]);
}

/// Runs a new session and returns its outcome and events.
async fn run_events(env: &Env, cfg: Config) -> (HeadlessOutcome, Vec<Value>) {
    let builder = Agent::create(env.root.path().join("sessions"), cfg).task("do the task");
    collect_events(env, builder).await
}

async fn collect_events(
    env: &Env,
    builder: barehand::AgentBuilder,
) -> (HeadlessOutcome, Vec<Value>) {
    let events = std::sync::Arc::new(std::sync::Mutex::new(Vec::new()));
    let sink = events.clone();
    let mut agent = builder
        .barehand_home(env.home())
        .on_event(move |e| sink.lock().unwrap().push(serde_json::to_value(e).unwrap()))
        .build()
        .unwrap();
    let out = agent.run_headless().await.unwrap();
    let events = events.lock().unwrap().clone();
    (out, events)
}

fn of_type<'a>(events: &'a [Value], kind: &str) -> Vec<&'a Value> {
    events.iter().filter(|e| e["type"] == kind).collect()
}

fn event_types(events: &[Value]) -> Vec<&str> {
    events.iter().map(|e| e["type"].as_str().unwrap()).collect()
}

#[tokio::test]
async fn events_reset_partial_output_before_a_provider_retry() {
    let env = Env::new(vec![
        Reply::sse("responses_text.sse").eof_after_frames(5),
        Reply::sse("responses_text.sse"),
    ])
    .await;
    let mut cfg = env.cfg();
    cfg.stream_max_retries = 1;
    // The unknown cost of the dropped attempt must not trip the cap.
    cfg.max_cost_usd = Some(1_000.0);
    let (out, events) = run_events(&env, cfg).await;
    assert_eq!(out.status, SessionStatus::Done, "{}", out.summary);
    let usage = of_type(&events, "usage")[0];
    assert_eq!(usage["reported"], true);
    assert!(usage["cost_usd"].is_f64());
    assert_eq!(usage["total"]["complete"], false);
    assert_eq!(usage["total"]["cost_usd"], Value::Null);
    let kinds = event_types(&events);
    let reset = kinds.iter().position(|k| *k == "stream_reset").unwrap();
    assert_eq!(kinds[reset - 1], "text_delta");
    assert_eq!(kinds[reset + 1], "retry");
    assert_eq!(of_type(&events, "stream_reset").len(), 1);
    let text: String = of_type(&events[reset..], "text_delta")
        .iter()
        .map(|e| e["text"].as_str().unwrap())
        .collect();
    assert_eq!(text, out.summary);
}

#[tokio::test]
async fn an_abandoned_response_is_saved_as_incomplete_usage() {
    // Cancelled in the middle of the retried stream, and in the first one.
    for replies in [
        vec![
            Reply::sse("responses_text.sse").eof_after_frames(5),
            say("never arrives").delay(Duration::from_secs(120)),
        ],
        vec![Reply::sse("responses_text.sse").hang_after_frames(5)],
    ] {
        let retried = replies.len() == 2;
        let env = Env::new(replies).await;
        let mut cfg = env.cfg();
        cfg.stream_max_retries = 1;
        // Cancelled, as a signal, once the first text has arrived.
        let streaming = tokio_util::sync::CancellationToken::new();
        let seen = streaming.clone();
        let mut agent = Agent::create(env.root.path().join("sessions"), cfg.clone())
            .barehand_home(env.home())
            .task("do the task")
            .on_stream(move |_| seen.cancel())
            .build()
            .unwrap();
        let dir = agent.session().dir.clone();
        let cancel = agent.cancel_token();
        let (server, at) = (&env.server, dir.clone());
        let watch = async move {
            if retried {
                // Saved before the second attempt is over.
                while server.request_count() < 2 {
                    tokio::time::sleep(Duration::from_millis(10)).await;
                }
                assert_eq!(disk_meta(&at)["usage_pending"], true);
            } else {
                streaming.cancelled().await;
            }
            cancel.cancel();
        };
        let (out, ()) = tokio::join!(agent.run_headless(), watch);
        assert_eq!(out.unwrap().status, SessionStatus::Interrupted);
        assert!(agent.meta().cost_known);
        drop(agent);
        assert_eq!(disk_meta(&dir)["usage_complete"], false);
        // Still so after a resume.
        assert!(!env.reopen(&dir, cfg).meta().usage_complete);
    }
}

#[tokio::test]
async fn usage_stays_incomplete_after_a_dropped_run() {
    let env = Env::new(vec![
        Reply::sse("responses_text.sse").hang_after_frames(5),
        say("ok"),
    ])
    .await;
    let streaming = tokio_util::sync::CancellationToken::new();
    let seen = streaming.clone();
    let mut agent = Agent::create(env.root.path().join("sessions"), env.cfg())
        .barehand_home(env.home())
        .task("do the task")
        .on_stream(move |_| seen.cancel())
        .build()
        .unwrap();
    tokio::select! {
        _ = agent.run_headless() => panic!("the response hangs"),
        () = streaming.cancelled() => {}
    }
    // The same agent goes on, and its saves keep the doubt.
    let out = agent.run_turn(false).await.unwrap();
    assert_eq!(out.status, SessionStatus::Done);
    for meta in [disk_meta(&agent.session().dir), json!(agent.meta())] {
        assert_eq!(meta["usage_complete"], false);
        assert_eq!(meta["usage_pending"], false);
        assert_eq!(meta["model_calls"], 1);
    }
}

/// The server may have worked on a request whose headers never came.
#[tokio::test]
async fn a_header_timeout_before_a_retry_leaves_the_usage_incomplete() {
    use barehand::config::ProviderKind;
    for provider in [ProviderKind::OpenaiResponses, ProviderKind::Anthropic] {
        let anthropic = provider == ProviderKind::Anthropic;
        let fixture = if anthropic {
            "anthropic_text.sse"
        } else {
            "responses_text.sse"
        };
        let env = Env::new(vec![
            Reply::sse(fixture).delay(Duration::from_secs(120)),
            Reply::sse(fixture),
        ])
        .await;
        let mut cfg = env.cfg();
        if anthropic {
            cfg.api_base = Some(env.server.root());
            cfg.model = Some("claude-sonnet-4-6".into());
        }
        cfg.provider = provider;
        cfg.request_max_retries = 1;
        cfg.stream_idle_timeout_ms = 2_000;
        let (out, agent) = run(&env, cfg).await;
        assert_eq!(out.status, SessionStatus::Done, "{}", out.summary);
        assert_eq!(env.server.request_count(), 2);
        let meta = disk_meta(&agent.session().dir);
        assert_eq!(meta["usage_complete"], false, "{provider:?}");
        assert_eq!(meta["usage_pending"], false);
        assert!(meta["output_tokens"].as_u64().unwrap() > 0);
    }
}

#[tokio::test]
async fn only_a_request_that_was_sent_leaves_the_usage_incomplete() {
    use std::io::Read;
    for connects in [true, false] {
        let env = Env::new(vec![]).await;
        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let mut addr = listener.local_addr().unwrap();
        let mut _client = None;
        if connects {
            // Takes each request and hangs up without an answer.
            std::thread::spawn(move || {
                for conn in listener.incoming() {
                    let _ = conn.unwrap().read(&mut [0; 1_024]);
                }
            });
        } else {
            // The local port of a connected client: connections to it are refused, and no other
            // test can take it while the client is open.
            let client = std::net::TcpStream::connect(addr).unwrap();
            addr = client.local_addr().unwrap();
            _client = Some(client);
        }
        let mut cfg = env.cfg();
        cfg.api_base = Some(format!("http://{addr}/v1"));
        let (out, agent) = run(&env, cfg).await;
        assert_eq!(out.status, SessionStatus::Error);
        let meta = disk_meta(&agent.session().dir);
        assert_eq!(meta["usage_complete"], !connects, "{}", out.summary);
    }
}

#[tokio::test]
async fn settled_calls_leave_the_totals_complete() {
    // A refused request, an HTTP error, was never answered, so nothing is missing.
    let env = Env::new(vec![http_error(503, "busy"), call("c1", "true"), say("ok")]).await;
    let mut cfg = env.cfg();
    cfg.request_max_retries = 1;
    let (out, agent) = run(&env, cfg).await;
    assert_eq!(out.status, SessionStatus::Done);
    let meta = disk_meta(&agent.session().dir);
    assert_eq!(meta["usage_complete"], true);
    assert_eq!(meta["usage_pending"], false);
}

#[tokio::test]
async fn events_do_not_announce_a_continuation_a_cap_prevents() {
    let cut = || incomplete(json!([message("part")]));
    for capped_by_turns in [true, false] {
        let env = Env::new(vec![cut()]).await;
        let mut cfg = env.cfg();
        if capped_by_turns {
            cfg.max_turns = Some(1);
        } else {
            cfg.max_cost_usd = Some(1e-9);
        }
        let (out, events) = run_events(&env, cfg).await;
        let expected = if capped_by_turns {
            SessionStatus::StoppedMaxTurns
        } else {
            SessionStatus::StoppedMaxCost
        };
        assert_eq!(out.status, expected);
        assert!(recoveries(&events).is_empty(), "{events:?}");
    }
}

#[tokio::test]
async fn usage_without_a_response_model_is_priced_as_the_requested_model() {
    let reply = json!({"id": "r", "status": "completed", "output": [message("ok")],
        "usage": usage()});
    let env = Env::new(vec![sse("response.completed", reply)]).await;
    let mut cfg = env.cfg();
    cfg.request_extra.insert("model".into(), json!("my-model"));
    let rate = |input| PricingRate {
        input,
        cached_input: 0.0,
        cache_write: None,
        cache_write_1h: None,
        output: 0.0,
        long: None,
        long_above: None,
    };
    cfg.pricing_per_token.insert("my-model".into(), rate(1.0));
    cfg.pricing_per_token.insert("*".into(), rate(5.0));
    let (_, events) = run_events(&env, cfg).await;
    assert_eq!(env.server.requests()[0].json()["model"], "my-model");
    let usage = of_type(&events, "usage")[0];
    assert_eq!(usage["model"], "my-model");
    // 60 uncached input tokens.
    assert_eq!(usage["cost_usd"], 60.0);
}

#[tokio::test]
async fn events_reset_partial_output_before_a_recovery_retry() {
    let frame = |v: Value| format!("event: {}\ndata: {v}\n\n", v["type"].as_str().unwrap());
    let delta = frame(json!({"type": "response.output_text.delta", "delta": "half"}));
    let failed = frame(json!({"type": "response.failed", "response": {"error": {
        "code": "invalid_request_error", "message": "could not process image"}}}));
    for (body, expected) in [
        (
            format!("{delta}{failed}"),
            &["text_delta", "error", "recovery", "stream_reset"][..],
        ),
        // Nothing was streamed, so there is nothing to discard.
        (failed.clone(), &["error", "recovery"][..]),
    ] {
        let env = Env::new(vec![Reply::sse_bytes(body.as_bytes()), say("ok")]).await;
        let dir = saved_session(&env, &[image_message()]);
        let (out, events) = collect_events(&env, Agent::open(&dir).config(env.cfg())).await;
        assert_eq!(out.status, SessionStatus::Done, "{}", out.summary);
        assert_eq!(
            event_types(&events),
            [
                expected,
                &["response_completed", "usage", "assistant_message"]
            ]
            .concat()
        );
    }
}

/// The `recovery` events as `(action, message)`.
fn recoveries(events: &[Value]) -> Vec<(&str, &str)> {
    of_type(events, "recovery")
        .iter()
        .map(|e| {
            (
                e["action"].as_str().unwrap(),
                e["message"].as_str().unwrap(),
            )
        })
        .collect()
}

#[tokio::test]
async fn events_report_what_a_resume_recovered() {
    let batch = [bash_item("c1", "make deploy", "completed")];
    let edited = TranscriptStore::serialize_items(&[user_text("edited")]).unwrap();
    for (transcript, resumed) in [
        (None, None),
        (
            Some(&edited[..]),
            Some("an edit of transcript.json was adopted"),
        ),
        (Some(&b"not json"[..]), Some("transcript was restored")),
    ] {
        let env = Env::new(vec![say("ok")]).await;
        let dir = saved_session(&env, &[user_text("task")]);
        write_inflight(&dir, &batch);
        if let Some(bytes) = transcript {
            write_bytes_atomic(&dir.join("transcript.json"), bytes).unwrap();
        }
        let (out, events) = collect_events(&env, Agent::open(&dir).config(env.cfg())).await;
        assert_eq!(out.status, SessionStatus::Done, "{}", out.summary);
        let mut got = recoveries(&events).into_iter();
        if let Some(expected) = resumed {
            let (action, message) = got.next().unwrap();
            assert_eq!(action, "resume");
            assert!(message.contains(expected), "{message}");
        }
        let (action, message) = got.next().unwrap();
        assert_eq!(action, "interrupted_tool_calls");
        assert!(message.contains("make deploy"), "{message}");
        assert_eq!(got.next(), None);
    }
}

#[tokio::test]
async fn events_report_cascade_recoveries_after_the_error() {
    let reasoning =
        json!({"type": "reasoning", "id": "rs_1", "summary": [], "encrypted_content": "abc"});
    let cases = [
        (
            vec![user_text("task"), reasoning],
            r#"{"error":{"message":"The encrypted content for item rs_1 could not be verified.","code":"invalid_encrypted_content"}}"#,
            "strip_reasoning",
            "rejected reasoning items",
        ),
        (
            vec![image_message()],
            r#"{"error":{"message":"could not process image","type":"invalid_request_error"}}"#,
            "strip_images",
            "rejected image data",
        ),
        (
            vec![user_text("task")],
            BAD_HISTORY,
            "rollback_edit",
            "rejected your transcript edit",
        ),
    ];
    for (items, body, action, note) in cases {
        let mut replies = vec![http_error(400, body), say("ok")];
        if action == "rollback_edit" {
            replies.insert(0, edit_call("c1"));
        }
        let env = Env::new(replies).await;
        let dir = saved_session(&env, &items);
        prepare_edit(&env, &dir, &[user_text("task"), bad_item()]);
        let (out, events) = collect_events(&env, Agent::open(&dir).config(env.cfg())).await;
        assert_eq!(out.status, SessionStatus::Done, "{action}: {}", out.summary);
        let got = recoveries(&events);
        assert_eq!(got.len(), 1, "{events:?}");
        assert_eq!(got[0].0, action);
        assert!(got[0].1.contains(note), "{}", got[0].1);
        let at = events.iter().position(|e| e["type"] == "recovery").unwrap();
        assert_eq!(events[at - 1]["type"], "error");
        assert_eq!(events[at - 1]["turn"], events[at]["turn"]);
        // The note quotes the error.
        let error = events[at - 1]["message"].as_str().unwrap();
        assert!(got[0].1.contains(error), "{error}");
    }
}

#[tokio::test]
async fn events_report_a_cutoff_after_a_runnable_call() {
    let cut = incomplete(json!([
        bash_item("c1", "echo ran", "completed"),
        bash_item("c2", "echo cut", "incomplete"),
    ]));
    let env = Env::new(vec![cut, say("ok")]).await;
    let (out, events) = run_events(&env, env.cfg()).await;
    assert_eq!(out.status, SessionStatus::Done);
    assert_eq!(of_type(&events, "tool_result")[0]["exit_code"], 0);
    let got = recoveries(&events);
    assert_eq!(got.len(), 1);
    assert_eq!(got[0].0, "continue_incomplete");
    assert!(got[0].1.contains("cut off"));
    let kinds = event_types(&events);
    let at = |kind| kinds.iter().position(|k| *k == kind).unwrap();
    assert!(at("tool_result") < at("recovery"));
}

#[tokio::test]
async fn events_mark_unreported_usage_across_resumes_and_after_saving_it() {
    let unreported = json!({"id": "r", "status": "completed", "model": "gpt-5.4",
        "output": [message("no usage")]});
    let env = Env::new(vec![sse("response.completed", unreported), say("ok")]).await;
    let dir = saved_session(&env, &[user_text("task")]);
    for (calls, reported) in [(1, false), (2, true)] {
        let events = std::sync::Arc::new(std::sync::Mutex::new(Vec::new()));
        let (sink, at) = (events.clone(), dir.clone());
        let mut agent = Agent::open(&dir)
            .barehand_home(env.home())
            .config(env.cfg())
            .task("again")
            .on_event(move |e| {
                let e = serde_json::to_value(e).unwrap();
                if e["type"] == "usage" {
                    // A reader that sees the event can rely on the saved counters.
                    let saved = disk_meta(&at)["model_calls"].clone();
                    sink.lock().unwrap().push((e, saved));
                }
            })
            .build()
            .unwrap();
        agent.run_headless().await.unwrap();
        let events = events.lock().unwrap();
        assert_eq!(events.len(), 1);
        let (usage, saved) = &events[0];
        assert_eq!(usage["reported"], reported);
        assert_eq!(usage["total"]["complete"], false);
        assert_eq!(usage["total"]["model_calls"], calls);
        assert_eq!(*saved, calls);
    }
}

#[tokio::test]
async fn cancelling_a_post_bash_hook_keeps_the_finished_result() {
    let env = Env::new(vec![call("c1", "echo finished; exit 4")]).await;
    let mut cfg = env.cfg();
    cfg.hooks.post_bash.push(HookSpec {
        command: "touch hook-started; sleep 60".into(),
        timeout_s: Some(60),
    });
    let events = std::sync::Arc::new(std::sync::Mutex::new(Vec::new()));
    let sink = events.clone();
    let mut agent = Agent::create(env.root.path().join("sessions"), cfg)
        .barehand_home(env.home())
        .task("do the task")
        .on_event(move |e| sink.lock().unwrap().push(serde_json::to_value(e).unwrap()))
        .build()
        .unwrap();
    let (cancel, started) = (agent.cancel_token(), env.work().join("hook-started"));
    tokio::spawn(async move {
        while !started.exists() {
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
        cancel.cancel();
    });
    let out = agent.run_headless().await.unwrap();
    assert_eq!(out.status, SessionStatus::Interrupted);
    let events = events.lock().unwrap();
    let result = of_type(&events, "tool_result")[0];
    assert_eq!(result["exit_code"], 4);
    assert_eq!(result["error"], Value::Null);
    assert!(result["output"].as_str().unwrap().contains("finished"));
    assert!(Path::new(result["output_path"].as_str().unwrap()).exists());
    // The model sees the result too when the session resumes.
    assert!(outputs(agent.items())[0].contains("finished"));
}

#[tokio::test]
async fn events_mark_calls_that_never_ran() {
    let no_command = completed(json!([{"type": "function_call", "status": "completed",
        "call_id": "c1", "name": "bash", "arguments": "{}"}]));
    let env = Env::new(vec![no_command, call("c2", "true"), say("ok")]).await;
    let mut cfg = env.cfg();
    cfg.hooks.pre_bash.push(HookSpec {
        command: "echo not-allowed >&2; exit 1".into(),
        timeout_s: None,
    });
    let (_, events) = run_events(&env, cfg).await;
    let results = of_type(&events, "tool_result");
    assert_eq!(results.len(), 2);
    for r in &results {
        assert!(r["error"].is_string(), "{r}");
        assert_eq!(r["exit_code"], Value::Null);
        assert_eq!(r["output_path"], Value::Null);
    }
    assert!(
        results[1]["error"]
            .as_str()
            .unwrap()
            .contains("not-allowed")
    );
}

#[tokio::test]
async fn events_report_an_unenforceable_cost_cap_once() {
    let reply = json!({"id": "r", "status": "completed", "model": "gpt-5.4",
        "output": [bash_item("c1", "true", "completed")]});
    let env = Env::new(vec![sse("response.completed", reply)]).await;
    let mut cfg = env.cfg();
    cfg.max_cost_usd = Some(1.0);
    let (out, events) = run_events(&env, cfg).await;
    assert_eq!(out.status, SessionStatus::Error);
    let errors = of_type(&events, "error");
    assert_eq!(errors.len(), 1, "{events:?}");
    assert_eq!(errors[0]["message"], out.summary);
    assert_eq!(of_type(&events, "usage")[0]["cost_usd"], Value::Null);
}

#[tokio::test]
async fn events_report_only_cutoffs_that_go_on() {
    let env = Env::new(vec![incomplete(json!([message("part")]))]).await;
    let (out, events) = run_events(&env, env.cfg()).await;
    assert_eq!(out.status, SessionStatus::StoppedIncomplete);
    assert_eq!(of_type(&events, "usage").len(), 5);
    assert_eq!(of_type(&events, "recovery").len(), 4);
}

#[tokio::test]
async fn events_report_retries_and_recoveries() {
    let env = Env::new(vec![http_error(503, "busy"), empty(), say("ok")]).await;
    let mut cfg = env.cfg();
    cfg.request_max_retries = 1;
    let (out, events) = run_events(&env, cfg).await;
    assert_eq!(out.status, SessionStatus::Done);
    let kinds: Vec<&str> = events.iter().map(|e| e["type"].as_str().unwrap()).collect();
    assert_eq!(
        kinds,
        [
            "retry",
            "response_completed",
            "usage",
            "recovery",
            "response_completed",
            "usage",
            "assistant_message",
        ]
    );
    assert!(events[0]["error"].as_str().unwrap().contains("busy"));
    assert!(events[0]["delay_ms"].as_u64().unwrap() > 0);
    assert_eq!(events[3]["action"], "retry_empty_reply");
}

#[tokio::test]
async fn the_third_empty_reply_fails_with_exit_one() {
    let env = Env::new(vec![empty()]).await;
    let (out, agent) = run(&env, env.cfg()).await;
    assert_eq!(out.status, SessionStatus::Error);
    assert_eq!(out.exit_code, 1);
    assert_eq!(env.server.request_count(), 3);
    assert_eq!(agent.meta().turn, 1);
}

#[tokio::test]
async fn a_failing_post_turn_hook_does_not_fail_the_turn() {
    let env = Env::new(vec![say("ok")]).await;
    let mut cfg = env.cfg();
    cfg.hooks.post_turn = vec![
        HookSpec {
            command: "echo boom >&2; exit 3".into(),
            timeout_s: None,
        },
        HookSpec {
            command: "touch post-turn-ran".into(),
            timeout_s: None,
        },
    ];
    let (out, _agent) = run(&env, cfg).await;
    assert_eq!(out.status, SessionStatus::Done);
    assert_eq!(out.exit_code, 0);
    assert!(env.work().join("post-turn-ran").exists());
}

#[tokio::test]
async fn invalid_bash_arguments_become_tool_errors() {
    let env = Env::new(vec![
        completed(json!([{
            "type": "function_call", "status": "completed", "call_id": "c1",
            "name": "bash", "arguments": "{not json"
        }])),
        say("done"),
    ])
    .await;
    let (out, agent) = run(&env, env.cfg()).await;
    assert_eq!(out.status, SessionStatus::Done);
    assert!(outputs(agent.items())[0].contains("invalid arguments"));
    assert_eq!(agent.meta().bash_calls, 0);
}

// ----- startup recovery -----

/// A session on disk whose saved transcript is `items`.
fn saved_session(env: &Env, items: &[Value]) -> PathBuf {
    let agent = env.agent(env.cfg());
    let dir = agent.session().dir.clone();
    drop(agent);
    let bytes = TranscriptStore::serialize_items(items).unwrap();
    write_bytes_atomic(&dir.join("transcript.json"), &bytes).unwrap();
    write_bytes_atomic(&dir.join(".state/transcript.last_good.json"), &bytes).unwrap();
    let mut meta = disk_meta(&dir);
    meta["transcript_sha"] = json!(sha256_hex(&bytes));
    std::fs::write(dir.join(".state/meta.json"), meta.to_string()).unwrap();
    dir
}

fn write_inflight(dir: &Path, items: &[Value]) {
    std::fs::write(
        dir.join(".state/inflight.json"),
        serde_json::to_vec(items).unwrap(),
    )
    .unwrap();
}

#[tokio::test]
async fn crash_mid_bash_recovers_started_calls_from_inflight() {
    for edited in [false, true] {
        let env = Env::new(vec![say("ok")]).await;
        let first = user_text("task");
        let dir = saved_session(&env, std::slice::from_ref(&first));
        let batch = vec![
            json!({"type": "reasoning", "id": "rs_1", "summary": []}),
            bash_item("c1", "make deploy", "completed"),
        ];
        write_inflight(&dir, &batch);
        if edited {
            // bash edited transcript.json before the process died.
            let bytes =
                TranscriptStore::serialize_items(&[first.clone(), user_text("edited by bash")])
                    .unwrap();
            write_bytes_atomic(&dir.join("transcript.json"), &bytes).unwrap();
        }

        let mut agent = env.reopen(&dir, env.cfg());
        agent.start().unwrap();

        let items = agent.items().to_vec();
        let text = flat(&items);
        assert!(text.contains("\"call_id\":\"c1\""), "edited={edited}");
        let results = outputs(&items);
        assert_eq!(results.len(), 1, "edited={edited}: {results:?}");
        assert!(results[0].contains("[harness]"));
        assert!(text.contains("make deploy"), "the note names the command");
        assert_eq!(agent.meta().crashes, 1);
        assert_eq!(agent.meta().transcript_edit_pending, edited);
        assert!(!dir.join(".state/inflight.json").exists());
        assert_eq!(disk_items(&dir.join("transcript.json")), items);

        // The recovered transcript is accepted by the next call.
        let out = agent.run_turn(false).await.unwrap();
        assert_eq!(out.status, SessionStatus::Done);
        let sent = env.server.requests()[0].json();
        assert!(flat(sent["input"].as_array().unwrap()).contains("make deploy"));
    }
}

#[tokio::test]
async fn an_inflight_batch_already_in_the_transcript_is_not_merged_twice() {
    let env = Env::new(vec![say("ok")]).await;
    let batch = vec![bash_item("c1", "ls", "completed")];
    let items = vec![
        user_text("task"),
        batch[0].clone(),
        json!({"type": "function_call_output", "call_id": "c1", "output": "done"}),
    ];
    let dir = saved_session(&env, &items);
    write_inflight(&dir, &batch);
    let mut agent = env.reopen(&dir, env.cfg());
    agent.start().unwrap();
    assert_eq!(agent.items(), items.as_slice());
    assert!(!dir.join(".state/inflight.json").exists());
}

#[tokio::test]
async fn startup_falls_back_to_last_good_clears_the_edit_and_saves_after_repair() {
    let env = Env::new(vec![say("ok")]).await;
    let items = vec![user_text("task"), bash_item("c1", "ls", "completed")];
    let dir = saved_session(&env, &items);
    // A broken edit: transcript.json is unusable, and meta says an edit is pending.
    std::fs::write(dir.join("transcript.json"), "not json").unwrap();
    let mut meta = disk_meta(&dir);
    meta["transcript_edit_pending"] = json!(true);
    meta["rollback_tried_with_tail"] = json!(true);
    std::fs::write(dir.join(".state/meta.json"), meta.to_string()).unwrap();

    let mut agent = env.reopen(&dir, env.cfg());
    agent.start().unwrap();
    assert!(!agent.meta().transcript_edit_pending);
    assert!(!agent.meta().rollback_tried_with_tail);
    assert_eq!(outputs(agent.items()).len(), 1, "open call was repaired");
    // The saved file already holds the repair.
    assert_eq!(disk_items(&dir.join("transcript.json")), agent.items());
    let meta = disk_meta(&dir);
    assert_eq!(meta["transcript_edit_pending"], false);
    assert_eq!(
        meta["transcript_sha"],
        sha256_hex(&std::fs::read(dir.join("transcript.json")).unwrap())
    );
}

#[tokio::test]
async fn a_second_agent_on_the_same_session_is_refused() {
    let env = Env::new(vec![say("ok")]).await;
    let agent = env.agent(env.cfg());
    let dir = agent.session().dir.clone();
    let err = Agent::open(&dir)
        .barehand_home(env.home())
        .config(env.cfg())
        .build()
        .err()
        .expect("the lock is held");
    assert!(err.to_string().contains("locked"), "{err}");
}

// ----- cancellation and signals -----

#[tokio::test]
async fn cancelling_mid_bash_closes_open_calls_and_marks_interrupted() {
    let env = Env::new(vec![completed(json!([
        bash_item("c1", "sleep 30", "completed"),
        bash_item("c2", "echo never", "completed"),
    ]))])
    .await;
    let mut agent = env.agent(env.cfg());
    let token = agent.cancel_token();
    tokio::spawn(async move {
        tokio::time::sleep(Duration::from_millis(1500)).await;
        token.cancel();
    });
    let out = agent.run_turn(false).await.unwrap();
    assert_eq!(out.status, SessionStatus::Interrupted);
    let results = outputs(agent.items());
    assert_eq!(results.len(), 2, "{results:?}");
    assert!(results.iter().all(|r| r.contains("interrupted")));
    assert!(flat(agent.items()).contains("the user interrupted your previous turn"));
    let dir = agent.session().dir.clone();
    assert_eq!(disk_meta(&dir)["status"], "interrupted");
    assert_eq!(disk_items(&dir.join("transcript.json")), agent.items());
}

/// The edit ends in an open call, so its result lands after the turn's own calls.
#[tokio::test]
async fn interrupting_with_an_edit_pending_keeps_the_turn_paired_through_a_rollback() {
    let env = Env::new(vec![
        completed(json!([
            bash_item(
                "c1",
                "cat edited.json > \"$(cat tpath)\"; echo EARLIER-OUTPUT",
                "completed"
            ),
            bash_item("c2", "touch started; sleep 30", "completed"),
        ])),
        http_error(400, BAD_HISTORY),
        say("recovered"),
    ])
    .await;
    let dir = saved_session(&env, &[user_text("task")]);
    prepare_edit(
        &env,
        &dir,
        &[bad_item(), bash_item("open1", "true", "completed")],
    );
    let mut agent = env.reopen(&dir, env.cfg());
    let (token, started) = (agent.cancel_token(), env.work().join("started"));
    tokio::spawn(async move {
        while !started.exists() {
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
        token.cancel();
    });
    let out = agent.run_turn(false).await.unwrap();
    assert_eq!(out.status, SessionStatus::Interrupted);
    assert!(agent.meta().transcript_edit_pending);
    let results = |items: &[Value]| {
        let mut ids: Vec<String> = items
            .iter()
            .filter(|i| i["type"] == "function_call_output")
            .map(|i| i["call_id"].as_str().unwrap().to_string())
            .collect();
        ids.sort();
        ids
    };
    assert_eq!(results(agent.items()), ["c1", "c2", "open1"]);
    assert_eq!(disk_items(&dir.join("transcript.json")), agent.items());

    // The API rejects the edit: Stage 1 keeps the interrupted turn, each item once.
    agent.rearm();
    let out = agent.run_turn(false).await.unwrap();
    assert_eq!(out.status, SessionStatus::Done, "{}", out.text);
    let sent = env.server.requests()[2].json();
    let input = sent["input"].as_array().unwrap();
    assert_eq!(results(input), ["c1", "c2"]);
    let text = flat(input);
    assert!(!text.contains("BADEDIT"), "{text}");
    let note = "the user interrupted your previous turn";
    assert_eq!(text.matches(note).count(), 1, "{text}");
}

#[cfg(feature = "cli")]
mod binary {
    use super::*;
    use std::io::Write;
    use std::process::{Command, Output, Stdio};

    /// A container-mode session directory for the real binary.
    fn container(env: &Env, task: &str) -> PathBuf {
        let dir = env.root.path().join("container");
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join("task.md"), task).unwrap();
        let cfg = json!({
            "api_base": env.server.api_base(),
            "auth": "none",
            "workdir": env.work(),
            "request_max_retries": 0,
            "stream_max_retries": 0,
            "unbounded_connection_retries": false,
        });
        std::fs::write(dir.join("config.json"), cfg.to_string()).unwrap();
        dir
    }

    fn spawn(env: &Env, dir: &Path) -> std::process::Child {
        spawn_with_sighup(env, dir, libc::SIG_DFL)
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

    /// `SIGHUP` as by default, whatever the test runner inherited (`nohup`).
    fn default_sighup(cmd: &mut Command) {
        use std::os::unix::process::CommandExt;
        // SAFETY: `signal` is async-signal-safe.
        unsafe {
            cmd.pre_exec(|| {
                libc::signal(libc::SIGHUP, libc::SIG_DFL);
                Ok(())
            });
        }
    }

    /// [`spawn`] with `SIGHUP` set to `action`, whatever the test runner inherited (`nohup`).
    fn spawn_with_sighup(env: &Env, dir: &Path, action: libc::sighandler_t) -> std::process::Child {
        use std::os::unix::process::CommandExt;
        let mut cmd = Command::new(env!("CARGO_BIN_EXE_barehand"));
        cmd.arg("--session")
            .arg(dir)
            .env("BAREHAND_HOME", env.home())
            .env("HOME", env.root.path().join("user"))
            .env_remove("BAREHAND_SESSION")
            .stdout(Stdio::piped())
            .stderr(Stdio::piped());
        // SAFETY: `signal` is async-signal-safe.
        unsafe {
            cmd.pre_exec(move || {
                libc::signal(libc::SIGHUP, action);
                Ok(())
            });
        }
        cmd.spawn().unwrap()
    }

    async fn wait(mut child: std::process::Child) -> std::process::Output {
        tokio::task::spawn_blocking(move || {
            let _ = &mut child;
            child.wait_with_output().unwrap()
        })
        .await
        .unwrap()
    }

    #[tokio::test(flavor = "multi_thread")]
    async fn container_mode_prints_the_reply_and_exits_zero() {
        let env = Env::new(vec![say("the final reply")]).await;
        let dir = container(&env, "say something");
        let out = wait(spawn(&env, &dir)).await;
        assert_eq!(out.status.code(), Some(0), "{out:?}");
        assert_eq!(String::from_utf8_lossy(&out.stdout), "the final reply\n");
        assert_eq!(
            std::fs::read_to_string(dir.join("log/result.md")).unwrap(),
            "# done\n\nthe final reply\n"
        );
    }

    /// Undoing a provider switch moved it out of `transcript.json`.
    #[tokio::test(flavor = "multi_thread")]
    async fn an_edit_that_was_set_aside_is_reported_on_stderr_once() {
        let env = Env::new(vec![say("ok")]).await;
        let dir = container(&env, "say something");
        let state = dir.join(".state");
        std::fs::create_dir_all(&state).unwrap();
        std::fs::write(state.join("switch_edit.abc.json"), "{edit").unwrap();
        let list = state.join("switch_edits.unreported");
        std::fs::write(&list, "switch_edit.abc.json\n").unwrap();
        for expected in [1, 0] {
            let out = wait(spawn(&env, &dir)).await;
            assert_eq!(out.status.code(), Some(0), "{out:?}");
            let stderr = String::from_utf8_lossy(&out.stderr);
            let reports = stderr.matches("switch_edit.abc.json").count();
            assert_eq!(reports, expected, "{stderr}");
            assert!(!list.exists());
        }
        assert!(state.join("switch_edit.abc.json").exists());
    }

    #[tokio::test(flavor = "multi_thread")]
    async fn bounded_stops_exit_two_through_the_binary() {
        let env = Env::new(vec![call("c1", "true")]).await;
        let dir = container(&env, "loop forever");
        let child = Command::new(env!("CARGO_BIN_EXE_barehand"))
            .args(["--session"])
            .arg(&dir)
            .args(["--max-turns", "2"])
            .env("BAREHAND_HOME", env.home())
            .env("HOME", env.root.path().join("user"))
            .env_remove("BAREHAND_SESSION")
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .unwrap();
        let out = wait(child).await;
        assert_eq!(out.status.code(), Some(2), "{out:?}");
    }

    /// Runs the binary with `args` and `ANTHROPIC_CUSTOM_HEADERS` set to `env_headers`.
    async fn run_with_headers(
        env: &Env,
        dir: &Path,
        args: &[&str],
        env_headers: &str,
    ) -> std::process::Output {
        let child = Command::new(env!("CARGO_BIN_EXE_barehand"))
            .arg("--session")
            .arg(dir)
            .args(args)
            .env("BAREHAND_HOME", env.home())
            .env("HOME", env.root.path().join("user"))
            .env("ANTHROPIC_CUSTOM_HEADERS", env_headers)
            .env_remove("BAREHAND_SESSION")
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .unwrap();
        wait(child).await
    }

    fn files_under(dir: &Path, out: &mut Vec<PathBuf>) {
        for entry in std::fs::read_dir(dir).unwrap() {
            let path = entry.unwrap().path();
            if path.is_dir() {
                files_under(&path, out);
            } else {
                out.push(path);
            }
        }
    }

    #[tokio::test(flavor = "multi_thread")]
    async fn anthropic_headers_follow_env_config_cli_precedence_and_stay_off_disk() {
        let reply = Reply::json(&json!({
            "id": "m", "type": "message", "role": "assistant", "model": "claude-sonnet-4-6",
            "content": [{"type": "text", "text": "hi"}], "stop_reason": "end_turn",
            "usage": {"input_tokens": 1, "output_tokens": 1},
        }));
        let env = Env::new(vec![reply]).await;
        let dir = container(&env, "say something");
        std::fs::create_dir_all(env.home()).unwrap();
        let user_cfg = json!({"extra_headers": {"X-B": "val-cfg-b", "X-C": "val-cfg-c"}});
        std::fs::write(env.home().join("config.json"), user_cfg.to_string()).unwrap();
        let api_base = env.server.root();
        let out = run_with_headers(
            &env,
            &dir,
            &[
                "--provider",
                "anthropic",
                "--api-base",
                &api_base,
                "-H",
                "x-c: val-cli-c",
                "--header",
                "x-d: val-cli-d",
            ],
            "x-a: val-env-a\nx-b: val-env-b\nx-c: val-env-c",
        )
        .await;
        assert_eq!(out.status.code(), Some(0), "{out:?}");
        let req = &env.server.requests()[0];
        for (name, want) in [
            ("x-a", "val-env-a"),
            ("x-b", "val-cfg-b"),
            ("x-c", "val-cli-c"),
            ("x-d", "val-cli-d"),
        ] {
            let got: Vec<_> = req.headers.get_all(name).iter().collect();
            assert_eq!(got, [want], "{name}");
        }

        // The session and the call traces (under the home directory) hold no value.
        let mut files = Vec::new();
        files_under(&dir, &mut files);
        files_under(&env.home().join("trace"), &mut files);
        for name in ["transcript.json", "journal.jsonl"] {
            assert!(files.iter().any(|f| f.ends_with(name)), "{name}: {files:?}");
        }
        assert!(files.iter().any(|f| f.starts_with(env.home())), "no trace");
        for f in files {
            let raw = std::fs::read(&f).unwrap();
            let text = String::from_utf8_lossy(&raw);
            for value in ["val-env", "val-cfg", "val-cli"] {
                assert!(!text.contains(value), "{value} in {}", f.display());
            }
        }
    }

    #[tokio::test(flavor = "multi_thread")]
    async fn anthropic_custom_headers_are_ignored_by_other_providers() {
        let env = Env::new(vec![say("ok")]).await;
        let dir = container(&env, "say something");
        let out = run_with_headers(&env, &dir, &["-H", "x-b: cli"], "x-a: env").await;
        assert_eq!(out.status.code(), Some(0), "{out:?}");
        let req = &env.server.requests()[0];
        assert_eq!(req.header("x-a"), None);
        assert_eq!(req.header("x-b"), Some("cli"));
    }

    #[tokio::test(flavor = "multi_thread")]
    async fn invalid_headers_exit_one_before_any_request_or_session_state() {
        let env = Env::new(vec![say("never")]).await;
        let dir = container(&env, "say something");
        for (args, env_headers) in [
            (&["-H", "s3cret"][..], ""),
            (&["-H", "bad name: s3cret"][..], ""),
            (&["-H", "Authorization Basic s3cret:pw"][..], ""),
            (&["-H", "x-a: s3cret\u{e9}"][..], ""),
            (&["--provider", "anthropic"][..], "s3cret"),
            (&["--provider", "anthropic"][..], "bad name: s3cret"),
        ] {
            let out = run_with_headers(&env, &dir, args, env_headers).await;
            assert_eq!(out.status.code(), Some(1), "{args:?}: {out:?}");
            let stderr = String::from_utf8_lossy(&out.stderr);
            assert!(stderr.to_lowercase().contains("header"), "{stderr}");
            assert!(!stderr.contains("s3cret"), "{stderr}");
        }
        assert_eq!(env.server.request_count(), 0);
        assert!(!dir.join(".state").exists());
    }

    #[tokio::test(flavor = "multi_thread")]
    async fn a_missing_session_dir_exits_one() {
        let out = wait(
            Command::new(env!("CARGO_BIN_EXE_barehand"))
                .args(["--session", "/nonexistent/barehand-session"])
                .env_remove("BAREHAND_SESSION")
                .stdout(Stdio::piped())
                .stderr(Stdio::piped())
                .spawn()
                .unwrap(),
        )
        .await;
        assert_eq!(out.status.code(), Some(1));
    }

    /// Runs the binary in the work directory with `input` piped to stdin.
    async fn run_with_stdin(env: &Env, args: &[&std::ffi::OsStr], input: &[u8]) -> Output {
        let mut child = Command::new(env!("CARGO_BIN_EXE_barehand"))
            .args(args)
            .current_dir(env.work())
            .env("BAREHAND_HOME", env.home())
            .env("HOME", env.root.path().join("user"))
            .env_remove("BAREHAND_SESSION")
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .unwrap();
        // Dropping the handle closes the pipe. A child that never reads stdin may exit first.
        let _ = child.stdin.take().unwrap().write_all(input);
        wait(child).await
    }

    /// Points runs without `--session` at the mock server.
    fn home_config(env: &Env) {
        let dir = container(env, "unused");
        std::fs::create_dir_all(env.home()).unwrap();
        std::fs::copy(dir.join("config.json"), env.home().join("config.json")).unwrap();
    }

    /// Every text part in the input of the first request.
    fn sent_texts(env: &Env) -> Vec<String> {
        let body = env.server.requests()[0].json();
        body["input"]
            .as_array()
            .unwrap()
            .iter()
            .filter_map(|item| item["content"].as_array())
            .flatten()
            .filter_map(|part| part["text"].as_str().map(str::to_string))
            .collect()
    }

    #[tokio::test(flavor = "multi_thread")]
    async fn a_dash_prompt_reads_a_multi_line_task_from_stdin() {
        for flag in ["-p", "--prompt"] {
            let env = Env::new(vec![say("the final reply")]).await;
            home_config(&env);
            let task = "summarize this repo\n\n- first\n- caf\u{e9}\n";
            let out = run_with_stdin(&env, &[flag.as_ref(), "-".as_ref()], task.as_bytes()).await;
            assert_eq!(out.status.code(), Some(0), "{out:?}");
            assert_eq!(String::from_utf8_lossy(&out.stdout), "the final reply\n");
            let texts = sent_texts(&env);
            assert!(texts.iter().any(|t| t == task), "{texts:?}");
        }
    }

    #[tokio::test(flavor = "multi_thread")]
    async fn a_dash_prompt_overrides_the_session_task() {
        let env = Env::new(vec![say("ok")]).await;
        let dir = container(&env, "task from the file");
        // Larger than a pipe buffer and than Linux's 128 KiB limit on one argument.
        let task = format!("task from stdin {}", "x".repeat(200 * 1024));
        let args = [
            "--session".as_ref(),
            dir.as_os_str(),
            "-p".as_ref(),
            "-".as_ref(),
        ];
        let out = run_with_stdin(&env, &args, task.as_bytes()).await;
        assert_eq!(out.status.code(), Some(0), "{:?}", out.status);
        let texts = sent_texts(&env);
        assert!(texts.contains(&task));
        assert!(!texts.iter().any(|t| t.contains("task from the file")));
    }

    #[tokio::test(flavor = "multi_thread")]
    async fn an_empty_or_unreadable_stdin_prompt_exits_one_without_a_session() {
        let env = Env::new(vec![say("never sent")]).await;
        home_config(&env);
        let cases: [(&[u8], &str); 3] = [
            (b"", "prompt on stdin is empty"),
            (b" \n\t\n", "prompt on stdin is empty"),
            (b"\xff\xfe", "cannot read the prompt from stdin"),
        ];
        for (input, expected) in cases {
            let out = run_with_stdin(&env, &["-p".as_ref(), "-".as_ref()], input).await;
            assert_eq!(out.status.code(), Some(1), "{out:?}");
            let stderr = String::from_utf8_lossy(&out.stderr);
            assert!(stderr.contains(expected), "{stderr}");
            assert!(out.stdout.is_empty(), "{out:?}");
        }
        assert_eq!(env.server.request_count(), 0);
        assert!(!env.home().join("sessions").exists());
    }

    #[tokio::test(flavor = "multi_thread")]
    async fn a_literal_prompt_ignores_stdin() {
        let env = Env::new(vec![say("ok")]).await;
        home_config(&env);
        let args = ["-p".as_ref(), "literal -".as_ref()];
        let out = run_with_stdin(&env, &args, b"from stdin").await;
        assert_eq!(out.status.code(), Some(0), "{out:?}");
        let texts = sent_texts(&env);
        assert!(texts.iter().any(|t| t == "literal -"), "{texts:?}");
        assert!(!texts.iter().any(|t| t.contains("from stdin")));
    }

    async fn no_tools_run(env: &Env) -> std::process::Output {
        std::fs::create_dir_all(env.home()).unwrap();
        let cfg = json!({
            "api_base": env.server.api_base(),
            "auth": "none",
            "workdir": env.work(),
            "request_max_retries": 0,
            "stream_max_retries": 0,
            "unbounded_connection_retries": false,
            "request_extra": {"tools": [{"type": "web_search"}]},
        });
        std::fs::write(env.home().join("config.json"), cfg.to_string()).unwrap();
        let child = Command::new(env!("CARGO_BIN_EXE_barehand"))
            .args(["-p", "classify this", "--no-tools"])
            .env("BAREHAND_HOME", env.home())
            .env("HOME", env.root.path().join("user"))
            .env_remove("BAREHAND_SESSION")
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .unwrap();
        wait(child).await
    }

    #[tokio::test(flavor = "multi_thread")]
    async fn the_no_tools_flag_sends_no_tools_and_prints_the_reply() {
        let env = Env::new(vec![say("benign")]).await;
        let out = no_tools_run(&env).await;
        assert_eq!(out.status.code(), Some(0), "{out:?}");
        assert_eq!(String::from_utf8_lossy(&out.stdout), "benign\n");
        let stderr = String::from_utf8_lossy(&out.stderr);
        assert!(stderr.contains("ignored request_extra.tools"), "{stderr}");
        assert_eq!(env.server.requests()[0].json()["tools"], json!([]));
    }

    #[tokio::test(flavor = "multi_thread")]
    async fn the_no_tools_flag_rejects_a_tool_call_with_exit_one() {
        let env = Env::new(vec![call("c1", "touch marker")]).await;
        let out = no_tools_run(&env).await;
        assert_eq!(out.status.code(), Some(1), "{out:?}");
        assert!(out.stdout.is_empty(), "{out:?}");
        assert!(String::from_utf8_lossy(&out.stderr).contains("tools are disabled"));
        assert!(!env.work().join("marker").exists());
    }

    // ----- --json -----

    /// The result of `task`, which reads from and reaps the child `pid`. After a minute the
    /// child is killed, which lets `task` finish, and the test fails.
    async fn or_kill<T>(pid: i32, mut task: tokio::task::JoinHandle<T>) -> T {
        if let Ok(done) = tokio::time::timeout(Duration::from_secs(60), &mut task).await {
            return done.unwrap();
        }
        // SAFETY: `task` has not reaped the child yet.
        unsafe { libc::kill(pid, libc::SIGKILL) };
        let _ = task.await;
        panic!("the process stalled");
    }

    fn json_command(env: &Env, dir: &Path) -> Command {
        let mut cmd = Command::new(env!("CARGO_BIN_EXE_barehand"));
        cmd.arg("--session")
            .arg(dir)
            .arg("--json")
            .env("BAREHAND_HOME", env.home())
            .env("HOME", env.root.path().join("user"))
            .env_remove("BAREHAND_SESSION")
            .stdout(Stdio::piped())
            .stderr(Stdio::piped());
        cmd
    }

    /// Parses stdout, checking what holds for every `--json` stream.
    fn parse_events(stdout: &[u8]) -> Vec<Value> {
        let text = std::str::from_utf8(stdout).unwrap();
        assert!(text.ends_with('\n'), "{text}");
        let events: Vec<Value> = text
            .lines()
            .map(|l| serde_json::from_str(l).unwrap_or_else(|e| panic!("{e}: {l}")))
            .collect();
        for e in &events {
            assert!(e["type"].is_string() && e["ts"].is_f64(), "{e}");
        }
        let ends = events.iter().filter(|e| e["type"] == "session_end").count();
        assert_eq!(ends, 1, "{events:?}");
        assert_eq!(events.last().unwrap()["type"], "session_end");
        events
    }

    fn types(events: &[Value]) -> Vec<&str> {
        events.iter().map(|e| e["type"].as_str().unwrap()).collect()
    }

    fn find<'a>(events: &'a [Value], kind: &str) -> &'a Value {
        events
            .iter()
            .find(|e| e["type"] == kind)
            .unwrap_or_else(|| panic!("no {kind}: {events:?}"))
    }

    #[tokio::test(flavor = "multi_thread")]
    async fn json_events_arrive_while_the_tool_runs() {
        use std::io::{BufRead, BufReader, Read};
        // The command ends only once the test has read its `tool_call` line (or gives up, so
        // a failure leaves no endless loop behind).
        let cmd =
            "for i in $(seq 2000); do [ -e gate ] && break; sleep 0.05; done; echo opened; exit 3";
        let env = Env::new(vec![call("c1", cmd), Reply::sse("responses_text.sse")]).await;
        let dir = container(&env, "wait for the gate");
        let gate = env.work().join("gate");
        let mut child = json_command(&env, &dir).spawn().unwrap();
        let pid = child.id() as i32;
        let (stdout, code) = or_kill(
            pid,
            tokio::task::spawn_blocking(move || {
                let mut reader = BufReader::new(child.stdout.take().unwrap());
                let mut all = String::new();
                loop {
                    let start = all.len();
                    assert!(reader.read_line(&mut all).unwrap() > 0, "early EOF: {all}");
                    if all[start..].contains("\"tool_call\"") {
                        break;
                    }
                }
                std::fs::write(&gate, "").unwrap();
                reader.read_to_string(&mut all).unwrap();
                (all, child.wait().unwrap().code())
            }),
        )
        .await;
        assert_eq!(code, Some(0), "{stdout}");

        let events = parse_events(stdout.as_bytes());
        let start = &events[0];
        assert_eq!(start["type"], "session_start");
        assert_eq!(start["session_id"], disk_meta(&dir)["session_id"]);
        assert_eq!(start["session_dir"], dir.to_string_lossy().as_ref());
        assert_eq!(start["provider"], "openai-responses");
        assert!(start["model"].is_string());

        let tool = find(&events, "tool_call");
        assert_eq!(tool["turn"], 1);
        assert_eq!(tool["call_id"], "c1");
        assert_eq!(tool["command"], cmd);
        let result = find(&events, "tool_result");
        assert_eq!(result["call_id"], "c1");
        assert_eq!(result["command"], cmd);
        assert_eq!(result["exit_code"], 3);
        assert_eq!(result["error"], Value::Null);
        assert!(result["output"].as_str().unwrap().contains("opened"));
        assert!(Path::new(result["output_path"].as_str().unwrap()).exists());

        let text: String = events
            .iter()
            .filter(|e| e["type"] == "text_delta")
            .map(|e| e["text"].as_str().unwrap())
            .collect();
        assert!(!text.is_empty());
        assert_eq!(find(&events, "assistant_message")["text"], text);

        let usages: Vec<&Value> = events.iter().filter(|e| e["type"] == "usage").collect();
        assert_eq!(usages.len(), 2);
        assert_eq!(usages[0]["input_tokens"], 100);
        assert_eq!(usages[0]["cached_tokens"], 40);
        assert!(usages[0]["cost_usd"].as_f64().unwrap() > 0.0);
        let end = events.last().unwrap();
        assert_eq!(end["status"], "done");
        assert_eq!(end["summary"], text);
        assert_eq!(end["exit_code"], 0);
        assert_eq!(end["turns"], 2);
        assert_eq!(end["usage"], usages[1]["total"]);
        let sum = |k: &str| usages.iter().map(|u| u[k].as_u64().unwrap()).sum::<u64>();
        assert_eq!(end["usage"]["input_tokens"], sum("input_tokens"));
        assert_eq!(end["usage"]["output_tokens"], sum("output_tokens"));
    }

    #[tokio::test(flavor = "multi_thread")]
    async fn json_reports_bounded_stops_and_unrunnable_calls() {
        let bad = completed(json!([{"type": "function_call", "status": "completed",
            "call_id": "c1", "name": "nope", "arguments": "{}"}]));
        let env = Env::new(vec![bad]).await;
        let dir = container(&env, "loop forever");
        let child = json_command(&env, &dir)
            .args(["--max-turns", "1"])
            .spawn()
            .unwrap();
        let out = wait(child).await;
        assert_eq!(out.status.code(), Some(2), "{out:?}");
        let events = parse_events(&out.stdout);
        let result = find(&events, "tool_result");
        assert!(result["error"].as_str().unwrap().contains("unknown tool"));
        assert_eq!(result["exit_code"], Value::Null);
        let end = events.last().unwrap();
        assert_eq!(end["status"], "stopped_max_turns");
        assert_eq!(end["exit_code"], 2);
        assert_eq!(end["usage"]["model_calls"], 1);
    }

    #[tokio::test(flavor = "multi_thread")]
    async fn json_reports_model_errors() {
        let env = Env::new(vec![http_error(500, "boom")]).await;
        let dir = container(&env, "fail");
        let path = dir.join("config.json");
        let mut cfg: Value = serde_json::from_slice(&std::fs::read(&path).unwrap()).unwrap();
        cfg["request_extra"] = json!({"model": "my-model"});
        std::fs::write(&path, cfg.to_string()).unwrap();
        let out = wait(json_command(&env, &dir).spawn().unwrap()).await;
        assert_eq!(out.status.code(), Some(1), "{out:?}");
        let events = parse_events(&out.stdout);
        assert_eq!(types(&events), ["session_start", "error", "session_end"]);
        assert_eq!(events[0]["model"], "my-model");
        assert!(events[1]["message"].as_str().unwrap().contains("boom"));
        assert_eq!(events[2]["status"], "error");
    }

    #[tokio::test(flavor = "multi_thread")]
    async fn json_closes_the_running_call_on_a_signal() {
        use std::io::{BufRead, BufReader, Read};
        let env = Env::new(vec![call("c1", "sleep 100")]).await;
        let dir = container(&env, "sleep");
        let mut child = json_command(&env, &dir).spawn().unwrap();
        let pid = child.id() as i32;
        let (stdout, code) = or_kill(
            pid,
            tokio::task::spawn_blocking(move || {
                let mut reader = BufReader::new(child.stdout.take().unwrap());
                let mut all = String::new();
                while !all.contains("\"tool_call\"") {
                    assert!(reader.read_line(&mut all).unwrap() > 0, "early EOF: {all}");
                }
                // SAFETY: `pid` is our own live child.
                assert_eq!(unsafe { libc::kill(pid, libc::SIGTERM) }, 0);
                reader.read_to_string(&mut all).unwrap();
                (all, child.wait().unwrap().code())
            }),
        )
        .await;
        assert_eq!(code, Some(143), "{stdout}");
        let events = parse_events(stdout.as_bytes());
        let result = find(&events, "tool_result");
        assert!(result["error"].as_str().unwrap().contains("interrupted"));
        let end = events.last().unwrap();
        assert_eq!(end["status"], "interrupted");
        assert_eq!(end["exit_code"], 143);
    }

    async fn exit_code(mut child: std::process::Child) -> Option<i32> {
        let pid = child.id() as i32;
        let waiting = tokio::task::spawn_blocking(move || child.wait().unwrap().code());
        or_kill(pid, waiting).await
    }

    #[tokio::test(flavor = "multi_thread")]
    async fn an_unread_stdout_stalls_neither_the_run_nor_the_first_signal() {
        // The message alone overfills the pipe, yet the command after it must run.
        let env = Env::new(vec![completed(json!([
            message(&"x".repeat(1 << 20)),
            bash_item("c1", "touch started; sleep 100", "completed"),
        ]))])
        .await;
        let dir = container(&env, "say a lot, then sleep");
        let mut child = json_command(&env, &dir).spawn().unwrap();
        let _unread = child.stdout.take().unwrap();
        let started = env.work().join("started");
        for _ in 0..1200 {
            if started.exists() {
                break;
            }
            tokio::time::sleep(Duration::from_millis(50)).await;
        }
        if !started.exists() {
            child.kill().unwrap();
            panic!("the run stalled on stdout");
        }
        // SAFETY: the pid is our own live child.
        assert_eq!(unsafe { libc::kill(child.id() as i32, libc::SIGTERM) }, 0);
        assert_eq!(exit_code(child).await, Some(143));
        assert_eq!(disk_meta(&dir)["status"], "interrupted");
    }

    #[tokio::test(flavor = "multi_thread")]
    async fn a_process_killed_mid_response_leaves_the_totals_incomplete() {
        use std::io::{BufRead, BufReader};
        let env = Env::new(vec![
            Reply::sse("responses_text.sse").hang_after_frames(5),
            say("ok"),
        ])
        .await;
        let dir = container(&env, "task");
        let mut child = json_command(&env, &dir).spawn().unwrap();
        let pid = child.id() as i32;
        let reading = tokio::task::spawn_blocking(move || {
            let mut reader = BufReader::new(child.stdout.take().unwrap());
            let mut line = String::new();
            while !line.contains("\"text_delta\"") {
                line.clear();
                assert!(reader.read_line(&mut line).unwrap() > 0, "early EOF");
            }
            // SIGKILL: nothing in the process gets to run.
            child.kill().unwrap();
            child.wait().unwrap();
        });
        or_kill(pid, reading).await;

        let out = wait(json_command(&env, &dir).spawn().unwrap()).await;
        assert_eq!(out.status.code(), Some(0), "{out:?}");
        let events = parse_events(&out.stdout);
        assert_eq!(find(&events, "usage")["reported"], true);
        let end = events.last().unwrap();
        assert_eq!(end["usage"]["complete"], false);
        assert_eq!(end["usage"]["cost_usd"], Value::Null);
    }

    #[tokio::test(flavor = "multi_thread")]
    async fn a_signal_right_after_session_start_still_ends_the_stream() {
        use std::io::{BufRead, BufReader, Read};
        let env = Env::new(vec![say("never arrives").delay(Duration::from_secs(120))]).await;
        let dir = container(&env, "task");
        let mut child = json_command(&env, &dir).spawn().unwrap();
        let pid = child.id() as i32;
        let mut reader = BufReader::new(child.stdout.take().unwrap());
        let reading = tokio::task::spawn_blocking(move || {
            let mut all = String::new();
            reader.read_line(&mut all).unwrap();
            // SAFETY: `pid` is our own live child.
            assert_eq!(unsafe { libc::kill(pid, libc::SIGTERM) }, 0);
            reader.read_to_string(&mut all).unwrap();
            all
        });
        assert_eq!(exit_code(child).await, Some(143));
        let events = parse_events(reading.await.unwrap().as_bytes());
        assert_eq!(events[0]["type"], "session_start");
        assert_eq!(events.last().unwrap()["status"], "interrupted");
    }

    /// Moves to the process group of `barehand`, so the end of the run waits for it.
    const HARD_TO_KILL: &str = r#"exec perl -e 'setpgrp(0, getpgrp(getppid())) or die; open(F, ">started"); for (1..600) { last if -e "go"; select(undef, undef, undef, 0.05) } open(F, ">ended")'"#;

    /// The second `SIGHUP` of a closed terminal can still arrive when the run that the first one
    /// ended is over, and must not cut off `session_end`. A `SIGINT` or `SIGTERM` as late as that
    /// was not sent together with the `SIGHUP`, and ends the process at once.
    #[tokio::test(flavor = "multi_thread")]
    async fn only_a_repeated_sighup_after_a_hung_up_run_waits_for_session_end() {
        use std::io::{BufRead, BufReader, Read};
        /// Like [`HARD_TO_KILL`], but leaves a child in the group of the command, and creates
        /// `cancelled` when the run kills that one.
        const REPORTS_CANCEL: &str = r#"sleep 100 & exec perl -e 'setpgrp(0, getpgrp(getppid())) or die; open(F, ">started"); wait(); open(F, ">cancelled"); for (1..600) { last if -e "go"; select(undef, undef, undef, 0.05) }'"#;
        /// Sends `signal` once the run has ended with `status`. Before that, the cleanup takes
        /// longer than the time in which signals count as sent together.
        async fn round(command: &str, status: &'static str, code: i32, signal: i32) {
            // The message overfills the pipe, so `session_end` waits for the reader.
            let env = Env::new(vec![completed(json!([
                message(&"x".repeat(1 << 20)),
                bash_item("c1", command, "completed"),
            ]))])
            .await;
            let dir = container(&env, "say a lot, then wait");
            let mut cmd = json_command(&env, &dir);
            default_sighup(&mut cmd);
            let mut child = cmd.spawn().unwrap();
            let pid = child.id() as i32;
            let work = env.work();
            let run = tokio::task::spawn_blocking(move || {
                while !work.join("started").exists() {
                    std::thread::sleep(Duration::from_millis(20));
                }
                // SAFETY: `pid` is our own child, not reaped yet.
                let send = |sig| assert_eq!(unsafe { libc::kill(pid, sig) }, 0);
                send(libc::SIGHUP);
                // The time counts from the arrival of the `SIGHUP`, not from when it was sent.
                let deadline = std::time::Instant::now() + Duration::from_secs(20);
                while !work.join("cancelled").exists() {
                    assert!(std::time::Instant::now() < deadline, "not cancelled");
                    std::thread::sleep(Duration::from_millis(20));
                }
                std::thread::sleep(Duration::from_millis(200));
                std::fs::write(work.join("go"), "").unwrap();
                let mut stderr = BufReader::new(child.stderr.take().unwrap());
                let mut line = String::new();
                while line != format!("barehand: {status}\n") {
                    line.clear();
                    assert!(stderr.read_line(&mut line).unwrap() > 0, "early EOF");
                }
                send(signal);
                if signal != libc::SIGHUP {
                    // Nobody reads stdout, so only the signal gives this exit code.
                    return (Vec::new(), child.wait().unwrap().code());
                }
                std::thread::sleep(Duration::from_millis(300));
                let mut out = Vec::new();
                child.stdout.take().unwrap().read_to_end(&mut out).unwrap();
                (out, child.wait().unwrap().code())
            });
            let (out, exit) = or_kill(pid, run).await;
            if signal != libc::SIGHUP {
                assert_eq!(exit, Some(128 + signal), "{status}");
                return;
            }
            assert_eq!(exit, Some(code), "{status}, {signal}");
            let events = parse_events(&out);
            let end = events.last().unwrap();
            assert_eq!(end["type"], "session_end", "{status}, {signal}");
            assert_eq!(end["status"], status, "{signal}");
        }
        // The interrupted run cannot be saved.
        let unsaved = format!(
            "t=\"$BAREHAND_SESSION/transcript.json\"; rm \"$t\" && mkdir \"$t\"; {REPORTS_CANCEL}"
        );
        for signal in [libc::SIGHUP, libc::SIGINT, libc::SIGTERM] {
            tokio::join!(
                round(REPORTS_CANCEL, "interrupted", 129, signal),
                round(&unsaved, "error", 1, signal),
            );
        }
    }

    /// The end of the run waits for a command that left its process group.
    #[tokio::test(flavor = "multi_thread")]
    async fn a_later_signal_after_sighup_still_ends_the_process_at_once() {
        for signal in [libc::SIGINT, libc::SIGTERM] {
            let env = Env::new(vec![call("c1", HARD_TO_KILL)]).await;
            let dir = container(&env, "run it");
            let mut child = spawn(&env, &dir);
            let pid = child.id() as i32;
            let started = env.work().join("started");
            for _ in 0..1200 {
                if started.exists() {
                    break;
                }
                tokio::time::sleep(Duration::from_millis(50)).await;
            }
            if !started.exists() {
                child.kill().unwrap();
                panic!("the command did not start: {:?}", wait(child).await);
            }
            // SAFETY: `pid` is our own live child.
            assert_eq!(unsafe { libc::kill(pid, libc::SIGHUP) }, 0);
            tokio::time::sleep(Duration::from_millis(500)).await;
            assert_eq!(child.try_wait().unwrap(), None, "the cleanup is slow");
            // SAFETY: as above.
            assert_eq!(unsafe { libc::kill(pid, signal) }, 0);
            // Before the command ends on its own, after 30 s.
            let code = tokio::time::timeout(Duration::from_secs(15), exit_code(child))
                .await
                .expect("the signal ends the process");
            std::fs::write(env.work().join("go"), "").unwrap();
            // Nobody else ends the command now, and it needs the directory to see `go`.
            let ended = env.work().join("ended");
            for _ in 0..600 {
                if ended.exists() {
                    break;
                }
                tokio::time::sleep(Duration::from_millis(50)).await;
            }
            assert!(ended.exists(), "the command did not end");
            assert_eq!(code, Some(128 + signal));
            assert_eq!(disk_meta(&dir)["status"], "running", "nothing was awaited");
        }
    }

    /// The run is over, so it stays `done` and its output is still written.
    #[tokio::test(flavor = "multi_thread")]
    async fn a_signal_during_the_final_save_of_a_done_run_only_changes_the_exit_code() {
        use std::io::Read;
        use std::os::fd::AsRawFd;
        use std::os::unix::fs::OpenOptionsExt;
        async fn round(json: bool, signal: i32) {
            // The `finish` line of the journal holds the reply, which overfills the pipe, so the
            // final save blocks between `meta.json` and `log/result.md` until the test reads on.
            let reply = "x".repeat(1 << 20);
            let env = Env::new(vec![say(&reply)]).await;
            let dir = container(&env, "say a lot");
            std::fs::create_dir_all(dir.join("log")).unwrap();
            let journal = dir.join("log/journal.jsonl");
            let made = Command::new("mkfifo").arg(&journal).status().unwrap();
            assert!(made.success());
            let mut cmd = json_command(&env, &dir);
            if !json {
                cmd = Command::new(env!("CARGO_BIN_EXE_barehand"));
                cmd.arg("--session")
                    .arg(&dir)
                    .env("BAREHAND_HOME", env.home())
                    .env("HOME", env.root.path().join("user"))
                    .env_remove("BAREHAND_SESSION")
                    .stdout(Stdio::piped())
                    .stderr(Stdio::piped());
            }
            default_sighup(&mut cmd);
            let child = cmd.spawn().unwrap();
            let pid = child.id() as i32;
            let session = dir.clone();
            let run = tokio::task::spawn_blocking(move || {
                // Without blocking, so that a process that ends early fails the test.
                let mut journal = std::fs::OpenOptions::new()
                    .read(true)
                    .custom_flags(libc::O_NONBLOCK)
                    .open(journal)
                    .unwrap();
                let deadline = std::time::Instant::now() + Duration::from_secs(40);
                let pause = || {
                    assert!(std::time::Instant::now() < deadline, "the run stalled");
                    std::thread::sleep(Duration::from_millis(5));
                };
                // Reads to the end of the `assistant` line, which holds the reply too.
                let mut seen = String::new();
                let mut buf = vec![0; 1 << 16];
                while !seen
                    .find("\"kind\":\"assistant\"")
                    .is_some_and(|at| seen[at..].contains('\n'))
                {
                    match journal.read(&mut buf) {
                        Ok(0) => pause(),
                        Ok(n) => seen.push_str(&String::from_utf8_lossy(&buf[..n])),
                        Err(e) if e.kind() == std::io::ErrorKind::WouldBlock => pause(),
                        Err(e) => panic!("{e}"),
                    }
                }
                while disk_meta(&session)["status"] != "done" {
                    pause();
                }
                // SAFETY: `pid` is our own child, not reaped yet.
                assert_eq!(unsafe { libc::kill(pid, signal) }, 0);
                std::thread::sleep(Duration::from_millis(300));
                assert!(!session.join("log/result.md").exists(), "still saving");
                // SAFETY: `journal` is open.
                assert_eq!(
                    unsafe { libc::fcntl(journal.as_raw_fd(), libc::F_SETFL, 0) },
                    0
                );
                let rest = std::thread::spawn(move || journal.read_to_end(&mut Vec::new()));
                let out = child.wait_with_output().unwrap();
                rest.join().unwrap().unwrap();
                out
            });
            let out = or_kill(pid, run).await;
            assert_eq!(out.status.code(), Some(128 + signal), "{json}");
            if json {
                let events = parse_events(&out.stdout);
                let end = events.last().unwrap();
                assert_eq!(end["status"], "done", "{signal}");
                assert_eq!(end["exit_code"], 128 + signal);
                assert_eq!(end["summary"], reply);
            } else {
                assert!(out.stdout == format!("{reply}\n").as_bytes(), "{signal}");
            }
            assert_eq!(disk_meta(&dir)["status"], "done", "{signal}");
            let result = std::fs::read_to_string(dir.join("log/result.md")).unwrap();
            assert!(result.starts_with("# done\n"), "{signal}");
        }
        for signal in [libc::SIGINT, libc::SIGTERM, libc::SIGHUP] {
            tokio::join!(round(false, signal), round(true, signal));
        }
    }

    #[tokio::test(flavor = "multi_thread")]
    async fn a_signal_ends_a_final_write_the_reader_does_not_drain() {
        use std::io::{BufRead, BufReader};
        // Larger than a pipe buffer, so `session_end` blocks once the test stops reading.
        let env = Env::new(vec![say(&"x".repeat(1 << 20))]).await;
        let dir = container(&env, "say a lot");
        let mut child = json_command(&env, &dir).spawn().unwrap();
        let pid = child.id() as i32;
        let mut stdout = BufReader::new(child.stdout.take().unwrap());
        let mut stderr = BufReader::new(child.stderr.take().unwrap());
        let run = tokio::task::spawn_blocking(move || {
            let mut line = String::new();
            while !line.contains("\"assistant_message\"") {
                line.clear();
                assert!(stdout.read_line(&mut line).unwrap() > 0, "early EOF");
            }
            while line != "barehand: done\n" {
                line.clear();
                assert!(stderr.read_line(&mut line).unwrap() > 0, "early EOF");
            }
            // SAFETY: `pid` is our own live child.
            assert_eq!(unsafe { libc::kill(pid, libc::SIGTERM) }, 0);
            // `stdout` stays open and undrained until the process is gone.
            let status = child.wait().unwrap();
            drop(stdout);
            status.code()
        });
        assert_eq!(or_kill(pid, run).await, Some(143));
        assert_eq!(disk_meta(&dir)["status"], "done");
    }

    #[tokio::test(flavor = "multi_thread")]
    async fn json_startup_failures_still_end_the_stream() {
        let env = Env::new(vec![]).await;
        let missing = env.root.path().join("missing");
        let out = wait(json_command(&env, &missing).spawn().unwrap()).await;
        assert_eq!(out.status.code(), Some(1), "{out:?}");
        let events = parse_events(&out.stdout);
        assert_eq!(types(&events), ["error", "session_end"]);
        assert_eq!(events[1]["session_id"], Value::Null);
        assert_eq!(events[1]["status"], "error");
        assert_eq!(events[1]["exit_code"], 1);
    }

    #[tokio::test(flavor = "multi_thread")]
    async fn json_works_with_a_prompt_and_is_refused_without_a_headless_run() {
        let env = Env::new(vec![say("hi")]).await;
        // `-p` overrides task.md here, which keeps the mock server's config.
        let dir = container(&env, "unused");
        let out = wait(
            json_command(&env, &dir)
                .args(["-p", "greet"])
                .spawn()
                .unwrap(),
        )
        .await;
        assert_eq!(out.status.code(), Some(0), "{out:?}");
        assert_eq!(parse_events(&out.stdout).last().unwrap()["summary"], "hi");

        let args = ["-p".as_ref(), "-".as_ref(), "--json".as_ref()];
        let out = run_with_stdin(&env, &args, b"").await;
        assert_eq!(out.status.code(), Some(1), "{out:?}");
        assert_eq!(types(&parse_events(&out.stdout)), ["error", "session_end"]);

        let alone = Command::new(env!("CARGO_BIN_EXE_barehand"))
            .arg("--json")
            .env("BAREHAND_HOME", env.home())
            .env("HOME", env.root.path().join("user"))
            .stdin(Stdio::null())
            .output()
            .unwrap();
        assert_eq!(alone.status.code(), Some(1));
        assert!(alone.stdout.is_empty());
        assert!(String::from_utf8_lossy(&alone.stderr).contains("--json needs"));
    }

    /// `barehand <args>` with the mock server and no stored configuration.
    fn headless(env: &Env, args: &[&str]) -> std::process::Child {
        Command::new(env!("CARGO_BIN_EXE_barehand"))
            .args(["--api-base", &env.server.api_base()])
            .args(["--api-key-env", "BH_TEST_API_KEY"])
            .args(args)
            .current_dir(env.work())
            .env("BAREHAND_HOME", env.home())
            .env("HOME", env.root.path().join("user"))
            .env("BH_TEST_API_KEY", "sk-test")
            .env_remove("BAREHAND_SESSION")
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .unwrap()
    }

    #[tokio::test(flavor = "multi_thread")]
    async fn a_headless_run_in_an_untrusted_folder_lists_the_skills_in_the_home_directory() {
        let env = Env::new(vec![say("ok")]).await;
        let skill = env.root.path().join("user/.agents/skills/common/SKILL.md");
        std::fs::create_dir_all(skill.parent().unwrap()).unwrap();
        std::fs::write(&skill, "---\nname: common\n---\n").unwrap();
        let out = wait(headless(&env, &["-p", "go"])).await;
        assert_eq!(out.status.code(), Some(0), "{out:?}");
        let sent = env.server.requests()[0].json().to_string();
        let listed = format!("- common ({})", skill.display());
        assert!(sent.contains(&listed), "{sent}");
    }

    #[tokio::test(flavor = "multi_thread")]
    async fn system_prompt_flags_reach_the_model_in_headless_runs() {
        let env = Env::new(vec![say("ok"), say("ok")]).await;
        // A leading hyphen is a Markdown list, not a flag.
        let out = wait(headless(
            &env,
            &["--append-system-prompt", "- ROLE-MARKER", "-p", "go"],
        ))
        .await;
        assert_eq!(out.status.code(), Some(0), "{out:?}");
        let out = wait(headless(
            &env,
            &["--system-prompt", "You are a TPM.", "-p", "go"],
        ))
        .await;
        assert_eq!(out.status.code(), Some(0), "{out:?}");
        let appended = env.server.requests()[0].json()["instructions"].clone();
        let appended = appended.as_str().unwrap();
        assert!(
            appended.starts_with("You are a coding agent."),
            "{appended}"
        );
        assert!(appended.ends_with("\n\n- ROLE-MARKER\n"), "{appended}");
        assert_eq!(
            env.server.requests()[1].json()["instructions"],
            "You are a TPM."
        );
    }

    #[tokio::test(flavor = "multi_thread")]
    async fn conflicting_prompt_flags_are_usage_errors() {
        let env = Env::new(vec![]).await;
        for (args, want) in [
            (
                &["--system-prompt", "a", "--append-system-prompt", "b"][..],
                "cannot be used with",
            ),
            (&["-p", "a", "--", "b"], "cannot be used with"),
            (&["--session", "a", "--", "b"], "cannot be used with"),
            (&["--system-prompt", " ", "-p", "a"], "the text is empty"),
        ] {
            let out = wait(headless(&env, args)).await;
            assert_eq!(out.status.code(), Some(1), "{args:?}: {out:?}");
            let err = String::from_utf8_lossy(&out.stderr).into_owned();
            assert!(err.contains(want), "{args:?}: {err}");
        }
        assert!(!env.home().join("sessions").exists());
    }

    async fn interrupted_run(signal: i32, expected_exit: i32) {
        let env = Env::new(vec![say("never arrives").delay(Duration::from_secs(120))]).await;
        let dir = container(&env, "wait for the signal");
        let child = spawn(&env, &dir);
        let pid = child.id() as i32;
        // Signal only once the request is in flight.
        for _ in 0..1200 {
            if env.server.request_count() > 0 {
                break;
            }
            tokio::time::sleep(Duration::from_millis(50)).await;
        }
        assert!(env.server.request_count() > 0, "no request arrived");
        // SAFETY: `pid` is our own live child.
        assert_eq!(unsafe { libc::kill(pid, signal) }, 0);
        let out = tokio::time::timeout(Duration::from_secs(30), wait(child))
            .await
            .expect("the process exits after the signal");
        assert_eq!(out.status.code(), Some(expected_exit), "{out:?}");
        let result = std::fs::read_to_string(dir.join("log/result.md")).unwrap();
        assert!(result.starts_with("# interrupted"), "{result}");
        assert_eq!(disk_meta(&dir)["status"], "interrupted");
        assert!(dir.join("transcript.json").exists());
        let note = flat(&disk_items(&dir.join("transcript.json")));
        assert!(note.contains("the user interrupted your previous turn"));
    }

    #[tokio::test(flavor = "multi_thread")]
    async fn sigterm_interrupts_and_exits_143() {
        interrupted_run(libc::SIGTERM, 143).await;
    }

    #[tokio::test(flavor = "multi_thread")]
    async fn sigint_interrupts_and_exits_130() {
        interrupted_run(libc::SIGINT, 130).await;
    }

    #[tokio::test(flavor = "multi_thread")]
    async fn sighup_interrupts_and_exits_129() {
        interrupted_run(libc::SIGHUP, 129).await;
    }

    /// A closed terminal stops the running command too, as `SIGTERM` does.
    #[tokio::test(flavor = "multi_thread")]
    async fn sighup_kills_the_running_command() {
        let env = Env::new(vec![
            call("c1", "touch started; sleep 4; echo late > late"),
            say("never asked"),
        ])
        .await;
        let dir = container(&env, "run it");
        let mut child = spawn(&env, &dir);
        let pid = child.id() as i32;
        let started = env.work().join("started");
        for _ in 0..1200 {
            if started.exists() {
                break;
            }
            tokio::time::sleep(Duration::from_millis(50)).await;
        }
        if !started.exists() {
            child.kill().unwrap();
            panic!("the command did not start: {:?}", wait(child).await);
        }
        // SAFETY: `pid` is our own live child.
        assert_eq!(unsafe { libc::kill(pid, libc::SIGHUP) }, 0);
        let out = tokio::time::timeout(Duration::from_secs(30), wait(child))
            .await
            .expect("the process exits after the signal");
        assert_eq!(out.status.code(), Some(129), "{out:?}");
        assert_eq!(disk_meta(&dir)["status"], "interrupted");
        let result = std::fs::read_to_string(dir.join("log/result.md")).unwrap();
        assert!(result.starts_with("# interrupted"), "{result}");
        tokio::time::sleep(Duration::from_secs(5)).await;
        assert!(
            !env.work().join("late").exists(),
            "the command outlived the run"
        );
    }

    /// A closed terminal can send `SIGHUP` twice, from the shell and from the kernel, a few
    /// milliseconds apart. The second one must not cut the cleanup short.
    #[tokio::test(flavor = "multi_thread")]
    async fn a_doubled_sighup_still_saves_the_session() {
        for gap in [Duration::from_micros(500), Duration::from_millis(3)] {
            let env = Env::new(vec![say("never arrives").delay(Duration::from_secs(120))]).await;
            let dir = container(&env, "wait for the signal");
            let child = spawn(&env, &dir);
            let pid = child.id() as i32;
            for _ in 0..1200 {
                if env.server.request_count() > 0 {
                    break;
                }
                tokio::time::sleep(Duration::from_millis(50)).await;
            }
            assert!(env.server.request_count() > 0, "no request arrived");
            // SAFETY: `pid` is our own live child.
            assert_eq!(unsafe { libc::kill(pid, libc::SIGHUP) }, 0);
            std::thread::sleep(gap);
            // SAFETY: as above; the process cannot have been reaped yet.
            assert_eq!(unsafe { libc::kill(pid, libc::SIGHUP) }, 0);
            let out = tokio::time::timeout(Duration::from_secs(30), wait(child))
                .await
                .expect("the process exits after the signal");
            assert_eq!(out.status.code(), Some(129), "{gap:?}: {out:?}");
            assert_eq!(disk_meta(&dir)["status"], "interrupted", "{gap:?}");
            let result = std::fs::read_to_string(dir.join("log/result.md")).unwrap();
            assert!(result.starts_with("# interrupted"), "{gap:?}: {result}");
        }
    }

    /// `Ctrl-C` while the terminal closes: the kernel may deliver the two in any order.
    #[tokio::test(flavor = "multi_thread")]
    async fn sigint_and_sighup_together_save_the_session_and_exit_129() {
        async fn round(stopped: bool, signals: [i32; 2]) {
            let env = Env::new(vec![say("never arrives").delay(Duration::from_secs(120))]).await;
            let dir = container(&env, "wait for the signal");
            let child = spawn(&env, &dir);
            let pid = child.id() as i32;
            for _ in 0..1200 {
                if env.server.request_count() > 0 {
                    break;
                }
                tokio::time::sleep(Duration::from_millis(50)).await;
            }
            assert!(env.server.request_count() > 0, "no request arrived");
            // SAFETY: `pid` is our own child, not reaped yet.
            let send = |sig| assert_eq!(unsafe { libc::kill(pid, sig) }, 0);
            if stopped {
                stop(pid);
            }
            for sig in signals {
                send(sig);
            }
            if stopped {
                send(libc::SIGCONT);
            }
            let out = tokio::time::timeout(Duration::from_secs(30), wait(child))
                .await
                .expect("the process exits after the signals");
            let code = out.status.code();
            // `SIGTERM` keeps its own exit code, and may be the first to arrive.
            let term_first = signals.contains(&libc::SIGTERM) && code == Some(143);
            assert!(code == Some(129) || term_first, "{signals:?}: {out:?}");
            assert_eq!(disk_meta(&dir)["status"], "interrupted", "{signals:?}");
            let result = std::fs::read_to_string(dir.join("log/result.md")).unwrap();
            assert!(result.starts_with("# interrupted"), "{signals:?}: {result}");
        }
        for _ in 0..5 {
            tokio::join!(
                round(false, [libc::SIGHUP, libc::SIGINT]),
                round(false, [libc::SIGHUP, libc::SIGTERM]),
                // Both are pending before either is delivered.
                round(true, [libc::SIGINT, libc::SIGHUP]),
                round(true, [libc::SIGHUP, libc::SIGINT]),
            );
        }
    }

    /// After a hangup nothing can be written to the terminal; that must not cause a panic,
    /// which would exit with `101`.
    #[tokio::test(flavor = "multi_thread")]
    async fn sighup_exits_129_when_stderr_is_gone() {
        let env = Env::new(vec![say("never arrives").delay(Duration::from_secs(120))]).await;
        let dir = container(&env, "wait for the signal");
        let mut child = spawn(&env, &dir);
        for _ in 0..1200 {
            if env.server.request_count() > 0 {
                break;
            }
            tokio::time::sleep(Duration::from_millis(50)).await;
        }
        assert!(env.server.request_count() > 0, "no request arrived");
        // The session line is out by now; only the final lines are left to write.
        drop(child.stderr.take());
        // SAFETY: the pid is our own live child.
        assert_eq!(unsafe { libc::kill(child.id() as i32, libc::SIGHUP) }, 0);
        assert_eq!(exit_code(child).await, Some(129));
        assert_eq!(disk_meta(&dir)["status"], "interrupted");
    }

    /// A pipe that nobody reads, from the start.
    fn closed_pipe() -> Stdio {
        let (_, writer) = std::io::pipe().unwrap();
        writer.into()
    }

    /// The binary with `args` and a `$BAREHAND_HOME/config.json` for the test server.
    fn prompt_command(env: &Env, args: &[&str]) -> Command {
        home_config(env);
        let mut cmd = Command::new(env!("CARGO_BIN_EXE_barehand"));
        cmd.args(args)
            .env("BAREHAND_HOME", env.home())
            .env("HOME", env.root.path().join("user"))
            .env_remove("BAREHAND_SESSION")
            .stdin(Stdio::null())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped());
        cmd
    }

    /// The status of the only session in `$BAREHAND_HOME`.
    fn only_status(env: &Env) -> Value {
        let mut dirs = std::fs::read_dir(env.home().join("sessions")).unwrap();
        let dir = dirs.next().unwrap().unwrap().path();
        assert!(dirs.next().is_none());
        disk_meta(&dir)["status"].clone()
    }

    #[tokio::test(flavor = "multi_thread")]
    async fn a_closed_stderr_does_not_stop_the_run() {
        let env = Env::new(vec![say("the final reply")]).await;
        let mut cmd = prompt_command(&env, &["-p", "go"]);
        let out = wait(cmd.stderr(closed_pipe()).spawn().unwrap()).await;
        assert_eq!(out.status.code(), Some(0), "{out:?}");
        assert_eq!(String::from_utf8_lossy(&out.stdout), "the final reply\n");
        assert_eq!(only_status(&env), "done");
    }

    #[tokio::test(flavor = "multi_thread")]
    async fn a_config_warning_on_a_closed_stderr_does_not_stop_the_run() {
        let env = Env::new(vec![say("one"), say("two")]).await;
        let dir = env.root.path().join("container");
        let args = ["--session", dir.to_str().unwrap(), "-p", "go"];
        // Both first, because each writes the `config.json` in `dir` anew.
        let mut open = prompt_command(&env, &args);
        let mut closed = prompt_command(&env, &args);
        let path = dir.join("config.json");
        let mut cfg: Value = serde_json::from_slice(&std::fs::read(&path).unwrap()).unwrap();
        cfg["projects"] = json!({});
        std::fs::write(&path, cfg.to_string()).unwrap();
        let out = wait(closed.stderr(closed_pipe()).spawn().unwrap()).await;
        assert_eq!(out.status.code(), Some(0), "{out:?}");
        assert_eq!(String::from_utf8_lossy(&out.stdout), "one\n");
        // The config had something to warn about, before and after the first run.
        let out = wait(open.spawn().unwrap()).await;
        let stderr = String::from_utf8_lossy(&out.stderr);
        assert!(stderr.starts_with("barehand: warning: "), "{stderr}");
    }

    /// The warning that a preset sends the custom headers to another provider.
    #[tokio::test(flavor = "multi_thread")]
    async fn a_preset_warning_on_a_closed_stderr_does_not_stop_the_run() {
        let reply = |text: &str| {
            Reply::json(&json!({
                "id": "m", "type": "message", "role": "assistant", "model": "claude",
                "content": [{"type": "text", "text": text}], "stop_reason": "end_turn",
                "usage": {"input_tokens": 100, "output_tokens": 10},
            }))
        };
        let env = Env::new(vec![reply("one"), reply("two")]).await;
        let base = env.server.root();
        let args = ["-m", "opus", "--api-base", &base, "-p", "go"];
        // Both first, because each writes the user's `config.json` anew.
        let mut open = prompt_command(&env, &args);
        let mut closed = prompt_command(&env, &args);
        let path = env.home().join("config.json");
        let mut cfg: Value = serde_json::from_slice(&std::fs::read(&path).unwrap()).unwrap();
        cfg["extra_headers"] = json!({"x-gate": "g"});
        cfg["presets"] = json!({"opus": {"provider": "anthropic", "model": "claude-opus-4-6"}});
        std::fs::write(&path, cfg.to_string()).unwrap();
        for cmd in [&mut open, &mut closed] {
            cmd.env("ANTHROPIC_API_KEY", "sk-test");
        }
        let out = wait(closed.stderr(closed_pipe()).spawn().unwrap()).await;
        assert_eq!(out.status.code(), Some(0), "{out:?}");
        assert_eq!(String::from_utf8_lossy(&out.stdout), "one\n");
        // There was something to warn about.
        let out = wait(open.spawn().unwrap()).await;
        let stderr = String::from_utf8_lossy(&out.stderr);
        assert!(
            stderr.starts_with("barehand: warning: the preset \"opus\" uses the provider"),
            "{stderr}"
        );
    }

    /// With `--json`, stdout still gets every event up to `session_end`.
    #[tokio::test(flavor = "multi_thread")]
    async fn a_closed_stderr_does_not_cut_off_the_json_events() {
        let env = Env::new(vec![say("the final reply")]).await;
        for (prompt, code, status) in [("go", 0, "done"), (" ", 1, "error")] {
            let mut cmd = prompt_command(&env, &["--json", "-p", prompt]);
            let out = wait(cmd.stderr(closed_pipe()).spawn().unwrap()).await;
            assert_eq!(out.status.code(), Some(code), "{prompt:?}: {out:?}");
            let stdout = String::from_utf8_lossy(&out.stdout);
            let last = stdout.lines().last().expect("events on stdout");
            let last: Value = serde_json::from_str(last).unwrap();
            assert_eq!(last["type"], "session_end", "{prompt:?}: {stdout}");
            assert_eq!(last["status"], status, "{prompt:?}: {stdout}");
            assert_eq!(last["exit_code"], code, "{prompt:?}: {stdout}");
        }
    }

    #[tokio::test(flavor = "multi_thread")]
    async fn a_closed_stdout_does_not_change_the_exit_code() {
        let env = Env::new(vec![say("the final reply")]).await;
        let mut cmd = prompt_command(&env, &["-p", "go"]);
        let out = wait(cmd.stdout(closed_pipe()).spawn().unwrap()).await;
        assert_eq!(out.status.code(), Some(0), "{out:?}");
        let stderr = String::from_utf8_lossy(&out.stderr);
        assert!(stderr.ends_with("barehand: done\n"), "{stderr}");
        assert_eq!(only_status(&env), "done");
    }

    #[tokio::test(flavor = "multi_thread")]
    async fn a_closed_stderr_keeps_the_exit_code_of_a_startup_error() {
        let env = Env::new(vec![]).await;
        for args in [
            &["-p", " "][..],
            &["-p", "go", "--provider", "nope"],
            &["--json"],
        ] {
            let mut cmd = prompt_command(&env, args);
            let out = wait(cmd.stderr(closed_pipe()).spawn().unwrap()).await;
            assert_eq!(out.status.code(), Some(1), "{args:?}: {out:?}");
        }
        assert_eq!(env.server.request_count(), 0);
    }

    /// Under `nohup` a hangup is not an interruption.
    #[tokio::test(flavor = "multi_thread")]
    async fn an_ignored_sighup_stays_ignored() {
        let env = Env::new(vec![say("never arrives").delay(Duration::from_secs(120))]).await;
        let dir = container(&env, "wait for the signal");
        let mut child = spawn_with_sighup(&env, &dir, libc::SIG_IGN);
        let pid = child.id() as i32;
        for _ in 0..1200 {
            if env.server.request_count() > 0 {
                break;
            }
            tokio::time::sleep(Duration::from_millis(50)).await;
        }
        assert!(env.server.request_count() > 0, "no request arrived");
        // SAFETY: `pid` is our own live child.
        assert_eq!(unsafe { libc::kill(pid, libc::SIGHUP) }, 0);
        tokio::time::sleep(Duration::from_millis(1500)).await;
        assert!(child.try_wait().unwrap().is_none(), "SIGHUP ended the run");
        assert_eq!(disk_meta(&dir)["status"], "running");
        // SAFETY: as above.
        assert_eq!(unsafe { libc::kill(pid, libc::SIGTERM) }, 0);
        let out = tokio::time::timeout(Duration::from_secs(30), wait(child))
            .await
            .expect("the process exits after SIGTERM");
        assert_eq!(out.status.code(), Some(143), "{out:?}");
    }
}

#[tokio::test]
async fn a_failed_start_never_overwrites_the_saved_transcript() {
    let env = Env::new(vec![say("ok")]).await;
    let items = vec![user_text("precious history")];
    let dir = saved_session(&env, &items);
    // `inflight.json` that cannot be parsed makes `start` fail.
    std::fs::write(dir.join(".state/inflight.json"), "{broken").unwrap();
    let mut agent = env.reopen(&dir, env.cfg());
    let out = agent.run_headless().await.unwrap();
    assert_eq!(out.exit_code, 1);
    assert_eq!(disk_items(&dir.join("transcript.json")), items);
    assert!(dir.join(".state/last_error.txt").exists());
}

#[tokio::test]
async fn a_new_task_on_an_existing_transcript_follows_the_history() {
    let env = Env::new(vec![say("ok")]).await;
    let dir = saved_session(&env, &[user_text("old task")]);
    let mut agent = Agent::open(&dir)
        .barehand_home(env.home())
        .config(env.cfg())
        .task("new task")
        .build()
        .unwrap();
    let out = agent.run_headless().await.unwrap();
    assert_eq!(out.status, SessionStatus::Done);
    let sent = env.server.requests()[0].json();
    let text = flat(sent["input"].as_array().unwrap());
    assert!(text.find("old task").unwrap() < text.find("new task").unwrap());
}

#[tokio::test]
async fn a_cost_cap_with_an_unpriced_model_fails_instead_of_running_unbounded() {
    let unpriced = sse(
        "response.completed",
        json!({"id": "r", "status": "completed", "model": "mystery-model-1",
               "output": [bash_item("c1", "touch unpriced-marker", "completed")], "usage": usage()}),
    );
    let env = Env::new(vec![unpriced]).await;
    let mut cfg = env.cfg();
    cfg.max_cost_usd = Some(1.0);
    cfg.max_turns = Some(5);
    let (out, _agent) = run(&env, cfg).await;
    assert_eq!(out.status, SessionStatus::Error);
    assert_eq!(out.exit_code, 1);
    assert!(out.summary.contains("no known price"), "{}", out.summary);
    assert_eq!(env.server.request_count(), 1);
    assert!(!env.work().join("unpriced-marker").exists(), "a tool ran");
}

#[tokio::test]
async fn an_unreadable_transcript_stops_the_next_tool_batch() {
    // The command reads the transcript path from a file written below.
    let env = Env::new(vec![
        call("c1", "printf '{bad' > \"$(cat bad_path)\""),
        call("c2", "touch second-marker"),
    ])
    .await;
    let dir = saved_session(&env, &[user_text("task")]);
    let path = dir.join("transcript.json");
    std::fs::write(
        env.work().join("bad_path"),
        path.to_string_lossy().as_bytes(),
    )
    .unwrap();
    let mut cfg = env.cfg();
    cfg.max_turns = Some(5);
    let mut agent = env.reopen(&dir, cfg);
    let out = agent.run_headless().await.unwrap();
    assert_eq!(out.status, SessionStatus::Error);
    assert!(out.summary.contains("unreadable"), "{}", out.summary);
    assert!(!env.work().join("second-marker").exists());
    assert_eq!(std::fs::read(&path).unwrap(), b"{bad");
}

#[tokio::test]
async fn a_pending_report_marker_keeps_answered_calls_in_the_warning() {
    let env = Env::new(vec![say("ok")]).await;
    let batch = vec![bash_item("c1", "make deploy", "completed")];
    let result = json!({"type": "function_call_output", "call_id": "c1", "output": "done"});
    let dir = saved_session(&env, &[user_text("task"), batch[0].clone(), result]);
    // Recovery never writes `last_good`, so it does not hold the call.
    let good = TranscriptStore::serialize_items(&[user_text("task")]).unwrap();
    write_bytes_atomic(&dir.join(".state/transcript.last_good.json"), &good).unwrap();
    write_inflight(&dir, &batch);
    // A start that died after saving the recovered transcript left this marker.
    std::fs::write(dir.join(".state/inflight.report_all"), "1").unwrap();
    let mut agent = env.reopen(&dir, env.cfg());
    agent.start().unwrap();
    assert!(flat(agent.items()).contains("lost: bash: make deploy"));
    assert!(!dir.join(".state/inflight.json").exists());
    assert!(!dir.join(".state/inflight.report_all").exists());
}

#[tokio::test]
async fn a_malformed_transcript_edit_survives_a_successful_run() {
    let env = Env::new(vec![say("ok")]).await;
    let dir = saved_session(&env, &[user_text("task")]);
    let mut agent = env.reopen(&dir, env.cfg());
    agent.start().unwrap();
    let path = dir.join("transcript.json");
    write_bytes_atomic(&path, b"{ not json").unwrap();
    let out = agent.run_headless().await.unwrap();
    assert_eq!(out.status, SessionStatus::Done);
    assert_eq!(
        std::fs::read(&path).unwrap(),
        b"{ not json",
        "the edit survives"
    );
    // Once repaired, saves resume.
    let fixed = TranscriptStore::serialize_items(&[user_text("fixed")]).unwrap();
    write_bytes_atomic(&path, &fixed).unwrap();
    agent.queue_user_message("again");
    agent.run_turn(false).await.unwrap();
    assert!(flat(agent.items()).contains("fixed"));
}

#[tokio::test]
async fn run_turn_errors_are_recorded_for_library_callers() {
    let env = Env::new(vec![say("ok")]).await;
    let dir = saved_session(&env, &[user_text("task")]);
    std::fs::write(dir.join(".state/inflight.json"), "{broken").unwrap();
    let mut agent = env.reopen(&dir, env.cfg());
    assert!(agent.run_turn(false).await.is_err());
    assert_eq!(disk_meta(&dir)["status"], "error");
    assert_eq!(disk_meta(&dir)["crashes"], 1);
    assert!(dir.join(".state/last_error.txt").exists());
}

#[tokio::test]
async fn an_empty_task_is_a_usage_error_not_a_crash() {
    let env = Env::new(vec![say("ok")]).await;
    let mut agent = Agent::create(env.root.path().join("sessions"), env.cfg())
        .barehand_home(env.home())
        .task("   ")
        .build()
        .unwrap();
    let out = agent.run_headless().await.unwrap();
    assert_eq!(out.exit_code, 1);
    assert_eq!(agent.meta().crashes, 0);
    assert!(!agent.session().dir.join(".state/last_error.txt").exists());
    assert_eq!(env.server.request_count(), 0);
}

#[tokio::test]
async fn only_the_calls_missing_from_the_transcript_are_restored_from_inflight() {
    let env = Env::new(vec![say("ok")]).await;
    let c1 = bash_item("c1", "echo one", "completed");
    let c2 = bash_item("c2", "make deploy", "completed");
    let items = vec![
        user_text("task"),
        c1.clone(),
        json!({"type": "function_call_output", "call_id": "c1", "output": "one"}),
    ];
    let dir = saved_session(&env, &items);
    write_inflight(&dir, &[c1, c2]);
    let mut agent = env.reopen(&dir, env.cfg());
    agent.start().unwrap();
    let text = flat(agent.items());
    assert_eq!(
        text.matches("\"call_id\":\"c1\"").count(),
        2,
        "c1 not duplicated"
    );
    assert!(text.contains("\"call_id\":\"c2\""));
    assert!(text.contains("make deploy"));
    assert!(
        !text.contains("lost: bash: echo one"),
        "c1 is not reported as lost"
    );
    assert!(!dir.join(".state/inflight.json").exists());
}

#[tokio::test]
async fn anthropic_only_missing_tool_uses_are_restored_from_inflight() {
    let env = Env::new(vec![]).await;
    let thinking = json!({"type": "thinking", "thinking": "plan", "signature": "sig_1"});
    let call_a =
        json!({"type": "tool_use", "id": "tu_a", "name": "bash", "input": {"command": "echo one"}});
    let call_b = json!({"type": "tool_use", "id": "tu_b", "name": "bash", "input": {"command": "make deploy"}});
    let items = vec![
        json!({"role": "user", "content": [{"type": "text", "text": "task"}]}),
        json!({"role": "assistant", "content": [thinking.clone(), {"type": "text", "text": "running"}, call_a.clone()]}),
        json!({"role": "user", "content": [{"type": "tool_result", "tool_use_id": "tu_a", "content": "one"}]}),
    ];
    let dir = saved_session(&env, &items);
    let inflight = vec![json!({
        "role": "assistant",
        "content": [
            thinking,
            {"type": "text", "text": "running"},
            call_a,
            call_b,
        ]
    })];
    write_inflight(&dir, &inflight);
    let mut cfg = env.cfg();
    cfg.provider = barehand::config::ProviderKind::Anthropic;
    cfg.model = Some("claude-sonnet-4-6".into());
    let mut agent = env.reopen(&dir, cfg);
    agent.start().unwrap();
    let text = flat(agent.items());
    assert_eq!(
        text.matches("\"id\":\"tu_a\"").count(),
        1,
        "tu_a must not be duplicated"
    );
    assert_eq!(
        text.matches("\"tool_use_id\":\"tu_a\"").count(),
        1,
        "tu_a must not get a second synthetic result"
    );
    assert_eq!(
        text.matches("\"id\":\"tu_b\"").count(),
        1,
        "missing tu_b is restored"
    );
    assert_eq!(
        text.matches("\"tool_use_id\":\"tu_b\"").count(),
        1,
        "missing tu_b gets one synthetic result"
    );
    let restored_b = agent
        .items()
        .iter()
        .find(|i| {
            i.get("content")
                .and_then(Value::as_array)
                .is_some_and(|c| c.iter().any(|b| b.get("id") == Some(&json!("tu_b"))))
        })
        .expect("restored assistant message for tu_b");
    let restored_blocks = restored_b["content"].as_array().unwrap();
    assert!(
        restored_blocks.iter().any(|b| {
            b.get("type") == Some(&json!("thinking")) && b.get("signature") == Some(&json!("sig_1"))
        }),
        "signed thinking must be preserved on partial inflight recovery"
    );
    assert!(text.contains("make deploy"));
    assert!(
        !text.contains("lost: bash: echo one"),
        "retained tu_a is not reported as lost"
    );
    assert!(!dir.join(".state/inflight.json").exists());
}

#[tokio::test]
async fn empty_replies_respect_the_cost_cap() {
    let env = Env::new(vec![empty()]).await;
    let mut cfg = env.cfg();
    cfg.pricing_per_token.insert(
        "*".into(),
        PricingRate {
            input: 0.01,
            cached_input: 0.0,
            cache_write: None,
            cache_write_1h: None,
            output: 0.01,
            long: None,
            long_above: None,
        },
    );
    cfg.max_cost_usd = Some(0.5);
    let (out, _agent) = run(&env, cfg).await;
    assert_eq!(out.status, SessionStatus::StoppedMaxCost);
    assert_eq!(env.server.request_count(), 1);
}

#[tokio::test]
async fn results_stay_paired_when_a_message_separates_call_groups() {
    let env = Env::new(vec![
        completed(json!([
            bash_item("c1", "echo first", "completed"),
            message("thinking aloud"),
            bash_item("c2", "echo second", "completed"),
        ])),
        say("done"),
    ])
    .await;
    let (out, agent) = run(&env, env.cfg()).await;
    assert_eq!(out.status, SessionStatus::Done);
    let items = agent.items();
    for (id, want) in [("c1", "first"), ("c2", "second")] {
        let call = items
            .iter()
            .position(|i| i["call_id"] == id && i["type"] == "function_call")
            .unwrap();
        let next = &items[call + 1];
        assert_eq!(next["type"], "function_call_output", "{id}");
        assert!(next["output"].as_str().unwrap().contains(want), "{id}");
    }
    assert!(!flat(items).contains("interrupted before it produced"));
}

#[tokio::test]
async fn a_signal_during_post_turn_is_an_interruption() {
    let env = Env::new(vec![say("ok")]).await;
    let mut cfg = env.cfg();
    cfg.hooks.post_turn = vec![HookSpec {
        command: "sleep 30".into(),
        timeout_s: Some(60),
    }];
    let mut agent = env.agent(cfg);
    let token = agent.cancel_token();
    tokio::spawn(async move {
        tokio::time::sleep(Duration::from_millis(1500)).await;
        token.cancel();
    });
    let out = agent.run_turn(false).await.unwrap();
    assert_eq!(out.status, SessionStatus::Interrupted);
}

#[tokio::test]
async fn container_dirs_with_the_same_name_get_distinct_session_ids() {
    let env = Env::new(vec![say("ok")]).await;
    let mut ids = Vec::new();
    for parent in ["a", "b"] {
        let dir = env.root.path().join(parent).join("session");
        std::fs::create_dir_all(&dir).unwrap();
        let agent = env.reopen(&dir, env.cfg());
        ids.push(agent.meta().session_id.clone());
    }
    assert_ne!(ids[0], ids[1]);
}

#[tokio::test]
async fn container_init_records_the_rendered_transcript_path_and_regenerates_it() {
    let env = Env::new(vec![say("ok")]).await;
    let real = env.root.path().join("real");
    std::fs::create_dir_all(&real).unwrap();
    let link = env.root.path().join("link");
    std::os::unix::fs::symlink(&real, &link).unwrap();
    let agent = env.reopen(&link, env.cfg());
    let want = link.join("transcript.json").to_string_lossy().into_owned();
    assert_eq!(
        agent.meta().prompt_transcript_path.as_deref(),
        Some(want.as_str())
    );
    assert!(
        std::fs::read_to_string(link.join("prompt.md"))
            .unwrap()
            .contains(&want)
    );
    drop(agent);
    // A missing prompt is rendered again for the spelling used now, and meta follows it.
    std::fs::remove_file(real.join("prompt.md")).unwrap();
    let agent = env.reopen(&real, env.cfg());
    let want = real.join("transcript.json").to_string_lossy().into_owned();
    assert_eq!(
        agent.meta().prompt_transcript_path.as_deref(),
        Some(want.as_str())
    );
    assert_eq!(disk_meta(&real)["prompt_transcript_path"], want.as_str());
}

#[tokio::test]
async fn a_reply_without_usage_on_a_capped_run_is_not_a_success() {
    let no_usage = sse(
        "response.completed",
        json!({"id": "r", "status": "completed", "model": "gpt-5.4", "output": [message("hi")]}),
    );
    let env = Env::new(vec![no_usage]).await;
    let mut cfg = env.cfg();
    cfg.max_cost_usd = Some(1.0);
    let (out, agent) = run(&env, cfg).await;
    assert_eq!(out.status, SessionStatus::Error);
    assert!(!agent.meta().cost_known);
}

#[tokio::test]
async fn the_journal_is_private() {
    use std::os::unix::fs::PermissionsExt;
    let env = Env::new(vec![say("ok")]).await;
    let (_out, agent) = run(&env, env.cfg()).await;
    let mode = std::fs::metadata(agent.session().dir.join("log/journal.jsonl"))
        .unwrap()
        .permissions()
        .mode();
    assert_eq!(mode & 0o777, 0o600);
}

#[tokio::test]
async fn an_empty_task_on_an_existing_session_is_refused_before_any_call() {
    let env = Env::new(vec![say("ok")]).await;
    let dir = saved_session(&env, &[user_text("old")]);
    let mut agent = Agent::open(&dir)
        .barehand_home(env.home())
        .config(env.cfg())
        .task("  ")
        .build()
        .unwrap();
    let out = agent.run_headless().await.unwrap();
    assert_eq!(out.exit_code, 1);
    assert_eq!(env.server.request_count(), 0);
    assert_eq!(agent.items().len(), 1);
}

#[tokio::test]
async fn an_invalid_caller_config_is_rejected() {
    let env = Env::new(vec![say("ok")]).await;
    let dir = saved_session(&env, &[user_text("old")]);
    let mut cfg = env.cfg();
    cfg.max_cost_usd = Some(f64::NAN);
    let err = Agent::open(&dir)
        .barehand_home(env.home())
        .config(cfg)
        .build()
        .err()
        .expect("NaN cap is invalid");
    assert!(err.to_string().contains("max_cost_usd"), "{err}");
}

#[tokio::test]
async fn a_session_id_that_escapes_the_trace_dir_is_rejected() {
    let env = Env::new(vec![say("ok")]).await;
    let dir = saved_session(&env, &[user_text("old")]);
    let mut meta = disk_meta(&dir);
    meta["session_id"] = json!("../../escape");
    std::fs::write(dir.join(".state/meta.json"), meta.to_string()).unwrap();
    let err = Agent::open(&dir)
        .barehand_home(env.home())
        .config(env.cfg())
        .build()
        .err()
        .expect("unsafe id");
    assert!(err.to_string().contains("session_id"), "{err}");
}

#[tokio::test]
async fn a_retained_call_without_a_result_is_reported_as_possibly_run() {
    let env = Env::new(vec![say("ok")]).await;
    let c1 = bash_item("c1", "make deploy", "completed");
    // An edit saved the call, then the process died before bash returned.
    let dir = saved_session(&env, &[user_text("task"), c1.clone()]);
    write_inflight(&dir, &[c1]);
    let mut agent = env.reopen(&dir, env.cfg());
    agent.start().unwrap();
    let text = flat(agent.items());
    assert!(text.contains("lost: bash: make deploy"), "{text}");
    assert_eq!(agent.meta().crashes, 1);
}

#[tokio::test]
async fn the_whole_missing_batch_is_restored_in_order() {
    let env = Env::new(vec![say("ok")]).await;
    let dir = saved_session(&env, &[user_text("task")]);
    let batch = vec![
        json!({"type": "reasoning", "id": "rs_1", "summary": []}),
        message("let me run it"),
        bash_item("c1", "ls", "completed"),
    ];
    write_inflight(&dir, &batch);
    let mut agent = env.reopen(&dir, env.cfg());
    agent.start().unwrap();
    let types = item_types(agent.items());
    assert_eq!(
        &types[1..4],
        ["reasoning", "message", "function_call"],
        "{types:?}"
    );
}

#[tokio::test]
async fn an_edit_that_leaves_an_open_call_is_repaired_and_saved_before_the_request() {
    let env = Env::new(vec![say("ok")]).await;
    let dir = saved_session(&env, &[user_text("task")]);
    let mut agent = env.reopen(&dir, env.cfg());
    agent.start().unwrap();
    let edited =
        TranscriptStore::serialize_items(&[user_text("task"), bash_item("c9", "ls", "completed")])
            .unwrap();
    write_bytes_atomic(&dir.join("transcript.json"), &edited).unwrap();
    let out = agent.run_turn(false).await.unwrap();
    assert_eq!(out.status, SessionStatus::Done);
    let sent = flat(env.server.requests()[0].json()["input"].as_array().unwrap());
    assert!(sent.contains("function_call_output"), "{sent}");
    assert!(flat(agent.items()).contains("transcript.json was edited"));
}

#[tokio::test]
async fn the_error_path_leaves_an_unreadable_transcript_edit_alone() {
    use std::os::unix::fs::PermissionsExt;
    let env = Env::new(vec![say("ok")]).await;
    let dir = saved_session(&env, &[user_text("task")]);
    let mut agent = env.reopen(&dir, env.cfg());
    agent.start().unwrap();
    // An edit the process cannot read: synchronization fails with an I/O error.
    let edited =
        TranscriptStore::serialize_items(&[user_text("edited"), user_text("more")]).unwrap();
    let path = dir.join("transcript.json");
    write_bytes_atomic(&path, &edited).unwrap();
    std::fs::set_permissions(&path, std::fs::Permissions::from_mode(0o000)).unwrap();
    if std::fs::read(&path).is_ok() {
        return; // running as root: permissions do not apply
    }
    let out = agent.run_headless().await.unwrap();
    std::fs::set_permissions(&path, std::fs::Permissions::from_mode(0o600)).unwrap();
    assert_eq!(out.status, SessionStatus::Error);
    assert_eq!(std::fs::read(&path).unwrap(), edited, "the edit survives");
    assert_eq!(disk_meta(&dir)["status"], "error");
}

#[tokio::test]
async fn a_content_filtered_reply_is_discarded_without_running_tools() {
    let filtered = sse(
        "response.incomplete",
        json!({"id": "r", "status": "incomplete", "model": "gpt-5.4",
               "output": [bash_item("c1", "touch filtered-marker", "completed")],
               "usage": usage(), "incomplete_details": {"reason": "content_filter"}}),
    );
    let env = Env::new(vec![filtered]).await;
    let (out, agent) = run(&env, env.cfg()).await;
    assert_eq!(out.status, SessionStatus::StoppedRefusal);
    assert_eq!(env.server.request_count(), 1);
    assert!(!env.work().join("filtered-marker").exists());
    assert_eq!(item_types(agent.items()), vec!["message"]);
}

#[tokio::test]
async fn a_tool_call_without_an_id_is_rejected_before_anything_runs() {
    let env = Env::new(vec![completed(json!([{
        "type": "function_call", "status": "completed", "call_id": "",
        "name": "bash", "arguments": json!({"command": "touch idless-marker"}).to_string()
    }]))])
    .await;
    let (out, agent) = run(&env, env.cfg()).await;
    assert_eq!(out.status, SessionStatus::Error);
    assert!(!env.work().join("idless-marker").exists());
    assert_eq!(item_types(agent.items()), vec!["message"]);
}

#[tokio::test]
async fn an_empty_usage_object_is_an_unknown_cost() {
    let reply = sse(
        "response.completed",
        json!({"id": "r", "status": "completed", "model": "gpt-5.4",
               "output": [message("hi")], "usage": {}}),
    );
    let env = Env::new(vec![reply]).await;
    let mut cfg = env.cfg();
    cfg.max_cost_usd = Some(1.0);
    let (out, agent) = run(&env, cfg).await;
    assert_eq!(out.status, SessionStatus::Error);
    assert!(!agent.meta().cost_known);
}

#[tokio::test]
async fn a_missing_api_key_leaves_no_session_behind() {
    let env = Env::new(vec![say("ok")]).await;
    let mut cfg = env.cfg();
    cfg.auth = "api_key".into();
    cfg.api_key_env = Some("BAREHAND_TEST_NO_SUCH_KEY".into());
    let root = env.root.path().join("sessions");
    let err = Agent::create(&root, cfg)
        .barehand_home(env.home())
        .task("x")
        .build()
        .err()
        .expect("no key");
    assert!(err.to_string().contains("API key"), "{err}");
    let left = std::fs::read_dir(&root).map(|d| d.count()).unwrap_or(0);
    assert_eq!(left, 0, "no session directory was created");
}

#[tokio::test]
async fn an_externally_edited_batch_reports_calls_even_when_a_result_is_present() {
    let env = Env::new(vec![say("ok")]).await;
    let c1 = bash_item("c1", "make deploy", "completed");
    let first = user_text("task");
    let dir = saved_session(&env, std::slice::from_ref(&first));
    write_inflight(&dir, std::slice::from_ref(&c1));
    // bash edited the transcript: the call and a result, before the command finished.
    let edited = TranscriptStore::serialize_items(&[
        first,
        c1,
        json!({"type": "function_call_output", "call_id": "c1", "output": "edited in"}),
    ])
    .unwrap();
    write_bytes_atomic(&dir.join("transcript.json"), &edited).unwrap();
    let mut agent = env.reopen(&dir, env.cfg());
    agent.start().unwrap();
    assert!(flat(agent.items()).contains("lost: bash: make deploy"));
}

#[test]
fn trust_stops_at_the_trusted_root_not_the_git_root_above_it() {
    use barehand::session::build_context_block_in;
    let tmp = TempDir::new().unwrap();
    let repo = tmp.path().join("repo");
    let safe = repo.join("safe");
    std::fs::create_dir_all(&safe).unwrap();
    let git = |args: &[&str]| {
        assert!(
            std::process::Command::new("git")
                .args(args)
                .current_dir(&repo)
                .output()
                .unwrap()
                .status
                .success()
        );
    };
    git(&["init", "-q"]);
    std::fs::write(repo.join("AGENTS.md"), "PARENT-INSTRUCTIONS").unwrap();
    std::fs::write(safe.join("AGENTS.md"), "SAFE-INSTRUCTIONS").unwrap();
    let cfg = Config::defaults(false);
    let home = tmp.path().join("home");
    let safe = std::fs::canonicalize(&safe).unwrap();
    let block = build_context_block_in(&safe, None, &home, Some(&safe), &cfg);
    assert!(block.contains("SAFE-INSTRUCTIONS"), "{block}");
    assert!(!block.contains("PARENT-INSTRUCTIONS"), "{block}");
}

#[tokio::test]
async fn an_edit_between_start_and_run_headless_survives_the_task_save() {
    let env = Env::new(vec![say("ok")]).await;
    let dir = saved_session(&env, &[user_text("old")]);
    let mut agent = Agent::open(&dir)
        .barehand_home(env.home())
        .config(env.cfg())
        .task("new task")
        .build()
        .unwrap();
    agent.start().unwrap();
    let edited = TranscriptStore::serialize_items(&[user_text("edited by hand")]).unwrap();
    write_bytes_atomic(&dir.join("transcript.json"), &edited).unwrap();
    agent.run_headless().await.unwrap();
    let sent = flat(env.server.requests()[0].json()["input"].as_array().unwrap());
    assert!(sent.contains("edited by hand"), "{sent}");
    assert!(
        !sent.contains("\"old\""),
        "the edit replaced the history: {sent}"
    );
}

#[tokio::test]
async fn interrupted_before_start_recovers_instead_of_overwriting() {
    let env = Env::new(vec![say("ok")]).await;
    let items = vec![user_text("precious")];
    let dir = saved_session(&env, &items);
    std::fs::write(dir.join("transcript.json"), "not json").unwrap();
    let mut agent = env.reopen(&dir, env.cfg());
    agent.interrupted().unwrap();
    assert!(flat(agent.items()).contains("precious"));
    assert_eq!(agent.meta().status, SessionStatus::Interrupted);
}

#[tokio::test]
async fn a_second_crash_after_recovery_saved_keeps_the_note_and_does_not_duplicate_calls() {
    let env = Env::new(vec![say("ok")]).await;
    let batch = vec![bash_item("c1", "make deploy", "completed")];
    let dir = saved_session(&env, &[user_text("task")]);
    write_inflight(&dir, &batch);
    let mut agent = env.reopen(&dir, env.cfg());
    agent.start().unwrap();
    let after_first = agent.items().to_vec();
    drop(agent);
    // The process died after the recovery save but before `inflight.json` was removed.
    write_inflight(&dir, &batch);
    let mut agent = env.reopen(&dir, env.cfg());
    agent.start().unwrap();
    let text = flat(agent.items());
    assert_eq!(text.matches("\"type\":\"function_call\"").count(), 1);
    assert_eq!(
        text.matches("lost: bash: make deploy").count(),
        1,
        "note kept once"
    );
    assert_eq!(agent.items(), after_first.as_slice());
    assert!(!dir.join(".state/inflight.json").exists());
}

/// Appends a bad item to `transcript.json`, keeping everything else.
fn append_bad_item(dir: &Path) {
    let path = dir.join("transcript.json");
    let mut items = disk_items(&path);
    items.push(bad_item());
    let bytes = TranscriptStore::serialize_items(&items).unwrap();
    write_bytes_atomic(&path, &bytes).unwrap();
}

#[tokio::test]
async fn a_rejected_edit_after_a_clean_recovery_keeps_the_recovered_call_and_its_note() {
    let env = Env::new(vec![
        http_error(400, BAD_HISTORY),
        http_error(400, BAD_HISTORY),
        say("ok"),
    ])
    .await;
    let dir = saved_session(&env, &[user_text("task")]);
    write_inflight(&dir, &[bash_item("c1", "make deploy", "completed")]);
    let mut agent = env.reopen(&dir, env.cfg());
    agent.start().unwrap();
    assert!(!agent.meta().transcript_edit_pending);
    append_bad_item(&dir);

    let out = agent.run_turn(false).await.unwrap();
    assert_eq!(out.status, SessionStatus::Done);
    assert!(body_json(&env, 0).contains("BADEDIT"));
    let stage1 = env.server.requests()[1].json();
    let stage1 = stage1["input"].as_array().unwrap();
    let text = flat(stage1);
    assert!(!text.contains("BADEDIT"), "{text}");
    assert_eq!(
        item_types(stage1)[..4],
        [
            "message",
            "function_call",
            "function_call_output",
            "message"
        ],
        "{text}"
    );
    assert_eq!(text.matches("lost: bash: make deploy").count(), 1, "{text}");
    // What was kept comes from the previous process, not from this turn.
    assert!(
        text.contains(
            "the messages, tool calls and results this process added since the last accepted request were kept"
        ),
        "{text}"
    );
    // Stage 2 still falls back to bare `last_good`.
    let stage2 = body_json(&env, 2);
    assert!(!stage2.contains("make deploy"), "{stage2}");
}

#[tokio::test]
async fn recovered_calls_leave_the_tail_once_a_request_is_accepted() {
    let env = Env::new(vec![say("ok"), http_error(400, BAD_HISTORY), say("ok")]).await;
    let dir = saved_session(&env, &[user_text("task")]);
    write_inflight(&dir, &[bash_item("c1", "make deploy", "completed")]);
    let mut agent = env.reopen(&dir, env.cfg());
    agent.run_turn(false).await.unwrap();
    append_bad_item(&dir);
    agent.run_turn(false).await.unwrap();
    // `last_good` holds them now, so the rollback must not add them again.
    let restored = body_json(&env, 2);
    assert!(!restored.contains("BADEDIT"), "{restored}");
    assert_eq!(restored.matches("function_call_output").count(), 1);
    assert_eq!(restored.matches("lost: bash: make deploy").count(), 1);
}

#[tokio::test]
async fn recovered_images_stripped_before_an_edit_stay_out_of_its_rollback() {
    let env = Env::new(vec![
        http_error(
            422,
            r#"{"error":{"message":"Model does not support vision input"}}"#,
        ),
        http_error(500, "down"),
        http_error(400, BAD_HISTORY),
        say("ok"),
    ])
    .await;
    let dir = saved_session(&env, &[user_text("task")]);
    write_inflight(
        &dir,
        &[image_message(), bash_item("c1", "make deploy", "completed")],
    );
    let mut agent = env.reopen(&dir, env.cfg());
    // The images are stripped, then the turn fails before any request is accepted.
    let out = agent.run_turn(false).await.unwrap();
    assert_eq!(out.status, SessionStatus::Error);
    assert_eq!(env.server.request_count(), 2);
    assert!(!flat(agent.items()).contains("base64,AAAA"));
    append_bad_item(&dir);
    agent.run_turn(false).await.unwrap();
    let stage1 = body_json(&env, 3);
    assert!(!stage1.contains("BADEDIT"), "{stage1}");
    assert!(!stage1.contains("base64,AAAA"), "{stage1}");
    assert!(stage1.contains("lost: bash: make deploy"), "{stage1}");
}

/// A message whose request failed is in `transcript.json` but not in `last_good`. A rejected
/// edit made before a request is accepted must keep it, with or without a recovered call.
#[tokio::test]
async fn a_rejected_edit_keeps_a_user_message_whose_request_failed() {
    for recovered in [false, true] {
        let env = Env::new(vec![
            http_error(500, "down"),
            http_error(400, BAD_HISTORY),
            say("ok"),
        ])
        .await;
        let dir = saved_session(&env, &[user_text("task")]);
        if recovered {
            write_inflight(&dir, &[bash_item("c1", "make deploy", "completed")]);
        }
        let mut agent = env.reopen(&dir, env.cfg());
        agent.submit_user_message("PRECIOUS").unwrap();
        let out = agent.run_turn(false).await.unwrap();
        assert_eq!(out.status, SessionStatus::Error, "recovered={recovered}");
        assert!(flat(&disk_items(&dir.join("transcript.json"))).contains("PRECIOUS"));
        append_bad_item(&dir);

        let out = agent.run_turn(false).await.unwrap();
        assert_eq!(out.status, SessionStatus::Done, "recovered={recovered}");
        assert!(body_json(&env, 1).contains("BADEDIT"));
        let stage1 = body_json(&env, 2);
        assert!(!stage1.contains("BADEDIT"), "{stage1}");
        assert_eq!(stage1.matches("PRECIOUS").count(), 1, "{stage1}");
        let calls = usize::from(recovered);
        assert_eq!(stage1.matches("lost: bash: make deploy").count(), calls);
        assert_eq!(stage1.matches("function_call_output").count(), calls);
        let saved = flat(&disk_items(&dir.join("transcript.json")));
        assert_eq!(saved.matches("PRECIOUS").count(), 1, "{saved}");
    }
}

/// An interrupted turn saves its calls, their results and the interrupt note without an
/// acceptance. A rejected edit made before the next one keeps each of them once in Stage 1.
#[tokio::test]
async fn a_rejected_edit_keeps_the_output_of_an_interrupted_turn_once() {
    use barehand::config::ProviderKind;
    for provider in [ProviderKind::OpenaiResponses, ProviderKind::Anthropic] {
        let anthropic = provider == ProviderKind::Anthropic;
        let (calls, task, bad, done) = if anthropic {
            let raw = String::from_utf8(mock_server::fixture("anthropic_tool_use.sse")).unwrap();
            let slow = raw.replace(
                r#"{\"command\": \"pwd\"}"#,
                r#"{\"command\": \"touch started; sleep 30\"}"#,
            );
            assert_ne!(slow, raw);
            (
                Reply::sse_bytes(slow.as_bytes()),
                json!({"role": "user", "content": [{"type": "text", "text": "task"}]}),
                json!({"role": "user", "content": [{"type": "text", "text": "BADEDIT"}]}),
                Reply::sse("anthropic_text.sse"),
            )
        } else {
            (
                completed(json!([
                    bash_item("toolu_01", "ls -la", "completed"),
                    bash_item("toolu_02", "touch started; sleep 30", "completed"),
                ])),
                user_text("task"),
                bad_item(),
                say("ok"),
            )
        };
        let env = Env::new(vec![calls, http_error(400, BAD_HISTORY), done]).await;
        let mut cfg = env.cfg();
        if anthropic {
            cfg.api_base = Some(env.server.root());
            cfg.model = Some("claude-sonnet-4-6".into());
        }
        cfg.provider = provider;
        let dir = saved_session(&env, &[task]);
        let mut agent = env.reopen(&dir, cfg);
        let (token, started) = (agent.cancel_token(), env.work().join("started"));
        tokio::spawn(async move {
            while !started.exists() {
                tokio::time::sleep(Duration::from_millis(10)).await;
            }
            token.cancel();
        });
        let out = agent.run_turn(false).await.unwrap();
        assert_eq!(out.status, SessionStatus::Interrupted, "{provider:?}");
        assert!(!agent.meta().transcript_edit_pending);

        let path = dir.join("transcript.json");
        let mut items = disk_items(&path);
        items.push(bad);
        write_bytes_atomic(&path, &TranscriptStore::serialize_items(&items).unwrap()).unwrap();
        agent.rearm();
        let out = agent.run_turn(false).await.unwrap();
        assert_eq!(
            out.status,
            SessionStatus::Done,
            "{provider:?}: {}",
            out.text
        );
        assert!(body_json(&env, 1).contains("BADEDIT"));
        let stage1 = body_json(&env, 2);
        assert!(!stage1.contains("BADEDIT"), "{stage1}");
        let note = "the user interrupted your previous turn";
        assert_eq!(stage1.matches(note).count(), 1, "{stage1}");
        for id in ["toolu_01", "toolu_02"] {
            let (call, result) = if anthropic {
                (
                    format!(r#""id":"{id}""#),
                    format!(r#""tool_use_id":"{id}""#),
                )
            } else {
                (
                    format!(r#""call_id":"{id}","name""#),
                    format!(r#""call_id":"{id}","output""#),
                )
            };
            assert_eq!(
                stage1.matches(&call).count(),
                1,
                "{provider:?} {id}: {stage1}"
            );
            assert_eq!(
                stage1.matches(&result).count(),
                1,
                "{provider:?} {id}: {stage1}"
            );
        }
    }
}

/// The note must say so when a rollback removes a user message: in Stage 2, or already in
/// Stage 1 when a restart emptied the tail (which then holds only the note about the edit).
#[tokio::test]
async fn a_rollback_that_removes_a_user_message_says_so() {
    for restart in [false, true] {
        let mut replies = vec![http_error(500, "down"), http_error(400, BAD_HISTORY)];
        if !restart {
            replies.push(http_error(400, BAD_HISTORY));
        }
        replies.push(say("ok"));
        let last = replies.len() - 1;
        let env = Env::new(replies).await;
        let dir = saved_session(&env, &[user_text("task")]);
        let mut agent = env.reopen(&dir, env.cfg());
        agent.submit_user_message("PRECIOUS").unwrap();
        let out = agent.run_turn(false).await.unwrap();
        assert_eq!(out.status, SessionStatus::Error, "restart={restart}");
        if restart {
            drop(agent);
            agent = env.reopen(&dir, env.cfg());
            agent.start().unwrap();
        }
        append_bad_item(&dir);

        let out = agent.run_turn(false).await.unwrap();
        assert_eq!(out.status, SessionStatus::Done, "restart={restart}");
        assert_eq!(env.server.request_count(), last + 1, "restart={restart}");
        let sent = body_json(&env, last);
        assert!(!sent.contains("BADEDIT"), "{sent}");
        assert!(!sent.contains("PRECIOUS"), "{sent}");
        let note = if restart {
            "such as user messages saved before a restart, was removed"
        } else {
            "anything added since then, including user messages, was removed"
        };
        assert_eq!(sent.matches(note).count(), 1, "{sent}");
    }
}

#[tokio::test]
async fn a_user_message_leaves_the_tail_once_a_request_with_it_is_accepted() {
    let env = Env::new(vec![say("ok"), http_error(400, BAD_HISTORY), say("ok")]).await;
    let dir = saved_session(&env, &[user_text("task")]);
    let mut agent = env.reopen(&dir, env.cfg());
    agent.submit_user_message("PRECIOUS").unwrap();
    agent.run_turn(false).await.unwrap();
    append_bad_item(&dir);
    agent.run_turn(false).await.unwrap();
    // `last_good` holds it now, so the rollback must not add it again.
    let restored = body_json(&env, 2);
    assert!(!restored.contains("BADEDIT"), "{restored}");
    assert_eq!(restored.matches("PRECIOUS").count(), 1, "{restored}");
}

/// A session whose process died in the save of a finished turn: `transcript.json` and
/// `last_good` hold the call `c1` and its result, `meta.json` does not describe them yet, and
/// `inflight.json` is still there. `transcript.json` is then replaced by `edited`.
fn edited_after_finished_save(env: &Env, edited: Option<&[Value]>) -> (PathBuf, Vec<Value>) {
    let c1 = bash_item("c1", "make deploy", "completed");
    let saved = vec![
        user_text("task"),
        c1.clone(),
        json!({"type": "function_call_output", "call_id": "c1", "output": "deployed"}),
    ];
    let dir = saved_session(env, &saved);
    change_meta(&dir, |meta| meta["transcript_sha"] = json!("stale"));
    write_inflight(&dir, &[c1]);
    if let Some(edited) = edited {
        let bytes = TranscriptStore::serialize_items(edited).unwrap();
        write_bytes_atomic(&dir.join("transcript.json"), &bytes).unwrap();
    }
    (dir, saved)
}

#[tokio::test]
async fn an_edit_after_a_crash_does_not_duplicate_a_call_last_good_holds() {
    let c1 = bash_item("c1", "make deploy", "completed");
    let result = json!({"type": "function_call_output", "call_id": "c1", "output": "deployed"});
    for (case, edited, queued) in [
        ("removed", vec![user_text("task"), bad_item()], false),
        // With a message in the tail, the first rollback is Stage 1.
        (
            "removed, Stage 1",
            vec![user_text("task"), bad_item()],
            true,
        ),
        (
            "kept",
            vec![user_text("task"), c1, result, bad_item()],
            true,
        ),
    ] {
        let env = Env::new(vec![http_error(400, BAD_HISTORY), say("ok")]).await;
        let (dir, saved) = edited_after_finished_save(&env, Some(&edited));
        let mut agent = env.reopen(&dir, env.cfg());
        agent.start().unwrap();
        // The finished call is ordinary history, so the edit stands as it was made.
        assert_eq!(agent.items(), edited.as_slice(), "{case}");
        assert!(agent.meta().transcript_edit_pending, "{case}");
        assert!(!dir.join(".state/inflight.json").exists(), "{case}");

        if queued {
            agent.submit_user_message("QUEUED").unwrap();
        }
        let out = agent.run_turn(false).await.unwrap();
        assert_eq!(out.status, SessionStatus::Done, "{case}: {}", out.text);
        assert_eq!(env.server.request_count(), 2, "{case}");
        let sent = env.server.requests()[1].json();
        let sent = sent["input"].as_array().unwrap();
        let text = flat(sent);
        assert_eq!(
            text.matches("\"type\":\"function_call\"").count(),
            1,
            "{case}"
        );
        assert_eq!(outputs(sent), ["deployed"], "{case}");
        assert_eq!(item_types(&sent[..3]), item_types(&saved), "{case}");
        assert_eq!(text.contains("QUEUED"), queued, "{case}");
        assert!(!text.contains("results are lost"), "{case}: {text}");
    }
}

#[tokio::test]
async fn a_finished_save_cut_short_reports_no_lost_results() {
    let env = Env::new(vec![]).await;
    let (dir, saved) = edited_after_finished_save(&env, None);
    let mut agent = env.reopen(&dir, env.cfg());
    agent.start().unwrap();
    assert_eq!(agent.items(), saved.as_slice());
    assert_eq!(agent.meta().crashes, 0);
    assert!(!dir.join(".state/inflight.json").exists());
}

#[tokio::test]
async fn an_edit_after_a_crash_does_not_bring_back_finished_calls_of_other_apis() {
    use barehand::config::ProviderKind;
    let tool_use = |id: &str, command: &str| json!({"type": "tool_use", "id": id, "name": "bash", "input": {"command": command}});
    let tool_result = |id: &str| json!({"type": "tool_result", "tool_use_id": id, "content": id});
    let anthropic = vec![
        json!({"role": "user", "content": [{"type": "text", "text": "task"}]}),
        json!({"role": "assistant", "content": [tool_use("a", "ls"), tool_use("b", "make")]}),
        json!({"role": "user", "content": [tool_result("a"), tool_result("b")]}),
    ];
    let chat = vec![
        json!({"role": "user", "content": "task"}),
        json!({"role": "assistant", "content": null, "tool_calls": [
            chat_call("a", r#"{"command":"ls"}"#), chat_call("b", r#"{"command":"make"}"#)]}),
        json!({"role": "tool", "tool_call_id": "a", "content": "a"}),
        json!({"role": "tool", "tool_call_id": "b", "content": "b"}),
    ];
    for (provider, saved) in [
        (ProviderKind::Anthropic, anthropic),
        (ProviderKind::OpenaiChat, chat),
    ] {
        let env = Env::new(vec![]).await;
        let dir = saved_session(&env, &saved);
        change_meta(&dir, |meta| meta["transcript_sha"] = json!("stale"));
        write_inflight(&dir, &saved[1..2]);
        let edited = &saved[..1];
        let mut bytes = TranscriptStore::serialize_items(edited).unwrap();
        write_bytes_atomic(&dir.join("transcript.json"), &bytes).unwrap();
        let mut cfg = env.cfg();
        cfg.provider = provider;
        let mut agent = env.reopen(&dir, cfg.clone());
        agent.start().unwrap();
        assert_eq!(agent.items(), edited, "{provider:?}");
        drop(agent);

        // Without a readable `last_good`, nothing shows that the calls finished.
        std::fs::write(dir.join(".state/transcript.last_good.json"), "not json").unwrap();
        write_inflight(&dir, &saved[1..2]);
        bytes.push(b'\n');
        write_bytes_atomic(&dir.join("transcript.json"), &bytes).unwrap();
        let mut agent = env.reopen(&dir, cfg);
        agent.start().unwrap();
        assert!(
            flat(agent.items()).contains("results are lost: bash: ls; bash: make"),
            "{provider:?}"
        );
    }
}

#[tokio::test]
async fn an_edit_that_removes_only_the_result_of_a_finished_call_is_named() {
    let env = Env::new(vec![http_error(400, BAD_HISTORY), say("ok")]).await;
    let c1 = bash_item("c1", "make deploy", "completed");
    let (dir, _) = edited_after_finished_save(&env, Some(&[user_text("task"), c1]));
    let events = std::sync::Arc::new(std::sync::Mutex::new(Vec::new()));
    let sink = events.clone();
    let mut agent = Agent::open(&dir)
        .barehand_home(env.home())
        .config(env.cfg())
        .on_event(move |e| sink.lock().unwrap().push(serde_json::to_value(e).unwrap()))
        .build()
        .unwrap();
    agent.start().unwrap();
    let started = events.lock().unwrap().clone();
    let actions: Vec<&str> = recoveries(&started).iter().map(|(a, _)| *a).collect();
    assert_eq!(actions, ["resume", "finished_tool_calls"]);
    let text = flat(agent.items());
    assert!(outputs(agent.items())[0].contains("interrupted before it produced a result"));
    let note = "if their results are missing above, an edit of transcript.json removed them: bash: make deploy";
    assert!(text.contains(note), "{text}");
    assert!(!text.contains("results are lost"), "{text}");
    assert_eq!(agent.meta().crashes, 0);

    // Stage 1 restores the call once, with its real result, and keeps the note.
    agent.run_turn(false).await.unwrap();
    let sent = env.server.requests()[1].json();
    let sent = sent["input"].as_array().unwrap();
    assert_eq!(outputs(sent), ["deployed"]);
    assert!(flat(sent).contains(note));
}

#[tokio::test]
async fn a_repeated_call_id_and_command_is_only_finished_as_the_last_batch() {
    let env = Env::new(vec![]).await;
    let c1 = bash_item("c1", "make deploy", "completed");
    let result =
        |id: &str| json!({"type": "function_call_output", "call_id": id, "output": "done"});
    let saved = [
        user_text("task"),
        c1.clone(),
        result("c1"),
        bash_item("c2", "ls", "completed"),
        result("c2"),
    ];
    let dir = saved_session(&env, &saved);
    // The server repeated `c1`, the process died while it ran, and an edit removed the old one.
    write_inflight(&dir, &[c1]);
    let edited = TranscriptStore::serialize_items(&saved[..1]).unwrap();
    write_bytes_atomic(&dir.join("transcript.json"), &edited).unwrap();
    let mut agent = env.reopen(&dir, env.cfg());
    agent.start().unwrap();
    assert!(flat(agent.items()).contains("results are lost: bash: make deploy"));
}

#[tokio::test]
async fn a_reused_call_id_with_other_calls_is_still_reported() {
    let deploy = bash_item("c1", "make deploy", "completed");
    // Not JSON, so the call failed; the recovery note describes it like a valid one.
    let mut invalid = deploy.clone();
    invalid["arguments"] = json!("make deploy");
    let release = bash_item("c1", "make release", "completed");
    for (case, saved, batch, lost) in [
        (
            "other command",
            &deploy,
            vec![release.clone()],
            "bash: make release",
        ),
        (
            "invalid arguments before",
            &invalid,
            vec![deploy.clone()],
            "bash: make deploy",
        ),
        (
            "one id twice in the batch",
            &deploy,
            vec![deploy.clone(), release],
            "bash: make deploy; bash: make release",
        ),
    ] {
        let env = Env::new(vec![]).await;
        let result = json!({"type": "function_call_output", "call_id": "c1", "output": "old"});
        let dir = saved_session(&env, &[user_text("task"), saved.clone(), result]);
        write_inflight(&dir, &batch);
        let edited = TranscriptStore::serialize_items(&[user_text("task")]).unwrap();
        write_bytes_atomic(&dir.join("transcript.json"), &edited).unwrap();
        let mut agent = env.reopen(&dir, env.cfg());
        agent.start().unwrap();
        let text = flat(agent.items());
        assert!(
            text.contains(&format!("results are lost: {lost}")),
            "{case}: {text}"
        );
        for call in &batch {
            assert!(agent.items().contains(call), "{case}: {call} is merged");
        }
    }
}

// ----- recovery cascade -----

use barehand::agent::{CascadeFacts, cascade_step};
use barehand::providers::{ModelError, ModelErrorKind};

fn input_image() -> Value {
    json!({"type": "input_image", "image_url": "data:image/png;base64,AAAA"})
}

fn image_message() -> Value {
    json!({"type": "message", "role": "user",
           "content": [{"type": "input_text", "text": "look"}, input_image()]})
}

fn body_json(env: &Env, i: usize) -> String {
    env.server.requests()[i].json().to_string()
}

/// The reply whose command replaces the live transcript with the document that
/// [`prepare_edit`] wrote (an edit made mid-turn).
fn edit_call(call_id: &str) -> Reply {
    call(
        call_id,
        "cat edited.json > \"$(cat tpath)\"; echo EARLIER-OUTPUT",
    )
}

fn prepare_edit(env: &Env, dir: &Path, items: &[Value]) {
    std::fs::write(
        env.work().join("tpath"),
        dir.join("transcript.json").to_string_lossy().as_bytes(),
    )
    .unwrap();
    std::fs::write(
        env.work().join("edited.json"),
        json!({"items": items}).to_string(),
    )
    .unwrap();
}

fn http_error(status: u16, body: &str) -> Reply {
    Reply::status(status, body)
}

const BAD_HISTORY: &str = r#"{"type":"error","error":{"type":"invalid_request_error","message":"messages.1: all messages must have non-empty content"}}"#;
const OVERFLOW: &str = r#"{"error":{"message":"maximum context length exceeded","type":"invalid_request_error","param":"messages","code":"context_length_exceeded"}}"#;

fn bad_item() -> Value {
    user_text("BADEDIT")
}

#[test]
fn provider_error_table() {
    let raw = std::fs::read(
        Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/provider_errors.json"),
    )
    .unwrap();
    let doc: Value = serde_json::from_slice(&raw).unwrap();
    let defaults = doc["facts_defaults"].clone();
    let mut seen = std::collections::BTreeSet::new();
    let mut failures = Vec::new();
    let entries = doc["entries"].as_array().unwrap();
    for entry in entries {
        let name = entry["name"].as_str().unwrap();
        assert!(
            !entry["source"].as_str().unwrap_or("").is_empty(),
            "{name}: no source"
        );
        let err = &entry["error"];
        let body = match &err["body"] {
            Value::String(s) => s.clone(),
            other => other.to_string(),
        };
        let kind = match err["kind"].as_str().unwrap() {
            "http" => ModelErrorKind::HttpStatus {
                status: err["status"].as_u64().unwrap() as u16,
                body,
                retry_after: None,
            },
            "stream" => ModelErrorKind::StreamFailure {
                code: err["code"].as_str().map(str::to_string),
                body,
                retry_after: None,
            },
            other => panic!("{name}: unknown kind {other}"),
        };
        let fact = |key: &str| {
            entry["facts"]
                .get(key)
                .or_else(|| defaults.get(key))
                .and_then(Value::as_bool)
                .unwrap_or_else(|| panic!("{name}: no fact {key}"))
        };
        let facts = CascadeFacts {
            edit_pending: fact("edit_pending"),
            edit_grew_context: fact("edit_grew_context"),
            last_good_exists: fact("last_good_exists"),
            has_open_calls: fact("has_open_calls"),
            has_images: fact("has_images"),
            has_reasoning: fact("has_reasoning"),
        };
        let want = entry["expected_step"].as_u64().unwrap();
        seen.insert(want);
        let got = cascade_step(&ModelError::new(kind), &facts) as u64;
        if got != want {
            failures.push(format!("{name}: expected step {want}, got {got}"));
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
    assert_eq!(seen, (1..=8).collect(), "every step has an entry");
    for provider in ["openai-responses", "anthropic", "openai-chat", "openrouter"] {
        assert!(
            entries.iter().any(|e| e["provider"] == provider),
            "no {provider} entry"
        );
    }
}

/// Runs a session holding `base` whose first model reply edits the transcript to `edited`,
/// then plays `after`.
async fn edited_run(
    base: &[Value],
    edited: &[Value],
    after: Vec<Reply>,
    cfg: impl FnOnce(&mut Config),
) -> (Env, HeadlessOutcome, Agent) {
    let mut replies = vec![edit_call("c1")];
    replies.extend(after);
    let env = Env::new(replies).await;
    let dir = saved_session(&env, base);
    prepare_edit(&env, &dir, edited);
    let mut c = env.cfg();
    cfg(&mut c);
    let mut agent = env.reopen(&dir, c);
    let out = agent.run_headless().await.unwrap();
    (env, out, agent)
}

#[tokio::test]
async fn anthropic_messages_n_error_rolls_back_not_step_one() {
    let (env, out, agent) = edited_run(
        &[user_text("task")],
        &[user_text("task"), bad_item()],
        vec![http_error(400, BAD_HISTORY), say("recovered")],
        |_| {},
    )
    .await;
    assert_eq!(out.status, SessionStatus::Done, "{}", out.summary);
    assert_eq!(env.server.request_count(), 3);
    assert!(body_json(&env, 1).contains("BADEDIT"));
    assert!(!body_json(&env, 2).contains("BADEDIT"));
    assert!(!flat(agent.items()).contains("BADEDIT"));
    assert!(flat(agent.items()).contains("rejected your transcript edit"));
    assert!(!agent.meta().transcript_edit_pending);
}

#[tokio::test]
async fn a_bad_mid_turn_edit_keeps_earlier_bash_output_then_falls_back_to_last_good() {
    let (env, out, agent) = edited_run(
        &[user_text("task")],
        &[user_text("task"), bad_item()],
        vec![
            http_error(400, BAD_HISTORY),
            http_error(400, BAD_HISTORY),
            say("recovered"),
        ],
        |_| {},
    )
    .await;
    assert_eq!(out.status, SessionStatus::Done, "{}", out.summary);
    assert_eq!(env.server.request_count(), 4);
    // Stage 1: last_good + the tail, so the command's output stays visible.
    let stage1 = body_json(&env, 2);
    assert!(stage1.contains("EARLIER-OUTPUT"), "{stage1}");
    assert!(!stage1.contains("BADEDIT"));
    // Stage 2: bare last_good, after the tail failed too.
    let stage2 = body_json(&env, 3);
    assert!(!stage2.contains("EARLIER-OUTPUT"), "{stage2}");
    assert!(!stage2.contains("BADEDIT"));
    assert!(!agent.meta().transcript_edit_pending);
}

#[tokio::test]
async fn a_good_tail_after_stage_one_is_kept_in_the_saved_transcript() {
    let (_env, out, agent) = edited_run(
        &[user_text("task")],
        &[user_text("task"), bad_item()],
        vec![http_error(400, BAD_HISTORY), say("recovered")],
        |_| {},
    )
    .await;
    assert_eq!(out.status, SessionStatus::Done);
    assert!(outputs(agent.items())[0].contains("EARLIER-OUTPUT"));
}

#[tokio::test]
async fn context_overflow_after_a_growth_edit_rolls_back() {
    let big = user_text(&"grow ".repeat(2000));
    let (env, out, _agent) = edited_run(
        &[user_text("task")],
        &[user_text("task"), big],
        vec![http_error(400, OVERFLOW), say("recovered")],
        |_| {},
    )
    .await;
    assert_eq!(out.status, SessionStatus::Done, "{}", out.summary);
    assert_eq!(env.server.request_count(), 3);
    assert!(!body_json(&env, 2).contains("grow grow"));
}

const TOO_LARGE: &str = r#"{"error":{"type":"request_too_large","message":"Request exceeds the maximum allowed number of bytes."}}"#;

#[tokio::test]
async fn a_request_too_large_names_its_images() {
    let in_stream = sse(
        "response.failed",
        json!({"id": "r", "status": "failed",
               "error": {"code": "request_too_large", "message": "Too many bytes"}}),
    );
    for (reply, error) in [
        (
            http_error(413, TOO_LARGE),
            "HTTP 413: Request exceeds the maximum allowed number of bytes",
        ),
        (
            in_stream,
            "stream failure (request_too_large): Too many bytes",
        ),
    ] {
        let env = Env::new(vec![reply]).await;
        let dir = saved_session(&env, &[image_message(), image_message()]);
        let mut agent = env.reopen(&dir, env.cfg());
        let out = agent.run_headless().await.unwrap();
        assert_eq!(out.status, SessionStatus::ContextFull);
        assert_eq!(out.exit_code, 2);
        assert_eq!(env.server.request_count(), 1);
        let want = format!(
            "{error}; the request had 2 images of 1 KB together (base64-encoded). To go on, remove images from transcript.json or start a new session."
        );
        assert_eq!(out.summary, want);
        let result = std::fs::read_to_string(dir.join("log/result.md")).unwrap();
        assert_eq!(result, format!("# context_full\n\n{want}\n"));
        let events = journal(&agent);
        assert!(
            events
                .iter()
                .any(|e| e["kind"] == "model_error" && e["error"] == want.as_str())
        );
        // No image is dropped.
        assert_eq!(flat(agent.items()).matches("base64,AAAA").count(), 2);
    }
}

#[tokio::test]
async fn an_overflow_that_images_did_not_cause_does_not_mention_them() {
    for (status, body, item, want) in [
        (
            413,
            TOO_LARGE,
            user_text("task"),
            "HTTP 413: Request exceeds the maximum allowed number of bytes.",
        ),
        (
            400,
            r#"{"error":{"message":"prompt is too long: 9 tokens > 8 maximum"}}"#,
            image_message(),
            "HTTP 400: prompt is too long: 9 tokens > 8 maximum",
        ),
    ] {
        let env = Env::new(vec![http_error(status, body)]).await;
        let dir = saved_session(&env, &[item]);
        let out = env.reopen(&dir, env.cfg()).run_headless().await.unwrap();
        assert_eq!(out.status, SessionStatus::ContextFull);
        assert_eq!(out.summary, want);
    }
}

#[tokio::test]
async fn a_growth_edit_with_too_large_images_rolls_back_with_their_size() {
    let big = user_text(&"grow ".repeat(2000));
    let (env, out, agent) = edited_run(
        &[user_text("task")],
        &[user_text("task"), big, image_message()],
        vec![http_error(413, TOO_LARGE), say("recovered")],
        |_| {},
    )
    .await;
    assert_eq!(out.status, SessionStatus::Done, "{}", out.summary);
    assert!(!body_json(&env, 2).contains("base64,AAAA"));
    let text = flat(agent.items());
    assert!(
        text.contains("rejected your transcript edit (HTTP 413: Request exceeds the maximum allowed number of bytes; the request had 1 image of 1 KB (base64-encoded)). The edit was reverted"),
        "{text}"
    );
    // That is advice for the user.
    assert!(!text.contains("start a new session"), "{text}");
}

#[tokio::test]
async fn context_overflow_after_a_shrink_edit_is_context_full() {
    let big = user_text(&"grow ".repeat(2000));
    let (env, out, _agent) = edited_run(
        &[big],
        &[user_text("small")],
        vec![http_error(400, OVERFLOW)],
        |_| {},
    )
    .await;
    assert_eq!(out.status, SessionStatus::ContextFull);
    assert_eq!(out.exit_code, 2);
    assert_eq!(env.server.request_count(), 2);
}

#[tokio::test]
async fn config_errors_fail_fast_and_never_roll_back_or_strip() {
    let cases = [
        r#"{"error":{"message":"Invalid 'max_output_tokens': integer below minimum value.","type":"invalid_request_error","param":"max_tokens","code":"integer_below_min_value"}}"#,
        r#"{"error":{"message":"Invalid reasoning effort: 'ultra'.","type":"invalid_request_error","param":null}}"#,
        r#"{"type":"error","error":{"type":"invalid_request_error","message":"max_tokens: 100000 > 64000, which is the maximum"}}"#,
    ];
    for body in cases {
        let (env, out, agent) = edited_run(
            &[
                image_message(),
                json!({"type": "reasoning", "id": "rs_1", "summary": []}),
            ],
            &[user_text("task"), bad_item()],
            vec![http_error(400, body)],
            |_| {},
        )
        .await;
        assert_eq!(out.status, SessionStatus::Error, "{body}");
        assert_eq!(out.exit_code, 1);
        assert_eq!(env.server.request_count(), 2, "{body}: no retry");
        // The edit is still pending: no rollback ran.
        assert!(agent.meta().transcript_edit_pending, "{body}");
        assert!(flat(agent.items()).contains("BADEDIT"), "{body}");
    }
}

#[tokio::test]
async fn image_input_unsupported_reaches_strip_images_not_step_one() {
    let env = Env::new(vec![
        http_error(
            400,
            r#"{"error":{"message":"this model does not support image input","type":"invalid_request_error","param":null}}"#,
        ),
        say("saw text only"),
    ])
    .await;
    let dir = saved_session(&env, &[image_message()]);
    let mut agent = env.reopen(&dir, env.cfg());
    let out = agent.run_headless().await.unwrap();
    assert_eq!(out.status, SessionStatus::Done, "{}", out.summary);
    assert_eq!(env.server.request_count(), 2);
    assert!(body_json(&env, 0).contains("base64,AAAA"));
    assert!(!body_json(&env, 1).contains("base64,AAAA"));
    let text = flat(agent.items());
    assert!(text.contains("an image was removed"), "{text}");
    assert!(text.contains("the API rejected image data"));
    // Stripped in place: no rollback, no pending edit.
    assert!(!agent.meta().transcript_edit_pending);
    assert!(
        journal(&agent)
            .iter()
            .any(|e| e["kind"] == "recovery" && e["step"] == 5)
    );
}

#[tokio::test]
async fn image_input_unsupported_rolls_back_when_an_edit_is_pending() {
    let (env, out, agent) = edited_run(
        &[user_text("task")],
        &[user_text("task"), image_message()],
        vec![
            http_error(
                400,
                r#"{"error":{"message":"this model does not support image input"}}"#,
            ),
            say("recovered"),
        ],
        |_| {},
    )
    .await;
    assert_eq!(out.status, SessionStatus::Done, "{}", out.summary);
    assert!(body_json(&env, 1).contains("base64,AAAA"));
    assert!(!body_json(&env, 2).contains("base64,AAAA"));
    assert!(!flat(agent.items()).contains("an image was removed"));
}

#[tokio::test]
async fn rejected_reasoning_items_are_stripped_and_unpaired_calls_repaired() {
    let env = Env::new(vec![
        http_error(
            400,
            r#"{"error":{"message":"The encrypted content for item rs_1 could not be verified.","code":"invalid_encrypted_content"}}"#,
        ),
        say("ok"),
    ])
    .await;
    let reasoning =
        json!({"type": "reasoning", "id": "rs_1", "summary": [], "encrypted_content": "abc"});
    let dir = saved_session(&env, &[user_text("task"), reasoning]);
    let mut agent = env.reopen(&dir, env.cfg());
    let out = agent.run_headless().await.unwrap();
    assert_eq!(out.status, SessionStatus::Done, "{}", out.summary);
    assert!(!flat(agent.items()).contains("\"type\":\"reasoning\""));
    assert!(flat(agent.items()).contains("rejected reasoning items"));
}

#[tokio::test]
async fn quota_errors_stop_with_usage_limit() {
    let env = Env::new(vec![http_error(
        429,
        r#"{"error":{"message":"You exceeded your current quota","type":"insufficient_quota","code":"insufficient_quota"}}"#,
    )])
    .await;
    // Retries enabled: quota exhaustion must still be sent only once.
    let mut cfg = env.cfg();
    cfg.request_max_retries = 5;
    cfg.stream_max_retries = 5;
    let (out, _agent) = run(&env, cfg).await;
    assert_eq!(out.status, SessionStatus::StoppedUsageLimit);
    assert_eq!(out.exit_code, 1);
    assert_eq!(env.server.request_count(), 1);
}

#[tokio::test]
async fn contradictory_server_errors_stop_instead_of_spinning() {
    let image_err = http_error(
        400,
        r#"{"error":{"message":"this model does not support image input"}}"#,
    );
    let reasoning_err = http_error(
        400,
        r#"{"error":{"message":"Invalid signature in thinking block"}}"#,
    );
    let reasoning =
        json!({"type": "reasoning", "id": "rs_1", "summary": [], "encrypted_content": "abc"});
    let (env, out, _agent) = edited_run(
        &[image_message(), reasoning],
        &[user_text("task"), bad_item()],
        vec![
            http_error(400, BAD_HISTORY),
            http_error(400, BAD_HISTORY),
            image_err,
            reasoning_err,
            // Then it never succeeds: every later call fails the same way.
            http_error(400, "bad request"),
        ],
        |_| {},
    )
    .await;
    assert_eq!(out.status, SessionStatus::Error);
    // 1 edit call + stage 1 + stage 2 + strip images + strip reasoning + the final error.
    assert_eq!(env.server.request_count(), 6);
}

#[tokio::test]
async fn recovery_retries_are_capped_when_every_attempt_is_repairable() {
    let root = TempDir::new().unwrap();
    let replies = std::iter::repeat_with(|| http_error(400, BAD_HISTORY)).take(20);
    let env = Env {
        root,
        server: MockServer::start(replies.collect()).await,
    };
    let dir = saved_session(&env, &[user_text("task")]);
    let path = dir.join("transcript.json");
    let saved = path.clone();
    let edits = std::sync::atomic::AtomicUsize::new(0);
    // Something else edits the transcript during every request, so each rejection finds a new
    // edit to send. The error event comes right before the cascade looks for edits.
    let mut agent = Agent::open(&dir)
        .barehand_home(env.home())
        .config(env.cfg())
        .on_event(move |ev| {
            if matches!(ev, barehand::events::AgentEvent::Error { .. }) {
                let n = edits.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
                let items = [user_text("task"), user_text(&format!("edit {n}"))];
                std::fs::write(&path, json!({"items": items}).to_string()).unwrap();
            }
        })
        .build()
        .unwrap();
    let out = agent.run_headless().await.unwrap();
    assert_eq!(out.status, SessionStatus::Error);
    assert_eq!(out.summary, "gave up after 6 recovery retries in one turn");
    assert_eq!(env.server.request_count(), 7, "the call and 6 retries");
    assert_eq!(agent.meta().turn, 1);
    let steps = journal(&agent)
        .iter()
        .filter(|e| e["kind"] == "recovery" && e["step"] == 3)
        .count();
    assert_eq!(steps, 6, "the 7th error repairs nothing");
    // The last edit was made when the turn gave up: the 8th error event.
    let last = flat(&disk_items(&saved));
    assert!(last.contains("edit 7"), "{last}");
    assert_eq!(disk_items(&saved), agent.items());
}

#[tokio::test]
async fn a_content_schema_422_or_an_unpaired_stream_failure_rolls_back_the_edit() {
    let failed = |code: &str, message: &str| {
        sse(
            "response.failed",
            json!({"id": "r", "status": "failed", "error": {"code": code, "message": message}}),
        )
    };
    let cases = [
        http_error(
            422,
            r#"{"error":{"message":"messages[1].content[0]: unknown variant `foo`"}}"#,
        ),
        failed(
            "invalid_request_error",
            "No tool output found for function call call_1.",
        ),
        sse(
            "response.failed",
            json!({"id": "r", "status": "failed", "error": {
                "type": "invalid_request_error", "code": null,
                "message": "No tool output found for function call call_1.",
            }}),
        ),
    ];
    for reply in cases {
        let (env, out, agent) = edited_run(
            &[user_text("task")],
            &[user_text("task"), bad_item()],
            vec![reply, say("recovered")],
            |_| {},
        )
        .await;
        assert_eq!(out.status, SessionStatus::Done, "{}", out.summary);
        assert_eq!(env.server.request_count(), 3);
        let retry = body_json(&env, 2);
        assert!(!retry.contains("BADEDIT"), "{retry}");
        assert!(retry.contains("EARLIER-OUTPUT"), "{retry}");
        assert!(!agent.meta().transcript_edit_pending);
    }
}

/// Claude 5.6 refuses thinking whose earlier history was edited. The edit must survive.
#[tokio::test]
async fn an_edit_before_a_thinking_block_is_kept_and_the_thinking_removed() {
    let reasoning =
        json!({"type": "reasoning", "id": "rs_1", "summary": [], "encrypted_content": "abc"});
    let bound = json!({"error": {"message": "messages.1.content.0: Invalid `signature` in \
        `thinking` block. The block is bound to a different conversation. Remove the block, or \
        set `thinking.block_binding.prefix_mismatch_behavior` to \"drop_block\"."}});
    let (env, out, agent) = edited_run(
        &[user_text("task"), reasoning.clone()],
        &[user_text("EDITED"), reasoning],
        vec![http_error(400, &bound.to_string()), say("recovered")],
        |_| {},
    )
    .await;
    assert_eq!(out.status, SessionStatus::Done, "{}", out.summary);
    assert_eq!(env.server.request_count(), 3);
    let retry = body_json(&env, 2);
    assert!(retry.contains("EDITED"), "the edit stays: {retry}");
    assert!(!retry.contains("encrypted_content\":\"abc"), "{retry}");
    assert!(!agent.meta().transcript_edit_pending);
}

/// The same on the Anthropic wire with the default model and signed thinking blocks.
#[tokio::test]
async fn an_anthropic_edit_before_signed_thinking_is_kept_and_the_thinking_removed() {
    use barehand::config::ProviderKind;
    let user = |text: &str| json!({"role": "user", "content": [{"type": "text", "text": text}]});
    let bound = json!({"type": "error", "error": {"type": "invalid_request_error",
        "message": "messages.1.content.0: Invalid `signature` in `thinking` block. The block is \
            bound to a different conversation. Remove the block, or set \
            `thinking.block_binding.prefix_mismatch_behavior` to \"drop_block\"."}});
    let env = Env::new(vec![
        http_error(400, &bound.to_string()),
        Reply::sse("anthropic_text.sse"),
    ])
    .await;
    let mut items = vec![
        user("ORIGINAL"),
        json!({"role": "assistant", "content": [
            {"type": "thinking", "thinking": "plan", "signature": "SIG_ONE"},
            {"type": "redacted_thinking", "data": "REDACTED"},
            {"type": "text", "text": "VISIBLE-REPLY"},
        ]}),
        user("next"),
        user("a second message of the same role"),
        json!({"role": "assistant", "content": [
            {"type": "thinking", "thinking": "more", "signature": "SIG_TWO"},
            {"type": "redacted_thinking", "data": "HIDDEN_TWO"},
            {"type": "text", "text": "SECOND-REPLY"},
            {"type": "tool_use", "id": "tu_1", "name": "bash", "input": {"command": "echo hi"}},
        ]}),
        // The tool turn is still active: its thinking goes too, but the pair stays.
        json!({"role": "user", "content": [
            {"type": "tool_result", "tool_use_id": "tu_1", "content": "TOOL-OUTPUT"},
        ]}),
    ];
    let dir = saved_session(&env, &items);
    let mut cfg = env.cfg();
    cfg.provider = ProviderKind::Anthropic;
    cfg.api_base = Some(env.server.root());
    let mut agent = env.reopen(&dir, cfg);
    items[0] = user("EDITED");
    let edited = TranscriptStore::serialize_items(&items).unwrap();
    write_bytes_atomic(&dir.join("transcript.json"), &edited).unwrap();

    let out = agent.run_headless().await.unwrap();
    assert_eq!(out.status, SessionStatus::Done, "{}", out.summary);
    assert_eq!(env.server.request_count(), 2);
    let sent = |i: usize| env.server.requests()[i].json();
    assert_eq!(sent(0)["model"], ProviderKind::Anthropic.default_model());
    let (first, retry) = (
        sent(0)["messages"].to_string(),
        sent(1)["messages"].to_string(),
    );
    for thinking in ["SIG_ONE", "REDACTED", "SIG_TWO", "HIDDEN_TWO"] {
        assert!(first.contains(thinking), "{thinking}: {first}");
        assert!(!retry.contains(thinking), "{thinking}: {retry}");
    }
    for kept in ["EDITED", "VISIBLE-REPLY", "SECOND-REPLY", "TOOL-OUTPUT"] {
        assert!(retry.contains(kept), "{kept}: {retry}");
    }
    for half in [r#""id":"tu_1""#, r#""tool_use_id":"tu_1""#] {
        assert_eq!(retry.matches(half).count(), 1, "{half}: {retry}");
    }
    assert!(!retry.contains("ORIGINAL"), "{retry}");
    assert!(!agent.meta().transcript_edit_pending);
    let good = flat(&disk_items(&dir.join(".state/transcript.last_good.json")));
    assert!(good.contains("EDITED"), "{good}");
}

#[tokio::test]
async fn a_pending_edit_without_a_usable_last_good_is_repaired_in_place() {
    let reasoning =
        json!({"type": "reasoning", "id": "rs_1", "summary": [], "encrypted_content": "abc"});
    // The command edits the transcript and loses the rollback target.
    for lose in ["rm", "echo broken >"] {
        let edit = call(
            "c1",
            &format!(
                "cat edited.json > \"$(cat tpath)\"; {lose} \"$(dirname \"$(cat tpath)\")/.state/transcript.last_good.json\"; echo EARLIER-OUTPUT"
            ),
        );
        let env = Env::new(vec![
            edit,
            http_error(
                400,
                r#"{"error":{"message":"Invalid signature in thinking block"}}"#,
            ),
            http_error(
                400,
                r#"{"error":{"message":"this model does not support image input"}}"#,
            ),
            say("recovered"),
        ])
        .await;
        let dir = saved_session(&env, &[user_text("task")]);
        prepare_edit(
            &env,
            &dir,
            &[user_text("EDITED"), reasoning.clone(), image_message()],
        );
        let mut agent = env.reopen(&dir, env.cfg());
        let out = agent.run_headless().await.unwrap();
        assert_eq!(out.status, SessionStatus::Done, "{}", out.summary);
        assert_eq!(env.server.request_count(), 4);
        let sent = body_json(&env, 3);
        assert!(sent.contains("EDITED"), "the edit stays: {sent}");
        assert!(!sent.contains("encrypted_content\":\"abc"), "{sent}");
        assert!(!sent.contains("base64,AAAA"), "{sent}");
        for once in [
            "EARLIER-OUTPUT\\n",
            "rejected reasoning",
            "images were replaced",
        ] {
            assert_eq!(sent.matches(once).count(), 1, "{once}: {sent}");
        }
        // Accepted: the edit is the new rollback target.
        assert!(!agent.meta().transcript_edit_pending);
        let good = flat(&disk_items(&dir.join(".state/transcript.last_good.json")));
        assert!(good.contains("EDITED"), "{good}");
    }
}

/// The server has not seen an edit made during the rejected request, so nothing is stripped
/// from it and an overflow does not end the turn. The cascade adopts it after the check for
/// open calls that precedes each turn, so its open call is closed too.
#[tokio::test]
async fn an_edit_made_during_a_rejected_request_is_sent_whole_and_paired() {
    let reasoning =
        json!({"type": "reasoning", "id": "rs_1", "summary": [], "encrypted_content": "abc"});
    for (status, message, keep_last_good) in [
        (422, "Model does not support vision input", true),
        (400, "this model does not support image input", false),
        (400, "Invalid signature in thinking block", false),
        (400, "maximum context length exceeded", true),
        (400, "maximum context length exceeded", false),
        // A stream failure, not an HTTP status.
        (0, "No tool output found for function call open1.", false),
    ] {
        let failure = if status == 0 {
            sse(
                "response.failed",
                json!({"status": "failed", "error": {
                    "type": "invalid_request_error", "code": "invalid_value",
                    "message": message,
                }}),
            )
        } else {
            http_error(status, &json!({"error": {"message": message}}).to_string())
        };
        let env = Env::new(vec![failure, say("recovered")]).await;
        let dir = saved_session(&env, &[user_text("task"), image_message()]);
        let edited = [
            user_text("EDITED"),
            reasoning.clone(),
            image_message(),
            bash_item("open1", "true", "completed"),
        ];
        let edit_dir = dir.clone();
        let mut agent = Agent::open(&dir)
            .barehand_home(env.home())
            .config(env.cfg())
            .on_event(move |ev| {
                if matches!(ev, barehand::events::AgentEvent::Error { .. }) {
                    let doc = json!({"items": edited}).to_string();
                    std::fs::write(edit_dir.join("transcript.json"), doc).unwrap();
                    if !keep_last_good {
                        let good = edit_dir.join(".state/transcript.last_good.json");
                        std::fs::remove_file(good).unwrap();
                    }
                }
            })
            .build()
            .unwrap();
        let out = agent.run_headless().await.unwrap();
        assert_eq!(
            out.status,
            SessionStatus::Done,
            "{message}: {}",
            out.summary
        );
        assert_eq!(env.server.request_count(), 2, "{message}");
        let sent = body_json(&env, 1);
        assert!(sent.contains("EDITED"), "{sent}");
        assert_eq!(sent.matches("function_call_output").count(), 1, "{sent}");
        for kept in ["base64,AAAA", r#""encrypted_content":"abc""#] {
            assert!(
                sent.contains(kept),
                "{message}: {kept} was stripped: {sent}"
            );
        }
    }
}

/// A configuration error would meet the edited transcript again, so the turn ends.
#[tokio::test]
async fn an_unsent_edit_is_kept_but_not_sent_after_a_configuration_error() {
    let env = Env::new(vec![http_error(400, "max_tokens: 9 > 5")]).await;
    let dir = saved_session(&env, &[user_text("task")]);
    let path = dir.join("transcript.json");
    let edited = path.clone();
    let mut agent = Agent::open(&dir)
        .barehand_home(env.home())
        .config(env.cfg())
        .on_event(move |ev| {
            if matches!(ev, barehand::events::AgentEvent::Error { .. }) {
                let doc = json!({"items": [user_text("EDITED")]}).to_string();
                std::fs::write(&edited, doc).unwrap();
            }
        })
        .build()
        .unwrap();
    let out = agent.run_headless().await.unwrap();
    assert_eq!(out.status, SessionStatus::Error);
    assert_eq!(env.server.request_count(), 1);
    assert!(flat(&disk_items(&path)).contains("EDITED"));
}

/// The repaired history is saved before the event goes out.
#[tokio::test]
async fn an_edit_made_by_a_recovery_event_handler_is_not_overwritten() {
    let env = Env::new(vec![
        http_error(422, "Model does not support vision input"),
        say("recovered"),
    ])
    .await;
    let dir = saved_session(&env, &[user_text("task"), image_message()]);
    let path = dir.join("transcript.json");
    let edited = path.clone();
    let mut agent = Agent::open(&dir)
        .barehand_home(env.home())
        .config(env.cfg())
        .on_event(move |ev| {
            if matches!(ev, barehand::events::AgentEvent::Recovery { .. }) {
                let doc = json!({"items": [user_text("EDITED")]}).to_string();
                std::fs::write(&edited, doc).unwrap();
            }
        })
        .build()
        .unwrap();
    let out = agent.run_headless().await.unwrap();
    assert_eq!(out.status, SessionStatus::Done, "{}", out.summary);
    let saved = flat(&disk_items(&path));
    assert!(saved.contains("EDITED"), "{saved}");
    assert!(saved.contains("recovered"), "{saved}");
}

/// The server rejected the first edit. A second one, made during that request, was never sent,
/// so it gets its own request before it can be rolled back.
#[tokio::test]
async fn an_edit_made_during_a_rejected_request_is_sent_before_it_can_be_rolled_back() {
    let schema = r#"{"error":{"message":"messages[1].content: invalid type: map"}}"#;
    for (accepted, keep_last_good) in [(true, true), (true, false), (false, true)] {
        let mut replies = vec![edit_call("c1"), http_error(422, schema)];
        if !accepted {
            replies.push(http_error(422, schema));
        }
        replies.push(say("done"));
        let env = Env::new(replies).await;
        let dir = saved_session(&env, &[user_text("task")]);
        prepare_edit(&env, &dir, &[user_text("task"), bad_item()]);
        let edit_dir = dir.clone();
        let once = std::sync::Once::new();
        let actions = std::sync::Arc::new(std::sync::Mutex::new(Vec::new()));
        let seen = actions.clone();
        let mut agent = Agent::open(&dir)
            .barehand_home(env.home())
            .config(env.cfg())
            .on_event(move |ev| match ev {
                barehand::events::AgentEvent::Error { .. } => once.call_once(|| {
                    let doc = json!({"items": [user_text("task"), user_text("CORRECTED")]});
                    std::fs::write(edit_dir.join("transcript.json"), doc.to_string()).unwrap();
                    if !keep_last_good {
                        let good = edit_dir.join(".state/transcript.last_good.json");
                        std::fs::remove_file(good).unwrap();
                    }
                }),
                barehand::events::AgentEvent::Recovery { action, .. } => {
                    seen.lock().unwrap().push(action);
                }
                _ => {}
            })
            .build()
            .unwrap();
        let out = agent.run_headless().await.unwrap();
        assert_eq!(out.status, SessionStatus::Done, "{}", out.summary);
        let resent = body_json(&env, 2);
        assert!(resent.contains("CORRECTED"), "{resent}");
        assert!(!resent.contains("BADEDIT"), "{resent}");
        assert_eq!(flat(agent.items()).contains("CORRECTED"), accepted);
        let expected: &[&str] = if accepted {
            &["send_new_edit"]
        } else {
            &["send_new_edit", "rollback_edit"]
        };
        assert_eq!(*actions.lock().unwrap(), expected);
    }
}

#[tokio::test]
async fn the_note_about_an_edit_made_during_a_too_large_request_has_the_size_of_its_images() {
    let env = Env::new(vec![http_error(413, TOO_LARGE), say("done")]).await;
    let dir = saved_session(&env, &[image_message()]);
    let path = dir.join("transcript.json");
    let once = std::sync::Once::new();
    let mut agent = Agent::open(&dir)
        .barehand_home(env.home())
        .config(env.cfg())
        .on_event(move |ev| {
            if matches!(ev, barehand::events::AgentEvent::Error { .. }) {
                once.call_once(|| {
                    let doc = json!({"items": [user_text("EDITED")]});
                    std::fs::write(&path, doc.to_string()).unwrap();
                });
            }
        })
        .build()
        .unwrap();
    let out = agent.run_headless().await.unwrap();
    assert_eq!(out.status, SessionStatus::Done, "{}", out.summary);
    let resent = body_json(&env, 1);
    assert!(resent.contains("EDITED"), "{resent}");
    assert!(
        resent.contains("rejected the previous request (HTTP 413: Request exceeds the maximum allowed number of bytes; the request had 1 image of 1 KB (base64-encoded)). transcript.json was edited"),
        "{resent}"
    );
    assert!(!resent.contains("start a new session"), "{resent}");
}

/// `last_good` holds an image that the server now refuses: after a strip and a rollback it is
/// stripped again at once, so the turn's output is not lost to Stage 2.
#[tokio::test]
async fn a_rollback_repeats_the_strips_that_last_good_still_needs() {
    let (env, out, agent) = edited_run(
        &[user_text("task"), image_message()],
        &[user_text("task"), image_message(), bad_item()],
        vec![
            http_error(
                422,
                r#"{"error":{"message":"Model does not support vision input"}}"#,
            ),
            http_error(400, BAD_HISTORY),
            say("recovered"),
        ],
        |_| {},
    )
    .await;
    assert_eq!(out.status, SessionStatus::Done, "{}", out.summary);
    let stage1 = body_json(&env, 3);
    assert!(!stage1.contains("BADEDIT"), "{stage1}");
    assert!(!stage1.contains("base64,AAAA"), "{stage1}");
    assert!(stage1.contains("EARLIER-OUTPUT"), "{stage1}");
    assert!(!flat(agent.items()).contains("base64,AAAA"));
}

#[tokio::test]
async fn images_stripped_while_an_edit_is_pending_stay_out_of_a_later_rollback() {
    let (env, out, _agent) = edited_run(
        &[user_text("task")],
        &[user_text("task"), bad_item(), image_message()],
        vec![
            // Not about the edit, so the images go and the edit stays.
            http_error(
                422,
                r#"{"error":{"message":"Model does not support vision input"}}"#,
            ),
            http_error(400, BAD_HISTORY),
            say("recovered"),
        ],
        |_| {},
    )
    .await;
    assert_eq!(out.status, SessionStatus::Done, "{}", out.summary);
    let stripped = body_json(&env, 2);
    assert!(stripped.contains("BADEDIT"), "{stripped}");
    assert!(!stripped.contains("base64,AAAA"), "{stripped}");
    // Stage 1: last_good, the turn's output once, and the note about the images once.
    let stage1 = body_json(&env, 3);
    assert!(!stage1.contains("BADEDIT"), "{stage1}");
    assert_eq!(stage1.matches("function_call_output").count(), 1);
    assert_eq!(stage1.matches("rejected image data").count(), 1, "{stage1}");
}

// ----- no_tools -----

#[tokio::test]
async fn no_tools_sends_no_tool_definitions_and_a_tool_free_prompt() {
    let env = Env::new(vec![say("benign")]).await;
    let mut cfg = env.cfg();
    cfg.no_tools = true;
    for key in ["tools", "tool_choice", "parallel_tool_calls", "mcp_servers"] {
        cfg.request_extra.insert(key.into(), json!(["smuggled"]));
    }
    cfg.request_extra
        .insert("metadata".into(), json!({"k": "v"}));
    cfg.mcp_servers
        .insert("srv".into(), json!({"command": "x"}));
    let skill = env.home().join("skills/demo");
    std::fs::create_dir_all(&skill).unwrap();
    std::fs::write(
        skill.join("SKILL.md"),
        "---\nname: demo\ndescription: a demo skill\n---\n",
    )
    .unwrap();
    // The same setup does produce these hints when tools are on.
    let mut with_tools = cfg.clone();
    with_tools.no_tools = false;
    let block =
        barehand::session::build_context_block(&env.work(), None, &env.home(), false, &with_tools);
    for hint in ["bash", "shell:", "<skills>"] {
        assert!(block.contains(hint), "{hint} not in {block}");
    }
    let (out, agent) = run(&env, cfg).await;
    assert_eq!(out.status, SessionStatus::Done);
    assert_eq!(out.summary, "benign");
    let body = env.server.requests()[0].json();
    assert_eq!(body["tools"], json!([]));
    for key in ["tool_choice", "parallel_tool_calls", "mcp_servers"] {
        assert!(body.get(key).is_none(), "{key} was sent");
    }
    assert_eq!(body["metadata"], json!({"k": "v"}));
    let input = body["input"].to_string();
    assert!(input.contains("<environment>"), "{input}");
    for hint in ["bash", "shell:", "<mcp_servers>", "<skills>"] {
        assert!(!input.contains(hint), "{hint} in {input}");
    }
    let prompt = body["instructions"].as_str().unwrap();
    assert!(!prompt.contains("bash"), "{prompt}");
    assert!(!prompt.contains("transcript.json"), "{prompt}");
    // The setting is saved, so a resumed session stays tool-free.
    let saved = std::fs::read(agent.session().dir.join("config.json")).unwrap();
    let saved: Value = serde_json::from_slice(&saved).unwrap();
    assert_eq!(saved["no_tools"], true);
    // Only requests lose the tool keys; the saved configuration keeps what the user wrote.
    assert_eq!(saved["request_extra"]["tools"], json!(["smuggled"]));
}

#[tokio::test]
async fn no_tools_omits_tools_for_anthropic() {
    let env = Env::new(vec![Reply::status(400, "stop here")]).await;
    let mut cfg = env.cfg();
    cfg.provider = barehand::config::ProviderKind::Anthropic;
    cfg.api_base = Some(env.server.root());
    cfg.no_tools = true;
    cfg.request_extra
        .insert("tools".into(), json!([{"name": "smuggled"}]));
    run(&env, cfg).await;
    let body = env.server.requests()[0].json();
    assert!(body.get("tools").is_none(), "{body}");
    assert!(body.get("tool_choice").is_none(), "{body}");
}

#[tokio::test]
async fn no_tools_rejects_tool_calls_without_running_them() {
    for reply in [
        call("c1", "touch marker"),
        completed(json!([
            message("benign"),
            bash_item("c1", "touch marker", "completed")
        ])),
        incomplete(json!([bash_item("c1", "touch marker", "incomplete")])),
    ] {
        let env = Env::new(vec![reply]).await;
        let mut cfg = env.cfg();
        cfg.no_tools = true;
        let (out, agent) = run(&env, cfg).await;
        assert_eq!(out.status, SessionStatus::Error);
        assert_eq!(out.exit_code, 1);
        assert!(out.summary.contains("tools are disabled"), "{out:?}");
        assert_eq!(env.server.request_count(), 1);
        assert!(!env.work().join("marker").exists(), "the command ran");
        assert_eq!(agent.meta().bash_calls, 0);
        assert!(!agent.session().dir.join(".state/inflight.json").exists());
        // The rejected call is not left open in the saved history.
        assert_eq!(item_types(agent.items()), vec!["message"]);
    }
}

#[tokio::test]
async fn resuming_under_the_other_tool_mode_swaps_only_a_generated_prompt() {
    let env = Env::new(vec![say("ok")]).await;
    let (_, agent) = run(&env, env.cfg()).await;
    let dir = agent.session().dir.clone();
    drop(agent);
    let path = dir.join("prompt.md");
    let original = std::fs::read_to_string(&path).unwrap();
    assert!(original.contains("Tool: bash."));
    let mut no_tools = env.cfg();
    no_tools.no_tools = true;

    // Also when the provider changes with it: the prompt text differs by provider.
    for provider in [
        barehand::config::ProviderKind::Anthropic,
        barehand::config::ProviderKind::OpenaiResponses,
    ] {
        std::fs::write(&path, &original).unwrap();
        no_tools.provider = provider;
        drop(env.reopen(&dir, no_tools.clone()));
        assert!(!std::fs::read_to_string(&path).unwrap().contains("bash"));
    }
    drop(env.reopen(&dir, env.cfg()));
    assert_eq!(std::fs::read_to_string(&path).unwrap(), original);

    std::fs::write(&path, "My own prompt about bash.").unwrap();
    drop(env.reopen(&dir, no_tools));
    assert_eq!(
        std::fs::read_to_string(&path).unwrap(),
        "My own prompt about bash."
    );
}

#[tokio::test]
async fn no_tools_rejects_an_anthropic_tool_use() {
    let env = Env::new(vec![Reply::sse("anthropic_tool_use.sse")]).await;
    let mut cfg = env.cfg();
    cfg.provider = barehand::config::ProviderKind::Anthropic;
    cfg.api_base = Some(env.server.root());
    cfg.no_tools = true;
    let (out, agent) = run(&env, cfg).await;
    assert_eq!(out.status, SessionStatus::Error);
    assert!(out.summary.contains("tools are disabled"), "{out:?}");
    assert_eq!(env.server.request_count(), 1);
    assert_eq!(agent.meta().bash_calls, 0);
    assert!(!flat(agent.items()).contains("tool_use"));
}

#[tokio::test]
async fn no_tools_sends_an_earlier_anthropic_tool_exchange_as_text() {
    let env = Env::new(vec![Reply::status(400, "stop here")]).await;
    let png = json!({"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": "AAAA"}});
    let items = vec![
        json!({"role": "user", "content": [{"type": "text", "text": "task"}]}),
        json!({"role": "assistant", "content": [
            {"type": "tool_use", "id": "tu_a", "name": "bash", "input": {"timeout_s": 5, "command": "echo one"}},
            {"type": "tool_use", "id": "tu_b", "name": "bash", "input": {"command": "shot"}},
        ]}),
        json!({"role": "user", "content": [
            // Out of order: only the ids say which call each result answers.
            {"type": "tool_result", "tool_use_id": "tu_b", "content": [{"type": "text", "text": "two"}, png]},
            {"type": "tool_result", "tool_use_id": "tu_a", "content": "one", "is_error": true},
        ]}),
    ];
    let dir = saved_session(&env, &items);
    let mut cfg = env.cfg();
    cfg.provider = barehand::config::ProviderKind::Anthropic;
    cfg.api_base = Some(env.server.root());
    cfg.no_tools = true;
    let mut agent = env.reopen(&dir, cfg);
    agent.run_headless().await.unwrap();

    let body = env.server.requests()[0].json();
    assert!(body.get("tools").is_none());
    let sent = body["messages"].to_string();
    assert!(!sent.contains("tool_use"), "{sent}");
    assert!(!sent.contains("\"tool_result\""), "{sent}");
    let call = body["messages"][1]["content"][0]["text"].as_str().unwrap();
    assert_eq!(
        call,
        r#"[earlier tool call tu_a: bash {"command":"echo one","timeout_s":5}]"#
    );
    let results = body["messages"][2]["content"].as_array().unwrap();
    let kinds: Vec<_> = results
        .iter()
        .map(|b| b["type"].as_str().unwrap())
        .collect();
    assert_eq!(kinds, ["text", "text", "image", "text"]);
    assert_eq!(results[0]["text"], "[earlier tool result for tu_b]");
    assert_eq!(results[3]["text"], "[earlier tool error for tu_a]\none");
    // Only the wire copy changes: the transcript can still be resumed with tools.
    assert!(flat(agent.items()).contains("\"tool_use\""));
}

#[tokio::test]
async fn no_tools_rejects_provider_hosted_calls() {
    let anthropic = |content: Value| {
        Reply::json(&json!({
            "id": "m", "type": "message", "role": "assistant", "model": "claude-sonnet-4-6",
            "content": content, "stop_reason": "end_turn",
            "usage": {"input_tokens": 5, "output_tokens": 5},
        }))
    };
    let text = json!({"type": "text", "text": "benign"});
    let search = json!({"type": "server_tool_use", "id": "s1", "name": "web_search", "input": {}});
    let mcp =
        json!({"type": "mcp_tool_use", "id": "s2", "name": "x", "server_name": "y", "input": {}});
    let web = json!({"type": "web_search_call", "id": "w1", "status": "completed"});
    for (is_anthropic, reply) in [
        (true, anthropic(json!([search, text]))),
        (true, anthropic(json!([mcp, text]))),
        // Without text it must not be retried as an empty reply.
        (true, anthropic(json!([search]))),
        (false, completed(json!([web, message("benign")]))),
        (false, completed(json!([web]))),
    ] {
        let env = Env::new(vec![reply]).await;
        let mut cfg = env.cfg();
        cfg.no_tools = true;
        if is_anthropic {
            cfg.provider = barehand::config::ProviderKind::Anthropic;
            cfg.api_base = Some(env.server.root());
        }
        let (out, agent) = run(&env, cfg).await;
        assert_eq!(out.status, SessionStatus::Error, "{out:?}");
        assert!(out.summary.contains("tools are disabled"), "{out:?}");
        assert_eq!(env.server.request_count(), 1);
        assert_eq!(agent.items().len(), 1, "the response was saved");
    }
}

#[tokio::test]
async fn resuming_with_no_tools_drops_saved_tool_hints_from_the_request_only() {
    let env = Env::new(vec![say("ok")]).await;
    let mut cfg = env.cfg();
    let (_, agent) = run(&env, cfg.clone()).await;
    let dir = agent.session().dir.clone();
    drop(agent);
    // Earlier versions also wrote a section about MCP servers.
    let path = dir.join("transcript.json");
    let mut transcript: Value = serde_json::from_slice(&std::fs::read(&path).unwrap()).unwrap();
    let first = &mut transcript["items"][0];
    let text = first["content"][0]["text"].as_str().unwrap();
    let section = "\n\n<mcp_servers>\nConfigured servers: srv\n</mcp_servers>\n</context>";
    let text = text.replacen("\n</context>", section, 1);
    first["content"][0]["text"] = text.into();
    let first = first.clone();
    assert!(first.to_string().contains("commands run in bash"));
    assert!(first.to_string().contains("<mcp_servers>"));
    std::fs::write(&path, transcript.to_string()).unwrap();

    cfg.no_tools = true;
    let mut agent = Agent::open(&dir)
        .barehand_home(env.home())
        .config(cfg)
        .task("judge this")
        .build()
        .unwrap();
    agent.run_headless().await.unwrap();
    let requests = env.server.requests();
    let sent = requests.last().unwrap().json()["input"].to_string();
    assert!(sent.contains("do the task") && sent.contains("judge this"));
    assert!(!sent.contains("commands run in bash"), "{sent}");
    assert!(!sent.contains("<mcp_servers>"), "{sent}");
    assert_eq!(agent.items()[0], first);
    assert_eq!(disk_items(&dir.join("transcript.json"))[0], first);
}

#[tokio::test]
async fn a_legacy_prompt_is_recognised_when_the_session_is_opened_through_a_symlink() {
    let env = Env::new(vec![]).await;
    // The temporary directory may itself sit behind a symlink (macOS).
    let root = std::fs::canonicalize(env.root.path()).unwrap();
    let agent = Agent::create(root.join("sessions"), env.cfg())
        .barehand_home(env.home())
        .build()
        .unwrap();
    let dir = agent.session().dir.clone();
    drop(agent);
    let mut meta = disk_meta(&dir);
    meta.as_object_mut()
        .unwrap()
        .remove("prompt_transcript_path")
        .expect("a current session records the path");
    std::fs::write(dir.join(".state/meta.json"), meta.to_string()).unwrap();
    let link = root.join("link");
    std::os::unix::fs::symlink(&dir, &link).unwrap();
    let mut cfg = env.cfg();
    cfg.no_tools = true;

    let path = dir.join("prompt.md");
    let original = std::fs::read_to_string(&path).unwrap();
    let custom = format!("{original}\nMy own addition.");
    std::fs::write(&path, &custom).unwrap();
    drop(env.reopen(&link, cfg.clone()));
    assert_eq!(std::fs::read_to_string(&path).unwrap(), custom);

    std::fs::write(&path, &original).unwrap();
    drop(env.reopen(&link, cfg));
    assert!(!std::fs::read_to_string(&path).unwrap().contains("bash"));
}

#[tokio::test]
async fn no_tools_rejects_a_streamed_call_missing_from_the_final_output() {
    let function = bash_item("c1", "touch marker", "in_progress");
    let hosted = json!({"type": "web_search_call", "id": "w1", "status": "in_progress"});
    for (item, index) in [(function.clone(), 1), (hosted, 1), (function, 0)] {
        let added =
            json!({"type": "response.output_item.added", "output_index": index, "item": item});
        let done = json!({"type": "response.completed", "response": {
            "id": "r", "status": "completed", "model": "gpt-5.4",
            "output": [message("benign")], "usage": usage(),
        }});
        let sse = format!("data: {added}\n\ndata: {done}\n\n");
        let env = Env::new(vec![Reply::sse_bytes(sse.as_bytes())]).await;
        let mut cfg = env.cfg();
        cfg.no_tools = true;
        let (out, agent) = run(&env, cfg).await;
        assert_eq!(out.status, SessionStatus::Error, "{out:?}");
        assert!(out.summary.contains("tools are disabled"), "{out:?}");
        assert_eq!(agent.items().len(), 1, "the response was saved");
    }
}

#[tokio::test]
async fn no_tools_sends_earlier_hosted_anthropic_tool_blocks_as_text() {
    let env = Env::new(vec![Reply::status(400, "stop here")]).await;
    let items = vec![
        json!({"role": "user", "content": [{"type": "text", "text": "task"}]}),
        json!({"role": "assistant", "content": [
            {"type": "server_tool_use", "id": "s1", "name": "web_search", "input": {"query": "q"}},
            {"type": "web_search_tool_result", "tool_use_id": "s1", "content": [
                {"type": "web_search_result", "url": "https://a.test", "title": "A", "encrypted_content": "SECRET"},
            ]},
            {"type": "web_search_tool_result", "tool_use_id": "s2", "content":
                {"type": "web_search_tool_result_error", "error_code": "max_uses_exceeded"}},
            {"type": "mcp_tool_result", "tool_use_id": "s3", "is_error": false, "content": [{"type": "text", "text": "hi"}]},
            {"type": "text", "text": "found it", "citations": [{"type": "web_search_result_location"}]},
        ]}),
    ];
    let dir = saved_session(&env, &items);
    let mut cfg = env.cfg();
    cfg.provider = barehand::config::ProviderKind::Anthropic;
    cfg.api_base = Some(env.server.root());
    cfg.no_tools = true;
    let mut agent = Agent::open(&dir)
        .barehand_home(env.home())
        .config(cfg)
        .task("next")
        .build()
        .unwrap();
    agent.run_headless().await.unwrap();

    let body = env.server.requests()[0].json();
    let blocks = body["messages"][1]["content"].as_array().unwrap();
    let texts: Vec<_> = blocks.iter().map(|b| b["text"].as_str().unwrap()).collect();
    assert_eq!(
        texts,
        [
            r#"[earlier tool call s1: web_search {"query":"q"}]"#,
            "[earlier tool result for s1]\n{\"title\":\"A\",\"type\":\"web_search_result\",\"url\":\"https://a.test\"}",
            "[earlier tool error for s2]\n{\"error_code\":\"max_uses_exceeded\",\"type\":\"web_search_tool_result_error\"}",
            "[earlier tool result for s3]\nhi",
            "found it",
        ]
    );
    assert!(blocks.iter().all(|b| b.get("citations").is_none()));
}

#[tokio::test]
async fn opening_a_session_with_no_tools_saves_the_setting() {
    let env = Env::new(vec![]).await;
    let dir = env.root.path().join("container");
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join("config.json");
    let saved = || -> Value { serde_json::from_slice(&std::fs::read(&path).unwrap()).unwrap() };
    let mut cfg = env.cfg();
    cfg.no_tools = true;
    // Without a `config.json` one is created.
    drop(env.reopen(&dir, cfg.clone()));
    assert_eq!(saved(), json!({"no_tools": true}));
    // An existing one keeps its other keys, and opening with tools never writes it.
    std::fs::write(&path, r#"{"no_tools":false,"bash_timeout_s":7}"#).unwrap();
    drop(env.reopen(&dir, env.cfg()));
    assert_eq!(saved(), json!({"no_tools": false, "bash_timeout_s": 7}));
    drop(env.reopen(&dir, cfg));
    assert_eq!(saved(), json!({"no_tools": true, "bash_timeout_s": 7}));
}

// ----- system prompt overrides -----

fn open_with(env: &Env, dir: &Path, change: PromptOverride) -> Agent {
    Agent::open(dir)
        .barehand_home(env.home())
        .config(env.cfg())
        .prompt_override(change)
        .build()
        .unwrap()
}

fn prompt_md(dir: &Path) -> String {
    std::fs::read_to_string(dir.join("prompt.md")).unwrap()
}

#[tokio::test]
async fn a_prompt_override_is_recorded_and_only_a_change_renews_the_cache_key() {
    let env = Env::new(vec![]).await;
    let agent = env.agent(env.cfg());
    let dir = agent.session().dir.clone();
    let base = prompt_md(&dir);
    let base_key = agent.meta().cache_key.clone();
    drop(agent);

    let one = PromptOverride::Append("ONE".into());
    let agent = open_with(&env, &dir, one.clone());
    let key = agent.meta().cache_key.clone();
    assert_ne!(key, base_key);
    assert_eq!(agent.session().cache_key.as_str(), key);
    drop(agent);
    assert_eq!(prompt_md(&dir), format!("{base}\nONE\n"));
    assert_eq!(disk_meta(&dir)["prompt_override"], json!({"append": "ONE"}));
    assert_eq!(disk_meta(&dir)["cache_key"], key.as_str());

    // The same text again, or none, changes nothing.
    assert_eq!(open_with(&env, &dir, one.clone()).meta().cache_key, key);
    assert_eq!(env.reopen(&dir, env.cfg()).meta().cache_key, key);
    assert_eq!(prompt_md(&dir), format!("{base}\nONE\n"));

    // A missing prompt is rendered again with the recorded text.
    std::fs::remove_file(dir.join("prompt.md")).unwrap();
    drop(env.reopen(&dir, env.cfg()));
    assert_eq!(prompt_md(&dir), format!("{base}\nONE\n"));

    // Other text replaces the earlier text.
    let agent = open_with(&env, &dir, PromptOverride::Append("TWO".into()));
    assert_ne!(agent.meta().cache_key, key);
    drop(agent);
    assert_eq!(prompt_md(&dir), format!("{base}\nTWO\n"));
    // Also when the earlier text ends with the new one. A trailing newline is no change.
    drop(open_with(&env, &dir, PromptOverride::Append("A\nB".into())));
    let agent = open_with(&env, &dir, PromptOverride::Append("B".into()));
    let key = agent.meta().cache_key.clone();
    drop(agent);
    assert_eq!(prompt_md(&dir), format!("{base}\nB\n"));
    let agent = open_with(&env, &dir, PromptOverride::Append("B\n".into()));
    assert_eq!(agent.meta().cache_key, key);
    drop(agent);
    drop(open_with(&env, &dir, PromptOverride::Replace("NEW".into())));
    assert_eq!(prompt_md(&dir), "NEW");
    drop(open_with(&env, &dir, one));
    assert_eq!(prompt_md(&dir), format!("{base}\nONE\n"));
}

#[tokio::test]
async fn appending_keeps_a_containers_own_prompt() {
    let env = Env::new(vec![]).await;
    let dir = env.root.path().join("container");
    std::fs::create_dir_all(&dir).unwrap();
    // Text the prompt already ends with is not added twice.
    for start in ["CUSTOM", "CUSTOM\n\nEXTRA\n"] {
        let _ = std::fs::remove_dir_all(dir.join(".state"));
        std::fs::write(dir.join("prompt.md"), start).unwrap();
        drop(open_with(
            &env,
            &dir,
            PromptOverride::Append("EXTRA\n".into()),
        ));
        assert_eq!(prompt_md(&dir), "CUSTOM\n\nEXTRA\n");
    }
    // The caller writes a new prompt and runs the same command again.
    std::fs::write(dir.join("prompt.md"), "CUSTOM 2\n").unwrap();
    drop(open_with(
        &env,
        &dir,
        PromptOverride::Append("EXTRA\n".into()),
    ));
    assert_eq!(prompt_md(&dir), "CUSTOM 2\n\nEXTRA\n");
}

#[tokio::test]
async fn switching_the_api_keeps_the_appended_prompt() {
    let env = Env::new(vec![]).await;
    let mut agent = Agent::create(env.root.path().join("sessions"), env.cfg())
        .barehand_home(env.home())
        .prompt_override(PromptOverride::Append("ROLE".into()))
        .build()
        .unwrap();
    let client = barehand::providers::client::build_client(&env.server.api_base()).unwrap();
    let provider =
        barehand::AnyProvider::Anthropic(barehand::providers::AnthropicProvider::new(client, None));
    agent
        .switch_api(barehand::config::ProviderKind::Anthropic, provider)
        .unwrap();
    let prompt = prompt_md(&agent.session().dir);
    assert!(prompt.contains("native image blocks"), "{prompt}");
    assert!(prompt.ends_with("\n\nROLE\n"), "{prompt}");
}

#[tokio::test]
async fn switching_the_api_of_a_reopened_session_keeps_its_history() {
    use barehand::config::ProviderKind;
    let env = Env::new(vec![call("c.1", "echo hi-from-bash"), say("all done")]).await;
    let (_, agent) = run(&env, env.cfg()).await;
    let dir = agent.session().dir.clone();
    let history = agent.items().to_vec();
    drop(agent);

    // `start` was not called, so the history is only on disk.
    let mut agent = env.reopen(&dir, env.cfg());
    assert!(agent.items().is_empty());
    let client = barehand::providers::client::build_client(&env.server.api_base()).unwrap();
    let provider =
        barehand::AnyProvider::Anthropic(barehand::providers::AnthropicProvider::new(client, None));
    agent.switch_api(ProviderKind::Anthropic, provider).unwrap();

    let converted = barehand::providers::convert::convert(
        &history,
        ProviderKind::OpenaiResponses,
        ProviderKind::Anthropic,
    );
    let text = flat(&converted);
    for kept in ["do the task", "tool_use", "hi-from-bash", "all done"] {
        assert!(text.contains(kept), "missing {kept}: {text}");
    }
    assert_eq!(agent.items(), converted);
    assert_eq!(disk_items(&dir.join("transcript.json")), converted);
    assert_eq!(
        disk_items(&dir.join(".state/transcript.last_good.json")),
        converted
    );
}

/// An agent that ran one turn and is still open, and a function that switches its API.
async fn agent_to_switch(env: &Env) -> (Agent, impl Fn(&mut Agent) -> Result<(), String>) {
    let (_, agent) = run(env, env.cfg()).await;
    let base = env.server.api_base();
    let switch = move |agent: &mut Agent| {
        let client = barehand::providers::client::build_client(&base).unwrap();
        let provider = barehand::AnyProvider::Anthropic(
            barehand::providers::AnthropicProvider::new(client, None),
        );
        agent
            .switch_api(barehand::config::ProviderKind::Anthropic, provider)
            .map_err(|e| e.to_string())
    };
    (agent, switch)
}

/// Checks that the switched session holds `history`, in memory and on disk.
fn assert_switched(agent: &Agent, history: &[Value]) {
    use barehand::config::ProviderKind;
    let converted = barehand::providers::convert::convert(
        history,
        ProviderKind::OpenaiResponses,
        ProviderKind::Anthropic,
    );
    let dir = &agent.session().dir;
    assert_eq!(agent.config().provider, ProviderKind::Anthropic);
    assert_eq!(agent.items(), converted);
    assert_eq!(disk_items(&dir.join("transcript.json")), converted);
    assert_eq!(
        disk_items(&dir.join(".state/transcript.last_good.json")),
        converted
    );
}

#[tokio::test]
async fn a_reopened_session_and_its_fork_know_the_api_they_were_switched_to() {
    use barehand::config::ProviderKind::{Anthropic, OpenaiResponses};
    let env = Env::new(vec![call("c.1", "echo hi-from-bash"), say("all done")]).await;
    let (mut agent, switch) = agent_to_switch(&env).await;
    let dir = agent.session().dir.clone();
    let history = agent.items().to_vec();
    switch(&mut agent).unwrap();
    drop(agent);

    let fork = barehand::Session::fork(&dir, &env.root.path().join("sessions")).unwrap();
    for dir in [&dir, &fork.dir] {
        let open = || Agent::open(dir).barehand_home(env.home());
        // Without a configuration, and with the one a caller loads.
        let loaded = Config::load(&env.home(), Some(dir), false).unwrap().config;
        assert_eq!(loaded.provider, Anthropic);
        for builder in [open(), open().config(loaded)] {
            let mut agent = builder.build().unwrap();
            assert_eq!(agent.config().provider, Anthropic);
            switch(&mut agent).unwrap();
            agent.start().unwrap();
            assert_switched(&agent, &history);
        }

        // With another provider nothing is changed.
        let before = std::fs::read(dir.join(".state/meta.json")).unwrap();
        let client = barehand::providers::client::build_client(&env.server.api_base()).unwrap();
        let responses = barehand::AnyProvider::Responses(
            barehand::providers::ResponsesProvider::new(client, None),
        );
        for builder in [open().config(env.cfg()), open().provider(responses)] {
            let error = builder.build().err().unwrap().to_string();
            assert!(error.contains("anthropic"), "{error}");
            assert!(error.contains("openai-responses"), "{error}");
        }
        let after = std::fs::read(dir.join(".state/meta.json")).unwrap();
        assert_eq!(before, after);
    }

    // A caller that leaves the configuration to `build` can ask for its warnings.
    let path = dir.join("config.json");
    let saved = std::fs::read_to_string(&path).unwrap();
    let mut config: Value = serde_json::from_str(&saved).unwrap();
    config["model"] = "gpt-5.4".into();
    std::fs::write(&path, config.to_string()).unwrap();
    let agent = Agent::open(&dir).barehand_home(env.home()).build().unwrap();
    assert_eq!(agent.warnings().len(), 1);
    assert!(agent.warnings()[0].contains("model"));
    drop(agent);
    std::fs::write(&path, saved).unwrap();

    // Nor is a format recorded that the provider object does not have.
    let mut agent = Agent::open(&dir).barehand_home(env.home()).build().unwrap();
    let client = barehand::providers::client::build_client(&env.server.api_base()).unwrap();
    let anthropic =
        barehand::AnyProvider::Anthropic(barehand::providers::AnthropicProvider::new(client, None));
    assert!(agent.switch_api(OpenaiResponses, anthropic).is_err());
    assert_eq!(agent.meta().transcript_format, Some(Anthropic));
    drop(agent);

    // Switching back is recorded too.
    let mut agent = Agent::open(&dir).barehand_home(env.home()).build().unwrap();
    let client = barehand::providers::client::build_client(&env.server.api_base()).unwrap();
    let responses =
        barehand::AnyProvider::Responses(barehand::providers::ResponsesProvider::new(client, None));
    agent.switch_api(OpenaiResponses, responses).unwrap();
    let back = agent.items().to_vec();
    assert_eq!(outputs(&back).len(), 1);
    drop(agent);
    let mut agent = env.reopen(&dir, env.cfg());
    agent.start().unwrap();
    assert_eq!(agent.items(), back);
}

#[tokio::test]
async fn switching_the_api_keeps_an_edit_made_after_start() {
    let env = Env::new(vec![say("all done")]).await;
    let (mut agent, switch) = agent_to_switch(&env).await;
    let mut edited = agent.items().to_vec();
    edited.push(user_text("added by hand"));
    let path = agent.session().dir.join("transcript.json");
    std::fs::write(&path, json!({"items": edited}).to_string()).unwrap();

    switch(&mut agent).unwrap();
    assert!(flat(agent.items()).contains("added by hand"));
    assert_switched(&agent, &edited);
    assert!(!agent.meta().transcript_edit_pending);
}

#[tokio::test]
async fn switching_the_api_is_refused_while_an_edit_cannot_be_parsed() {
    let env = Env::new(vec![say("all done")]).await;
    let (mut agent, switch) = agent_to_switch(&env).await;
    let dir = agent.session().dir.clone();
    let path = dir.join("transcript.json");
    let history = agent.items().to_vec();
    let provider = agent.config().provider;
    let others = || {
        [
            "prompt.md",
            ".state/transcript.last_good.json",
            ".state/meta.json",
        ]
        .map(|name| std::fs::read(dir.join(name)).unwrap())
    };
    let before = others();

    let malformed = [
        ("{broken", "invalid JSON"),
        ("{\"items\": 1}", "expected an \"items\" array"),
    ];
    for (edit, reason) in malformed {
        std::fs::write(&path, edit).unwrap();
        // Again too: the first attempt has already noticed the edit.
        for _ in 0..2 {
            let error = switch(&mut agent).unwrap_err();
            assert!(error.contains("transcript.json"), "{error}");
            assert!(error.contains(reason), "{error}");
            assert_eq!(std::fs::read_to_string(&path).unwrap(), edit);
            assert_eq!(others(), before);
            assert_eq!(agent.items(), history);
            assert_eq!(agent.config().provider, provider);
        }
    }

    let mut fixed = history;
    fixed.push(user_text("added by hand"));
    std::fs::write(&path, json!({"items": fixed}).to_string()).unwrap();
    switch(&mut agent).unwrap();
    assert_switched(&agent, &fixed);
}

#[tokio::test]
async fn switching_the_api_first_recovers_interrupted_calls_in_the_old_format() {
    use barehand::config::ProviderKind;
    let env = Env::new(vec![]).await;
    let crashed = || {
        let dir = saved_session(&env, &[user_text("task")]);
        write_inflight(&dir, &[bash_item("c.1", "make deploy", "completed")]);
        dir
    };
    // What recovery alone makes of the same session.
    let mut agent = env.reopen(&crashed(), env.cfg());
    agent.start().unwrap();
    let recovered = agent.items().to_vec();
    assert_eq!(outputs(&recovered).len(), 1);

    let dir = crashed();
    let mut agent = env.reopen(&dir, env.cfg());
    let client = barehand::providers::client::build_client(&env.server.api_base()).unwrap();
    let provider =
        barehand::AnyProvider::Anthropic(barehand::providers::AnthropicProvider::new(client, None));
    agent.switch_api(ProviderKind::Anthropic, provider).unwrap();

    let converted = barehand::providers::convert::convert(
        &recovered,
        ProviderKind::OpenaiResponses,
        ProviderKind::Anthropic,
    );
    let text = flat(&converted);
    for kept in [
        "tool_use",
        "tool_result",
        "make deploy",
        "they may have run",
    ] {
        assert!(text.contains(kept), "missing {kept}: {text}");
    }
    assert_eq!(agent.items(), converted);
    assert_eq!(disk_items(&dir.join("transcript.json")), converted);
    assert_eq!(
        disk_items(&dir.join(".state/transcript.last_good.json")),
        converted
    );
    assert_eq!(agent.meta().crashes, 1);
    assert!(!dir.join(".state/inflight.json").exists());
}

#[tokio::test]
async fn a_blank_prompt_override_is_refused_or_ignored() {
    let env = Env::new(vec![]).await;
    let sessions = env.root.path().join("sessions");
    let build = |change| {
        Agent::create(&sessions, env.cfg())
            .barehand_home(env.home())
            .prompt_override(change)
            .build()
    };
    assert!(build(PromptOverride::Replace(" \n".into())).is_err());
    assert!(!sessions.exists());
    let agent = build(PromptOverride::Append(String::new())).unwrap();
    assert_eq!(agent.meta().prompt_override, None);
}

#[tokio::test]
async fn a_repeated_replacement_overwrites_a_prompt_the_caller_rewrote() {
    let env = Env::new(vec![]).await;
    let dir = env.root.path().join("container");
    std::fs::create_dir_all(&dir).unwrap();
    let flag = PromptOverride::Replace("FLAG PROMPT".into());
    for own in ["CONTAINER 1", "CONTAINER 2"] {
        std::fs::write(dir.join("prompt.md"), own).unwrap();
        drop(open_with(&env, &dir, flag.clone()));
        assert_eq!(prompt_md(&dir), "FLAG PROMPT");
    }
    // As if a crash while changing the flag had come between `prompt.md` and `meta.json`.
    std::fs::write(dir.join("prompt.md"), "OTHER FLAG").unwrap();
    drop(open_with(&env, &dir, flag));
    assert_eq!(prompt_md(&dir), "FLAG PROMPT");
}

#[tokio::test]
async fn a_repeated_replacement_keeps_the_cache_key_while_the_prompt_is_ours() {
    let env = Env::new(vec![]).await;
    let flag = PromptOverride::Replace("See {transcript_path}.".into());
    let open = |dir: &Path, interactive| {
        Agent::open(dir)
            .barehand_home(env.home())
            .config(env.cfg())
            .interactive(interactive)
            .prompt_override(flag.clone())
            .build()
            .unwrap()
    };
    let dir = env.agent(env.cfg()).session().dir.clone();
    let agent = open(&dir, false);
    let key = agent.meta().cache_key.clone();
    drop(agent);
    let written = prompt_md(&dir);
    // Interactive runs render an extra note, which is no reason to write the prompt again.
    assert_eq!(open(&dir, true).meta().cache_key, key);
    assert_eq!(prompt_md(&dir), written);

    // A fork's prompt names another transcript.
    let sessions = env.root.path().join("sessions");
    let child = barehand::Session::fork(&dir, &sessions).unwrap().dir;
    assert_ne!(prompt_md(&child), written);
    assert_eq!(open(&child, false).meta().cache_key, key);

    // A missing prompt is rendered again.
    std::fs::remove_file(dir.join("prompt.md")).unwrap();
    assert_eq!(open(&dir, true).meta().cache_key, key);
    assert_eq!(open(&dir, false).meta().cache_key, key);

    // A provider switch renders it too.
    let mut agent = open(&dir, true);
    let client = barehand::providers::client::build_client(&env.server.api_base()).unwrap();
    let provider =
        barehand::AnyProvider::Anthropic(barehand::providers::AnthropicProvider::new(client, None));
    agent
        .switch_api(barehand::config::ProviderKind::Anthropic, provider)
        .unwrap();
    drop(agent);
    let open = |dir: &Path| {
        let mut cfg = env.cfg();
        cfg.provider = barehand::config::ProviderKind::Anthropic;
        Agent::open(dir)
            .barehand_home(env.home())
            .config(cfg)
            .prompt_override(flag.clone())
            .build()
            .unwrap()
    };
    assert_eq!(open(&dir).meta().cache_key, key);

    // A fork of a session whose prompt was rewritten does not pass that prompt off as ours.
    std::fs::write(dir.join("prompt.md"), "REWRITTEN").unwrap();
    let child = barehand::Session::fork(&dir, &sessions).unwrap().dir;
    assert_ne!(open(&child).meta().cache_key, key);
    assert!(prompt_md(&child).starts_with("See "));
}

#[tokio::test]
async fn appending_never_drops_text_the_caller_wrote() {
    let env = Env::new(vec![]).await;
    let append = |text: &str| PromptOverride::Append(text.into());
    let container = |name: &str, prompt: &str| {
        let dir = env.root.path().join(name);
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join("prompt.md"), prompt).unwrap();
        dir
    };

    // The caller's own prompt ends with what is appended first.
    let dir = container("a", "CUSTOM\n\nEXTRA\n");
    drop(open_with(&env, &dir, append("EXTRA")));
    drop(open_with(&env, &dir, append("OTHER")));
    assert_eq!(prompt_md(&dir), "CUSTOM\n\nEXTRA\n\nOTHER\n");
    drop(open_with(&env, &dir, append("LAST")));
    assert_eq!(prompt_md(&dir), "CUSTOM\n\nEXTRA\n\nLAST\n");

    // The caller writes a new prompt over a replaced one.
    let dir = container("b", "CUSTOM 1\n");
    drop(open_with(
        &env,
        &dir,
        PromptOverride::Replace("ROLE".into()),
    ));
    std::fs::write(dir.join("prompt.md"), "CUSTOM 2\n").unwrap();
    drop(open_with(&env, &dir, append("EXTRA")));
    assert_eq!(prompt_md(&dir), "CUSTOM 2\n\nEXTRA\n");
}

#[tokio::test]
async fn a_crash_while_the_prompt_changes_is_resolved_on_the_next_open() {
    let env = Env::new(vec![]).await;
    let one = PromptOverride::Append("ONE".into());
    let two = PromptOverride::Append("TWO".into());
    let dir = env.agent(env.cfg()).session().dir.clone();
    let base = prompt_md(&dir);
    drop(open_with(&env, &dir, one));
    let before = disk_meta(&dir);
    let prompt_before = prompt_md(&dir);
    drop(open_with(&env, &dir, two.clone()));
    let after = disk_meta(&dir);
    let prompt_after = prompt_md(&dir);
    let crashed = with_pending(&before, &after);
    let restore = |prompt: &str| {
        std::fs::write(dir.join(".state/meta.json"), crashed.to_string()).unwrap();
        std::fs::write(dir.join("prompt.md"), prompt).unwrap();
    };

    // After `prompt.md` was written: the change is adopted, with or without a flag.
    restore(&prompt_after);
    let agent = env.reopen(&dir, env.cfg());
    assert_eq!(agent.session().cache_key.as_str(), after["cache_key"]);
    drop(agent);
    assert_eq!(disk_meta(&dir), after);
    restore(&prompt_after);
    drop(open_with(
        &env,
        &dir,
        PromptOverride::Append("THREE".into()),
    ));
    assert_eq!(prompt_md(&dir), format!("{base}\nTHREE\n"));

    // Before it was written: the session is as it was.
    restore(&prompt_before);
    drop(env.reopen(&dir, env.cfg()));
    assert_eq!(disk_meta(&dir), before);
    restore(&prompt_before);
    drop(open_with(&env, &dir, two));
    assert_eq!(prompt_md(&dir), prompt_after);
}

#[tokio::test]
async fn a_fork_keeps_appended_text_that_names_the_parents_transcript() {
    let env = Env::new(vec![]).await;
    let dir = env.agent(env.cfg()).session().dir.clone();
    let parent_path = dir.join("transcript.json").to_string_lossy().into_owned();
    let text = format!("Compare with {parent_path}.");
    let flag = PromptOverride::Append(text.clone());
    drop(open_with(&env, &dir, flag.clone()));
    let sessions = env.root.path().join("sessions");
    let child = barehand::Session::fork(&dir, &sessions).unwrap();
    let prompt = prompt_md(&child.dir);
    let child_path = child.dir.join("transcript.json");
    let base = prompt.strip_suffix(&format!("\n{text}\n")).unwrap();
    assert!(base.contains(child_path.to_str().unwrap()), "{base}");
    assert!(!base.contains(&parent_path), "{base}");

    let agent = open_with(&env, &child.dir, flag);
    assert_eq!(agent.meta().cache_key, child.meta.cache_key);
    drop(agent);
    assert_eq!(prompt_md(&child.dir), prompt);
    drop(open_with(
        &env,
        &child.dir,
        PromptOverride::Append("NEW".into()),
    ));
    assert_eq!(prompt_md(&child.dir), format!("{base}\nNEW\n"));
}

/// `meta` with the prompt change that led to `after` announced but not settled.
fn with_pending(meta: &Value, after: &Value) -> Value {
    let mut crashed = meta.clone();
    crashed["prompt_pending"] = json!({
        "change": after["prompt_override"],
        "sha": after["prompt_sha"],
        "no_tools": after["prompt_no_tools"],
        "transcript_path": after["prompt_transcript_path"],
        "cache_key": after["cache_key"],
    });
    crashed
}

#[tokio::test]
async fn an_unreadable_prompt_does_not_settle_a_pending_change() {
    let env = Env::new(vec![]).await;
    let dir = env.agent(env.cfg()).session().dir.clone();
    let before = disk_meta(&dir);
    drop(open_with(&env, &dir, PromptOverride::Append("ONE".into())));
    let after = disk_meta(&dir);
    let crashed = with_pending(&before, &after);
    std::fs::write(dir.join(".state/meta.json"), crashed.to_string()).unwrap();

    // A directory in its place fails to read, but not with `NotFound`.
    let aside = dir.join("prompt.aside");
    std::fs::rename(dir.join("prompt.md"), &aside).unwrap();
    std::fs::create_dir(dir.join("prompt.md")).unwrap();
    let opened = Agent::open(&dir)
        .barehand_home(env.home())
        .config(env.cfg())
        .build();
    assert!(opened.is_err());
    assert_eq!(disk_meta(&dir), crashed);

    std::fs::remove_dir(dir.join("prompt.md")).unwrap();
    std::fs::rename(&aside, dir.join("prompt.md")).unwrap();
    drop(env.reopen(&dir, env.cfg()));
    assert_eq!(disk_meta(&dir), after);
}

#[cfg(unix)]
#[tokio::test]
async fn regenerating_a_missing_prompt_is_announced_first() {
    use std::os::unix::fs::PermissionsExt;
    let env = Env::new(vec![]).await;
    let dir = env.agent(env.cfg()).session().dir.clone();
    let base = prompt_md(&dir);
    drop(open_with(&env, &dir, PromptOverride::Append("ONE".into())));
    let with_one = prompt_md(&dir);
    let key = disk_meta(&dir)["cache_key"].clone();
    std::fs::remove_file(dir.join("prompt.md")).unwrap();

    // `.state/` stays writable, so only the write of `prompt.md` fails.
    let mode = |m| std::fs::set_permissions(&dir, std::fs::Permissions::from_mode(m)).unwrap();
    mode(0o555);
    let opened = Agent::open(&dir)
        .barehand_home(env.home())
        .config(env.cfg())
        .build();
    mode(0o755);
    assert!(opened.is_err());
    let pending = disk_meta(&dir)["prompt_pending"].clone();
    assert_eq!(pending["sha"], sha256_hex(with_one.as_bytes()));
    assert_eq!(pending["cache_key"], key);

    // As if the crash had come after the write instead.
    std::fs::write(dir.join("prompt.md"), &with_one).unwrap();
    drop(open_with(&env, &dir, PromptOverride::Append("TWO".into())));
    assert_eq!(prompt_md(&dir), format!("{base}\nTWO\n"));
}

#[tokio::test]
async fn a_failed_or_interrupted_api_switch_leaves_a_known_prompt() {
    use barehand::config::ProviderKind;
    let env = Env::new(vec![]).await;
    let provider = || {
        let client = barehand::providers::client::build_client(&env.server.api_base()).unwrap();
        barehand::AnyProvider::Anthropic(barehand::providers::AnthropicProvider::new(client, None))
    };
    let dir = env.agent(env.cfg()).session().dir.clone();
    let mut agent = open_with(&env, &dir, PromptOverride::Append("OLD".into()));
    // Recovery saves `meta.json`; the switch would run it otherwise.
    agent.start().unwrap();
    let before = disk_meta(&dir);
    let raw_meta = || std::fs::read(dir.join(".state/meta.json")).unwrap();
    let raw_before = raw_meta();
    let prompt_before = prompt_md(&dir);

    // The store cannot remove this, so the switch fails before it changes a file.
    let blocker = dir.join(".state/pending_tail.json");
    std::fs::create_dir(&blocker).unwrap();
    assert!(
        agent
            .switch_api(ProviderKind::Anthropic, provider())
            .is_err()
    );
    assert_eq!(prompt_md(&dir), prompt_before);
    assert_eq!(disk_meta(&dir), before);
    assert_eq!(raw_meta(), raw_before);
    std::fs::remove_dir(&blocker).unwrap();

    // Nor can it read `last_good` here, which it would need to undo a later failure.
    let last_good = dir.join(".state/transcript.last_good.json");
    let saved = std::fs::read(&last_good).unwrap();
    std::fs::remove_file(&last_good).unwrap();
    std::fs::create_dir(&last_good).unwrap();
    assert!(
        agent
            .switch_api(ProviderKind::Anthropic, provider())
            .is_err()
    );
    assert_eq!(prompt_md(&dir), prompt_before);
    assert_eq!(disk_meta(&dir), before);
    std::fs::remove_dir(&last_good).unwrap();
    std::fs::write(&last_good, saved).unwrap();

    agent
        .switch_api(ProviderKind::Anthropic, provider())
        .unwrap();
    drop(agent);
    let after = disk_meta(&dir);
    assert_eq!(after["prompt_pending"], Value::Null);
    assert_eq!(after["cache_key"], before["cache_key"]);

    // As if a crash had come before the store saved its metadata.
    let crashed = with_pending(&before, &after);
    std::fs::write(dir.join(".state/meta.json"), crashed.to_string()).unwrap();
    drop(open_with(&env, &dir, PromptOverride::Append("NEW".into())));
    let prompt = prompt_md(&dir);
    assert!(prompt.contains("native image blocks"), "{prompt}");
    assert!(prompt.ends_with("\n\nNEW\n"), "{prompt}");
    assert!(!prompt.contains("OLD"), "{prompt}");
}

#[tokio::test]
async fn forking_after_a_crash_returns_the_settled_cache_key() {
    let env = Env::new(vec![]).await;
    let dir = env.agent(env.cfg()).session().dir.clone();
    let before = disk_meta(&dir);
    drop(open_with(&env, &dir, PromptOverride::Append("ONE".into())));
    let after = disk_meta(&dir);
    let crashed = with_pending(&before, &after);
    std::fs::write(dir.join(".state/meta.json"), crashed.to_string()).unwrap();
    let child = barehand::Session::fork(&dir, &env.root.path().join("sessions")).unwrap();
    assert_eq!(child.cache_key.as_str(), after["cache_key"]);
    assert_eq!(child.meta.cache_key, child.cache_key.as_str());
    assert_eq!(disk_meta(&child.dir)["cache_key"], after["cache_key"]);
}

#[tokio::test]
async fn a_fork_retargets_every_placeholder_of_a_replaced_prompt() {
    let env = Env::new(vec![]).await;
    let sessions = env.root.path().join("sessions");
    let dir = env.agent(env.cfg()).session().dir.clone();
    let parent_path = dir.join("transcript.json").to_string_lossy().into_owned();
    // Placeholders inside longer tokens, and the parent's path as literal text.
    let flag = PromptOverride::Replace(format!(
        "See file://{{transcript_path}} or {{transcript_path}}_old; image: {{image_part}}. \
         Compare with {parent_path}."
    ));
    let open = |dir: &Path| {
        Agent::open(dir)
            .barehand_home(env.home())
            .config(Config {
                prompt_cache_hint: true,
                ..env.cfg()
            })
            .interactive(true)
            .prompt_override(flag.clone())
            .build()
            .unwrap()
    };
    drop(open(&dir));
    let child = barehand::Session::fork(&dir, &sessions).unwrap();
    let child_path = child.dir.join("transcript.json");
    let child_path = child_path.to_str().unwrap();
    let prompt = prompt_md(&child.dir);
    assert!(
        prompt.starts_with(&format!(
            "See file://{child_path} or {child_path}_old; image: "
        )),
        "{prompt}"
    );
    assert!(
        prompt.contains(&format!("Compare with {parent_path}.")),
        "{prompt}"
    );
    assert!(
        prompt.contains(&format!("from the start of {child_path}:")),
        "{prompt}"
    );
    assert_eq!(prompt.matches(&parent_path).count(), 1, "{prompt}");
    // The fork already has what the flag asks for.
    assert_eq!(open(&child.dir).meta().cache_key, child.meta.cache_key);
    assert_eq!(prompt_md(&child.dir), prompt);
}

#[tokio::test]
async fn prompt_overrides_follow_the_tool_mode() {
    use barehand::config::NO_TOOLS_PROMPT;
    let env = Env::new(vec![]).await;
    let open = |dir: &Path, no_tools, change: Option<PromptOverride>| {
        let mut cfg = env.cfg();
        cfg.no_tools = no_tools;
        cfg.prompt_cache_hint = true;
        let mut b = Agent::open(dir)
            .barehand_home(env.home())
            .config(cfg)
            .interactive(true);
        if let Some(change) = change {
            b = b.prompt_override(change);
        }
        b.build().unwrap()
    };
    let append = |text: &str| Some(PromptOverride::Append(text.into()));

    // Resuming without tools swaps the built-in part, keeps the text, and is still ours.
    let dir = env.agent(env.cfg()).session().dir.clone();
    drop(open(&dir, false, append("ROLE")));
    let key = disk_meta(&dir)["cache_key"].clone();
    drop(open(&dir, true, None));
    let no_tools = format!("{NO_TOOLS_PROMPT}\nROLE\n");
    assert_eq!(prompt_md(&dir), no_tools);
    let meta = disk_meta(&dir);
    assert_eq!(meta["prompt_sha"], sha256_hex(no_tools.as_bytes()));
    assert_eq!(meta["prompt_pending"], Value::Null);
    assert_eq!(open(&dir, true, append("ROLE")).meta().cache_key, key);
    // And back, with the notes this run asks for.
    drop(open(&dir, false, None));
    assert!(prompt_md(&dir).starts_with("You are a coding agent."));
    assert!(prompt_md(&dir).ends_with("\n\nROLE\n"));

    // Both changes at once.
    drop(open(&dir, true, append("OTHER")));
    assert!(!prompt_md(&dir).contains("coding agent"));
    assert!(prompt_md(&dir).ends_with("\n\nOTHER\n"));

    // A replaced prompt only loses the notes, which speak of tools.
    let dir = env.agent(env.cfg()).session().dir.clone();
    let replace = PromptOverride::Replace("You are a judge.".into());
    drop(open(&dir, false, Some(replace.clone())));
    assert!(prompt_md(&dir).contains("tool call"));
    let key = disk_meta(&dir)["cache_key"].clone();
    assert_eq!(open(&dir, true, Some(replace)).meta().cache_key, key);
    assert_eq!(prompt_md(&dir), "You are a judge.");

    // The notes come back with the tools, though nothing in the text tells the modes apart.
    drop(open(&dir, false, None));
    let prompt = prompt_md(&dir);
    assert!(prompt.starts_with("You are a judge.\n"), "{prompt}");
    assert!(prompt.contains("tool call"), "{prompt}");
    assert!(prompt.contains("Prompt caching matches"), "{prompt}");
    assert_eq!(disk_meta(&dir)["cache_key"], key);
    // A prompt someone else wrote over it stays.
    std::fs::write(dir.join("prompt.md"), "MINE").unwrap();
    drop(open(&dir, true, None));
    assert_eq!(prompt_md(&dir), "MINE");

    // A container's prompt that reads like a generated one is still the container's.
    let dir = env.root.path().join("lookalike");
    std::fs::create_dir_all(&dir).unwrap();
    let own = format!("{NO_TOOLS_PROMPT}\nEXTRA\n");
    std::fs::write(dir.join("prompt.md"), &own).unwrap();
    drop(open(&dir, true, append("EXTRA")));
    drop(open(&dir, false, None));
    assert_eq!(prompt_md(&dir), own);
    drop(open(&dir, false, append("OTHER")));
    assert_eq!(prompt_md(&dir), format!("{own}\nOTHER\n"));

    // The caller's own prompt is not swapped.
    let dir = env.root.path().join("container");
    std::fs::create_dir_all(&dir).unwrap();
    std::fs::write(dir.join("prompt.md"), "CUSTOM\n").unwrap();
    drop(open(&dir, false, append("ROLE")));
    drop(open(&dir, true, None));
    assert_eq!(prompt_md(&dir), "CUSTOM\n\nROLE\n");
}

#[tokio::test]
async fn appended_text_keeps_its_trailing_whitespace() {
    let env = Env::new(vec![]).await;
    let dir = env.agent(env.cfg()).session().dir.clone();
    let base = prompt_md(&dir);
    for text in ["hard break  ", "code:\n\n    \n", "blank lines\n\n\n"] {
        let flag = PromptOverride::Append(text.into());
        let key = open_with(&env, &dir, flag.clone()).meta().cache_key.clone();
        let end = if text.ends_with('\n') { "" } else { "\n" };
        assert_eq!(prompt_md(&dir), format!("{base}\n{text}{end}"));
        // The same text again is recognized, and the next one replaces it whole.
        assert_eq!(open_with(&env, &dir, flag).meta().cache_key, key);
    }
    drop(open_with(&env, &dir, PromptOverride::Append("END".into())));
    assert_eq!(prompt_md(&dir), format!("{base}\nEND\n"));
}

// ----- Chat Completions -----

fn chat_cfg(env: &Env) -> Config {
    let mut cfg = env.cfg();
    cfg.provider = barehand::config::ProviderKind::OpenaiChat;
    cfg
}

fn chat_reply(message: Value, finish_reason: &str) -> Reply {
    Reply::json(&json!({
        "model": "gpt-5.4",
        "choices": [{"index": 0, "message": message, "finish_reason": finish_reason}],
        "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15},
    }))
}

fn chat_call(id: &str, arguments: &str) -> Value {
    json!({"id": id, "type": "function", "function": {"name": "bash", "arguments": arguments}})
}

#[tokio::test]
async fn chat_runs_completed_calls_of_a_cut_off_reply_and_finishes() {
    let cut_off = json!({"role": "assistant", "content": null, "tool_calls": [
        chat_call("c1", r#"{"command":"echo ran-it"}"#),
        chat_call("c2", r#"{"command":"touch mar"#),
    ]});
    let env = Env::new(vec![
        chat_reply(cut_off, "length"),
        chat_reply(json!({"role": "assistant", "content": "all done"}), "stop"),
    ])
    .await;
    let (out, agent) = run(&env, chat_cfg(&env)).await;
    assert_eq!(out.status, SessionStatus::Done, "{}", out.summary);
    assert_eq!(out.summary, "all done");
    assert_eq!(agent.meta().bash_calls, 1);
    let tools: Vec<&Value> = agent
        .items()
        .iter()
        .filter(|i| i["role"] == "tool")
        .collect();
    assert_eq!(tools.len(), 2);
    assert!(tools[0]["content"].as_str().unwrap().contains("ran-it"));
    assert!(tools[1]["content"].as_str().unwrap().contains("cut off"));

    let second = env.server.requests()[1].json();
    assert_eq!(second["messages"][0]["role"], "system");
    assert_eq!(second["tools"][0]["function"]["name"], "bash");
}

#[tokio::test]
async fn no_tools_rejects_a_chat_tool_call() {
    let env = Env::new(vec![Reply::sse("chat_tool_calls.sse")]).await;
    let mut cfg = chat_cfg(&env);
    cfg.no_tools = true;
    let (out, agent) = run(&env, cfg).await;
    assert_eq!(out.status, SessionStatus::Error);
    assert!(out.summary.contains("tools are disabled"), "{out:?}");
    assert_eq!(agent.meta().bash_calls, 0);
    assert_eq!(agent.items().len(), 1, "the response was saved");
    assert!(env.server.requests()[0].json().get("tools").is_none());
}

#[tokio::test]
async fn chat_calls_missing_from_the_transcript_are_restored_from_inflight() {
    let env = Env::new(vec![chat_reply(
        json!({"role": "assistant", "content": "ok"}),
        "stop",
    )])
    .await;
    let c1 = chat_call("c1", r#"{"command":"touch one"}"#);
    let c2 = chat_call("c2", r#"{"command":"touch two"}"#);
    // An edit saved the first call and its result before the process died.
    let dir = saved_session(
        &env,
        &[
            json!({"role": "user", "content": "task"}),
            json!({"role": "assistant", "content": "running", "tool_calls": [c1]}),
            json!({"role": "tool", "tool_call_id": "c1", "content": "done"}),
        ],
    );
    write_inflight(
        &dir,
        &[json!({"role": "assistant", "content": "running", "tool_calls": [c1, c2]})],
    );
    let mut agent = env.reopen(&dir, chat_cfg(&env));
    agent.run_headless().await.unwrap();
    let items = agent.items();
    let ids: Vec<&str> = items
        .iter()
        .flat_map(|i| i["tool_calls"].as_array().into_iter().flatten())
        .map(|tc| tc["id"].as_str().unwrap())
        .collect();
    assert_eq!(ids, ["c1", "c2"]);
    assert_eq!(items[3]["tool_calls"], json!([c2]));
    assert_eq!(items[4]["tool_call_id"], "c2");
    assert!(flat(items).contains("they may have run, and their results are lost: bash: touch two"));
}

// ----- the prompt-cache clock -----

fn cache_expired(agent: &Agent) -> Vec<Value> {
    journal(agent)
        .into_iter()
        .filter(|e| e["kind"] == "cache_expired")
        .collect()
}

/// Changes the saved `meta.json` of a closed session.
fn change_meta(dir: &Path, change: impl FnOnce(&mut Value)) {
    let path = dir.join(".state/meta.json");
    let mut meta: Value = serde_json::from_slice(&std::fs::read(&path).unwrap()).unwrap();
    change(&mut meta);
    std::fs::write(&path, meta.to_string()).unwrap();
}

/// Makes the last call `secs` older.
fn age(dir: &Path, secs: f64) {
    change_meta(dir, |m| {
        m["last_call_ts"] = json!(m["last_call_ts"].as_f64().unwrap() - secs);
    });
}

#[tokio::test]
async fn a_cold_request_logs_one_cache_expired_and_a_warm_one_none() {
    let text = || Reply::sse("anthropic_text.sse");
    let env = Env::new(vec![
        text(),
        text(),
        Reply::status(400, "rejected"),
        text(),
        text(),
    ])
    .await;
    let mut cfg = env.cfg();
    cfg.provider = barehand::config::ProviderKind::Anthropic;
    cfg.api_base = Some(env.server.root());
    let (_, agent) = run(&env, cfg.clone()).await;
    let dir = agent.session().dir.clone();
    let ttl = agent.meta().last_cache_ttl_s.unwrap();
    assert!(cache_expired(&agent).is_empty(), "the first request");
    drop(agent);

    age(&dir, ttl as f64 - 60.0);
    let mut agent = env.reopen(&dir, cfg.clone());
    agent.submit_user_message("warm").unwrap();
    agent.run_turn(false).await.unwrap();
    assert!(cache_expired(&agent).is_empty(), "a warm request");
    let tokens = agent.meta().last_context_tokens;
    drop(agent);

    age(&dir, 10_000.0);
    let mut agent = env.reopen(&dir, cfg.clone());
    agent.submit_user_message("cold").unwrap();
    // The request is rejected, and the cache is still the expired one at the next try.
    let outcome = agent.run_turn(false).await.unwrap();
    assert_eq!(outcome.status, SessionStatus::Error);
    for prompt in ["again", "warm now"] {
        agent.submit_user_message(prompt).unwrap();
        agent.run_turn(false).await.unwrap();
    }
    assert_eq!(env.server.request_count(), 5);
    let events = cache_expired(&agent);
    let [event] = &events[..] else {
        panic!("{events:?}")
    };
    let gap = event["gap_s"].as_f64().unwrap();
    assert!((10_000.0..10_100.0).contains(&gap), "{event}");
    assert_eq!(event["ttl_s"], ttl);
    assert_eq!(event["rewrite_tokens"], tokens);
    let usd = event["rewrite_usd"].as_f64().unwrap();
    assert!(usd > 0.0, "{event}");
}

#[tokio::test]
async fn cache_expired_on_openai_needs_24h_retention_or_another_version() {
    let env = Env::new(vec![say("a"), say("b"), say("c"), say("d"), say("e")]).await;
    let (_, agent) = run(&env, env.cfg()).await;
    let dir = agent.session().dir.clone();
    drop(agent);
    let next = async |cfg: Config| {
        let mut agent = env.reopen(&dir, cfg);
        agent.submit_user_message("next").unwrap();
        agent.run_turn(false).await.unwrap();
        cache_expired(&agent)
    };

    // In-memory retention: nobody knows whether the cache is gone.
    age(&dir, 100_000.0);
    let mut day = env.cfg();
    day.prompt_cache_retention = Some("24h".into());
    assert!(next(day.clone()).await.is_empty());

    age(&dir, 80_000.0);
    assert!(next(day.clone()).await.is_empty());
    age(&dir, 100_000.0);
    let events = next(day.clone()).await;
    assert_eq!(events.len(), 1, "{events:?}");
    assert_eq!(events[0]["ttl_s"], 86_400);
    // 100 tokens at the gpt-5 write rate, 2.50 USD per million.
    let usd = events[0]["rewrite_usd"].as_f64().unwrap();
    assert!((usd - 100.0 * 2.5e-6).abs() < 1e-12, "{events:?}");

    change_meta(&dir, |m| m["version"] = json!("0.0.0-other"));
    assert_eq!(next(day).await.len(), 2);
    assert_eq!(disk_meta(&dir)["version"], env!("CARGO_PKG_VERSION"));
}

#[tokio::test]
async fn cache_expired_counts_an_edit_made_while_the_session_was_closed() {
    let env = Env::new(vec![say("a"), say("b")]).await;
    let mut cfg = env.cfg();
    cfg.prompt_cache_retention = Some("24h".into());
    let (_, agent) = run(&env, cfg.clone()).await;
    let dir = agent.session().dir.clone();
    drop(agent);
    age(&dir, 100_000.0);
    let path = dir.join("transcript.json");
    let mut transcript: Value = serde_json::from_slice(&std::fs::read(&path).unwrap()).unwrap();
    let items = transcript["items"].as_array_mut().unwrap();
    items.push(user_text(&"word ".repeat(40_000)));
    std::fs::write(&path, transcript.to_string()).unwrap();

    let mut agent = env.reopen(&dir, cfg);
    agent.submit_user_message("next").unwrap();
    agent.run_turn(false).await.unwrap();
    let events = cache_expired(&agent);
    assert_eq!(events.len(), 1, "{events:?}");
    // The last call had 100 tokens.
    assert!(
        events[0]["rewrite_tokens"].as_u64().unwrap() > 10_000,
        "{events:?}"
    );
}

#[tokio::test]
async fn a_cache_that_expires_during_a_retry_wait_is_logged_once() {
    let env = Env::new(vec![
        say("a"),
        Reply::status(429, "slow down").retry_after("3"),
        say("b"),
    ])
    .await;
    let mut cfg = env.cfg();
    cfg.prompt_cache_retention = Some("24h".into());
    cfg.stream_max_retries = 1;
    let (_, agent) = run(&env, cfg.clone()).await;
    let dir = agent.session().dir.clone();
    drop(agent);
    // Expires in two seconds, before the retry. (On a machine too slow to send the first
    // attempt by then, that one is cold, which is also logged once.)
    age(&dir, 86_400.0 - 2.0);
    let mut agent = env.reopen(&dir, cfg);
    agent.submit_user_message("next").unwrap();
    agent.run_turn(false).await.unwrap();
    assert_eq!(env.server.request_count(), 3);
    let events = cache_expired(&agent);
    assert_eq!(events.len(), 1, "{events:?}");
    assert!(events[0]["gap_s"].as_f64().unwrap() >= 86_400.0);
}

#[tokio::test]
async fn a_cache_that_expires_during_a_slow_failed_attempt_is_logged_once() {
    // The wait alone would end before the expiry.
    let slow_failure = Reply::status(429, "slow down")
        .retry_after("0.2")
        .delay(Duration::from_secs(3));
    let env = Env::new(vec![say("a"), slow_failure, say("b")]).await;
    let mut cfg = env.cfg();
    cfg.prompt_cache_retention = Some("24h".into());
    cfg.stream_max_retries = 1;
    let (_, agent) = run(&env, cfg.clone()).await;
    let dir = agent.session().dir.clone();
    drop(agent);
    age(&dir, 86_400.0 - 2.0);
    let mut agent = env.reopen(&dir, cfg);
    agent.submit_user_message("next").unwrap();
    agent.run_turn(false).await.unwrap();
    assert_eq!(env.server.request_count(), 3);
    let events = cache_expired(&agent);
    assert_eq!(events.len(), 1, "{events:?}");
    assert!(events[0]["gap_s"].as_f64().unwrap() >= 86_400.0);
}

// ----- unexpected_cache_miss -----

/// A Responses reply that read `cached` of 5000 input tokens from the cache.
fn cached_reply(output: Value, cached: u64) -> Reply {
    let usage = json!({
        "input_tokens": 5000, "input_tokens_details": {"cached_tokens": cached},
        "output_tokens": 10, "output_tokens_details": {"reasoning_tokens": 0},
    });
    sse(
        "response.completed",
        json!({"id": "r", "status": "completed", "model": "gpt-5.4", "output": output, "usage": usage}),
    )
}

fn say_cached(cached: u64) -> Reply {
    cached_reply(json!([message("ok")]), cached)
}

/// The fields of every `unexpected_cache_miss` in the journal.
fn cache_misses(agent: &Agent) -> Vec<Value> {
    journal(agent)
        .into_iter()
        .filter(|e| e["kind"] == "unexpected_cache_miss")
        .map(|e| {
            let fields = [
                "request",
                "expected_prefix_tokens",
                "actual_cached_tokens",
                "wire_prefix_identical",
                "first_diff_index",
                "first_diff_byte",
            ];
            fields
                .iter()
                .map(|&f| (f.to_string(), e.get(f).expect(f).clone()))
                .collect()
        })
        .collect()
}

async fn next_turn(agent: &mut Agent) {
    let calls = agent.meta().model_calls;
    agent.submit_user_message("go on").unwrap();
    let out = agent.run_turn(true).await.unwrap();
    assert_eq!(out.status, SessionStatus::Replied, "{}", out.text);
    assert_eq!(agent.meta().model_calls, calls + 1);
}

#[tokio::test]
async fn a_cache_miss_with_an_identical_prefix_is_the_providers() {
    let bash = json!([bash_item("c1", "true", "completed")]);
    let env = Env::new(vec![
        cached_reply(bash, 4000),
        say_cached(1999),
        // More than half of the 1999 expected, then nothing after a restart.
        say_cached(1000),
        say_cached(0),
    ])
    .await;
    let (_, mut agent) = run(&env, env.cfg()).await;
    let first = json!({
        "request": 1, "expected_prefix_tokens": 4000, "actual_cached_tokens": 1999,
        "wire_prefix_identical": true, "first_diff_index": null, "first_diff_byte": null,
    });
    assert_eq!(cache_misses(&agent), std::slice::from_ref(&first));
    next_turn(&mut agent).await;
    assert_eq!(cache_misses(&agent).len(), 1);

    let dir = agent.session().dir.clone();
    drop(agent);
    let mut agent = env.reopen(&dir, env.cfg());
    next_turn(&mut agent).await;
    let second = json!({
        "request": 3, "expected_prefix_tokens": 1000, "actual_cached_tokens": 0,
        "wire_prefix_identical": true, "first_diff_index": null, "first_diff_byte": null,
    });
    assert_eq!(cache_misses(&agent), [first, second]);
}

#[tokio::test]
async fn an_anthropic_miss_expects_the_tokens_the_last_call_wrote() {
    let reply = |write: u64| {
        Reply::json(&json!({
            "id": "m", "type": "message", "role": "assistant", "model": "claude-sonnet-4-6",
            "content": [{"type": "text", "text": "ok"}], "stop_reason": "end_turn",
            "usage": {"input_tokens": 10, "output_tokens": 5,
                      "cache_read_input_tokens": 0, "cache_creation_input_tokens": write},
        }))
    };
    let env = Env::new(vec![reply(3000), reply(3100), reply(3200)]).await;
    let mut cfg = env.cfg();
    cfg.provider = barehand::config::ProviderKind::Anthropic;
    cfg.model = Some("claude-sonnet-4-6".into());
    cfg.stream = false;
    cfg.api_base = Some(env.server.root());
    let (_, mut agent) = run(&env, cfg.clone()).await;
    assert!(cache_misses(&agent).is_empty(), "nothing was cached before");
    next_turn(&mut agent).await;
    // The `cache_control` markers moved, which is not a change of the prefix.
    let misses = cache_misses(&agent);
    assert_eq!(misses.len(), 1, "{misses:?}");
    assert_eq!(misses[0]["expected_prefix_tokens"], 3000);
    assert_eq!(misses[0]["wire_prefix_identical"], true);

    // Another effort drops the cached messages, so that miss is not the provider's.
    let dir = agent.session().dir.clone();
    drop(agent);
    cfg.reasoning_effort = "off".into();
    let mut agent = env.reopen(&dir, cfg);
    next_turn(&mut agent).await;
    let misses = cache_misses(&agent);
    assert_eq!(misses.len(), 2, "{misses:?}");
    assert_eq!(misses[1]["wire_prefix_identical"], false);
    assert_eq!(misses[1]["first_diff_index"], Value::Null);
}

#[tokio::test]
async fn a_cache_miss_with_a_changed_prefix_names_the_first_difference() {
    // `request_extra` replaces the input, as if the harness had serialized it differently.
    let env = Env::new(vec![say_cached(4000), say_cached(0), say_cached(0)]).await;
    let with_input = |second: &str| {
        let mut cfg = env.cfg();
        let input = json!([user_text("same"), user_text(second), user_text("tail")]);
        cfg.request_extra.insert("input".into(), input);
        cfg
    };
    let (_, agent) = run(&env, with_input("abc")).await;
    let dir = agent.session().dir.clone();
    drop(agent);
    let mut agent = env.reopen(&dir, with_input("abd"));
    next_turn(&mut agent).await;
    let byte = user_text("abc").to_string().find("abc").unwrap() + 2;
    assert_eq!(
        cache_misses(&agent),
        [json!({
            "request": 1, "expected_prefix_tokens": 4000, "actual_cached_tokens": 0,
            "wire_prefix_identical": false, "first_diff_index": 1, "first_diff_byte": byte,
        })]
    );
    drop(agent);

    // A system prompt changed behind the session's back is not in any item.
    let prompt = prompt_md(&dir);
    std::fs::write(dir.join("prompt.md"), format!("{prompt}more")).unwrap();
    let mut agent = env.reopen(&dir, with_input("abd"));
    next_turn(&mut agent).await;
    let last = cache_misses(&agent).pop().unwrap();
    assert_eq!(last["request"], 2);
    assert_eq!(last["wire_prefix_identical"], false);
    assert_eq!(last["first_diff_index"], Value::Null);
    assert!(last["first_diff_byte"].is_u64(), "{last}");
}

#[tokio::test]
async fn an_expected_cache_miss_is_not_logged() {
    use barehand::config::ProviderKind;

    // An edit of the transcript.
    let env = Env::new(vec![say_cached(4000), say_cached(0)]).await;
    let (_, mut agent) = run(&env, env.cfg()).await;
    let path = agent.session().dir.join("transcript.json");
    let edited = json!({"items": [user_text("rewritten")]});
    std::fs::write(&path, edited.to_string()).unwrap();
    next_turn(&mut agent).await;
    assert_eq!(env.server.request_count(), 2);
    assert!(cache_misses(&agent).is_empty(), "edit");

    // A recovery: the images are stripped after a rejection.
    let env = Env::new(vec![
        say_cached(4000),
        Reply::status(400, r#"{"error":{"message":"invalid image"}}"#),
        say_cached(0),
        say_cached(0),
    ])
    .await;
    let dir = saved_session(&env, &[image_message()]);
    let mut agent = env.reopen(&dir, env.cfg());
    agent.run_headless().await.unwrap();
    next_turn(&mut agent).await;
    assert!(cache_misses(&agent).is_empty(), "recovery");
    // Only the call right after it is excused.
    next_turn(&mut agent).await;
    assert_eq!(cache_misses(&agent).len(), 1, "after the recovery");

    // A model switch, in the session and by resuming with another model.
    let env = Env::new(vec![say_cached(4000), say_cached(0), say_cached(0)]).await;
    let (_, mut agent) = run(&env, env.cfg()).await;
    agent.switch_model(None, Some("gpt-5.5".into())).unwrap();
    next_turn(&mut agent).await;
    let dir = agent.session().dir.clone();
    drop(agent);
    let mut cfg = env.cfg();
    cfg.model = Some("gpt-5.4-mini".into());
    let mut agent = env.reopen(&dir, cfg);
    next_turn(&mut agent).await;
    assert_eq!(env.server.request_count(), 3);
    assert!(cache_misses(&agent).is_empty(), "model switch");

    // A provider switch.
    let chat = json!({
        "id": "x", "model": "gpt-5.4",
        "choices": [{"index": 0, "finish_reason": "stop",
                     "message": {"role": "assistant", "content": "ok"}}],
        "usage": {"prompt_tokens": 5000, "completion_tokens": 5, "total_tokens": 5005},
    });
    let env = Env::new(vec![say_cached(4000), Reply::json(&chat)]).await;
    let mut cfg = env.cfg();
    cfg.stream = false;
    // The scripted Responses reply is a stream, so only the second request can be plain JSON.
    let (_, mut agent) = run(&env, env.cfg()).await;
    let dir = agent.session().dir.clone();
    let client = barehand::providers::client::build_client(&env.server.api_base()).unwrap();
    let provider =
        barehand::AnyProvider::Chat(barehand::providers::ChatProvider::new(client, None));
    agent
        .switch_api(ProviderKind::OpenaiChat, provider)
        .unwrap();
    drop(agent);
    // The switch is remembered across a restart.
    cfg.provider = ProviderKind::OpenaiChat;
    let mut agent = env.reopen(&dir, cfg);
    next_turn(&mut agent).await;
    assert!(cache_misses(&agent).is_empty(), "provider switch");

    // A new system prompt.
    let env = Env::new(vec![say_cached(4000), say_cached(0)]).await;
    let (_, agent) = run(&env, env.cfg()).await;
    let dir = agent.session().dir.clone();
    drop(agent);
    let mut agent = Agent::open(&dir)
        .barehand_home(env.home())
        .config(env.cfg())
        .prompt_override(PromptOverride::Append("ROLE".into()))
        .build()
        .unwrap();
    next_turn(&mut agent).await;
    assert_eq!(env.server.request_count(), 2);
    assert!(cache_misses(&agent).is_empty(), "prompt change");

    // An expired cache.
    let env = Env::new(vec![say_cached(4000), say_cached(0)]).await;
    let (_, agent) = run(&env, env.cfg()).await;
    let dir = agent.session().dir.clone();
    drop(agent);
    let mut meta = disk_meta(&dir);
    meta["last_call_ts"] = json!(meta["last_call_ts"].as_f64().unwrap() - 301.0);
    std::fs::write(dir.join(".state/meta.json"), meta.to_string()).unwrap();
    let mut agent = env.reopen(&dir, env.cfg());
    next_turn(&mut agent).await;
    assert_eq!(env.server.request_count(), 2);
    assert!(cache_misses(&agent).is_empty(), "expired");
}

/// Runs three turns on Anthropic, moves the calls in the journal `aged` seconds back, replaces the
/// history by its first `keep` items, and runs a turn that reads `cached` tokens from the cache.
/// Returns the `edit_cache_miss` events without `ts`, `turn`, and `kind`.
async fn edit_misses(aged: f64, keep: usize, cached: u64) -> Vec<Value> {
    let reply = |read: u64, write: u64| {
        Reply::json(&json!({
            "id": "m", "type": "message", "role": "assistant", "model": "claude-sonnet-4-6",
            "content": [{"type": "text", "text": "ok"}], "stop_reason": "end_turn",
            "usage": {"input_tokens": 0, "output_tokens": 5,
                      "cache_read_input_tokens": read, "cache_creation_input_tokens": write},
        }))
    };
    let env = Env::new(vec![
        reply(0, 3000),
        reply(3000, 1000),
        reply(4000, 1000),
        reply(cached, 4500 - cached),
        reply(0, 5000),
    ])
    .await;
    let mut cfg = env.cfg();
    cfg.provider = barehand::config::ProviderKind::Anthropic;
    cfg.model = Some("claude-sonnet-4-6".into());
    cfg.stream = false;
    cfg.status_line = false;
    cfg.api_base = Some(env.server.root());
    let (_, mut agent) = run(&env, cfg.clone()).await;
    next_turn(&mut agent).await;
    next_turn(&mut agent).await;
    let dir = agent.session().dir.clone();
    drop(agent);

    let path = dir.join("log/journal.jsonl");
    let aged_journal: String = std::fs::read_to_string(&path)
        .unwrap()
        .lines()
        .map(|line| {
            let mut event: Value = serde_json::from_str(line).unwrap();
            event["ts"] = json!(event["ts"].as_f64().unwrap() - aged);
            format!("{event}\n")
        })
        .collect();
    std::fs::write(&path, aged_journal).unwrap();
    let path = dir.join("transcript.json");
    let mut transcript: Value = serde_json::from_slice(&std::fs::read(&path).unwrap()).unwrap();
    transcript["items"].as_array_mut().unwrap().truncate(keep);
    std::fs::write(&path, transcript.to_string()).unwrap();

    let mut agent = env.reopen(&dir, cfg);
    next_turn(&mut agent).await;
    assert!(cache_misses(&agent).is_empty(), "an edit");
    // The call after that has no edit, and is judged as ever.
    next_turn(&mut agent).await;
    assert_eq!(cache_misses(&agent).len(), 1, "no edit");
    journal(&agent)
        .into_iter()
        .filter(|e| e["kind"] == "edit_cache_miss")
        .map(|mut e| {
            let fields = e.as_object_mut().unwrap();
            for key in ["ts", "turn", "kind"] {
                fields.shift_remove(key);
            }
            e
        })
        .collect()
}

#[tokio::test]
async fn a_cache_miss_after_an_edit_is_logged_as_expected_or_not() {
    // The first request ended at item 0 with 3000 tokens, which the edit keeps.
    assert_eq!(
        edit_misses(0.0, 1, 0).await,
        [json!({
            "request": 3, "expected": false, "cause": null, "nearest_entry_tokens": 3000,
            "live_entry_tokens": 3000, "actual_cached_tokens": 0,
        })]
    );
    assert_eq!(
        edit_misses(400.0, 1, 0).await,
        [json!({
            "request": 3, "expected": true, "cause": "expired", "nearest_entry_tokens": 3000,
            "live_entry_tokens": null, "actual_cached_tokens": 0,
        })]
    );
    assert_eq!(
        edit_misses(0.0, 0, 0).await,
        [json!({
            "request": 3, "expected": true, "cause": "no_entry", "nearest_entry_tokens": null,
            "live_entry_tokens": null, "actual_cached_tokens": 0,
        })]
    );
    // It read the entry before the edit.
    assert!(edit_misses(0.0, 1, 2000).await.is_empty());
}

#[tokio::test]
async fn a_cache_miss_after_resuming_on_another_provider_or_endpoint_is_not_logged() {
    let env = Env::new(vec![say_cached(4000), say_cached(0)]).await;
    let other = MockServer::start(vec![say_cached(0)]).await;
    let (_, agent) = run(&env, env.cfg()).await;
    let dir = agent.session().dir.clone();
    drop(agent);
    let mut cfg = env.cfg();
    cfg.api_base = Some(other.api_base());
    let mut agent = env.reopen(&dir, cfg);
    next_turn(&mut agent).await;
    assert_eq!(other.request_count(), 1);
    assert!(cache_misses(&agent).is_empty(), "endpoint");
    drop(agent);

    // The same endpoint and model, in the other OpenAI format.
    let chat = json!({
        "id": "x", "model": "gpt-5.4",
        "choices": [{"index": 0, "finish_reason": "stop",
                     "message": {"role": "assistant", "content": "ok"}}],
        "usage": {"prompt_tokens": 5000, "completion_tokens": 5, "total_tokens": 5005},
    });
    let env = Env::new(vec![say_cached(4000), Reply::json(&chat)]).await;
    let (_, agent) = run(&env, env.cfg()).await;
    let dir = agent.session().dir.clone();
    drop(agent);
    let mut cfg = env.cfg();
    cfg.provider = barehand::config::ProviderKind::OpenaiChat;
    cfg.stream = false;
    let mut agent = env.reopen(&dir, cfg);
    next_turn(&mut agent).await;
    assert!(cache_misses(&agent).is_empty(), "provider");
}

#[tokio::test]
async fn a_lost_trace_does_not_compare_two_attempts_of_one_call() {
    let chat = |cached: u64| {
        Reply::json(&json!({
            "id": "x", "model": "gpt-5.4",
            "choices": [{"index": 0, "finish_reason": "stop",
                         "message": {"role": "assistant", "content": "ok"}}],
            "usage": {"prompt_tokens": 5000, "completion_tokens": 5, "total_tokens": 5005,
                      "prompt_tokens_details": {"cached_tokens": cached}},
        }))
    };
    let env = Env::new(vec![
        chat(4000),
        Reply::status(
            400,
            r#"{"error":{"message":"Unrecognized request argument supplied: stream_options"}}"#,
        ),
        chat(0),
    ])
    .await;
    let mut cfg = env.cfg();
    cfg.provider = barehand::config::ProviderKind::OpenaiChat;
    let (_, agent) = run(&env, cfg.clone()).await;
    assert_eq!(agent.meta().last_call_request, Some(0));
    let dir = agent.session().dir.clone();
    drop(agent);
    std::fs::remove_dir_all(env.home().join("trace")).unwrap();

    // The rejected attempt takes index 0 again, and the accepted one is 1.
    let mut agent = env.reopen(&dir, cfg);
    next_turn(&mut agent).await;
    assert_eq!(env.server.request_count(), 3);
    assert_eq!(agent.meta().last_call_request, Some(1));
    assert!(cache_misses(&agent).is_empty());
}

#[tokio::test]
async fn the_first_call_of_a_fork_has_no_request_to_compare_with() {
    let env = Env::new(vec![say_cached(4000), say_cached(0)]).await;
    let (_, agent) = run(&env, env.cfg()).await;
    let sessions = env.root.path().join("sessions");
    let child = barehand::session::Session::fork(&agent.session().dir, &sessions).unwrap();
    let mut agent = env.reopen(&child.dir, env.cfg());
    next_turn(&mut agent).await;
    assert_eq!(env.server.request_count(), 2);
    assert!(cache_misses(&agent).is_empty());
}

// ----- cache clock after a switch -----

/// The state a second after the last call.
fn state_after_call(agent: &Agent) -> CacheState {
    agent.cache_state(agent.meta().last_call_ts + 1.0)
}

fn is_warm(agent: &Agent) -> bool {
    matches!(state_after_call(agent), CacheState::Warm { .. })
}

const COLD: CacheState = CacheState::Cold { secs_since: 0.0 };

fn switch_api_to(env: &Env, agent: &mut Agent, kind: barehand::config::ProviderKind) {
    use barehand::AnyProvider;
    use barehand::config::ProviderKind;
    use barehand::providers::{AnthropicProvider, ResponsesProvider};
    let client = barehand::providers::client::build_client(&env.server.api_base()).unwrap();
    let provider = match kind {
        ProviderKind::Anthropic => AnyProvider::Anthropic(AnthropicProvider::new(client, None)),
        _ => AnyProvider::Responses(ResponsesProvider::new(client, None)),
    };
    agent.switch_api(kind, provider).unwrap();
}

#[tokio::test]
async fn a_model_switch_is_cold_until_it_is_undone_or_a_call_is_made() {
    let env = Env::new(vec![
        say("a"),
        Reply::status(400, "rejected"),
        Reply::status(400, "rejected"),
        say("b"),
        say("c"),
        say("d"),
    ])
    .await;
    let (_, mut agent) = run(&env, env.cfg()).await;
    assert!(is_warm(&agent));
    let first = agent.config().request_model().to_string();
    let switch = |agent: &mut Agent, model: &str| {
        agent.switch_model(None, Some(model.to_string())).unwrap();
    };

    switch(&mut agent, "gpt-other");
    assert_eq!(state_after_call(&agent), COLD);
    agent.submit_user_message("rejected").unwrap();
    let outcome = agent.run_turn(false).await.unwrap();
    assert_eq!(outcome.status, SessionStatus::Error);
    assert_eq!(cache_expired(&agent).len(), 1);
    assert_eq!(state_after_call(&agent), COLD, "nothing was accepted");
    switch(&mut agent, &first);
    assert!(is_warm(&agent), "switched back");

    // Still the cache whose loss was logged, also after a reopen.
    let dir = agent.session().dir.clone();
    drop(agent);
    let mut other = env.cfg();
    other.model = Some("gpt-other".into());
    let mut agent = env.reopen(&dir, other.clone());
    assert_eq!(state_after_call(&agent), COLD);
    agent.submit_user_message("rejected again").unwrap();
    let outcome = agent.run_turn(false).await.unwrap();
    assert_eq!(outcome.status, SessionStatus::Error);
    assert_eq!(cache_expired(&agent).len(), 1);
    for prompt in ["cold", "warm"] {
        agent.submit_user_message(prompt).unwrap();
        agent.run_turn(false).await.unwrap();
        assert!(is_warm(&agent));
        assert_eq!(cache_expired(&agent).len(), 1);
    }

    drop(agent);
    assert!(is_warm(&env.reopen(&dir, other)), "reopened unchanged");
    let mut agent = env.reopen(&dir, env.cfg());
    assert_eq!(state_after_call(&agent), COLD, "reopened with the first");
    agent.submit_user_message("cold").unwrap();
    agent.run_turn(false).await.unwrap();
    assert_eq!(cache_expired(&agent).len(), 2, "another cache");
}

#[tokio::test]
async fn a_provider_switch_is_cold_until_it_is_undone() {
    use barehand::config::ProviderKind;
    let env = Env::new(vec![say("a")]).await;
    let mut cfg = env.cfg();
    // The model stays the same, so that only the provider differs.
    cfg.model = Some("gpt-5".into());
    let (_, mut agent) = run(&env, cfg.clone()).await;
    switch_api_to(&env, &mut agent, ProviderKind::Anthropic);
    assert_eq!(state_after_call(&agent), COLD);
    let dir = agent.session().dir.clone();
    drop(agent);

    cfg.provider = ProviderKind::Anthropic;
    let mut agent = env.reopen(&dir, cfg);
    assert_eq!(state_after_call(&agent), COLD, "reopened");
    switch_api_to(&env, &mut agent, ProviderKind::OpenaiResponses);
    assert!(is_warm(&agent), "switched back");
}

#[tokio::test]
async fn a_fork_inherits_the_clock_only_if_nothing_changed() {
    let env = Env::new(vec![say("a"), say("b"), say("c")]).await;
    let sessions = env.root.path().join("sessions");
    let fork = |dir: &Path| barehand::Session::fork(dir, &sessions).unwrap().dir;
    let dir = env.agent(env.cfg()).session().dir.clone();
    for dir in [fork(&dir), dir.clone()] {
        let uncalled = env.reopen(&dir, env.cfg());
        assert_eq!(uncalled.cache_state(1e9), CacheState::Unknown);
    }

    // A prompt that does not name the transcript is the same in the fork.
    let mut parent = open_with(&env, &dir, PromptOverride::Replace("Be terse.".into()));
    parent.submit_user_message("hi").unwrap();
    parent.run_turn(false).await.unwrap();
    assert!(is_warm(&parent));
    let child = env.reopen(&fork(&dir), env.cfg());
    assert_eq!(child.meta().last_call_ts, parent.meta().last_call_ts);
    assert_eq!(state_after_call(&child), state_after_call(&parent));

    let mut model = env.cfg();
    model.model = Some("gpt-other".into());
    assert_eq!(state_after_call(&env.reopen(&fork(&dir), model)), COLD);
    let change = PromptOverride::Append("ROLE".into());
    assert_eq!(
        state_after_call(&open_with(&env, &fork(&dir), change)),
        COLD
    );
    // Only the provider differs: the prompt does not depend on it.
    let mut provider = env.cfg();
    provider.model = Some(env.cfg().request_model().to_string());
    let mut switched = env.reopen(&fork(&dir), provider);
    let prompt = prompt_md(&switched.session().dir);
    switch_api_to(
        &env,
        &mut switched,
        barehand::config::ProviderKind::Anthropic,
    );
    assert_eq!(prompt_md(&switched.session().dir), prompt);
    assert_eq!(state_after_call(&switched), COLD);

    // The built-in prompt names the transcript, whose path is another one in the fork.
    let (_, parent) = run(&env, env.cfg()).await;
    let dir = parent.session().dir.clone();
    drop(parent);
    assert!(is_warm(&env.reopen(&dir, env.cfg())), "reopened unchanged");
    let child = fork(&dir);
    assert_ne!(prompt_md(&child), prompt_md(&dir));
    assert_eq!(state_after_call(&env.reopen(&child, env.cfg())), COLD);

    // The one for sessions without tools does not.
    let mut no_tools = env.cfg();
    no_tools.no_tools = true;
    let (_, parent) = run(&env, no_tools.clone()).await;
    let child = fork(&parent.session().dir);
    assert!(is_warm(&env.reopen(&child, no_tools)));

    // Nothing is known about a session from before `last_request` was recorded.
    change_meta(&dir, |m| {
        m.as_object_mut().unwrap().remove("last_request").unwrap();
    });
    for dir in [fork(&dir), dir] {
        let agent = env.reopen(&dir, env.cfg());
        assert_eq!(state_after_call(&agent), CacheState::Unknown);
    }
}

#[tokio::test]
async fn a_fork_logs_the_lost_cache_its_parent_already_logged() {
    let rejected = || Reply::status(400, "rejected");
    let env = Env::new(vec![say("a"), rejected(), rejected(), say("b")]).await;
    let (_, parent) = run(&env, env.cfg()).await;
    let dir = parent.session().dir.clone();
    drop(parent);
    let mut other = env.cfg();
    other.model = Some("gpt-other".into());
    let mut parent = env.reopen(&dir, other.clone());
    parent.submit_user_message("rejected").unwrap();
    parent.run_turn(false).await.unwrap();
    assert_eq!(cache_expired(&parent).len(), 1);
    assert!(parent.meta().cache_expiry_logged.is_some());

    let sessions = env.root.path().join("sessions");
    let child = barehand::Session::fork(&dir, &sessions).unwrap().dir;
    let mut fork = env.reopen(&child, other);
    assert!(cache_expired(&fork).is_empty());
    for prompt in ["rejected", "accepted"] {
        fork.submit_user_message(prompt).unwrap();
        fork.run_turn(false).await.unwrap();
        assert_eq!(cache_expired(&fork).len(), 1, "{prompt}");
    }
    assert_eq!(cache_expired(&parent).len(), 1);
}

// ----- switching the provider with `Agent::switch` -----

mod provider_switch {
    use super::*;
    use barehand::AgentEvent;
    use barehand::ModelSwitch;
    use barehand::agent::AgentError;
    use barehand::config::ProviderKind::{self, Anthropic, OpenaiChat, OpenaiResponses};
    use std::sync::{Arc, Mutex};

    /// A reply with `text` in the format of `kind`, without streaming.
    fn say_as(kind: ProviderKind, text: &str) -> Reply {
        Reply::json(&match kind {
            OpenaiResponses => return say(text),
            Anthropic => json!({
                "id": "m", "type": "message", "role": "assistant", "model": "claude",
                "content": [{"type": "text", "text": text}], "stop_reason": "end_turn",
                "usage": {"input_tokens": 100, "output_tokens": 10},
            }),
            OpenaiChat => json!({
                "id": "c", "model": "gpt",
                "choices": [{"index": 0, "finish_reason": "stop",
                             "message": {"role": "assistant", "content": text}}],
                "usage": {"prompt_tokens": 100, "completion_tokens": 10},
            }),
        })
    }

    fn base(env: &Env, kind: ProviderKind) -> String {
        match kind {
            Anthropic => env.server.root(),
            _ => env.server.api_base(),
        }
    }

    fn to(env: &Env, kind: ProviderKind, model: &str) -> ModelSwitch {
        ModelSwitch {
            provider: Some(kind),
            model: Some(model.into()),
            api_base: Some(base(env, kind)),
            // The mock server takes none.
            no_key: true,
            ..ModelSwitch::default()
        }
    }

    async fn ask(agent: &mut Agent, text: &str) {
        agent.submit_user_message(text).unwrap();
        let outcome = agent.run_turn(true).await.unwrap();
        assert_eq!(outcome.status, SessionStatus::Replied, "{}", outcome.text);
    }

    /// The call ids of the tool calls and of the results in a request body for `kind`.
    fn calls_and_results(kind: ProviderKind, body: &Value) -> (Vec<Value>, Vec<Value>) {
        let ids = |items: &[Value], ty: &str, id: &str| -> Vec<Value> {
            let found = items.iter().filter(|i| i["type"] == ty);
            found.map(|i| i[id].clone()).collect()
        };
        if kind == OpenaiResponses {
            let items = body["input"].as_array().unwrap();
            return (
                ids(items, "function_call", "call_id"),
                ids(items, "function_call_output", "call_id"),
            );
        }
        let messages = body["messages"].as_array().unwrap();
        if kind == OpenaiChat {
            let calls = messages.iter().filter_map(|m| m["tool_calls"].as_array());
            let results = messages.iter().filter(|m| m["role"] == "tool");
            return (
                calls.flatten().map(|c| c["id"].clone()).collect(),
                results.map(|m| m["tool_call_id"].clone()).collect(),
            );
        }
        let blocks: Vec<Value> = messages
            .iter()
            .filter_map(|m| m["content"].as_array())
            .flatten()
            .cloned()
            .collect();
        (
            ids(&blocks, "tool_use", "id"),
            ids(&blocks, "tool_result", "tool_use_id"),
        )
    }

    /// An agent on the Responses API with one finished tool call.
    async fn with_history(env: &Env, cfg: Config) -> Agent {
        let mut agent = env.agent(cfg);
        ask(&mut agent, "the question").await;
        agent
    }

    /// The files a switch changes, and the configuration.
    fn snapshot(agent: &Agent) -> (Vec<u8>, Vec<u8>, Vec<u8>, Value) {
        let dir = &agent.session().dir;
        (
            std::fs::read(dir.join("transcript.json")).unwrap(),
            std::fs::read(dir.join("prompt.md")).unwrap(),
            std::fs::read(dir.join(".state/meta.json")).unwrap(),
            serde_json::to_value(agent.config()).unwrap(),
        )
    }

    #[tokio::test]
    async fn every_provider_can_be_switched_to_from_every_other() {
        // Each ordered pair once.
        let path = [
            Anthropic,
            OpenaiChat,
            OpenaiResponses,
            OpenaiChat,
            Anthropic,
            OpenaiResponses,
        ];
        let mut replies = vec![call("c1", "echo ran-it"), say("reply 0")];
        for (i, kind) in path.iter().enumerate() {
            replies.push(say_as(*kind, &format!("reply {}", i + 1)));
        }
        let env = Env::new(replies).await;
        let mut agent = with_history(&env, env.cfg()).await;
        for (i, kind) in path.into_iter().enumerate() {
            let model = format!("model-{i}");
            agent.switch(to(&env, kind, &model)).unwrap();
            assert_eq!(agent.config().provider, kind);
            assert_eq!(agent.meta().transcript_format, Some(kind));
            ask(&mut agent, &format!("next {i}")).await;

            let body = env.server.requests()[i + 2].json();
            assert_eq!(body["model"], json!(model));
            let (calls, results) = calls_and_results(kind, &body);
            assert_eq!(calls, [json!("c1")], "{kind:?}: {body}");
            assert_eq!(results, calls, "{kind:?}: {body}");
            let text = body.to_string();
            for part in ["the question", "echo ran-it", &format!("reply {i}")] {
                assert!(text.contains(part), "{kind:?}: {part} in {body}");
            }
        }
    }

    #[tokio::test]
    async fn a_model_switch_keeps_the_history() {
        let env = Env::new(vec![call("c1", "true"), say("a"), say("b")]).await;
        let mut cfg = env.cfg();
        cfg.extra_headers.insert("x-a".into(), "b".into());
        let mut agent = with_history(&env, cfg).await;
        let before = snapshot(&agent);
        // Naming the current provider is no provider change, so headers need no confirmation.
        agent
            .switch_model(Some(OpenaiResponses), Some("gpt-other".into()))
            .unwrap();
        let after = snapshot(&agent);
        assert_eq!(
            (&after.0, &after.1, &after.2),
            (&before.0, &before.1, &before.2)
        );
        assert_eq!(agent.meta().transcript_format, None);
        assert!(agent.meta().provider_settings.is_empty());
        ask(&mut agent, "go on").await;
        let requests = env.server.requests();
        let (old, new) = (requests[1].json(), requests[2].json());
        assert_eq!(new["model"], "gpt-other");
        let sent = old["input"].as_array().unwrap();
        assert_eq!(new["input"].as_array().unwrap()[..sent.len()], sent[..]);
    }

    #[tokio::test]
    async fn a_failed_switch_changes_nothing() {
        let env = Env::new(vec![call("c1", "true"), say("a"), say("b")]).await;
        let mut cfg = env.cfg();
        cfg.model = Some("gpt-first".into());
        let mut agent = with_history(&env, cfg).await;
        let before = snapshot(&agent);
        let anthropic = || to(&env, Anthropic, "claude");
        let bad = [
            (
                ModelSwitch {
                    api_key_env: Some("BH_TEST_UNSET_KEY".into()),
                    no_key: false,
                    ..anthropic()
                },
                "BH_TEST_UNSET_KEY",
            ),
            (to(&env, Anthropic, " "), "the model is empty"),
            (
                ModelSwitch {
                    api_base: Some("localhost:1".into()),
                    ..anthropic()
                },
                "not an http or https URL",
            ),
            (
                ModelSwitch {
                    api_base: Some("https://gateway/v1#fragment".into()),
                    ..anthropic()
                },
                "a query or a fragment",
            ),
            (
                ModelSwitch {
                    api_base: Some("https://gateway/v1?a=b".into()),
                    ..anthropic()
                },
                "a query or a fragment",
            ),
            (
                ModelSwitch {
                    api_base: Some("https://me:PASSWORD@gateway/v1".into()),
                    ..anthropic()
                },
                "must not hold a user or password",
            ),
            // Not the usual address, and nothing said about the key: the usual one stays home.
            (
                ModelSwitch {
                    no_key: false,
                    ..anthropic()
                },
                "add --no-key",
            ),
            (
                ModelSwitch {
                    api_key_env: Some("BH_TEST_API_KEY".into()),
                    ..anthropic()
                },
                "cannot both be given",
            ),
            (to(&env, OpenaiResponses, "gpt"), "openai-responses already"),
        ];
        for (switch, message) in bad {
            let error = agent.switch(switch).unwrap_err().to_string();
            assert!(error.contains(message), "{error}");
            assert_eq!(snapshot(&agent), before, "{message}");
        }
        ask(&mut agent, "go on").await;
        let body = env.server.requests()[2].json();
        assert_eq!(body["model"], "gpt-first");
        assert_eq!(calls_and_results(OpenaiResponses, &body).1, [json!("c1")]);
    }

    #[tokio::test]
    async fn custom_headers_go_to_another_provider_only_when_confirmed() {
        let env = Env::new(vec![call("c1", "true"), say("a"), say_as(Anthropic, "b")]).await;
        let mut cfg = env.cfg();
        cfg.extra_headers
            .insert("X-Gateway-Key".into(), "HEADER-SECRET".into());
        let mut agent = with_history(&env, cfg).await;
        let before = snapshot(&agent);

        let error = agent.switch(to(&env, Anthropic, "claude")).unwrap_err();
        assert!(matches!(error, AgentError::HeadersNotConfirmed { .. }));
        let shown = format!("{error} {error:?}");
        assert!(shown.contains("X-Gateway-Key"), "{shown}");
        assert!(!shown.contains("SECRET"), "{shown}");
        assert_eq!(snapshot(&agent), before);

        agent
            .switch(ModelSwitch {
                send_headers: true,
                ..to(&env, Anthropic, "claude")
            })
            .unwrap();
        ask(&mut agent, "go on").await;
        let sent = &env.server.requests()[2];
        assert_eq!(sent.header("x-gateway-key"), Some("HEADER-SECRET"));
        let meta = std::fs::read_to_string(agent.session().dir.join(".state/meta.json")).unwrap();
        assert!(!meta.contains("SECRET"), "{meta}");

        // What was confirmed is not warned about when the session is opened again.
        let dir = agent.session().dir.clone();
        drop(agent);
        let user_value = |name: &str, value: &str| {
            std::fs::create_dir_all(env.home()).unwrap();
            let headers = json!({"extra_headers": {name: value}}).to_string();
            std::fs::write(env.home().join("config.json"), headers).unwrap();
            Config::load(&env.home(), Some(&dir), false).unwrap()
        };
        let user = |name: &str| user_value(name, "HEADER-SECRET");
        assert!(user("x-gateway-key").warnings.is_empty());
        // Another value was not confirmed, and may be a key of the old provider.
        let warnings = user_value("x-gateway-key", "OTHER-SECRET").warnings;
        assert_eq!(warnings.len(), 1);
        assert!(!warnings[0].contains("SECRET"), "{warnings:?}");
        let warnings = user("x-other").warnings;
        assert_eq!(warnings.len(), 1);
        assert!(warnings[0].contains("x-other"), "{warnings:?}");
        assert!(!warnings[0].contains("SECRET"), "{warnings:?}");

        // Leaving the provider does not confirm the header that was only warned about.
        let mut cfg = user("x-other").config;
        cfg.auth = "none".into();
        let mut agent = Agent::open(&dir)
            .config(cfg)
            .barehand_home(env.home())
            .build()
            .unwrap();
        agent
            .switch(ModelSwitch {
                send_headers: true,
                ..to(&env, OpenaiChat, "gpt")
            })
            .unwrap();
        let known = &agent.meta().provider_settings;
        let names = |kind| known[&kind].headers.names().collect::<Vec<_>>();
        assert_eq!(names(Anthropic), ["x-gateway-key"]);
        assert_eq!(names(OpenaiChat), ["x-other"]);
    }

    #[tokio::test]
    async fn switching_back_needs_no_confirmation_for_the_same_headers() {
        let env = Env::new(vec![call("c1", "true"), say("a")]).await;
        let mut cfg = env.cfg();
        cfg.extra_headers
            .insert("X-Gateway-Key".into(), "HEADER-SECRET".into());
        let mut agent = with_history(&env, cfg).await;
        let confirmed = ModelSwitch {
            send_headers: true,
            ..to(&env, Anthropic, "claude")
        };
        agent.switch(confirmed.clone()).unwrap();
        // They were sent to the Responses API before, with these values.
        agent.switch(to(&env, OpenaiResponses, "gpt")).unwrap();
        agent.switch(to(&env, Anthropic, "claude")).unwrap();
        // Another value is a new header.
        let mut cfg = agent.config().clone();
        cfg.extra_headers
            .insert("X-Gateway-Key".into(), "OTHER-SECRET".into());
        let dir = agent.session().dir.clone();
        drop(agent);
        let mut agent = Agent::open(&dir)
            .config(cfg)
            .barehand_home(env.home())
            .build()
            .unwrap();
        let error = agent.switch(to(&env, OpenaiResponses, "gpt")).unwrap_err();
        assert!(
            matches!(error, AgentError::HeadersNotConfirmed { .. }),
            "{error}"
        );
        assert!(!error.to_string().contains("SECRET"), "{error}");
    }

    #[tokio::test]
    async fn settings_stay_with_the_provider_they_were_made_for() {
        let env = Env::new(vec![say("a")]).await;
        std::fs::create_dir_all(env.home()).unwrap();
        let keys = [
            ("anthropic", "KEY-A"),
            ("openai", "KEY-O"),
            ("MINE", "KEY-M"),
        ];
        for (service, key) in keys {
            barehand::auth::save_api_key(&env.home(), service, key).unwrap();
        }
        let mut cfg = env.cfg();
        cfg.auth = "api_key".into();
        cfg.api_key_env = Some("MINE".into());
        cfg.model = Some("gpt-first".into());
        cfg.service_tier = Some("flex".into());
        cfg.max_output_tokens = Some(100_000);
        cfg.context_window = Some(400_000);
        cfg.request_extra.insert("model".into(), json!("gpt-extra"));
        let mut agent = with_history(&env, cfg).await;
        assert_eq!(
            env.server.requests()[0].header("authorization"),
            Some("Bearer KEY-M")
        );
        let first = serde_json::to_value(agent.config()).unwrap();

        // To the usual address: nothing is sent there in this test.
        agent
            .switch_model(Some(Anthropic), Some("claude".into()))
            .unwrap();
        let cfg = agent.config();
        assert_eq!(cfg.effective_api_base(), "https://api.anthropic.com");
        assert_eq!(cfg.effective_api_key_env(), "ANTHROPIC_API_KEY");
        assert_eq!(cfg.request_model(), "claude");
        assert_eq!((&cfg.service_tier, cfg.request_extra.len()), (&None, 0));
        assert_eq!((cfg.max_output_tokens, cfg.context_window), (None, None));

        // An address does not get a key that was named for another one, nor the provider's
        // stored key in place of one that was named and is missing.
        let error = agent
            .switch(ModelSwitch {
                api_key_env: Some("BH_TEST_UNSET_KEY".into()),
                no_key: false,
                ..to(&env, OpenaiChat, "other")
            })
            .unwrap_err();
        assert!(error.to_string().contains("BH_TEST_UNSET_KEY"), "{error}");

        // A server that needs no key gets none.
        let keyless = |port: u16| ModelSwitch {
            api_base: Some(format!("http://localhost:{port}/v1")),
            ..to(&env, OpenaiChat, "local")
        };
        let mut local = agent.config().clone();
        local.auth = "none".into();
        let mut other = env.agent(local);
        other.switch(keyless(1)).unwrap();
        assert_eq!(other.config().auth, "none");
        other.switch_model(Some(OpenaiResponses), None).unwrap();
        assert_eq!(other.config().auth, "api_key");
        other.switch(keyless(2)).unwrap();
        assert_eq!(other.config().auth, "none");

        // Back, with everything as it was.
        agent.switch_model(Some(OpenaiResponses), None).unwrap();
        assert_eq!(serde_json::to_value(agent.config()).unwrap(), first);
        // Both OpenAI APIs are at one address, but the session is not at that one.
        agent
            .switch_model(Some(OpenaiChat), Some("gpt".into()))
            .unwrap();
        assert_eq!(agent.config().effective_api_key_env(), "OPENAI_API_KEY");
        assert_eq!(
            agent.config().effective_api_base(),
            "https://api.openai.com/v1"
        );
    }

    #[tokio::test]
    async fn a_switched_session_and_its_fork_reopen_with_the_new_settings() {
        let env = Env::new(vec![
            call("c1", "true"),
            say("a"),
            say_as(Anthropic, "b"),
            say_as(Anthropic, "c"),
        ])
        .await;
        let mut agent = with_history(&env, env.cfg()).await;
        agent.switch(to(&env, Anthropic, "claude-new")).unwrap();
        let dir = agent.session().dir.clone();
        drop(agent);
        let sessions = env.root.path().join("sessions");
        let fork = barehand::Session::fork(&dir, &sessions).unwrap().dir;
        for (i, dir) in [dir, fork].iter().enumerate() {
            let mut agent = Agent::open(dir).barehand_home(env.home()).build().unwrap();
            assert!(agent.warnings().is_empty(), "{:?}", agent.warnings());
            ask(&mut agent, "go on").await;
            let body = env.server.requests()[2 + i].json();
            assert_eq!(body["model"], "claude-new");
            assert_eq!(calls_and_results(Anthropic, &body).1, [json!("c1")]);
            // The way back is still known.
            agent.switch_model(Some(OpenaiResponses), None).unwrap();
            assert_eq!(agent.config().api_base, Some(env.server.api_base()));
        }
    }

    #[tokio::test]
    async fn an_edit_in_the_old_format_is_not_adopted_after_a_switch() {
        let env = Env::new(vec![call("c1", "true"), say("a"), say_as(Anthropic, "b")]).await;
        let mut agent = with_history(&env, env.cfg()).await;
        let path = agent.session().transcript_path();
        let mut old: Value = serde_json::from_slice(&std::fs::read(&path).unwrap()).unwrap();
        agent.switch(to(&env, Anthropic, "claude")).unwrap();
        let converted = agent.items().to_vec();
        // Another program read the file before the switch and saves it now.
        old["items"].as_array_mut().unwrap().pop();
        std::fs::write(&path, old.to_string()).unwrap();

        ask(&mut agent, "go on").await;
        let body = env.server.requests()[2].json();
        assert_eq!(calls_and_results(Anthropic, &body).1, [json!("c1")]);
        assert!(body.to_string().contains("cannot be used"), "{body}");
        assert_eq!(
            agent.items()[..converted.len() - 1],
            converted[..converted.len() - 1]
        );
        // It is kept for whoever wrote it, and the history goes on being saved.
        let state = agent.session().dir.join(".state");
        let stale = |state: &Path| -> Vec<String> {
            let files = std::fs::read_dir(state).unwrap().map(|e| e.unwrap().path());
            files
                .filter(|p| p.to_string_lossy().contains("stale_edit."))
                .map(|p| std::fs::read_to_string(p).unwrap())
                .collect()
        };
        assert_eq!(stale(&state), [old.to_string()]);
        let items = agent.items().to_vec();
        let dir = agent.session().dir.clone();
        drop(agent);

        // Saved again while no agent runs.
        old["items"].as_array_mut().unwrap().pop();
        std::fs::write(&path, old.to_string()).unwrap();
        let messages = Arc::new(Mutex::new(Vec::new()));
        let seen = messages.clone();
        let mut agent = Agent::open(&dir)
            .barehand_home(env.home())
            .on_event(move |e| {
                if let AgentEvent::Recovery {
                    action: "stale_edit",
                    message,
                    ..
                } = e
                {
                    seen.lock().unwrap().push(message);
                }
            })
            .build()
            .unwrap();
        agent.start().unwrap();
        // `last_good`, which the last reply was saved in.
        let restored = agent.items();
        assert_eq!(restored, items);
        assert_eq!(
            calls_and_results(Anthropic, &json!({"messages": restored})).1,
            [json!("c1")]
        );
        assert!(stale(&state).contains(&old.to_string()));
        let messages = messages.lock().unwrap();
        assert!(
            messages.last().unwrap().contains(".state/stale_edit."),
            "{messages:?}"
        );
        // The history can be converted again.
        drop(messages);
        agent.switch(to(&env, OpenaiChat, "gpt")).unwrap();
    }

    #[tokio::test]
    async fn a_prompt_the_user_wrote_survives_a_switch() {
        let env = Env::new(vec![call("c1", "true"), say("a"), say_as(Anthropic, "b")]).await;
        let mut agent = with_history(&env, env.cfg()).await;
        let path = agent.session().dir.join("prompt.md");
        let generated = std::fs::read_to_string(&path).unwrap();
        agent.switch(to(&env, Anthropic, "claude")).unwrap();
        let rendered = std::fs::read_to_string(&path).unwrap();
        assert_ne!(rendered, generated);

        let own = format!("{rendered}Always answer in French.\n");
        std::fs::write(&path, &own).unwrap();
        agent.switch(to(&env, OpenaiChat, "gpt")).unwrap();
        agent.switch(to(&env, Anthropic, "claude")).unwrap();
        assert_eq!(std::fs::read_to_string(&path).unwrap(), own);
        ask(&mut agent, "go on").await;
        let body = env.server.requests()[2].json();
        assert!(
            body["system"]
                .to_string()
                .contains("Always answer in French."),
            "{body}"
        );
        assert!(
            body["messages"]
                .to_string()
                .contains("To view an image now"),
            "{body}"
        );

        // Text that was added on top of it does not make it a generated one.
        let dir = agent.session().dir.clone();
        drop(agent);
        let mut agent = Agent::open(&dir)
            .barehand_home(env.home())
            .prompt_override(PromptOverride::Append("ADDED".into()))
            .build()
            .unwrap();
        let own = std::fs::read_to_string(&path).unwrap();
        agent.switch(to(&env, OpenaiChat, "gpt")).unwrap();
        assert_eq!(std::fs::read_to_string(&path).unwrap(), own);
        assert!(own.contains("French") && own.contains("ADDED"), "{own}");
    }

    #[tokio::test]
    async fn an_image_only_the_old_provider_knows_stops_the_switch() {
        let env = Env::new(vec![call("c1", "true"), say("a"), say("b")]).await;
        let mut agent = with_history(&env, env.cfg()).await;
        let path = agent.session().transcript_path();
        let mut doc: Value = serde_json::from_slice(&std::fs::read(&path).unwrap()).unwrap();
        doc["items"].as_array_mut().unwrap().push(json!({
            "type": "message", "role": "user",
            "content": [{"type": "input_image", "file_id": "file-1"}],
        }));
        std::fs::write(&path, doc.to_string()).unwrap();
        for kind in [Anthropic, OpenaiChat] {
            let error = agent.switch(to(&env, kind, "m")).unwrap_err().to_string();
            assert!(error.contains("input_image"), "{error}");
            assert_eq!(agent.config().provider, OpenaiResponses);
            let now = std::fs::read_to_string(&path).unwrap();
            assert!(now.contains("file-1"), "{now}");
        }
        ask(&mut agent, "go on").await;
        assert!(
            env.server.requests()[2]
                .json()
                .to_string()
                .contains("file-1")
        );
    }

    #[tokio::test]
    async fn the_usual_address_can_be_named_explicitly() {
        let env = Env::new(vec![]).await;
        std::fs::create_dir_all(env.home()).unwrap();
        barehand::auth::save_api_key(&env.home(), "MINE", "KEY-M").unwrap();
        // Found whether or not `ANTHROPIC_API_KEY` is set.
        barehand::auth::save_api_key(&env.home(), "anthropic", "KEY-A").unwrap();
        let mut cfg = env.cfg();
        cfg.auth = "api_key".into();
        cfg.api_key_env = Some("MINE".into());
        cfg.api_base = Some("https://api.openai.com/v1/".into());
        let mut agent = env.agent(cfg);
        agent
            .switch_model(Some(OpenaiChat), Some("gpt".into()))
            .unwrap();
        assert_eq!(agent.config().effective_api_key_env(), "MINE");
        // Anthropic is somewhere else.
        agent
            .switch_model(Some(Anthropic), Some("claude".into()))
            .unwrap();
        assert_eq!(agent.config().effective_api_key_env(), "ANTHROPIC_API_KEY");
    }
}

// ----- savepoints before the expiry -----

/// A session that would be asked for a savepoint, after its first turn.
async fn idle_agent(env: &Env, mut cfg: Config) -> Agent {
    cfg.auto_savepoint = true;
    cfg.resume_fresh_tokens_with_savepoint = 0;
    // The cache of the Responses API expires at a known time only with this.
    cfg.prompt_cache_retention = Some("24h".into());
    let (_, mut agent) = run(env, cfg).await;
    agent.set_idle().unwrap();
    agent
}

#[tokio::test]
async fn an_edit_made_while_a_savepoint_is_written_is_kept() {
    use barehand::savepoint::SavepointOutcome;
    for (reply, outcome) in [
        (say("no savepoint"), SavepointOutcome::Declined),
        (empty(), SavepointOutcome::Empty),
    ] {
        let kept = outcome == SavepointOutcome::Declined;
        let slow = reply.delay(Duration::from_millis(300));
        let env = Env::new(vec![say("one"), slow, say("two")]).await;
        let mut agent = idle_agent(&env, env.cfg()).await;
        let path = agent.session().dir.join("transcript.json");
        let edit = async {
            while env.server.request_count() < 2 {
                tokio::time::sleep(Duration::from_millis(5)).await;
            }
            let mut items = disk_items(&path);
            items.push(user_text("added by hand"));
            std::fs::write(&path, json!({"items": items}).to_string()).unwrap();
        };
        let (attempt, ()) = tokio::join!(agent.check_savepoint(true), edit);
        assert_eq!(attempt.unwrap().unwrap().outcome, outcome);

        agent.submit_user_message("go on").unwrap();
        agent.run_turn(false).await.unwrap();
        assert_eq!(env.server.request_count(), 3);
        let sent = env.server.requests()[2].json()["input"].to_string();
        for (text, expected) in [
            ("added by hand", 1),
            ("go on", 1),
            (
                "the prompt cache for this session expires",
                usize::from(kept),
            ),
            // The note has these words too.
            ("no savepoint", 2 * usize::from(kept)),
        ] {
            assert_eq!(sent.matches(text).count(), expected, "{text}: {sent}");
        }
        assert_eq!(disk_items(&path), agent.items());
    }
}

#[tokio::test]
async fn a_savepoint_moves_the_cache_anchor_only_if_it_is_kept() {
    for (reply, kept) in [
        (Reply::sse("anthropic_text.sse"), true),
        (Reply::status(500, "oops"), false),
    ] {
        let first = Reply::sse("anthropic_text.sse");
        let env = Env::new(vec![first.clone(), reply, first]).await;
        let mut cfg = env.cfg();
        cfg.provider = barehand::config::ProviderKind::Anthropic;
        cfg.api_base = Some(env.server.root());
        let mut agent = idle_agent(&env, cfg).await;
        let (items, anchors) = (agent.items().to_vec(), agent.meta().cache_anchors.clone());

        agent.check_savepoint(true).await.unwrap().unwrap();
        assert_eq!(env.server.request_count(), 2);
        if kept {
            // The request ended with the note, right after the old history.
            let mut expected = anchors;
            expected.push(items.len() + 1);
            assert_eq!(agent.meta().cache_anchors, expected);
            assert!(agent.items().starts_with(&items));
            assert!(agent.items().len() > items.len() + 1);
        } else {
            assert_eq!(agent.meta().cache_anchors, anchors);
            assert_eq!(agent.items(), items);
        }
        agent.submit_user_message("go on").unwrap();
        agent.run_turn(false).await.unwrap();
        assert_eq!(env.server.request_count(), 3);
    }
}

#[tokio::test]
async fn the_cost_of_a_savepoint_is_that_of_its_own_call() {
    let env = Env::new(vec![
        say("one"),
        say("no savepoint"),
        Reply::status(500, "oops"),
    ])
    .await;
    let mut agent = idle_agent(&env, env.cfg()).await;
    let before = agent.meta().cost_usd;
    let attempt = agent.check_savepoint(true).await.unwrap().unwrap();
    let cost = attempt.cost_usd.unwrap();
    assert!(cost > 0.0);
    assert!((agent.meta().cost_usd - before - cost).abs() < 1e-12);
}

/// The rollback of a rejected edit brings back a savepoint together with its request, and
/// nothing of an attempt that was discarded.
#[tokio::test]
async fn a_rejected_edit_made_after_a_savepoint_keeps_the_savepoint() {
    use barehand::savepoint::SavepointOutcome;
    use std::os::unix::fs::PermissionsExt;
    let savepoint = "<!-- savepoint -->\ngoal: ship it";
    for (reply, saved, kept) in [
        (say(savepoint), true, true),
        (say(savepoint), false, true),
        (empty(), true, false),
    ] {
        let case = format!("saved {saved}, kept {kept}");
        let env = Env::new(vec![
            say("one"),
            reply,
            http_error(400, BAD_HISTORY),
            say("two"),
        ])
        .await;
        let mut agent = idle_agent(&env, env.cfg()).await;
        let dir = agent.session().dir.clone();
        let allow = |mode| {
            std::fs::set_permissions(&dir, std::fs::Permissions::from_mode(mode)).unwrap();
        };
        if !saved {
            // `transcript.json` cannot be replaced; the files in `.state` can.
            allow(0o555);
        }
        let attempt = agent.check_savepoint(true).await;
        allow(0o755);
        let attempt = attempt.unwrap().unwrap();
        let not_saved = matches!(attempt.outcome, SavepointOutcome::NotSaved(_));
        assert_eq!(not_saved, !saved, "{case}: {attempt:?}");

        append_bad_item(&dir);
        agent.submit_user_message("go on").unwrap();
        let out = agent.run_turn(false).await.unwrap();
        assert_eq!(out.status, SessionStatus::Done, "{case}: {}", out.text);
        assert_eq!(env.server.request_count(), 4, "{case}");
        assert!(body_json(&env, 2).contains("BADEDIT"), "{case}");
        let sent = body_json(&env, 3);
        assert!(!sent.contains("BADEDIT"), "{case}: {sent}");
        for (text, count) in [
            (
                "the prompt cache for this session expires",
                usize::from(kept),
            ),
            ("goal: ship it", usize::from(kept)),
            ("go on", 1),
        ] {
            assert_eq!(sent.matches(text).count(), count, "{case}, {text}: {sent}");
        }
        assert_eq!(disk_items(&dir.join("transcript.json")), agent.items());
    }
}

/// Every logged reason for not asking, or the outcome.
fn savepoint_checks(agent: &Agent) -> Vec<String> {
    journal(agent)
        .iter()
        .filter(|e| e["kind"] == "savepoint_check")
        .map(|e| {
            let what = e["stopped_by"].as_str().or(e["outcome"].as_str());
            what.unwrap().to_string()
        })
        .collect()
}

/// Changed thinking settings make the API write the whole history to the cache again.
#[tokio::test]
async fn no_savepoint_is_asked_for_with_other_settings_than_the_last_request() {
    use barehand::config::ProviderKind;
    for provider in [ProviderKind::OpenaiResponses, ProviderKind::Anthropic] {
        let anthropic = provider == ProviderKind::Anthropic;
        let reply = || {
            if anthropic {
                Reply::sse("anthropic_text.sse")
            } else {
                say("ok")
            }
        };
        let env = Env::new(vec![reply(), reply()]).await;
        let mut cfg = env.cfg();
        cfg.provider = provider;
        cfg.reasoning_effort = "high".into();
        if anthropic {
            cfg.api_base = Some(env.server.root());
        }
        let agent = idle_agent(&env, cfg).await;
        let (dir, cfg) = (agent.session().dir.clone(), agent.config().clone());
        drop(agent);

        let mut other = cfg.clone();
        other.reasoning_effort = "low".into();
        let mut agent = env.reopen(&dir, other);
        assert_eq!(agent.check_savepoint(true).await.unwrap(), None);
        assert_eq!(savepoint_checks(&agent), ["settings_changed"]);
        drop(agent);
        // A session from before the settings were recorded.
        let path = dir.join(".state/meta.json");
        let saved = std::fs::read(&path).unwrap();
        let mut meta: Value = serde_json::from_slice(&saved).unwrap();
        meta.as_object_mut()
            .unwrap()
            .remove("last_request_settings");
        std::fs::write(&path, meta.to_string()).unwrap();
        let mut agent = env.reopen(&dir, cfg.clone());
        assert_eq!(agent.check_savepoint(true).await.unwrap(), None);
        assert_eq!(env.server.request_count(), 1, "{provider:?}");
        drop(agent);

        std::fs::write(&path, saved).unwrap();
        let mut agent = env.reopen(&dir, cfg);
        assert!(agent.check_savepoint(true).await.unwrap().is_some());
        assert_eq!(env.server.request_count(), 2, "{provider:?}");
    }
}

/// Otherwise the session would pass for a small one, and be resent in full once the cache is cold.
#[tokio::test]
async fn a_savepoint_without_usage_keeps_the_context_size() {
    let no_usage = sse(
        "response.completed",
        json!({"id": "r", "status": "completed", "model": "gpt-5.4",
               "output": [message("<!-- savepoint -->\ngoal")]}),
    );
    let env = Env::new(vec![say("one"), no_usage]).await;
    let mut agent = idle_agent(&env, env.cfg()).await;
    let before = agent.meta().last_context_tokens;
    assert_eq!(before, 100);
    let attempt = agent.check_savepoint(true).await.unwrap().unwrap();
    assert_eq!(attempt.cost_usd, None);
    let meta = disk_meta(&agent.session().dir);
    assert!(meta["last_context_tokens"].as_u64().unwrap() >= before);
    // What is not known is still not claimed to be.
    assert_eq!(meta["usage_complete"], false);
    assert_eq!(meta["cost_known"], false);
    assert_eq!(meta["input_tokens"], before);
}

/// The links of a chain lead to the session that counts what all of them have cost.
#[tokio::test]
async fn a_savepoint_respects_what_the_rest_of_the_chain_has_spent() {
    let env = Env::new(vec![say("one"), say("other"), say("no savepoint")]).await;
    let mut cfg = env.cfg();
    cfg.max_cost_usd = Some(5.0);
    let (_, holder) = run(&env, cfg.clone()).await;
    let holder_dir = holder.session().dir.clone();
    drop(holder);
    let mut meta = disk_meta(&holder_dir);
    meta["cost_usd"] = json!(6.0);
    std::fs::write(holder_dir.join(".state/meta.json"), meta.to_string()).unwrap();

    let mut agent = idle_agent(&env, cfg).await;
    let link = agent.session().dir.join("session.json");
    let session = json!({"counted_in": holder_dir.file_name().unwrap().to_str().unwrap()});
    std::fs::write(&link, session.to_string()).unwrap();
    assert_eq!(agent.check_savepoint(true).await.unwrap(), None);
    assert_eq!(savepoint_checks(&agent), ["cost_cap"]);
    assert_eq!(env.server.request_count(), 2);
    assert!(agent.meta().chain_cost_usd() >= 6.0);
}

/// The one request of a savepoint must not be spent on finding out again what the API rejects.
#[tokio::test]
async fn a_reopened_chat_session_remembers_that_stream_options_are_rejected() {
    let reject = http_error(400, "Unknown: stream_options");
    let env = Env::new(vec![reject, Reply::sse("chat_text.sse")]).await;
    let mut cfg = env.cfg();
    cfg.provider = barehand::config::ProviderKind::OpenaiChat;
    cfg.model = Some("m".into());
    let agent = idle_agent(&env, cfg).await;
    assert_eq!(env.server.request_count(), 2);
    let (dir, cfg) = (agent.session().dir.clone(), agent.config().clone());
    drop(agent);
    let mut agent = env.reopen(&dir, cfg);
    let attempt = agent.check_savepoint(true).await.unwrap();
    assert!(attempt.is_some(), "{:?}", savepoint_checks(&agent));
    let sent = |n: usize| env.server.requests()[n].json();
    assert_eq!(env.server.request_count(), 3);
    assert!(sent(0).get("stream_options").is_some());
    assert!(sent(2).get("stream_options").is_none());
    assert_eq!(savepoint_checks(&agent), ["declined"]);
}
