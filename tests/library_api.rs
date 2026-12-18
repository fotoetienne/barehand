//! External-consumer smoke test: drives the library through the top-level `barehand`
//! facade only, so it must build and pass with `--no-default-features` (no `clap`, no
//! `src/main.rs`).
//!
//! `cargo test --test library_api --no-default-features`

#[path = "support/mock_server.rs"]
mod mock_server;

use std::sync::{Arc, Mutex};

use barehand::{
    Agent, AgentBuilder, AnyProvider, Config, ModelError, SessionLock, SessionStatus, StreamEvent,
};
use mock_server::{MockServer, Reply};
use serde_json::{Value, json};
use tempfile::TempDir;

fn say(text: &str, input: u64, cached: u64) -> Reply {
    let item = json!({"type": "message", "role": "assistant", "status": "completed",
                      "content": [{"type": "output_text", "text": text}]});
    let response = json!({
        "id": "r", "status": "completed", "model": "gpt-5.4", "output": [item],
        "usage": {
            "input_tokens": input,
            "input_tokens_details": {"cached_tokens": cached},
            "output_tokens": 10,
            "output_tokens_details": {"reasoning_tokens": 0},
        },
    });
    let delta = json!({"type": "response.output_text.delta", "output_index": 0,
                       "item_id": "m", "content_index": 0, "delta": text});
    let done = json!({"type": "response.completed", "response": response});
    Reply::sse_bytes(
        format!(
            "event: response.output_text.delta\ndata: {delta}\n\n\
             event: response.completed\ndata: {done}\n\n"
        )
        .as_bytes(),
    )
}

fn assistant_count(items: &[Value]) -> usize {
    items.iter().filter(|i| i["role"] == "assistant").count()
}

fn cfg(root: &TempDir, server: &MockServer) -> Config {
    let mut c = Config::defaults(false);
    c.api_base = Some(server.api_base());
    c.auth = "none".into();
    c.workdir = root.path().join("work");
    std::fs::create_dir_all(&c.workdir).unwrap();
    c.request_max_retries = 0;
    c.stream_max_retries = 0;
    c.unbounded_connection_retries = false;
    c
}

fn builder(root: &TempDir, server: &MockServer) -> AgentBuilder {
    Agent::create(root.path().join("sessions"), cfg(root, server))
        .barehand_home(root.path().join("home"))
}

#[tokio::test]
async fn multi_turn_session_streams_events_and_reports_meta() {
    let root = TempDir::new().unwrap();
    let server = MockServer::start(vec![say("first", 100, 0), say("second", 150, 90)]).await;
    let events: Arc<Mutex<Vec<StreamEvent>>> = Arc::default();
    let sink = Arc::clone(&events);

    let mut agent = builder(&root, &server)
        .task("hello")
        .on_stream(move |e| sink.lock().unwrap().push(e))
        .build()
        .unwrap();

    let first = agent.run_headless().await.unwrap();
    assert_eq!(first.status, SessionStatus::Done);
    assert_eq!(first.exit_code, 0);
    assert_eq!(first.summary, "first");

    agent.queue_user_message("and again");
    let second = agent.run_turn(false).await.unwrap();
    assert_eq!(second.text, "second");

    let meta = agent.meta();
    assert_eq!(meta.model_calls, 2);
    assert_eq!(meta.input_tokens, 250);
    assert_eq!(meta.cached_tokens, 90);
    assert_eq!(meta.last_cached_tokens, 90);
    assert_eq!(server.request_count(), 2);

    let events = events.lock().unwrap();
    let text: String = events
        .iter()
        .filter_map(|e| match e {
            StreamEvent::TextDelta(t) => Some(t.as_str()),
            _ => None,
        })
        .collect();
    assert_eq!(text, "firstsecond");
    assert_eq!(
        events
            .iter()
            .filter(|e| matches!(e, StreamEvent::Completed))
            .count(),
        2
    );

    // Both prompts and both replies are in the transcript (the harness may add notes).
    let flat = serde_json::to_string(agent.items()).unwrap();
    assert!(
        flat.contains("hello") && flat.contains("and again"),
        "{flat}"
    );
    assert_eq!(assistant_count(agent.items()), 2);
}

#[tokio::test]
async fn a_session_can_be_reopened_and_continued() {
    let root = TempDir::new().unwrap();
    let server = MockServer::start(vec![say("one", 10, 0), say("two", 20, 0)]).await;

    let mut agent = builder(&root, &server).task("start").build().unwrap();
    agent.run_headless().await.unwrap();
    let dir = agent.session().dir.clone();
    drop(agent);

    // The lock is released on drop, so the session reopens and continues.
    let mut agent = Agent::open(&dir)
        .barehand_home(root.path().join("home"))
        .config(cfg(&root, &server))
        .build()
        .unwrap();
    assert_eq!(agent.session().dir, dir);
    agent.start().unwrap();
    assert_eq!(assistant_count(agent.items()), 1);
    agent.queue_user_message("continue");
    let out = agent.run_turn(false).await.unwrap();
    assert_eq!(out.text, "two");
    assert_eq!(assistant_count(agent.items()), 2);
}

#[tokio::test]
async fn a_second_holder_cannot_take_the_session_lock() {
    let root = TempDir::new().unwrap();
    let server = MockServer::start(vec![say("x", 1, 0)]).await;
    let agent = builder(&root, &server).task("t").build().unwrap();
    assert!(SessionLock::acquire(&agent.session().dir).is_err());
}

#[tokio::test]
async fn model_errors_surface_as_a_failed_session_not_a_panic() {
    let root = TempDir::new().unwrap();
    let server = MockServer::start(vec![Reply::status(
        401,
        r#"{"error":{"message":"bad key"}}"#,
    )])
    .await;
    let mut agent = builder(&root, &server).task("hi").build().unwrap();
    let out = agent.run_headless().await.unwrap();
    assert_ne!(out.status, SessionStatus::Done);
    assert_ne!(out.exit_code, 0);
    // `ModelError` is part of the facade; the type must be nameable by consumers.
    assert!(ModelError::cancelled().is_cancelled());
    let _: Option<AnyProvider> = None;
}
