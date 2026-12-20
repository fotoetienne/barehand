//! Phase 6: the library as an external consumer sees it.
//!
//! Run with `cargo test --test library_api --no-default-features`: no `clap`, no binary.
//! Only names re-exported at the top of the `barehand` crate are used, so a change to that
//! facade that breaks embedders breaks this file.

#[path = "support/mock_server.rs"]
mod mock_server;

use std::path::Path;
use std::sync::{Arc, Mutex};

use barehand::{
    Agent, AgentBuilder, AnyProvider, Config, ModelError, Session, SessionLock, SessionStatus,
    StreamEvent,
};
use mock_server::{MockServer, Reply};
use serde_json::{Value, json};
use tempfile::TempDir;

type Events = Arc<Mutex<Vec<StreamEvent>>>;

/// A configuration for the mock server, built from JSON so that it needs no other type.
fn config(provider: &str, api_base: &str, workdir: &Path) -> Config {
    let raw = json!({
        "provider": provider,
        "api_base": api_base,
        "auth": "none",
        "workdir": workdir,
        "request_max_retries": 0,
        "stream_max_retries": 0,
        "unbounded_connection_retries": false,
    });
    Config::from_json_overlay(&raw.to_string(), true).unwrap()
}

/// Finishes `builder` as an interactive agent that records its stream.
fn build(builder: AgentBuilder, home: &Path) -> (Agent, Events) {
    let events = Events::default();
    let sink = events.clone();
    let agent = builder
        .barehand_home(home)
        .interactive(true)
        .on_stream(move |ev| sink.lock().unwrap().push(ev))
        .build()
        .unwrap();
    (agent, events)
}

async fn say(agent: &mut Agent, text: &str) -> String {
    agent.submit_user_message(text).unwrap();
    let outcome = agent.run_turn(true).await.unwrap();
    assert_eq!(outcome.status, SessionStatus::Replied, "{}", outcome.text);
    outcome.text
}

fn take(events: &Events) -> Vec<StreamEvent> {
    std::mem::take(&mut *events.lock().unwrap())
}

fn text(s: &str) -> StreamEvent {
    StreamEvent::TextDelta(s.into())
}

fn reasoning(s: &str) -> StreamEvent {
    StreamEvent::ReasoningDelta(s.into())
}

#[tokio::test]
async fn creates_drives_and_reopens_a_session() {
    let root = TempDir::new().unwrap();
    let (home, work) = (root.path().join("home"), root.path().join("work"));
    std::fs::create_dir_all(&work).unwrap();
    let server = MockServer::start(vec![
        Reply::sse("responses_function_calls.sse"),
        Reply::sse("responses_text.sse"),
        Reply::sse("responses_reasoning.sse"),
        Reply::sse("responses_text.sse"),
    ])
    .await;

    let cfg = config("openai-responses", &server.api_base(), &work);
    let (mut agent, events) = build(Agent::create(root.path().join("sessions"), cfg), &home);

    // First user turn: a batch of tool calls, then the reply.
    assert_eq!(say(&mut agent, "list the files").await, "Hello, world!");
    assert_eq!(
        take(&events),
        [
            StreamEvent::Completed,
            text("Hello, "),
            text("world!"),
            StreamEvent::Completed,
        ]
    );

    // Second user turn, with reasoning.
    assert_eq!(say(&mut agent, "now greet me").await, "Hi there.");
    assert_eq!(
        take(&events),
        [
            reasoning("Thinking about "),
            reasoning("greeting."),
            StreamEvent::ReasoningPartDone,
            text("Hi there."),
            StreamEvent::Completed,
        ]
    );

    // Each fixture reports 120 input (64 cached) and 30 output (12 reasoning) tokens.
    let meta = agent.meta();
    assert_eq!(meta.status, SessionStatus::Replied);
    assert_eq!((meta.turn, meta.model_calls, meta.bash_calls), (3, 3, 2));
    assert_eq!((meta.input_tokens, meta.cached_tokens), (360, 192));
    assert_eq!((meta.output_tokens, meta.reasoning_tokens), (90, 36));
    assert!(meta.usage_is_complete());

    // The agent holds the session lock for as long as it lives.
    let session: Session = agent.session().clone();
    assert_eq!(session.meta.session_id, session.session_id.as_str());
    assert!(SessionLock::acquire(&session.dir).is_err());
    let items = agent.items().to_vec();
    drop(agent);
    drop(SessionLock::acquire(&session.dir).unwrap());

    // Reopened from disk alone, the session goes on where it stopped.
    let (mut agent, events) = build(Agent::open(&session.dir), &home);
    agent.start().unwrap();
    assert_eq!(agent.items(), items);
    assert_eq!(say(&mut agent, "once more").await, "Hello, world!");
    assert_eq!(take(&events).last(), Some(&StreamEvent::Completed));
    assert_eq!(agent.session().session_id, session.session_id);
    assert_eq!(agent.meta().cache_key, session.meta.cache_key);
    assert_eq!((agent.meta().turn, agent.meta().model_calls), (4, 4));

    // The last request carries the history: both user turns, tool results, and reasoning.
    let requests = server.requests();
    assert_eq!(requests.len(), 4);
    let input = requests[3].json()["input"].to_string();
    for part in [
        "list the files",
        "function_call_output",
        "now greet me",
        "gAAAAAB_synthetic_encrypted_blob==",
        "once more",
    ] {
        assert!(input.contains(part), "missing {part}: {input}");
    }
}

#[tokio::test]
async fn every_provider_is_reachable_through_the_configuration() {
    for (provider, fixture) in [
        ("openai-responses", "responses_text.sse"),
        ("anthropic", "anthropic_text.sse"),
        ("openai-chat", "chat_text.sse"),
    ] {
        let root = TempDir::new().unwrap();
        let server = MockServer::start(vec![Reply::sse(fixture)]).await;
        let api_base = match provider {
            "anthropic" => server.root(),
            _ => server.api_base(),
        };
        let cfg = config(provider, &api_base, root.path());
        let sessions = root.path().join("sessions");
        let (mut agent, events) = build(Agent::create(sessions, cfg), &root.path().join("home"));
        for message in ["hello", "hello again"] {
            let reply = say(&mut agent, message).await;
            let events = take(&events);
            let streamed: String = events
                .iter()
                .filter_map(|ev| match ev {
                    StreamEvent::TextDelta(t) => Some(t.as_str()),
                    _ => None,
                })
                .collect();
            assert!(!reply.is_empty(), "{provider}");
            assert_eq!(streamed, reply, "{provider}");
            assert_eq!(events.last(), Some(&StreamEvent::Completed), "{provider}");
        }
        assert_eq!(agent.meta().model_calls, 2, "{provider}");
        let last: Value = server.requests()[1].json();
        assert!(last.to_string().contains("hello again"), "{provider}");
    }
}

#[tokio::test]
async fn a_rejected_request_ends_the_turn_as_an_error() {
    let root = TempDir::new().unwrap();
    let server = MockServer::start(vec![Reply::status(400, "bad request")]).await;
    let cfg = config("openai-responses", &server.api_base(), root.path());
    let sessions = root.path().join("sessions");
    let (mut agent, _events) = build(Agent::create(sessions, cfg), &root.path().join("home"));
    agent.submit_user_message("hello").unwrap();
    let outcome = agent.run_turn(true).await.unwrap();
    assert_eq!(outcome.status, SessionStatus::Error);
    assert!(outcome.text.contains("bad request"), "{}", outcome.text);
    assert_eq!(agent.meta().status, SessionStatus::Error);
}

/// The types an embedder needs to name to supply a provider or inspect its errors.
#[test]
fn provider_types_are_nameable() {
    let _: fn(AgentBuilder, AnyProvider) -> AgentBuilder = AgentBuilder::provider;
    assert!(ModelError::cancelled().is_cancelled());
}
