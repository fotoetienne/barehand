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
    Agent, AgentBuilder, AgentEvent, AnyProvider, Config, ModelError, Session, SessionLock,
    SessionStatus, StreamEvent, UserMessage,
};
use base64::Engine;
use base64::engine::general_purpose::STANDARD;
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

/// The start of a PNG file, different for each `tag`.
fn png(tag: u8) -> Vec<u8> {
    let mut bytes = b"\x89PNG\r\n\x1a\n\0\0\0\rIHDR\0\0\0\x01\0\0\0\x01\x08\x06\0\0\0".to_vec();
    bytes.push(tag);
    bytes
}

/// The `images` of each `user` line in the journal.
fn journaled_images(session: &Session) -> Vec<Value> {
    let journal = std::fs::read_to_string(session.dir.join("log/journal.jsonl")).unwrap();
    let lines = journal
        .lines()
        .map(|l| serde_json::from_str::<Value>(l).unwrap());
    lines
        .filter(|l| l["kind"] == "user")
        .map(|l| l["images"].clone())
        .collect()
}

#[tokio::test]
async fn images_reach_every_provider_from_every_kind_of_message() {
    for (provider, text, tool, as_sent) in [
        (
            "openai-responses",
            "responses_text.sse",
            "responses_function_calls.sse",
            r#""image_url":"data:image/png;base64,"#,
        ),
        (
            "anthropic",
            "anthropic_text.sse",
            "anthropic_tool_use.sse",
            r#""data":""#,
        ),
        (
            "openai-chat",
            "chat_text.sse",
            "chat_tool_calls.sse",
            r#""image_url":{"url":"data:image/png;base64,"#,
        ),
    ] {
        let root = TempDir::new().unwrap();
        let server = MockServer::start([text, text, tool, text, text].map(Reply::sse).into()).await;
        let api_base = match provider {
            "anthropic" => server.root(),
            _ => server.api_base(),
        };
        let cfg = config(provider, &api_base, root.path());
        let home = root.path().join("home");
        let queued = Arc::new(Mutex::new(
            None::<(barehand::agent::MessageQueue, UserMessage)>,
        ));
        let from_stream = queued.clone();
        let mut agent = Agent::create(root.path().join("sessions"), cfg)
            .barehand_home(&home)
            .interactive(true)
            .on_stream(move |_| {
                if let Some((queue, message)) = from_stream.lock().unwrap().take() {
                    queue.push(message);
                }
            })
            .build()
            .unwrap();
        // The file is gone before the message is submitted.
        let attach = |agent: &Agent, text: &str, tag: u8| {
            let path = root.path().join("shot.png");
            std::fs::write(&path, png(tag)).unwrap();
            let message = agent.image_reader().message(text, ["shot.png"]).unwrap();
            std::fs::remove_file(path).unwrap();
            message
        };
        let sent = |request: usize, tag: u8| {
            let body = server.requests()[request].json().to_string();
            let image = format!("{as_sent}{}", STANDARD.encode(png(tag)));
            assert!(body.contains(&image), "{provider} {request} {tag}: {body}");
        };

        let first = attach(&agent, "the first", 1);
        agent.submit_message(first).unwrap();
        agent.run_turn(true).await.unwrap();
        sent(0, 1);
        // An image needs no text.
        let later = attach(&agent, "", 2);
        agent.submit_message(later).unwrap();
        agent.run_turn(true).await.unwrap();
        sent(1, 2);
        // The next request of a running turn has a queued one.
        *queued.lock().unwrap() = Some((agent.message_queue(), attach(&agent, "third", 3)));
        say(&mut agent, "run it").await;
        assert_eq!(server.request_count(), 4, "{provider}");
        sent(3, 3);

        let session = agent.session().clone();
        assert_eq!(journaled_images(&session), [1, 1, 0, 1], "{provider}");
        drop(agent);
        // The session still has them all.
        let (mut agent, _) = build(Agent::open(&session.dir), &home);
        say(&mut agent, "again").await;
        for tag in 1..=3 {
            sent(4, tag);
        }
    }
}

/// A caller of the queue cannot be told, so an event says it.
#[tokio::test]
async fn a_queued_image_that_cannot_be_stored_is_reported() {
    let root = TempDir::new().unwrap();
    let server = MockServer::start(vec![
        Reply::sse("responses_text.sse"),
        Reply::sse("responses_text.sse"),
    ])
    .await;
    std::fs::write(root.path().join("shot.png"), png(1)).unwrap();
    let cfg = config("openai-responses", &server.api_base(), root.path());
    let reports = Arc::new(Mutex::new(Vec::new()));
    let seen = reports.clone();
    let mut agent = Agent::create(root.path().join("sessions"), cfg)
        .barehand_home(root.path().join("home"))
        .interactive(true)
        .on_event(move |ev| {
            if let AgentEvent::Recovery {
                action, message, ..
            } = ev
            {
                seen.lock().unwrap().push((action, message));
            }
        })
        .build()
        .unwrap();
    say(&mut agent, "hello").await;
    let message = agent.image_reader().message("look", ["shot.png"]).unwrap();
    // Nothing can be stored in what is no directory.
    let images_dir = agent.session().images_dir();
    std::fs::remove_dir(&images_dir).unwrap();
    std::fs::write(&images_dir, "").unwrap();
    // A message that is submitted is refused instead.
    let e = agent.submit_message(message.clone()).unwrap_err();
    assert!(e.to_string().contains("cannot attach shot.png"), "{e}");
    // So is one that is stored before it is queued.
    let e = agent.image_reader().store(&message).unwrap_err();
    assert!(e.to_string().contains("cannot attach shot.png"), "{e}");
    agent.message_queue().push(message);
    agent.run_turn(true).await.unwrap();
    let reports = reports.lock().unwrap();
    assert_eq!(reports.len(), 1, "{reports:?}");
    assert_eq!(reports[0].0, "image_not_stored");
    assert!(
        reports[0].1.starts_with("shot.png is not sent"),
        "{reports:?}"
    );
    let request = server.requests()[1].json().to_string();
    assert!(request.contains("image not sent") && request.contains("look"));
    assert_eq!(journaled_images(agent.session()), [0, 0]);
}

#[tokio::test]
async fn an_image_that_cannot_be_sent_is_refused_before_anything_happens() {
    let root = TempDir::new().unwrap();
    for (provider, limit) in [
        ("anthropic", 5 * 1024 * 1024 / 4 * 3),
        ("openai-responses", 20 * 1024 * 1024),
    ] {
        let cfg = config(provider, "http://127.0.0.1:9", root.path());
        let sessions = root.path().join("sessions");
        let (agent, _) = build(Agent::create(sessions, cfg), &root.path().join("home"));
        let mut large = png(0);
        large.resize(limit + 1, 0);
        std::fs::write(root.path().join("large.png"), &large).unwrap();
        std::fs::write(root.path().join("text.png"), "text").unwrap();
        std::fs::write(root.path().join("ok.png"), png(0)).unwrap();
        std::fs::write(root.path().join("cut.png"), &png(0)[..20]).unwrap();
        let mut wide = png(0);
        wide[16..20].copy_from_slice(&8001u32.to_be_bytes());
        std::fs::write(root.path().join("wide.png"), &wide).unwrap();
        let wide = agent.image_reader().read("wide.png");
        if provider == "anthropic" {
            let e = wide.unwrap_err().to_string();
            assert!(
                e.contains("8001x1 pixels, over the limit of 8000x8000"),
                "{e}"
            );
        } else {
            assert!(wide.is_ok());
        }
        for (path, why) in [
            ("missing.png", "cannot read missing.png"),
            (
                "text.png",
                "text.png is not a PNG, JPEG, GIF, or WEBP image",
            ),
            ("large.png", "byte limit (`image_max_bytes`)"),
            (".", "not a regular file"),
            ("cut.png", "cut.png: the image is damaged"),
        ] {
            let e = agent.image_reader().message("look", ["ok.png", path]);
            let e = e.unwrap_err().to_string();
            assert!(e.contains(why) && e.contains(path), "{e}");
        }
        assert!(agent.items().is_empty());
        assert_eq!(
            std::fs::read_dir(agent.session().images_dir())
                .unwrap()
                .count(),
            0
        );
        large.pop();
        std::fs::write(root.path().join("large.png"), &large).unwrap();
        assert!(agent.image_reader().read("large.png").is_ok(), "{provider}");
    }
}

/// An image can be read before the session gets a provider that takes less.
#[tokio::test]
async fn an_image_read_for_another_provider_is_checked_again() {
    let root = TempDir::new().unwrap();
    let server = MockServer::start(vec![
        Reply::sse("anthropic_text.sse"),
        Reply::sse("anthropic_text.sse"),
    ])
    .await;
    let mut large = png(0);
    large.resize(6 * 1024 * 1024, 0);
    std::fs::write(root.path().join("large.png"), &large).unwrap();
    let agent = |provider: &str| {
        let cfg = config(provider, &server.root(), root.path());
        let sessions = root.path().join("sessions");
        build(Agent::create(sessions, cfg), &root.path().join("home")).0
    };
    let reader = agent("openai-responses").image_reader();
    let message = reader.message("look", ["large.png"]).unwrap();
    let mut agent = agent("anthropic");
    let e = agent.submit_message(message.clone()).unwrap_err();
    assert!(e.to_string().contains("byte limit"), "{e}");
    assert!(agent.items().is_empty());
    say(&mut agent, "hello").await;
    // The queue cannot refuse it. The count says that it was left out.
    agent.message_queue().push(message);
    agent.run_turn(true).await.unwrap();
    assert_eq!(journaled_images(agent.session()), [0, 0]);
}

/// Every kind of text that these calls took before messages could have images.
#[test]
fn text_only_calls_take_what_they_took() {
    fn queue_both(agent: &mut Agent, text: impl Into<String> + Clone) {
        agent.queue_user_message(text.clone());
        agent.message_queue().push(text);
    }
    let root = TempDir::new().unwrap();
    let cfg = config("openai-responses", "http://127.0.0.1:9", root.path());
    let sessions = root.path().join("sessions");
    let (mut agent, _) = build(Agent::create(sessions, cfg), &root.path().join("home"));
    let owned = String::from("a");
    queue_both(&mut agent, "a");
    queue_both(&mut agent, &owned);
    queue_both(&mut agent, std::borrow::Cow::Borrowed("a"));
    queue_both(&mut agent, Box::<str>::from("a"));
    queue_both(&mut agent, 'a');
    assert_eq!(agent.message_queue().len(), 10);
    let borrowed: &&str = &"a";
    agent.submit_user_message(borrowed).unwrap();
    agent.submit_user_message(&owned).unwrap();
    let _: fn(&mut Agent, &str) -> Result<(), barehand::agent::AgentError> =
        Agent::submit_user_message;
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
