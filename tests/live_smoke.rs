//! Phase 6: smoke tests against the real provider APIs. They cost money, so they are ignored
//! and also need `BAREHAND_LIVE_TESTS=1`:
//!
//! ```sh
//! BAREHAND_LIVE_TESTS=1 cargo test --test live_smoke -- --ignored --nocapture
//! ```
//!
//! A provider whose API key variable is unset is skipped with a message, unless its
//! configuration (below) has `"auth": "none"`, for a local server without keys.
//!
//! `BAREHAND_LIVE_RESPONSES_CONFIG`, `BAREHAND_LIVE_ANTHROPIC_CONFIG`, and
//! `BAREHAND_LIVE_CHAT_CONFIG` each take a JSON object in the `config.json` format, to test
//! another model or host.
//!
//! Claude on Vertex AI needs a Google Cloud project, and Google credentials: those that
//! `gcloud auth application-default login` writes, or `GOOGLE_APPLICATION_CREDENTIALS`. Without
//! `BAREHAND_LIVE_VERTEX_CONFIG` it is skipped:
//!
//! ```sh
//! BAREHAND_LIVE_VERTEX_CONFIG='{"vertex": {"project": "<ID>", "location": "global"},
//!   "model": "claude-sonnet-5-5"}'
//! ```
//!
//! The default Chat Completions run has no reasoning to check: with tools, `barehand` sends
//! `reasoning_effort: "none"` from GPT-5.4 on, so "0 reasoning" in its summary is expected, and
//! OpenAI does not return the reasoning of older models there. The round trip is checked when a
//! host that `barehand` sends reasoning back to by default (OpenRouter, DeepSeek, Kimi, GLM)
//! returns some. With `send_reasoning` on, the host must return some:
//!
//! ```sh
//! BAREHAND_LIVE_CHAT_CONFIG='{"api_base": "https://openrouter.ai/api/v1",
//!   "api_key_env": "OPENROUTER_API_KEY", "model": "<vendor>/<model>",
//!   "send_reasoning": true}'
//! ```

use std::path::Path;
use std::sync::{Arc, Mutex};
use std::time::Duration;

use barehand::cache_entries::{accepted_calls, live_entries};
use barehand::calltrace::{TraceReader, default_trace_dir};
use barehand::config::{GOOGLE_ADC, ProviderKind, ShellEnvironmentPolicy};
use barehand::{Agent, AgentEvent, Config, SessionStatus};
use base64::Engine;
use base64::engine::general_purpose::STANDARD;
use serde_json::{Value, json};
use tempfile::TempDir;

/// Only in a file, so a reply that holds it proves that the tool result came back.
const MARKER: &str = "maple-4271-quartz";
/// 128x128, left half pure blue, right half pure yellow.
const SWATCH_PNG: &str = "iVBORw0KGgoAAAANSUhEUgAAAIAAAACACAIAAABMXPacAAAA9ElEQVR42u3RAQkAMBADsfNvurOxh0AcpNppW6clQIAAAQIECBAgQIAAAQIECBAgQIAAAQIECBAgQIAAAQIECBAgQIAAAQIECBAgQIAAAQIECBAgQIAAAQIECBAgQIAAAQIECBAgQIAAAQIECBAgQIAAAQIECBAgQIAAAQIECBAgQIAAAQIECBAgQIAAAQIECBAgQIAAAQIECBAgQIAAAQIECBAgQIAAAQIECBAgQIAAAQIECBAgQIAAAQIECBAgQIAAAQIECBAgQIAAAQIECBAgQIAAAQIECBAgQIAAAQIECBAgQIAAAQIECBAgQIAAAQJ+8AB3YaWSrZyplAAAAABJRU5ErkJggg==";
/// The name of the test of Claude on Vertex AI.
const VERTEX: &str = "VERTEX";
const MIN_PADDING_TOKENS: usize = 4_500;
const TURN_TIMEOUT: Duration = Duration::from_secs(300);

/// The same text on every run, above every provider's minimum cacheable prefix. A word is at
/// least one token, so it has more tokens than words.
fn padding() -> String {
    let mut out = String::from("<reference>\n");
    for n in 0..400 {
        out.push_str(&format!(
            "Entry {n}: shelf {} holds {} boxes of archived survey maps for later review.\n",
            n % 17,
            n * 7 % 101,
        ));
    }
    out.push_str("</reference>");
    out
}

fn provider_name(provider: ProviderKind) -> &'static str {
    match provider {
        ProviderKind::OpenaiResponses => "RESPONSES",
        ProviderKind::Anthropic => "ANTHROPIC",
        ProviderKind::OpenaiChat => "CHAT",
    }
}

/// The configuration to test `provider` with, or `None` (with a message) to skip it.
fn live_config(provider: ProviderKind) -> Option<Config> {
    live_config_named(provider_name(provider), provider)
}

/// The same with the configuration in `BAREHAND_LIVE_<name>_CONFIG`.
fn live_config_named(name: &str, provider: ProviderKind) -> Option<Config> {
    if std::env::var("BAREHAND_LIVE_TESTS").as_deref() != Ok("1") {
        eprintln!("skipping {name}: BAREHAND_LIVE_TESTS is not 1");
        return None;
    }
    let var = format!("BAREHAND_LIVE_{name}_CONFIG");
    let overlay = std::env::var(&var).unwrap_or_else(|_| "{}".into());
    let mut cfg =
        Config::from_json_overlay(&overlay, true).unwrap_or_else(|e| panic!("{var}: {e}"));
    cfg.provider = provider;
    let key = cfg.effective_api_key_env();
    if name == VERTEX {
        cfg.auth = GOOGLE_ADC.into();
        if cfg.vertex.project.is_none() {
            eprintln!("skipping {name}: {var} has no project");
            return None;
        }
    } else if cfg.auth != "none" && std::env::var(key).map_or(true, |v| v.trim().is_empty()) {
        eprintln!("skipping {name}: {key} is not set");
        return None;
    }
    // Fail instead of running on.
    cfg.max_turns = Some(8);
    cfg.unbounded_connection_retries = false;
    cfg.retry_budget_s = Some(60.0);
    // The default policy of a configured shell keeps the API keys out of it.
    cfg.shell_environment_policy = Some(ShellEnvironmentPolicy::default());
    Some(cfg)
}

/// Whether Chat reasoning should go back to the provider when `send_reasoning` is unset. Written
/// out here, not taken from the provider, so that a change there is noticed.
fn chat_replays_by_default(cfg: &Config) -> bool {
    let (base, model) = (
        cfg.effective_api_base().to_lowercase(),
        cfg.request_model().to_lowercase(),
    );
    [
        "openrouter.ai",
        "deepseek.com",
        "moonshot.ai",
        "moonshot.cn",
        "z.ai",
        "bigmodel.cn",
    ]
    .iter()
    .any(|host| base.contains(&format!("/{host}")) || base.contains(&format!(".{host}")))
        || ["deepseek", "kimi", "glm"]
            .iter()
            .any(|family| model.contains(family))
}

/// The opaque or literal reasoning payloads in `items`, as the provider must get them back.
fn reasoning_payloads(provider: ProviderKind, items: &[Value]) -> Vec<String> {
    let mut found = Vec::new();
    let mut add = |v: &Value| {
        if let Some(s) = v.as_str().filter(|s| !s.is_empty()) {
            found.push(s.to_string());
        }
    };
    for item in items {
        match provider {
            ProviderKind::OpenaiResponses if item["type"] == "reasoning" => {
                add(&item["encrypted_content"]);
            }
            ProviderKind::OpenaiResponses => {}
            ProviderKind::Anthropic => {
                for block in item["content"].as_array().into_iter().flatten() {
                    match block["type"].as_str() {
                        Some("thinking") => add(&block["signature"]),
                        Some("redacted_thinking") => add(&block["data"]),
                        _ => {}
                    }
                }
            }
            ProviderKind::OpenaiChat => {
                add(&item["reasoning_content"]);
                add(&item["reasoning"]);
                for detail in item["reasoning_details"].as_array().into_iter().flatten() {
                    for key in ["text", "summary", "data", "signature"] {
                        add(&detail[key]);
                    }
                }
            }
        }
    }
    found
}

/// Whether any string inside `value` satisfies `test`.
fn any_string(value: &Value, test: &dyn Fn(&str) -> bool) -> bool {
    match value {
        Value::String(s) => test(s),
        Value::Array(a) => a.iter().any(|v| any_string(v, test)),
        Value::Object(o) => o.values().any(|v| any_string(v, test)),
        _ => false,
    }
}

/// Adds a `path` image to `transcript.json`, the way the system prompt tells the model to.
fn append_image(transcript: &Path, image: &str) {
    let mut doc: Value = serde_json::from_slice(&std::fs::read(transcript).unwrap()).unwrap();
    doc["items"].as_array_mut().unwrap().push(json!({
        "role": "user",
        "content": [{"type": "image", "path": image}],
    }));
    std::fs::write(transcript, serde_json::to_vec_pretty(&doc).unwrap()).unwrap();
}

struct Live {
    agent: Agent,
    events: Arc<Mutex<Vec<AgentEvent>>>,
}

impl Live {
    /// Runs one user turn, checks that its reply was streamed, and returns it with the events.
    async fn say(&mut self, text: &str) -> (String, Vec<AgentEvent>) {
        self.agent.submit_user_message(text).unwrap();
        let outcome = tokio::time::timeout(TURN_TIMEOUT, self.agent.run_turn(true))
            .await
            .expect("the turn timed out")
            .unwrap();
        assert_eq!(outcome.status, SessionStatus::Replied, "{}", outcome.text);
        let events = std::mem::take(&mut *self.events.lock().unwrap());
        let last_turn = self.agent.meta().turn;
        let mut streamed = String::new();
        let mut completed = false;
        for event in &events {
            match event {
                AgentEvent::TextDelta { turn, text } if *turn == last_turn => {
                    streamed.push_str(text);
                }
                AgentEvent::StreamReset { turn } if *turn == last_turn => streamed.clear(),
                AgentEvent::ResponseCompleted { turn } if *turn == last_turn => completed = true,
                _ => {}
            }
        }
        assert!(!streamed.trim().is_empty(), "no text was streamed");
        assert!(completed, "the stream did not complete");
        (streamed, events)
    }
}

/// `(input_tokens, cached_tokens)` of the model call of `turn`.
fn usage_of(events: &[AgentEvent], turn: u64) -> (u64, u64) {
    events
        .iter()
        .find_map(|event| match event {
            AgentEvent::Usage {
                turn: t,
                reported: true,
                input_tokens,
                cached_tokens,
                ..
            } if *t == turn => Some((*input_tokens, *cached_tokens)),
            _ => None,
        })
        .unwrap_or_else(|| panic!("no usage was reported for turn {turn}"))
}

async fn smoke(provider: ProviderKind) {
    if let Some(cfg) = live_config(provider) {
        smoke_with(provider_name(provider), cfg).await;
    }
}

async fn smoke_with(name: &str, mut cfg: Config) {
    let provider = cfg.provider;
    let root = TempDir::new().unwrap();
    let (home, work) = (root.path().join("home"), root.path().join("work"));
    std::fs::create_dir_all(&work).unwrap();
    std::fs::write(work.join("marker.txt"), MARKER).unwrap();
    std::fs::write(
        work.join("swatch.png"),
        STANDARD.decode(SWATCH_PNG).unwrap(),
    )
    .unwrap();
    cfg.workdir = work;
    let must_reason = provider != ProviderKind::OpenaiChat || cfg.send_reasoning == Some(true);
    let replays = must_reason || (cfg.send_reasoning.is_none() && chat_replays_by_default(&cfg));

    let events = Arc::new(Mutex::new(Vec::new()));
    let sink = events.clone();
    let agent = Agent::create(root.path().join("sessions"), cfg)
        .barehand_home(&home)
        .interactive(true)
        .on_event(move |event| sink.lock().unwrap().push(event))
        .build()
        .unwrap();
    let mut live = Live { agent, events };

    // A tool call (turn 1) and the answer to its result (turn 2).
    let (reply, seen) = live
        .say(&format!(
            "{}\n\nThe reference above is only background. Exactly one of 8051, 8053 and 8059 is \
             not prime: work out which by careful reasoning, without a tool. Then run \
             `cat marker.txt` with the bash tool. After you have seen its output, reply with the \
             number and the exact content of the file.",
            padding()
        ))
        .await;
    assert!(reply.contains(MARKER), "{reply}");
    assert!(live.agent.meta().bash_calls >= 1);
    let (input, _) = usage_of(&seen, 1);
    assert!(input > MIN_PADDING_TOKENS as u64, "only {input} tokens");
    let (input, cached) = usage_of(&seen, 2);
    assert!(
        cached > 0,
        "turn 2 read none of its {input} tokens from cache"
    );

    let reasoning = reasoning_payloads(provider, live.agent.items());
    // With adaptive thinking the model may decide not to think, though the prompt asks for it.
    assert!(
        !must_reason || !reasoning.is_empty(),
        "the model returned no reasoning; if it thinks adaptively, try again"
    );
    let check_replay = replays && !reasoning.is_empty();
    if !check_replay {
        eprintln!(
            "CHAT: reasoning round trip not checked: the host returned none, or barehand does \
             not send it back there"
        );
    }

    // An image the API accepts and the model sees, behind the same history.
    append_image(&live.agent.session().transcript_path(), "swatch.png");
    let (reply, _) = live
        .say("What are the two colors in the image? Answer with the left one, then the right one.")
        .await;
    let reply = reply.to_lowercase();
    let (blue, yellow) = (reply.find("blue"), reply.find("yellow"));
    assert!(
        blue.is_some() && yellow.is_some() && blue < yellow,
        "{reply}"
    );
    let meta = live.agent.meta();
    assert_eq!(meta.transcript_edits, 1);
    assert!(!meta.transcript_edit_pending, "the edit was not accepted");

    // What the provider accepted last: the image bytes and all the earlier reasoning.
    let trace_dir = default_trace_dir(&home, live.agent.session().session_id.as_str());
    let trace = TraceReader::open(trace_dir).unwrap();
    let body = trace.body_value(trace.len() - 1).unwrap();
    assert!(
        any_string(&body, &|s| s.ends_with(SWATCH_PNG)),
        "the image was not sent"
    );
    if check_replay {
        assert!(
            reasoning.iter().all(|r| any_string(&body, &|s| s == r)),
            "reasoning was not sent back"
        );
    }
    eprintln!(
        "{name}: {} calls, {} input tokens ({} cached), {} output tokens ({} reasoning)",
        meta.model_calls,
        meta.input_tokens,
        meta.cached_tokens,
        meta.output_tokens,
        meta.reasoning_tokens,
    );
}

#[tokio::test]
#[ignore = "calls the real OpenAI Responses API; needs BAREHAND_LIVE_TESTS=1"]
async fn live_openai_responses() {
    smoke(ProviderKind::OpenaiResponses).await;
}

#[tokio::test]
#[ignore = "calls the real Anthropic Messages API; needs BAREHAND_LIVE_TESTS=1"]
async fn live_anthropic() {
    smoke(ProviderKind::Anthropic).await;
}

#[tokio::test]
#[ignore = "calls Claude on Vertex AI; needs BAREHAND_LIVE_TESTS=1 and a Google Cloud project"]
async fn live_vertex() {
    let Some(mut cfg) = live_config_named(VERTEX, ProviderKind::Anthropic) else {
        return;
    };
    smoke_with(VERTEX, cfg.clone()).await;
    // `rawPredict` too.
    cfg.stream = false;
    smoke_with(VERTEX, cfg.clone()).await;
    // Google wraps the errors of the two methods differently. This costs nothing.
    cfg.model = Some("claude-no-such-model".into());
    for stream in [true, false] {
        cfg.stream = stream;
        let root = TempDir::new().unwrap();
        cfg.workdir = root.path().to_path_buf();
        let mut agent = Agent::create(root.path().join("sessions"), cfg.clone())
            .barehand_home(root.path())
            .build()
            .unwrap();
        agent.submit_user_message("hi").unwrap();
        let outcome = agent.run_turn(false).await.unwrap();
        assert_eq!(outcome.status, SessionStatus::Error, "{}", outcome.text);
        assert!(outcome.text.starts_with("HTTP 4"), "{}", outcome.text);
        assert!(!outcome.text.contains('{'), "{}", outcome.text);
    }
}

#[tokio::test]
#[ignore = "calls a real Chat Completions API; needs BAREHAND_LIVE_TESTS=1"]
async fn live_openai_chat() {
    smoke(ProviderKind::OpenaiChat).await;
}

/// Whether reading a longer prefix refreshes the shorter cache entries inside it, as
/// `barehand::cache_entries` assumes. Takes about 8 minutes.
///
/// Request `k` has `2k - 1` messages. The entry behind message 22 is made by request 12 and read
/// for the last time by request 13. The one behind message 20 is the stride milestone of all
/// requests from 12 to 21. After more than 5 minutes of activity, the history is cut back to its
/// first 24 items, so that it goes on after a complete turn as before. The next request has
/// breakpoints at both, and must read up to message 22. Requests 14 to 17 must each read beyond
/// message 22, as a shorter read could be a direct one of that entry.
///
/// The control is a session with another first message, which is sent after request 13. Nothing
/// reads its entry until the session goes on, just before the history of the other one is cut
/// back. So that entry is younger than the last direct read of the one behind message 22, and must
/// have expired all the same. Otherwise entries outlive their TTL, and the test shows no refresh.
#[tokio::test]
#[ignore = "calls the real Anthropic Messages API for 8 minutes; needs BAREHAND_LIVE_TESTS=1"]
async fn live_anthropic_reading_a_longer_prefix_refreshes_shorter_entries() {
    const TTL_S: f64 = 300.0;
    let Some(mut cfg) = live_config(ProviderKind::Anthropic) else {
        return;
    };
    let root = TempDir::new().unwrap();
    let home = root.path().join("home");
    cfg.workdir = root.path().to_path_buf();
    cfg.cache_ttl = barehand::config::CacheTtl::FiveMin;
    cfg.cache_stride = 20;
    cfg.max_turns = None;
    cfg.no_tools = true;
    cfg.status_line = false;
    cfg.reasoning_effort = "off".into();
    let start = || {
        let events = Arc::new(Mutex::new(Vec::new()));
        let sink = events.clone();
        let agent = Agent::create(root.path().join("sessions"), cfg.clone())
            .barehand_home(&home)
            .interactive(true)
            .on_event(move |event| sink.lock().unwrap().push(event))
            .build()
            .unwrap();
        Live { agent, events }
    };
    let (mut live, mut control) = (start(), start());
    // The accepted calls of a session, and the messages in which its live entries end.
    let state = |live: &Live| {
        let session = live.agent.session();
        let journal = std::fs::read(session.dir.join("log/journal.jsonl")).unwrap();
        let trace =
            TraceReader::open(default_trace_dir(&home, session.session_id.as_str())).unwrap();
        let accepted = accepted_calls(&journal, |_| 0);
        let entries = live_entries(&trace, &accepted, barehand::journal::now_ts()).unwrap();
        let alive: Vec<_> = entries.iter().filter_map(|e| e.message).collect();
        (accepted, alive)
    };

    // Long enough to tell the entries apart by their size.
    let prompt = |n: usize| {
        let filler = format!("Note {n} is only background. ").repeat(60);
        format!("{filler}\nReply with the single word ok.")
    };
    let mut inputs = vec![0];
    let mut last_read_of_22 = 0.0;
    let (mut control_input, mut control_made) = (0, 0.0);
    for request in 1..=17 {
        if request > 13 {
            tokio::time::sleep(Duration::from_secs(100)).await;
        }
        let text = match request {
            1 => format!("{}\n{}", padding(), prompt(1)),
            n => prompt(n),
        };
        let (_, seen) = live.say(&text).await;
        let turn = live.agent.meta().turn;
        let (input, cached) = usage_of(&seen, turn);
        inputs.push(input);
        assert_eq!(
            live.agent.items().len(),
            2 * request,
            "one item per message"
        );
        // Requests 12 and 13 ended with the messages 22 and 24.
        assert!(
            request <= 13 || cached > inputs[12].midpoint(inputs[13]),
            "request {request} read only {cached} tokens, so it may have read the entry at \
             message 22 directly, and this run shows nothing"
        );
        if request == 13 {
            last_read_of_22 = live.agent.meta().last_call_ts;
            // It differs from the start, so the two sessions share at most the system prompt.
            let text = format!("Control.\n{}\n{}", padding(), prompt(1));
            let (_, seen) = control.say(&text).await;
            control_input = usage_of(&seen, control.agent.meta().turn).0;
            control_made = control.agent.meta().last_call_ts;
            let (accepted, alive) = state(&control);
            assert!(
                accepted[0].cached_tokens > MIN_PADDING_TOKENS as u64 && alive.contains(&0),
                "the control entry was not made: {accepted:?}"
            );
        }
    }

    assert!(control_made >= last_read_of_22);
    let now = barehand::journal::now_ts();
    assert!(now - control_made > TTL_S + 30.0, "waited too short");
    let (_, alive) = state(&control);
    assert!(!alive.contains(&0), "{alive:?}");
    let (_, seen) = control.say(&prompt(2)).await;
    let (_, control_cached) = usage_of(&seen, control.agent.meta().turn);
    eprintln!("control: read {control_cached} tokens; its entry held {control_input}");
    // Without the message, at most this much is left for the system prompt.
    assert!(
        control_cached < control_input - MIN_PADDING_TOKENS as u64,
        "the control entry was alive though nothing read it: entries outlive their TTL, so this \
         run shows nothing"
    );

    let (_, alive) = state(&live);
    assert!(alive.contains(&20) && alive.contains(&22), "{alive:?}");
    let transcript = live.agent.session().transcript_path();
    let mut doc: Value = serde_json::from_slice(&std::fs::read(&transcript).unwrap()).unwrap();
    doc["items"].as_array_mut().unwrap().truncate(24);
    std::fs::write(&transcript, doc.to_string()).unwrap();
    let (_, seen) = live.say(&prompt(18)).await;
    let (_, cached) = usage_of(&seen, live.agent.meta().turn);
    // Requests 11 and 12 ended with the messages 20 and 22.
    let (to_20, to_22) = (inputs[11], inputs[12]);
    eprintln!("read {cached} tokens; message 20 ends at {to_20}, message 22 at {to_22}");
    assert!(
        cached > to_20.midpoint(inputs[10]),
        "the entry at message 20 was not read either, so this run shows nothing"
    );
    assert!(
        cached > to_22.midpoint(to_20),
        "the entry at message 22 had expired: longer reads do not refresh it"
    );
}

#[test]
fn padding_is_deterministic_and_long_enough() {
    let text = padding();
    assert_eq!(text, padding());
    let words = text.split_whitespace().count();
    assert!(words > MIN_PADDING_TOKENS, "{words} words");
}

/// Providers reject a damaged image, but neither the harness nor a mock server would notice.
#[test]
fn swatch_is_an_intact_png() {
    let png = STANDARD.decode(SWATCH_PNG).unwrap();
    let mut rest = png.strip_prefix(b"\x89PNG\r\n\x1a\n").unwrap();
    let mut kinds = Vec::new();
    while !rest.is_empty() {
        let len = u32::from_be_bytes(rest[..4].try_into().unwrap()) as usize;
        let (chunk, tail) = rest[4..].split_at(4 + len);
        let crc = u32::from_be_bytes(tail[..4].try_into().unwrap());
        assert_eq!(crc32(chunk), crc, "{}", chunk[..4].escape_ascii());
        kinds.push(&chunk[..4]);
        rest = &tail[4..];
    }
    assert_eq!(kinds, [b"IHDR", b"IDAT", b"IEND"]);
}

fn crc32(bytes: &[u8]) -> u32 {
    !bytes.iter().fold(!0, |crc, byte| {
        (0..8).fold(crc ^ u32::from(*byte), |c, _| {
            (c >> 1) ^ (0xEDB8_8320 * (c & 1))
        })
    })
}
