//! Gated live smoke tests against the real provider APIs.
//!
//! Every test is `#[ignore]`d and also needs `BAREHAND_LIVE_TESTS=1`; a provider whose API
//! key variable is unset is skipped. Run with:
//!
//! `BAREHAND_LIVE_TESTS=1 cargo test --test live_smoke -- --ignored --nocapture`
//!
//! Optional overrides: `BAREHAND_LIVE_<PROVIDER>_MODEL` with `PROVIDER` one of `RESPONSES`,
//! `ANTHROPIC`, `CHAT`.

use std::sync::{Arc, Mutex};

use barehand::config::ProviderKind;
use barehand::{Agent, Config, SessionStatus, StreamEvent};
use serde_json::Value;
use tempfile::TempDir;

/// Lines in the static context block; ~14 tokens each puts it well above 4,500 tokens, over
/// OpenAI's 1,024 and Anthropic's 4,096 cache minimums.
const PADDING_LINES: usize = 500;

/// A deterministic block of static context that never changes between runs.
fn padding() -> String {
    let mut s = String::from(
        "Reference notes (static background, safe to ignore unless asked about them):\n",
    );
    for i in 0..PADDING_LINES {
        s.push_str(&format!(
            "Note {i:04}: the {}-th archive shelf holds ledger volume {} with checksum {:08x}.\n",
            i * 7 + 3,
            (i * 13) % 97,
            (i as u32).wrapping_mul(2_654_435_761),
        ));
    }
    s
}

/// A solid red 8x8 PNG (stored deflate blocks, so no compression crate is needed).
fn red_png() -> Vec<u8> {
    fn crc32(data: &[u8]) -> u32 {
        let mut crc = !0u32;
        for &b in data {
            crc ^= u32::from(b);
            for _ in 0..8 {
                crc = if crc & 1 == 1 {
                    (crc >> 1) ^ 0xEDB8_8320
                } else {
                    crc >> 1
                };
            }
        }
        !crc
    }
    fn chunk(out: &mut Vec<u8>, kind: &[u8; 4], body: &[u8]) {
        out.extend_from_slice(&(body.len() as u32).to_be_bytes());
        let mut crc_in = kind.to_vec();
        crc_in.extend_from_slice(body);
        out.extend_from_slice(&crc_in);
        out.extend_from_slice(&crc32(&crc_in).to_be_bytes());
    }
    const N: usize = 8;
    let mut raw = Vec::new();
    for _ in 0..N {
        raw.extend_from_slice(&[0]); // filter: none
        for _ in 0..N {
            raw.extend_from_slice(&[255, 0, 0]);
        }
    }
    let (mut a, mut b) = (1u32, 0u32);
    for &x in &raw {
        a = (a + u32::from(x)) % 65_521;
        b = (b + a) % 65_521;
    }
    let mut z = vec![0x78, 0x01, 0x01];
    z.extend_from_slice(&(raw.len() as u16).to_le_bytes());
    z.extend_from_slice(&(!(raw.len() as u16)).to_le_bytes());
    z.extend_from_slice(&raw);
    z.extend_from_slice(&((b << 16) | a).to_be_bytes());

    let mut ihdr = Vec::new();
    ihdr.extend_from_slice(&(N as u32).to_be_bytes());
    ihdr.extend_from_slice(&(N as u32).to_be_bytes());
    ihdr.extend_from_slice(&[8, 2, 0, 0, 0]);
    let mut png = vec![0x89, b'P', b'N', b'G', 0x0D, 0x0A, 0x1A, 0x0A];
    chunk(&mut png, b"IHDR", &ihdr);
    chunk(&mut png, b"IDAT", &z);
    chunk(&mut png, b"IEND", &[]);
    png
}

struct Live {
    kind: ProviderKind,
    name: &'static str,
    model_var: &'static str,
}

const PROVIDERS: [Live; 3] = [
    Live {
        kind: ProviderKind::OpenaiResponses,
        name: "openai-responses",
        model_var: "BAREHAND_LIVE_RESPONSES_MODEL",
    },
    Live {
        kind: ProviderKind::Anthropic,
        name: "anthropic",
        model_var: "BAREHAND_LIVE_ANTHROPIC_MODEL",
    },
    Live {
        kind: ProviderKind::OpenaiChat,
        name: "openai-chat",
        model_var: "BAREHAND_LIVE_CHAT_MODEL",
    },
];

fn enabled() -> bool {
    std::env::var("BAREHAND_LIVE_TESTS").as_deref() == Ok("1")
}

impl Live {
    /// `None` (with a note on stderr) when the gate is closed or the key is unset.
    fn config(&self, root: &TempDir) -> Option<Config> {
        if !enabled() {
            eprintln!("skip {}: BAREHAND_LIVE_TESTS is not 1", self.name);
            return None;
        }
        let key_var = self.kind.default_api_key_env();
        if std::env::var_os(key_var).is_none_or(|v| v.is_empty()) {
            eprintln!("skip {}: {key_var} is unset", self.name);
            return None;
        }
        let mut c = Config::defaults(false);
        c.provider = self.kind;
        c.model = std::env::var(self.model_var).ok().filter(|m| !m.is_empty());
        c.workdir = root.path().join("work");
        std::fs::create_dir_all(&c.workdir).unwrap();
        c.max_turns = Some(20);
        c.max_cost_usd = Some(2.0);
        c.reasoning_effort = "low".into();
        if self.kind == ProviderKind::OpenaiResponses {
            c.reasoning_summary = Some("auto".into());
        }
        Some(c)
    }

    /// Builds the agent, or `None` when the provider is not available in this build yet.
    fn agent(
        &self,
        root: &TempDir,
        cfg: Config,
        task: &str,
        sink: Option<Arc<Mutex<Vec<StreamEvent>>>>,
    ) -> Option<Agent> {
        let mut b = Agent::create(root.path().join("sessions"), cfg)
            .barehand_home(root.path().join("home"))
            .task(task);
        if let Some(sink) = sink {
            b = b.on_stream(move |e| sink.lock().unwrap().push(e));
        }
        let built = b.build();
        match built {
            Ok(a) => Some(a),
            Err(e) if e.to_string().contains("not implemented yet") => {
                eprintln!("skip {}: {e}", self.name);
                None
            }
            Err(e) => panic!("{}: cannot build the agent: {e}", self.name),
        }
    }
}

fn is_final(s: SessionStatus) -> bool {
    matches!(s, SessionStatus::Done | SessionStatus::Replied)
}

/// A top-level `reasoning` item (Responses) or a `thinking` content block (Anthropic).
fn has_reasoning(items: &[Value]) -> bool {
    items.iter().any(|i| {
        i["type"] == "reasoning"
            || i["content"]
                .as_array()
                .is_some_and(|c| c.iter().any(|b| b["type"] == "thinking"))
    })
}

/// A user content part that is an image referencing the swatch (`path` or a native part).
fn has_image_part(items: &[Value]) -> bool {
    items.iter().any(|i| {
        i["role"] == "user"
            && i["content"].as_array().is_some_and(|c| {
                c.iter().any(|b| {
                    b["type"] == "image" || b["type"] == "input_image" || b["type"] == "image_url"
                })
            })
    })
}

/// Real multi-turn streaming, reasoning round-trip, and a cache hit on turn 2.
async fn streaming_cache_and_reasoning(p: &Live) {
    let root = TempDir::new().unwrap();
    let Some(cfg) = p.config(&root) else { return };
    let events: Arc<Mutex<Vec<StreamEvent>>> = Arc::default();
    let task = format!(
        "{}\nQuestion 1: what is 17 * 23? Work it out step by step in your head, then answer \
         with just the number.",
        padding()
    );
    let Some(mut agent) = p.agent(&root, cfg, &task, Some(Arc::clone(&events))) else {
        return;
    };

    let first = agent.run_headless().await.unwrap();
    assert!(is_final(first.status), "{}: turn 1: {first:?}", p.name);
    assert!(
        first.summary.contains("391"),
        "{}: {}",
        p.name,
        first.summary
    );
    {
        let events = events.lock().unwrap();
        assert!(
            events
                .iter()
                .any(|e| matches!(e, StreamEvent::TextDelta(t) if !t.is_empty())),
            "{}: no streamed text",
            p.name
        );
        assert!(events.iter().any(|e| matches!(e, StreamEvent::Completed)));
    }

    // Turn 2 replays turn 1 (including any reasoning items) as a cached prefix.
    agent.queue_user_message("Question 2: what is 391 + 9? Answer with just the number.");
    let second = agent.run_turn(false).await.unwrap();
    assert!(is_final(second.status), "{}: turn 2: {second:?}", p.name);
    assert!(second.text.contains("400"), "{}: {}", p.name, second.text);

    let meta = agent.meta();
    assert!(meta.model_calls >= 2);
    assert!(
        meta.last_cached_tokens > 0,
        "{}: no cached tokens on turn 2 (input {}, total cached {})",
        p.name,
        meta.input_tokens,
        meta.cached_tokens
    );
    if p.kind != ProviderKind::OpenaiChat {
        // Chat Completions exposes no reasoning items; the other two must round-trip them.
        assert!(
            has_reasoning(agent.items()),
            "{}: no reasoning/thinking item kept in the transcript",
            p.name
        );
    }
}

/// The model views an image by adding a `path` image part to the transcript.
async fn image_by_path(p: &Live) {
    let root = TempDir::new().unwrap();
    let Some(cfg) = p.config(&root) else { return };
    std::fs::write(cfg.workdir.join("swatch.png"), red_png()).unwrap();
    let Some(mut agent) = p.agent(
        &root,
        cfg,
        "There is an image at swatch.png in your working directory. View it (add it to your \
         transcript as an image part, as your instructions describe), then reply with the \
         single word naming its dominant color.",
        None,
    ) else {
        return;
    };
    let out = agent.run_headless().await.unwrap();
    assert!(is_final(out.status), "{}: {out:?}", p.name);
    assert!(
        out.summary.to_lowercase().contains("red"),
        "{}: {}",
        p.name,
        out.summary
    );
    assert!(has_image_part(agent.items()), "{}: no image part", p.name);
}

macro_rules! live_tests {
    ($($test:ident => $idx:expr),* $(,)?) => {$(
        mod $test {
            use super::*;

            #[tokio::test]
            #[ignore = "needs BAREHAND_LIVE_TESTS=1 and a provider API key"]
            async fn streaming_cache_and_reasoning_round_trip() {
                streaming_cache_and_reasoning(&PROVIDERS[$idx]).await;
            }

            #[tokio::test]
            #[ignore = "needs BAREHAND_LIVE_TESTS=1 and a provider API key"]
            async fn views_an_image_by_path() {
                image_by_path(&PROVIDERS[$idx]).await;
            }
        }
    )*};
}

live_tests! {
    openai_responses => 0,
    anthropic => 1,
    openai_chat => 2,
}

#[test]
fn padding_is_deterministic_and_large_enough() {
    assert_eq!(padding(), padding());
    // Conservative floor of ~4 bytes per token against the 4,500-token requirement.
    assert!(padding().len() / 4 > 4_500, "{}", padding().len());
}

#[test]
fn red_png_has_a_valid_signature_and_trailer() {
    let png = red_png();
    assert_eq!(&png[..8], b"\x89PNG\r\n\x1a\n");
    assert_eq!(&png[png.len() - 8..png.len() - 4], b"IEND");
}
