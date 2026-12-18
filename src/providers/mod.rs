//! Provider transport pieces: the SSE framer, the TLS client builder, the
//! unified retry loop, the types every provider shares, and static dispatch
//! over the concrete providers.

use std::path::Path;
use std::time::Duration;

use serde_json::{Map, Value};
use tokio_util::sync::CancellationToken;

use crate::calltrace::CallTrace;
use crate::config::{Config, Meta, ProviderKind};

pub mod client;
pub mod responses;
pub mod retry;
pub mod sse;

pub use responses::ResponsesProvider;

/// Everything one provider call needs. `trace` is mutable so `send` can record
/// the final wire body.
pub struct SendContext<'a> {
    pub cfg: &'a Config,
    pub meta: &'a Meta,
    pub system_prompt: &'a str,
    pub tools: &'a [Value],
    pub items: &'a [Value],
    pub workdir: &'a Path,
    pub images_dir: &'a Path,
    pub trace: Option<&'a mut CallTrace>,
    pub observer: retry::Observer<'a>,
    pub cancel: CancellationToken,
}

#[derive(Debug, Clone, Default, PartialEq)]
pub struct Usage {
    /// Whether the response carried valid `input_tokens` and `output_tokens`. Without them
    /// (and without a reported cost) the call's cost is unknown, not zero.
    pub reported: bool,
    /// Always inclusive of cached + cache-write tokens.
    pub input_tokens: u64,
    pub cached_tokens: u64,
    pub cache_write_tokens: u64,
    pub cache_write_5m_tokens: u64,
    pub cache_write_1h_tokens: u64,
    pub output_tokens: u64,
    pub reasoning_tokens: u64,
    pub reported_cost_usd: Option<f64>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ResponseStatus {
    Completed,
    Incomplete,
}

#[derive(Debug, Clone, PartialEq)]
pub struct NormalizedResponse {
    /// Array for Responses or Anthropic, assistant object for Chat.
    pub output: Value,
    pub usage: Usage,
    pub model: Option<String>,
    pub status: ResponseStatus,
    pub incomplete_details: Option<Value>,
    pub refusal: Option<Value>,
    pub stop_reason: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ToolCall {
    pub call_id: String,
    pub name: String,
    pub arguments_json: String,
    /// Set when the call must not run (for example, a cut-off response).
    /// Providers set it only for cut-off responses; the loop must still parse
    /// `arguments_json` itself, since a completed response can carry invalid JSON.
    pub invalid_reason: Option<String>,
}

/// What the loop takes from a response.
#[derive(Debug, Clone, PartialEq)]
pub struct Digest {
    pub items: Vec<Value>,
    pub tool_calls: Vec<ToolCall>,
    pub reply_text: String,
}

/// Static dispatch over the providers (`async fn` in traits is not
/// dyn-compatible, so there is no `Box<dyn Provider>`).
pub enum AnyProvider {
    Responses(ResponsesProvider),
}

impl AnyProvider {
    /// Send one request through the retry loop.
    pub async fn send(&self, ctx: &mut SendContext<'_>) -> retry::Retried<NormalizedResponse> {
        match self {
            Self::Responses(p) => p.send(ctx).await,
        }
    }

    pub fn digest(&self, resp: &NormalizedResponse, keep_reasoning_items: bool) -> Digest {
        match self {
            Self::Responses(_) => ResponsesProvider::digest(resp, keep_reasoning_items),
        }
    }

    pub fn pair_calls(&self, items: &[Value]) -> Vec<Value> {
        match self {
            Self::Responses(_) => ResponsesProvider::pair_calls(items),
        }
    }

    /// `call_id`s of tool calls that have no result yet.
    pub fn open_calls(&self, items: &[Value]) -> Vec<String> {
        match self {
            Self::Responses(_) => responses::open_calls(items),
        }
    }

    /// The transcript item that answers tool call `call_id`.
    pub fn tool_result(&self, call_id: &str, output: &str) -> Value {
        match self {
            Self::Responses(_) => serde_json::json!({
                "type": "function_call_output",
                "call_id": call_id,
                "output": output,
            }),
        }
    }

    /// A user message holding `parts` as text parts.
    pub fn user_message(&self, parts: &[&str]) -> Value {
        match self {
            Self::Responses(_) => serde_json::json!({
                "type": "message",
                "role": "user",
                "content": parts
                    .iter()
                    .map(|t| serde_json::json!({"type": "input_text", "text": t}))
                    .collect::<Vec<_>>(),
            }),
        }
    }
}

/// Map the configured reasoning effort to what `provider` accepts.
pub fn map_effort(provider: ProviderKind, effort: &str) -> String {
    match (provider, effort) {
        // OpenAI does not accept "max".
        (ProviderKind::OpenaiResponses | ProviderKind::OpenaiChat, "max") => "xhigh".to_string(),
        // Responses rejects "off"; its spelling is "none".
        (ProviderKind::OpenaiResponses, "off") => "none".to_string(),
        _ => effort.to_string(),
    }
}

/// Recursively sort object keys. Arrays keep their order and every value,
/// including unknown vendor fields, is preserved. Apply to transcript items
/// only: `tools` and `instructions` must keep their authored order.
pub fn canonicalize_json(value: &Value) -> Value {
    match value {
        Value::Object(map) => {
            let mut keys: Vec<&String> = map.keys().collect();
            keys.sort();
            let mut out = Map::with_capacity(map.len());
            for k in keys {
                out.insert(k.clone(), canonicalize_json(&map[k]));
            }
            Value::Object(out)
        }
        Value::Array(items) => Value::Array(items.iter().map(canonicalize_json).collect()),
        other => other.clone(),
    }
}

/// Incremental output delivered to a UI while a response streams.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum StreamEvent {
    TextDelta(String),
    ReasoningDelta(String),
    ReasoningPartDone,
    /// Emitted before retrying a mid-stream failure so UIs clear partial output.
    Reset,
    Completed,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ModelErrorKind {
    HttpStatus {
        status: u16,
        body: String,
        retry_after: Option<Duration>,
    },
    StreamFailure {
        code: Option<String>,
        body: String,
        retry_after: Option<Duration>,
    },
    StreamInterrupted {
        message: String,
    },
    Connection {
        message: String,
        is_local_refused: bool,
        is_tls_cert: bool,
        is_network_down: bool,
    },
    JsonDecode {
        message: String,
    },
    AuthMissing {
        message: String,
    },
    Cancelled,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ModelError {
    pub kind: ModelErrorKind,
}

impl ModelError {
    pub fn new(kind: ModelErrorKind) -> Self {
        Self { kind }
    }

    pub fn cancelled() -> Self {
        Self::new(ModelErrorKind::Cancelled)
    }

    pub fn is_cancelled(&self) -> bool {
        matches!(self.kind, ModelErrorKind::Cancelled)
    }

    /// Whether the request was refused because it did not fit the model's context window.
    pub fn is_context_overflow(&self) -> bool {
        const MARKERS: &[&str] = &[
            "context_length_exceeded",
            "maximum context length",
            "context window",
            "prompt is too long",
            "exceeds the context",
        ];
        let (text, status_ok) = match &self.kind {
            // 413 is a size rejection whatever the body says.
            ModelErrorKind::HttpStatus { status: 413, .. } => return true,
            ModelErrorKind::HttpStatus { status, body, .. } => {
                (body.to_ascii_lowercase(), matches!(status, 400 | 422))
            }
            ModelErrorKind::StreamFailure { code, body, .. } => (
                format!("{} {}", code.as_deref().unwrap_or(""), body).to_ascii_lowercase(),
                true,
            ),
            _ => return false,
        };
        status_ok && MARKERS.iter().any(|m| text.contains(m))
    }
}

impl std::fmt::Display for ModelError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match &self.kind {
            ModelErrorKind::HttpStatus { status, body, .. } => {
                write!(f, "HTTP {status}: {}", error_detail(body))
            }
            ModelErrorKind::StreamFailure { code, body, .. } => match code {
                Some(code) => write!(f, "stream failure ({code}): {}", error_detail(body)),
                None => write!(f, "stream failure: {}", error_detail(body)),
            },
            ModelErrorKind::StreamInterrupted { message } => {
                write!(f, "stream interrupted: {message}")
            }
            ModelErrorKind::Connection { message, .. } => write!(f, "connection error: {message}"),
            ModelErrorKind::JsonDecode { message } => write!(f, "invalid JSON response: {message}"),
            ModelErrorKind::AuthMissing { message } => write!(f, "{message}"),
            ModelErrorKind::Cancelled => write!(f, "cancelled"),
        }
    }
}

impl std::error::Error for ModelError {}

/// Extract the human-readable message from an error body, unwrapping gateway
/// errors that nest a JSON error object inside a string field (recursively).
/// Falls back to the trimmed input when nothing structured is found.
pub fn error_detail(body: &str) -> String {
    const MAX_DEPTH: usize = 8;
    let mut current = body.trim().to_string();
    for _ in 0..MAX_DEPTH {
        let Ok(value) = serde_json::from_str::<Value>(&current) else {
            break;
        };
        match inner_message(&value) {
            Some(next) if next != current => current = next.trim().to_string(),
            _ => break,
        }
    }
    current
}

fn inner_message(value: &Value) -> Option<String> {
    match value {
        Value::String(s) => Some(s.clone()),
        Value::Object(map) => {
            for key in ["error", "response", "message", "detail"] {
                if let Some(v) = map.get(key)
                    && let Some(found) = inner_message(v)
                {
                    return Some(found);
                }
            }
            None
        }
        _ => None,
    }
}

#[cfg(test)]
mod overflow_tests {
    use super::*;

    fn http(status: u16, body: &str) -> ModelError {
        ModelError::new(ModelErrorKind::HttpStatus {
            status,
            body: body.into(),
            retry_after: None,
        })
    }

    fn stream(code: Option<&str>, body: &str) -> ModelError {
        ModelError::new(ModelErrorKind::StreamFailure {
            code: code.map(str::to_string),
            body: body.into(),
            retry_after: None,
        })
    }

    #[test]
    fn classifies_context_overflow() {
        let cases: Vec<(&str, ModelError, bool)> = vec![
            (
                "400 code",
                http(400, r#"{"error":{"code":"context_length_exceeded"}}"#),
                true,
            ),
            (
                "400 max length",
                http(400, "This model's Maximum Context Length is 8192"),
                true,
            ),
            ("400 window", http(400, "exceeds the context window"), true),
            (
                "400 prompt too long",
                http(400, "prompt is too long: 300000 tokens"),
                true,
            ),
            (
                "400 exceeds the context",
                http(400, "input exceeds the context of the model"),
                true,
            ),
            ("422 marker", http(422, "context window exceeded"), true),
            ("413 bare", http(413, "Request Entity Too Large"), true),
            ("400 unrelated", http(400, "bad request"), false),
            ("500 marker", http(500, "context_length_exceeded"), false),
            ("429 marker", http(429, "context window"), false),
            (
                "stream code",
                stream(Some("context_length_exceeded"), ""),
                true,
            ),
            ("stream body", stream(None, "prompt is too long"), true),
            (
                "stream unrelated",
                stream(Some("server_error"), "boom"),
                false,
            ),
            (
                "interrupted",
                ModelError::new(ModelErrorKind::StreamInterrupted {
                    message: "context window".into(),
                }),
                false,
            ),
            ("cancelled", ModelError::cancelled(), false),
        ];
        for (name, err, want) in cases {
            assert_eq!(err.is_context_overflow(), want, "{name}");
        }
    }
}
