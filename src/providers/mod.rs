//! Provider transport pieces: the SSE framer, the TLS client builder, the
//! unified retry loop, and the types every provider shares.

use std::time::Duration;

use serde_json::Value;

pub mod client;
pub mod retry;
pub mod sse;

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
