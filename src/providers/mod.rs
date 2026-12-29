//! Provider transport pieces: the SSE framer, the TLS client builder, the
//! unified retry loop, the types every provider shares, and static dispatch
//! over the concrete providers.

use std::borrow::Cow;
use std::path::Path;
use std::time::Duration;

use serde_json::{Map, Value};
use tokio_util::sync::CancellationToken;

use crate::calltrace::CallTrace;
use crate::config::{Config, Meta, ProviderKind};

pub mod anthropic;
pub mod chat;
pub mod client;
pub mod convert;
pub mod responses;
pub mod retry;
pub mod sse;
pub(crate) mod vertex;
#[cfg(test)]
mod vertex_tests;

pub use anthropic::AnthropicProvider;
pub use chat::ChatProvider;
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
    /// Called when an attempt that may be billed ends without its usage being known: a response
    /// the server accepted (HTTP 2xx) failed or was cancelled, or a request that may have
    /// reached the server got no response headers, also because `send` was cancelled or
    /// dropped while waiting for them (even if it was still connecting: that is not known).
    pub on_abandoned: Abandoned<'a>,
    pub cancel: CancellationToken,
}

impl<'a> SendContext<'a> {
    /// The configuration for the retry loop. `single` allows one HTTP request at most.
    pub(crate) fn retry_config(&self, single: bool) -> Cow<'a, Config> {
        if !single {
            return Cow::Borrowed(self.cfg);
        }
        let mut cfg = self.cfg.clone();
        // Every retry waits first, so this rules out all of them. The limits on their number do
        // not cover each kind.
        cfg.retry_budget_s = Some(0.0);
        Cow::Owned(cfg)
    }
}

/// Where each of `items` is among the messages of a request with cache breakpoints, or `None` for
/// one that is not sent. Only reads.
#[cfg(feature = "cli")]
pub(crate) fn wire_indices(
    cfg: &Config,
    meta: &Meta,
    items: &[Value],
    images_dir: &Path,
) -> Vec<Option<usize>> {
    let ctx = SendContext {
        cfg,
        meta,
        system_prompt: "",
        tools: &[],
        items,
        workdir: &cfg.workdir,
        images_dir,
        trace: None,
        observer: None,
        on_abandoned: None,
        cancel: CancellationToken::new(),
    };
    match cfg.provider {
        ProviderKind::Anthropic => anthropic::wire_indices(&ctx),
        ProviderKind::OpenaiChat => chat::wire_indices(&ctx),
        ProviderKind::OpenaiResponses => (0..items.len()).map(Some).collect(),
    }
}

pub type Abandoned<'a> = Option<&'a (dyn Fn() + Send + Sync)>;

/// A request that may be billed. Calls `on_abandoned` when dropped before
/// [`BillableRequest::settle`], which also covers an attempt whose future is dropped by a
/// cancellation.
pub(crate) struct BillableRequest<'a>(Abandoned<'a>);

impl BillableRequest<'_> {
    /// The usage is known, or the request cannot be billed.
    pub(crate) fn settle(mut self) {
        self.0 = None;
    }
}

impl Drop for BillableRequest<'_> {
    fn drop(&mut self) {
        if let Some(report) = self.0 {
            report();
        }
    }
}

/// Sends `req` and waits up to `wait` for the response headers. The guard covers the wait too:
/// the server may be working on a request that is cancelled before it answers.
pub(crate) async fn send_billable<'a>(
    req: reqwest::RequestBuilder,
    wait: Duration,
    loopback: bool,
    on_abandoned: Abandoned<'a>,
) -> Result<(reqwest::Response, BillableRequest<'a>), ModelError> {
    let billable = BillableRequest(on_abandoned);
    match tokio::time::timeout(wait, req.send()).await {
        Ok(Ok(resp)) => Ok((resp, billable)),
        Ok(Err(e)) => {
            // Without a connection nothing was sent, so nothing can be billed.
            if e.is_connect() || e.is_builder() {
                billable.settle();
            }
            Err(retry::connection_error(&e, loopback))
        }
        Err(_) => Err(ModelError::new(ModelErrorKind::Connection {
            message: format!("no response headers received for {wait:?}"),
            is_local_refused: false,
            is_tls_cert: false,
            is_network_down: false,
        })),
    }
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
    Anthropic(AnthropicProvider),
    Chat(ChatProvider),
}

impl AnyProvider {
    pub fn kind(&self) -> ProviderKind {
        match self {
            Self::Responses(_) => ProviderKind::OpenaiResponses,
            Self::Anthropic(_) => ProviderKind::Anthropic,
            Self::Chat(_) => ProviderKind::OpenaiChat,
        }
    }

    fn client(&self) -> &client::LazyClient {
        match self {
            Self::Responses(p) => p.client(),
            Self::Anthropic(p) => p.client(),
            Self::Chat(p) => p.client(),
        }
    }

    /// Whether [`Self::ready`] has nothing to wait for.
    pub(crate) fn is_ready(&self) -> bool {
        self.client().is_ready()
    }

    /// Waits until a request does not have to wait for the certificates of the system. Fails if
    /// `cancel` comes first, or if the client cannot be built: then no request can be sent.
    pub(crate) async fn ready(&self, cancel: &CancellationToken) -> Result<(), ModelError> {
        let client = self.client();
        tokio::select! {
            biased;
            () = cancel.cancelled() => Err(ModelError::cancelled()),
            client = client.get() => client.map(drop),
        }
    }

    /// Send one request through the retry loop.
    pub async fn send(&self, ctx: &mut SendContext<'_>) -> retry::Retried<NormalizedResponse> {
        self.send_with(ctx, false).await
    }

    /// Like [`Self::send`], but sends one HTTP request at most: no retry of any kind.
    pub async fn send_once(&self, ctx: &mut SendContext<'_>) -> retry::Retried<NormalizedResponse> {
        self.send_with(ctx, true).await
    }

    async fn send_with(
        &self,
        ctx: &mut SendContext<'_>,
        single: bool,
    ) -> retry::Retried<NormalizedResponse> {
        match self {
            Self::Responses(p) => p.send_with(ctx, single).await,
            Self::Anthropic(p) => p.send_with(ctx, single).await,
            Self::Chat(p) => p.send_with(ctx, single).await,
        }
    }

    /// The body of a request without the history, and without the cache marker that the
    /// harness places depending on it.
    pub(crate) fn body_without_history(&self, ctx: &SendContext<'_>) -> Value {
        let ctx = SendContext {
            items: &[],
            trace: None,
            cancel: ctx.cancel.clone(),
            ..*ctx
        };
        let mut body = match self {
            Self::Responses(_) => responses::build_body(&ctx),
            Self::Anthropic(_) => anthropic::build_body(&ctx),
            Self::Chat(_) => chat::build_body(&ctx, false),
        };
        if let Some(body) = body.as_object_mut() {
            body.shift_remove("input");
            body.shift_remove("messages");
            if !ctx.cfg.request_extra.contains_key("cache_control") {
                body.shift_remove("cache_control");
            }
        }
        body
    }

    /// Whether the endpoint was found to reject `stream_options`.
    pub(crate) fn rejects_stream_options(&self) -> bool {
        matches!(self, Self::Chat(p) if p.rejects_stream_options())
    }

    pub fn digest(&self, resp: &NormalizedResponse, keep_reasoning_items: bool) -> Digest {
        match self {
            Self::Responses(_) => ResponsesProvider::digest(resp, keep_reasoning_items),
            Self::Anthropic(_) => AnthropicProvider::digest(resp, keep_reasoning_items),
            Self::Chat(_) => ChatProvider::digest(resp, keep_reasoning_items),
        }
    }

    pub fn pair_calls(&self, items: &[Value]) -> Vec<Value> {
        match self {
            Self::Responses(_) => ResponsesProvider::pair_calls(items),
            Self::Anthropic(_) => AnthropicProvider::pair_calls(items),
            Self::Chat(_) => ChatProvider::pair_calls(items),
        }
    }

    /// Replace image parts with text placeholders. Returns how many were replaced.
    pub fn strip_images(&self, items: &mut [Value]) -> usize {
        match self {
            Self::Responses(_) => responses::strip_images(items),
            Self::Anthropic(_) => anthropic::strip_images(items),
            Self::Chat(_) => chat::strip_images(items),
        }
    }

    /// Remove reasoning items. Returns how many were removed.
    pub fn strip_reasoning(&self, items: &mut Vec<Value>) -> usize {
        match self {
            Self::Responses(_) => responses::strip_reasoning(items),
            Self::Anthropic(_) => anthropic::strip_reasoning(items),
            Self::Chat(_) => chat::strip_reasoning(items),
        }
    }

    /// `call_id`s of tool calls that have no result yet.
    pub fn open_calls(&self, items: &[Value]) -> Vec<String> {
        match self {
            Self::Responses(_) => responses::open_calls(items),
            Self::Anthropic(_) => anthropic::open_calls(items),
            Self::Chat(_) => chat::open_calls(items),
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
            Self::Anthropic(_) => anthropic::tool_result_message(call_id, output),
            Self::Chat(_) => chat::tool_result_message(call_id, output),
        }
    }

    /// Put the result of `call_id` where it pairs with its call. Responses keeps results
    /// after the contiguous group of call items; Anthropic keeps them all in the one `user`
    /// message right after the call's `assistant` message; Chat keeps them in the run of `tool`
    /// messages after it.
    pub fn insert_tool_result(&self, items: &mut Vec<Value>, call_id: &str, result: Value) {
        match self {
            Self::Responses(_) => {
                let is_call_item = |i: &Value| {
                    matches!(
                        i.get("type").and_then(Value::as_str),
                        Some("function_call" | "function_call_output")
                    )
                };
                let at = items
                    .iter()
                    .rposition(|i| {
                        i.get("type").and_then(Value::as_str) == Some("function_call")
                            && i.get("call_id").and_then(Value::as_str) == Some(call_id)
                    })
                    .map(|start| {
                        let mut end = start;
                        while end < items.len() && is_call_item(&items[end]) {
                            end += 1;
                        }
                        end
                    })
                    .unwrap_or(items.len());
                items.insert(at, result);
            }
            Self::Anthropic(_) => anthropic::insert_tool_result(items, call_id, result),
            Self::Chat(_) => chat::insert_tool_result(items, call_id, result),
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
            Self::Anthropic(_) => anthropic::user_message(parts),
            Self::Chat(_) => chat::user_message(parts),
        }
    }

    /// [`AnyProvider::user_message`] with `path` image blocks after the text.
    pub(crate) fn user_message_with_images(
        &self,
        parts: &[&str],
        images: Vec<serde_json::Value>,
    ) -> Value {
        let mut item = self.user_message(parts);
        if images.is_empty() {
            return item;
        }
        let content = &mut item["content"];
        // The Chat format has a single text as a string.
        if let Value::String(text) = content {
            *content = serde_json::json!([{"type": "text", "text": text}]);
        }
        if let Value::Array(blocks) = content {
            blocks.extend(images);
        }
        item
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

/// The name (else the type) of the first tool item in a response's `output`: a call the
/// harness would run, or any part of one the provider hosts (`server_tool_use`,
/// `web_search_call`, `mcp_list_tools`, ...), which `digest` does not report as a tool call.
/// For Chat, whose `output` is one message, the first entry of `tool_calls`.
pub fn first_tool_item(output: &Value) -> Option<&str> {
    if output.is_object() {
        let call = output.get("tool_calls")?.as_array()?.first()?;
        let name = call.pointer("/function/name").and_then(Value::as_str);
        return Some(name.unwrap_or("unnamed"));
    }
    let item = output.as_array()?.iter().find(|item| is_tool_item(item))?;
    let field = |key: &str| item.get(key).and_then(Value::as_str);
    field("name").or_else(|| field("type"))
}

fn is_tool_item(item: &Value) -> bool {
    item.get("type")
        .and_then(Value::as_str)
        .is_some_and(|kind| {
            kind.contains("tool") || kind.contains("_call") || kind.starts_with("mcp_")
        })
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
    /// The request failed and is sent again after `delay_ms` (after any `Reset`).
    Retrying {
        error: String,
        delay_ms: u64,
        /// Counts the waits for the network during this request, from 1. `None` for a retry
        /// that `request_max_retries` or another such limit covers.
        network_wait: Option<u32>,
    },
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
    /// The request cannot be built from the configuration; nothing was sent.
    InvalidConfig {
        message: String,
    },
    Cancelled,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ModelError {
    pub kind: ModelErrorKind,
    /// The images in the refused request, if it was refused for its size and had any.
    pub sent_images: Option<SentImages>,
}

/// The images whose data was part of a request.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SentImages {
    pub count: usize,
    /// The size of their data together, as sent (base64-encoded).
    pub encoded_bytes: usize,
}

impl SentImages {
    /// Counts the images in `body`, the final body of a request to any provider. An image that
    /// is only referred to, by a URL or a file id, adds nothing to the size and is left out.
    fn in_body(body: &Value) -> Option<Self> {
        let mut found = Self {
            count: 0,
            encoded_bytes: 0,
        };
        for key in ["messages", "input"] {
            found.add(body.get(key));
        }
        (found.count > 0).then_some(found)
    }

    /// Only looks where a provider takes images, so not at the arguments of tool calls.
    fn add(&mut self, parts: Option<&Value>) {
        for part in parts.and_then(Value::as_array).into_iter().flatten() {
            if let Some(data) = inline_image_data(part) {
                self.count += 1;
                self.encoded_bytes += data.len();
            } else {
                // Of a message or a `tool_result`, and of a `function_call_output`.
                self.add(part.get("content"));
                self.add(part.get("output"));
            }
        }
    }
}

impl std::fmt::Display for SentImages {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        const MB: usize = 1024 * 1024;
        let Self {
            count,
            encoded_bytes,
        } = *self;
        let (images, together) = if count == 1 {
            ("image", "")
        } else {
            ("images", " together")
        };
        write!(f, "{count} {images} of ")?;
        if encoded_bytes < MB {
            write!(f, "{} KB", encoded_bytes.div_ceil(1024))?;
        } else {
            let tenths = (encoded_bytes * 10).div_ceil(MB);
            write!(f, "{}.{} MB", tenths / 10, tenths % 10)?;
        }
        write!(f, "{together} (base64-encoded)")
    }
}

/// The data of an image part in the wire format of any provider.
fn inline_image_data(part: &Value) -> Option<&str> {
    match part.get("type")?.as_str()? {
        "image" => part.pointer("/source/data")?.as_str(),
        "input_image" | "image_url" => {
            let wrapper = part.get("image_url")?;
            let url = wrapper.as_str().or_else(|| wrapper.get("url")?.as_str())?;
            let (scheme, rest) = url.split_once(':')?;
            let (_, data) = rest.split_once(',')?;
            scheme.eq_ignore_ascii_case("data").then_some(data)
        }
        _ => None,
    }
}

impl ModelError {
    pub fn new(kind: ModelErrorKind) -> Self {
        Self {
            kind,
            sent_images: None,
        }
    }

    /// Adds what the user needs to know about the images in `body`, the request that failed.
    pub(crate) fn with_sent_images(mut self, body: &Value) -> Self {
        if self.is_request_too_large() {
            self.sent_images = SentImages::in_body(body);
        }
        self
    }

    pub fn cancelled() -> Self {
        Self::new(ModelErrorKind::Cancelled)
    }

    /// Changes the text that came from outside.
    pub(crate) fn map_text(mut self, change: impl Fn(&str) -> String) -> Self {
        if let ModelErrorKind::StreamFailure {
            code: Some(code), ..
        } = &mut self.kind
        {
            *code = change(code);
        }
        match &mut self.kind {
            ModelErrorKind::HttpStatus { body: text, .. }
            | ModelErrorKind::StreamFailure { body: text, .. }
            | ModelErrorKind::StreamInterrupted { message: text }
            | ModelErrorKind::Connection { message: text, .. }
            | ModelErrorKind::JsonDecode { message: text }
            | ModelErrorKind::AuthMissing { message: text }
            | ModelErrorKind::InvalidConfig { message: text } => *text = change(text),
            ModelErrorKind::Cancelled => {}
        }
        self
    }

    pub fn is_cancelled(&self) -> bool {
        matches!(self.kind, ModelErrorKind::Cancelled)
    }

    /// Whether the request was refused because it did not fit the model's context window.
    /// Rate limits (a token-per-minute rejection also says "too large") never count.
    pub fn is_context_overflow(&self) -> bool {
        let status_ok = match &self.kind {
            ModelErrorKind::HttpStatus { status, .. } => matches!(status, 400 | 413 | 422),
            ModelErrorKind::StreamFailure { .. } => true,
            _ => return false,
        };
        let Some(text) = self.text() else {
            return false;
        };
        if !status_ok || is_rate_limit_text(&text) {
            return false;
        }
        // 413 is a size rejection whatever the body says, also as a code inside a stream.
        self.is_413() || names_request_size(&text) || names_context_window(&text)
    }

    /// Whether [`Self::is_context_overflow`] is about the size of the request in bytes, which
    /// images add to, and not about the tokens in the context window. Some APIs report the
    /// latter with a 413 too, so wording about tokens decides.
    pub fn is_request_too_large(&self) -> bool {
        self.is_context_overflow()
            // Not `text`, which has the prompt when a failed response echoes it.
            && self.kind.error_text().is_some_and(|text| {
                // GitHub Models: "Request body too large", but the limit is in tokens.
                let tokens = names_context_window(&text) || text.contains("tokens_limit_reached");
                !tokens && (self.is_413() || names_request_size(&text))
            })
    }

    fn is_413(&self) -> bool {
        match &self.kind {
            ModelErrorKind::HttpStatus { status, .. } => *status == 413,
            ModelErrorKind::StreamFailure { code, .. } => code.as_deref() == Some("413"),
            _ => false,
        }
    }

    /// Lowercased error text: the body, plus the code for a stream failure.
    fn text(&self) -> Option<String> {
        self.kind.text()
    }

    /// The structured `error.param` of an HTTP or stream error body, when it has one.
    fn error_param(&self) -> Option<String> {
        match &self.kind {
            ModelErrorKind::HttpStatus { body, .. }
            | ModelErrorKind::StreamFailure { body, .. } => error_field(body, "param"),
            _ => None,
        }
    }

    /// Whether a structured `error.param` blames a part of the request that steps 4 to 6
    /// cannot repair, such as the tool schemas, whatever words the message contains. `model`
    /// is not listed: a model without vision is what stripping images is for.
    pub fn names_request_parameter(&self) -> bool {
        const ROOTS: &[&str] = &[
            "tools",
            "tool_choice",
            "parallel_tool_calls",
            "functions",
            "function_call",
            "instructions",
            "system",
            "temperature",
            "top_p",
            "text",
            "response_format",
            "metadata",
            "include",
            "stream",
            "stream_options",
            "reasoning",
            "reasoning_effort",
            "thinking",
            "output_config",
            "service_tier",
            "max_tokens",
            "max_output_tokens",
            "max_completion_tokens",
        ];
        self.error_param().is_some_and(|param| {
            let root = param.split(['.', '[']).next().unwrap_or_default();
            ROOTS.contains(&root)
        })
    }

    fn http_status(&self) -> Option<u16> {
        match &self.kind {
            ModelErrorKind::HttpStatus { status, .. } => Some(*status),
            _ => None,
        }
    }

    /// Step 1 of the recovery cascade: an HTTP 400 about a request parameter, not about the
    /// history. It never matches an error naming `messages[N]`, `messages.N`, `input[N]` or
    /// `input.N`, and never a bare `model` in free text (so "this model does not support
    /// image input" is not one).
    ///
    /// With a structured `error.param`, only a top-level parameter name counts. Without
    /// one (Anthropic), the message must begin with `max_tokens:`, `model:`, `output_config:`
    /// or `thinking:`, or be an explicit diagnostic. Google says with `FAILED_PRECONDITION`, or a
    /// message about the "Publisher Model", that the project or the location lacks the model. It
    /// has the same status for a request with too many bytes, which is about the history.
    pub fn is_non_history_config_error(&self) -> bool {
        const PARAMS: &[&str] = &[
            "max_tokens",
            "max_output_tokens",
            "max_completion_tokens",
            "model",
            "reasoning.effort",
            "reasoning_effort",
            "output_config",
            "service_tier",
        ];
        const PREFIXES: &[&str] = &["max_tokens:", "model:", "output_config:", "thinking:"];
        let ModelErrorKind::HttpStatus {
            status: 400, body, ..
        } = &self.kind
        else {
            return false;
        };
        if references_history_item(body) {
            return false;
        }
        let parsed = parse_error_body(body);
        let param = parsed.as_ref().and_then(|v| {
            v.pointer("/error/param")
                .or_else(|| v.get("param"))
                .and_then(Value::as_str)
                .filter(|p| !p.is_empty())
        });
        if let Some(param) = param {
            return PARAMS.contains(&param);
        }
        let message = error_detail(body).to_ascii_lowercase();
        let message = message.trim();
        PREFIXES.iter().any(|p| message.starts_with(p))
            || message.starts_with("publisher model")
            || (error_field(body, "status").is_some_and(|s| s == "FAILED_PRECONDITION")
                && !self.is_context_overflow())
            || message.contains("invalid reasoning effort")
            || message.contains("model not found")
            || message
                .find("model:")
                .is_some_and(|at| message[at..].contains("does not exist"))
    }

    /// Step 3 of the recovery cascade: whether the server refused the history a transcript
    /// edit produced. Not a parameter error, and one of: a context overflow after an edit
    /// that grew the context (an overflow after a shrinking edit is not the edit's fault), any
    /// other HTTP 400, an HTTP 422 that names a content schema problem, or a stream that fails
    /// validation because of unpaired tool calls.
    pub fn rejects_transcript_edit(&self, edit_grew_context: bool) -> bool {
        // A spent quota says nothing about the history, whatever the status.
        if self.is_non_history_config_error() || self.is_quota_exhausted() {
            return false;
        }
        // A structured `error.param` naming a field other than the history (`tools`,
        // `temperature`, ...) is not the edit's fault. `input` and `messages` are the history.
        if let Some(param) = self.error_param()
            && !param.starts_with("input")
            && !param.starts_with("messages")
        {
            return false;
        }
        if self.is_context_overflow() {
            return edit_grew_context;
        }
        match &self.kind {
            ModelErrorKind::HttpStatus { status: 400, .. } => true,
            ModelErrorKind::HttpStatus {
                status: 422, body, ..
            } => names_content_schema_problem(body, self.error_param().as_deref()),
            ModelErrorKind::StreamFailure { .. } => self.is_unpaired_stream_failure(),
            _ => false,
        }
    }

    /// Whether the error is about the history that was sent, so that another history may pass:
    /// anything steps 2 to 6 handle, whatever the session holds now.
    pub fn blames_history(&self) -> bool {
        !self.is_non_history_config_error()
            && !self.is_quota_exhausted()
            && !self.names_request_parameter()
            && (self.is_context_overflow()
                || self.rejects_transcript_edit(true)
                || self.reports_unpaired_tool_calls()
                || self.rejects_image()
                || self.rejects_reasoning())
    }

    /// Step 4: an HTTP 400 or a stream validation failure that reports a tool call without a
    /// result (or a result without a call).
    pub fn reports_unpaired_tool_calls(&self) -> bool {
        self.is_unpaired_stream_failure()
            || (self.http_status() == Some(400) && self.mentions_unpaired_tool_calls())
    }

    fn is_unpaired_stream_failure(&self) -> bool {
        matches!(&self.kind, ModelErrorKind::StreamFailure { code, body, .. }
            if is_validation_failure(code.as_deref(), body))
            && self.mentions_unpaired_tool_calls()
    }

    fn mentions_unpaired_tool_calls(&self) -> bool {
        const MARKERS: &[&str] = &[
            "no tool output found",
            "no tool call found",
            "ids were found without",
            "did not have response messages",
            "must be followed by tool messages",
        ];
        self.text()
            .is_some_and(|t| MARKERS.iter().any(|m| t.contains(m)))
    }

    /// Step 5: an HTTP 400 or 422, or a failure inside a stream, that names image data.
    pub fn rejects_image(&self) -> bool {
        let status_ok = match &self.kind {
            ModelErrorKind::HttpStatus { status, .. } => matches!(status, 400 | 422),
            ModelErrorKind::StreamFailure { .. } => true,
            _ => false,
        };
        status_ok
            && self.text().is_some_and(|t| {
                ["image", "vision", "multimodal"]
                    .iter()
                    .any(|m| t.contains(m))
            })
    }

    /// Step 6: an HTTP 400 that names reasoning items.
    pub fn rejects_reasoning(&self) -> bool {
        if self.thinking_lost_its_prefix() {
            return true;
        }
        // A `thinking.budget_tokens: ...` message is a parameter error, not a bad item.
        let parameter_error = self
            .text()
            .is_some_and(|t| t.contains("thinking.") || t.contains("thinking:"));
        self.http_status() == Some(400)
            && !parameter_error
            && self.text().is_some_and(|t| {
                ["reasoning", "encrypted", "thinking", "signature", "thought"]
                    .iter()
                    .any(|m| t.contains(m))
            })
    }

    /// Anthropic refuses a thinking block when anything before it changed (Claude 5.6 and Fable
    /// 5.2 by default). The changed history is fine without its thinking, so step 6 handles this
    /// even while an edit is pending. The API documents this phrase as the one to match.
    pub fn thinking_lost_its_prefix(&self) -> bool {
        self.http_status() == Some(400)
            && self
                .text()
                .is_some_and(|t| t.contains("the block is bound to a different conversation"))
    }

    /// Step 7: the account is out of quota or credit (not a rate limit, which clears).
    pub fn is_quota_exhausted(&self) -> bool {
        self.kind.is_quota_exhausted()
    }
}

impl ModelErrorKind {
    /// Lowercased error text: the body, plus the code for a stream failure.
    fn text(&self) -> Option<String> {
        match self {
            ModelErrorKind::HttpStatus { body, .. } => Some(body.to_ascii_lowercase()),
            ModelErrorKind::StreamFailure { code, body, .. } => {
                Some(format!("{} {}", code.as_deref().unwrap_or(""), body).to_ascii_lowercase())
            }
            _ => None,
        }
    }

    /// The account is out of quota or credit (not a rate limit, which clears).
    pub fn is_quota_exhausted(&self) -> bool {
        matches!(self, ModelErrorKind::HttpStatus { status: 402, .. })
            || self
                .error_text()
                .is_some_and(|t| names_quota(&t) || t.contains(AMBIGUOUS_QUOTA))
    }

    /// Quota exhaustion that retrying cannot clear, so the transport never retries it, even
    /// as an HTTP 429. Gemini words its per-minute limits as "exceeded your current quota", so
    /// an error with only that wording still retries when it also shows rate-limit evidence (a
    /// retry delay, a per-minute quota, or the words "rate limit").
    pub fn is_unretryable_quota(&self) -> bool {
        const RATE_LIMIT_HINTS: &[&str] = &["retrydelay", "perminute", "per minute", "rate-limit"];
        self.error_text().is_some_and(|t| {
            let rate_limit =
                || is_rate_limit_text(&t) || RATE_LIMIT_HINTS.iter().any(|h| t.contains(h));
            names_quota(&t) || (t.contains(AMBIGUOUS_QUOTA) && !rate_limit())
        })
    }

    /// Lowercased text of the error itself: an HTTP body, or a stream failure's code plus its
    /// error. A `response.failed` event echoes the whole response (instructions, partial
    /// output), whose text must not decide what the error is.
    fn error_text(&self) -> Option<String> {
        match self {
            ModelErrorKind::HttpStatus { body, .. } => Some(body.to_ascii_lowercase()),
            ModelErrorKind::StreamFailure { code, body, .. } => {
                let detail = match parse_error_body(body) {
                    Some(v) => {
                        // The whole error, because the cause may be in `details` or `metadata`.
                        let whole = [
                            v.get("error"),
                            v.pointer("/response/error"),
                            first_choice(&v).and_then(|c| c.get("error")),
                        ];
                        let whole = whole.into_iter().flatten().filter(|e| !e.is_null());
                        // The fields of a flat error, which has no error object.
                        let flat = ["code", "type", "message"]
                            .iter()
                            .filter_map(|k| error_field(body, k));
                        let parts: Vec<_> = whole.map(Value::to_string).chain(flat).collect();
                        parts.join(" ")
                    }
                    None => body.clone(),
                };
                Some(format!("{} {}", code.as_deref().unwrap_or(""), detail).to_ascii_lowercase())
            }
            _ => None,
        }
    }
}

/// Whether lowercased error text says that the request has too many bytes: with Anthropic's error
/// type, or as Vertex AI does in an HTTP 400, "The message size (30037042 bytes) exceeds 30.000MB
/// limit."
fn names_request_size(text: &str) -> bool {
    text.contains("request_too_large")
        || text.split("message size (").skip(1).any(|rest| {
            rest.trim_start_matches(|c: char| c.is_ascii_digit())
                .starts_with(" bytes) exceeds")
        })
}

/// Whether lowercased error text says that the context window of the model is too small.
fn names_context_window(text: &str) -> bool {
    const MARKERS: &[&str] = &[
        "context_length_exceeded",
        "maximum context length",
        "context window",
        "prompt is too long",
        "exceeds the context",
        "reduce the length of the messages",
    ];
    MARKERS.iter().any(|m| text.contains(m))
}

/// Quota wording that Gemini also uses for limits that clear within a minute.
const AMBIGUOUS_QUOTA: &str = "exceeded your current quota";

/// Whether lowercased error text names quota or credit exhaustion unambiguously.
fn names_quota(text: &str) -> bool {
    const MARKERS: &[&str] = &[
        "insufficient_quota",
        "usage_limit_reached",
        "usage limit has been reached",
        "billing_hard_limit_reached",
        "credit balance is too low",
        "insufficient credits",
        "requires more credits",
    ];
    MARKERS.iter().any(|m| text.contains(m))
}

fn is_rate_limit_text(text: &str) -> bool {
    text.contains("rate limit") || text.contains("rate_limit")
}

/// The choice that the Chat provider reads: index 0, or else the first one.
fn first_choice(v: &Value) -> Option<&Value> {
    let all = v.get("choices").and_then(Value::as_array)?;
    all.iter()
        .find(|c| c.get("index").and_then(Value::as_u64).unwrap_or(0) == 0)
        .or(all.first())
}

/// The JSON of an error body. Vertex AI sends the error of a streaming request as the only item of
/// an array, `[{"error": ...}]`, and that of any other request without one.
fn parse_error_body(body: &str) -> Option<Value> {
    match serde_json::from_str(body).ok()? {
        Value::Array(mut items) if items.len() == 1 && items[0].is_object() => items.pop(),
        value => Some(value),
    }
}

/// A string field of the error object in an error body: an HTTP body, a stream `error` event,
/// a `response.failed` event, or the choice that the Chat provider reads (its `error`, or the
/// choice itself when the fields are flat).
fn error_field(body: &str, key: &str) -> Option<String> {
    let v = parse_error_body(body)?;
    let choice = first_choice(&v);
    [
        v.get("error"),
        v.pointer("/response/error"),
        choice.and_then(|c| c.get("error")),
        choice,
        Some(&v),
    ]
    .into_iter()
    .flatten()
    .find_map(|err| err.get(key).and_then(Value::as_str))
    .filter(|s| !s.is_empty())
    .map(str::to_string)
}

/// Whether a stream failure says that the request itself is invalid. The error `type` counts
/// too, because a more specific `code` (`invalid_value`) may hide it, unless the code names a
/// condition that can clear.
pub(crate) fn is_validation_failure(code: Option<&str>, body: &str) -> bool {
    const TYPES: &[&str] = &["validation_error", "invalid_request_error"];
    const TRANSIENT: &[&str] = &["rate_limit", "server_error", "overloaded", "timeout"];
    if let Some(code) = code {
        // OpenRouter puts the upstream HTTP status in `code`.
        if code == "400" || TYPES.contains(&code) {
            return true;
        }
        if code.parse::<u16>().is_ok() || TRANSIENT.iter().any(|t| code.contains(t)) {
            return false;
        }
    }
    error_field(body, "type").is_some_and(|t| TYPES.contains(&t.as_str()))
}

/// Whether `text` names a transcript item by position: `messages[N]`, `messages.N`,
/// `input[N]` or `input.N`.
fn references_history_item(text: &str) -> bool {
    !history_paths(&text.to_ascii_lowercase()).is_empty()
}

/// One mention of a transcript item in an error text.
struct HistoryPath<'a> {
    before: &'a str,
    /// The path inside the item: `.content[0]` for `messages[3].content[0]`.
    inside: &'a str,
    after: &'a str,
}

impl HistoryPath<'_> {
    fn is_content(&self) -> bool {
        self.inside
            .strip_prefix(".content")
            .is_some_and(|rest| rest.is_empty() || rest.starts_with(['.', '[']))
    }
}

/// Every transcript item position in `lower` (already lowercased). The index needs a bracket
/// or a dot (`input1` is a name), and the path must start at the request: a tool schema can
/// have a property called `input` too.
fn history_paths(lower: &str) -> Vec<HistoryPath<'_>> {
    let in_path = |c: char| c.is_ascii_alphanumeric() || "_.[]$".contains(c);
    let mut found = Vec::new();
    for key in ["messages", "input"] {
        for (at, _) in lower.match_indices(key) {
            let before = &lower[..at];
            let parent = &before[before.trim_end_matches(in_path).len()..];
            // In raw JSON text, the `n` of an escaped newline is not a name.
            let escaped = before[..before.len() - parent.len()].ends_with('\\');
            let parent = if escaped {
                parent.get(1..).unwrap_or_default()
            } else {
                parent
            };
            if !matches!(parent, "" | "$." | "body." | "request.") {
                continue;
            }
            let rest = &lower[at + key.len()..];
            // `messages.[2].role` (Chat Completions) is a position too.
            let Some(index) = [".[", "[", "."].iter().find_map(|p| rest.strip_prefix(p)) else {
                continue;
            };
            let tail = index.trim_start_matches(|c: char| c.is_ascii_digit());
            if tail.len() == index.len() {
                continue;
            }
            let tail = tail.strip_prefix(']').unwrap_or(tail);
            let end = tail.find(|c| !in_path(c)).unwrap_or(tail.len());
            found.push(HistoryPath {
                before,
                inside: tail[..end].trim_end_matches('.'),
                after: &tail[end..],
            });
        }
    }
    found
}

/// Whether an HTTP 422 body says that the `content` of a transcript item does not fit the
/// schema. The problem must be reported for that very path, as a deserializer writes it
/// (`messages[1].content: invalid type: ...`, ``messages[1]: missing field `content` ``),
/// before the path (`Invalid type for 'messages[1].content'`), or with the path in
/// `error.param`. Another field's problem in the same body does not count.
fn names_content_schema_problem(body: &str, param: Option<&str>) -> bool {
    const PROBLEMS: &[&str] = &[
        "missing field",
        "invalid type",
        "unknown variant",
        "unknown field",
    ];
    const QUOTES: [char; 4] = ['"', '\'', '`', '\\'];
    let fits = |path: &HistoryPath, text: &str| {
        (path.is_content() && PROBLEMS.iter().any(|p| text.starts_with(p)))
            || (path.inside.is_empty() && text.starts_with("missing field `content`"))
    };
    let lower = body.to_ascii_lowercase();
    if history_paths(&lower).iter().any(|path| {
        let follows = path
            .after
            .trim_start_matches(QUOTES)
            .strip_prefix(':')
            .is_some_and(|text| fits(path, text.trim_start()));
        let before = path.before.trim_end_matches(QUOTES);
        let precedes = [" for", " at", " in"]
            .iter()
            .find_map(|word| before.trim_end().strip_suffix(word))
            .and_then(|text| text.rsplit([':', ';', '\n']).next())
            .is_some_and(|text| {
                fits(
                    path,
                    text.trim_start_matches(|c: char| c == ' ' || QUOTES.contains(&c)),
                )
            });
        follows || precedes
    }) {
        return true;
    }
    let message = error_detail(body).to_ascii_lowercase();
    let param = param.unwrap_or_default().to_ascii_lowercase();
    history_paths(&param)
        .iter()
        .any(|path| path.before.is_empty() && fits(path, message.trim_start()))
}

impl ModelError {
    /// The error for a note to the model: with the numbers of [`Self::sent_images`], but without
    /// the advice to the user.
    pub(crate) fn note_text(&self) -> String {
        let error = self.kind.to_string();
        match &self.sent_images {
            Some(images) => format!(
                "{}; the request had {images}",
                error.trim_end_matches(['.', ':', ' '])
            ),
            None => error,
        }
    }
}

impl std::fmt::Display for ModelError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.note_text())?;
        if self.sent_images.is_some() {
            f.write_str(". To go on, remove images from transcript.json or start a new session.")?;
        }
        Ok(())
    }
}

impl std::fmt::Display for ModelErrorKind {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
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
            ModelErrorKind::AuthMissing { message } | ModelErrorKind::InvalidConfig { message } => {
                write!(f, "{message}")
            }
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
        let Some(value) = parse_error_body(&current) else {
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
    use serde_json::json;

    use super::*;

    /// From Vertex AI, for a streaming request.
    const TOO_MANY_BYTES: &str = r#"[{"error": {"code": 400, "message": "The message size (30037042 bytes) exceeds 30.000MB limit.", "status": "FAILED_PRECONDITION"}}]"#;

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
            ("400 bytes", http(400, TOO_MANY_BYTES), true),
            ("429 bytes", http(429, TOO_MANY_BYTES), false),
            (
                "400 size without a limit",
                http(400, "the message size (12 bytes) is not a multiple of 16"),
                false,
            ),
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

    #[test]
    fn only_a_request_with_too_many_bytes_counts_its_images() {
        let body = json!({"messages": [{"role": "user", "content": [
            {"type": "image", "source": {"type": "base64", "data": "AAAA"}}]}]});
        for (err, want) in [
            (http(413, "Request Entity Too Large"), true),
            (http(413, ""), true),
            (http(400, r#"{"error":{"type":"request_too_large"}}"#), true),
            (http(400, TOO_MANY_BYTES), true),
            (stream(Some("request_too_large"), "too big"), true),
            (stream(Some("413"), "too big"), true),
            // Tokens, not bytes.
            (http(413, "Prompt is too long"), false),
            (
                http(
                    413,
                    r#"{"error":{"type":"request_too_large","message":"Prompt is too long"}}"#,
                ),
                false,
            ),
            (
                http(
                    413,
                    r#"{"error":{"code":"tokens_limit_reached","message":"Request body too large for gpt-4o model. Max size: 8000 tokens."}}"#,
                ),
                false,
            ),
            (stream(Some("413"), "exceeds the context window"), false),
            (http(400, "context_length_exceeded"), false),
            (stream(Some("context_length_exceeded"), ""), false),
            (http(413, "rate limit exceeded"), false),
            (http(500, "request_too_large"), false),
        ] {
            let before = err.to_string();
            let err = err.with_sent_images(&body);
            assert_eq!(err.sent_images.is_some(), want, "{before}");
            assert_eq!(err.to_string() != before, want, "{before}");
        }
        assert_eq!(
            http(413, "").with_sent_images(&body).note_text(),
            "HTTP 413; the request had 1 image of 1 KB (base64-encoded)"
        );
    }

    #[test]
    fn an_echoed_prompt_does_not_decide_whether_a_request_was_too_large() {
        let failed = |code: &str, instructions: &str| {
            let body = json!({"type": "response.failed", "response": {
                "instructions": instructions, "error": {"code": code, "message": "Refused"}}});
            stream(Some(code), &body.to_string())
        };
        for code in ["413", "request_too_large"] {
            assert!(failed(code, "Mind the context window").is_request_too_large());
        }
        let tokens = failed("context_length_exceeded", "Explain request_too_large");
        assert!(tokens.is_context_overflow() && !tokens.is_request_too_large());
        let other = failed("server_error", "Explain request_too_large");
        assert!(!other.is_request_too_large());
    }

    #[test]
    fn images_are_counted_in_every_wire_format() {
        let count = |body: Value| SentImages::in_body(&body).map(|i| (i.count, i.encoded_bytes));
        let anthropic = json!({"type": "image", "source": {"type": "base64", "data": "AAAA"}});
        let body = json!({"messages": [
            {"role": "user", "content": [anthropic, {"type": "text", "text": "x"}]},
            {"role": "assistant", "content": [{"type": "tool_use", "input": {"content": [anthropic]}}]},
            {"role": "user", "content": [{"type": "tool_result", "content": [anthropic]}]},
        ]});
        assert_eq!(count(body), Some((2, 8)));
        let url = "data:image/png;base64,AAAAAAAA";
        let chat = json!({"type": "image_url", "image_url": {"url": url}});
        let body = json!({"messages": [{"role": "user", "content": [chat]},
                                       {"role": "user", "content": "data:image/png;base64,AAAA"}]});
        assert_eq!(count(body), Some((1, 8)));
        let responses = json!({"type": "input_image", "image_url": url});
        let body = json!({"input": [{"role": "user", "content": [responses]},
                                    {"type": "function_call_output", "output": [responses]}]});
        assert_eq!(count(body), Some((2, 16)));
        // These add nothing to the size of the request.
        let body = json!({"input": [{"role": "user", "content": [
            {"type": "input_image", "image_url": "https://a.b/c,d.png"},
            {"type": "input_image", "file_id": "f"},
            {"type": "image", "source": {"type": "url", "url": "https://a.b/c.png"}},
        ]}]});
        assert_eq!(count(body), None);
        assert_eq!(count(json!({"input": "hi"})), None);
    }

    #[test]
    fn the_size_of_the_images_is_readable() {
        const MB: usize = 1024 * 1024;
        for (count, encoded_bytes, want) in [
            (1, 4, "1 image of 1 KB (base64-encoded)"),
            (2, MB - 1, "2 images of 1024 KB together (base64-encoded)"),
            (2, MB, "2 images of 1.0 MB together (base64-encoded)"),
            (
                14,
                129 * MB + 1,
                "14 images of 129.1 MB together (base64-encoded)",
            ),
        ] {
            let images = SentImages {
                count,
                encoded_bytes,
            };
            assert_eq!(images.to_string(), want);
        }
    }
}

#[cfg(test)]
mod classifier_tests {
    use super::*;
    use serde_json::json;

    fn http(status: u16, body: &str) -> ModelError {
        ModelError::new(ModelErrorKind::HttpStatus {
            status,
            body: body.into(),
            retry_after: None,
        })
    }

    #[test]
    fn history_positions_are_recognised() {
        for t in [
            "messages[3].content",
            "messages.3.content",
            "input[2].type",
            "input.2",
            "messages.[2].role",
        ] {
            assert!(references_history_item(t), "{t}");
        }
        for t in [
            "messages: invalid",
            "input1.content",
            "tools[0].properties.input[1]",
            "my_input[1]",
            "input",
            "max_tokens: 5",
            "messages.content",
        ] {
            assert!(!references_history_item(t), "{t}");
        }
    }

    #[test]
    fn config_errors_need_a_parameter_not_a_bare_model() {
        let yes = [
            http(400, r#"{"error":{"message":"x","param":"max_tokens"}}"#),
            http(
                400,
                r#"{"error":{"message":"x","param":"reasoning.effort"}}"#,
            ),
            http(400, r#"{"error":{"message":"max_tokens: 9 > 5"}}"#),
            http(400, "model: foo does not exist"),
            http(400, "Invalid reasoning effort"),
            // In an array, as Vertex AI sends it for a streaming request.
            http(400, r#"[{"error":{"message":"x","param":"max_tokens"}}]"#),
            http(400, r#"[{"error":{"message":"max_tokens: 9 > 5"}}]"#),
        ];
        for e in yes {
            assert!(e.is_non_history_config_error(), "{e}");
        }
        let no = [
            http(400, "this model does not support image input"),
            http(
                400,
                r#"{"error":{"message":"max_tokens: 1","param":"input[1]"}}"#,
            ),
            http(400, r#"{"error":{"message":"bad","param":"tools"}}"#),
            http(400, r#"[{"error":{"message":"model: 1","param":"tools"}}]"#),
            http(400, "messages.3: max_tokens: nope"),
            http(404, "model: foo does not exist"),
            http(500, "max_tokens: 1"),
        ];
        for e in no {
            assert!(!e.is_non_history_config_error(), "{e}");
        }
    }

    #[test]
    fn transcript_edit_rejection_depends_on_growth_for_overflow() {
        let overflow = http(400, "context_length_exceeded");
        assert!(overflow.rejects_transcript_edit(true));
        assert!(!overflow.rejects_transcript_edit(false));
        assert!(http(400, "bad request").rejects_transcript_edit(false));
        assert!(!http(500, "boom").rejects_transcript_edit(true));
        // A top-level parameter other than the history is not an edit rejection.
        assert!(
            !http(400, r#"{"error":{"message":"bad tools","param":"tools"}}"#)
                .rejects_transcript_edit(false)
        );
        assert!(
            http(400, r#"{"error":{"message":"bad","param":"input"}}"#)
                .rejects_transcript_edit(false)
        );
        assert!(
            !http(429, "You've hit the usage limit for requests per minute").is_quota_exhausted()
        );
        assert!(
            !http(400, r#"{"error":{"param":"model","message":"x"}}"#)
                .rejects_transcript_edit(true)
        );
        let broke = http(400, "Your credit balance is too low");
        assert!(!broke.rejects_transcript_edit(true));
    }

    #[test]
    fn a_422_rejects_an_edit_only_for_a_content_schema_problem() {
        for body in [
            "messages[1].content: missing field `type`",
            "input[2].content[0]: unknown variant `foo`, expected `input_text`",
            "Messages.3.Content: Invalid type: integer `5`, expected a string",
            r#"{"error":{"message":"unknown field `x`","param":"messages[1].content"}}"#,
            "messages[2]: missing field `content` at line 1 column 90",
            r#"{"error":{"message":"Invalid type for 'messages[1].content[0]': expected a string"}}"#,
            r#"{"error":{"message":"bad body:\nmessages[1].content: invalid type: map"}}"#,
        ] {
            assert!(http(422, body).rejects_transcript_edit(false), "{body}");
            assert!(!http(500, body).rejects_transcript_edit(false), "{body}");
        }
        for body in [
            "unprocessable",
            "messages[1].content: too long",
            "messages[1].role: unknown variant `x`",
            "messages[1].content_type: unknown field `content_type`",
            "tools[0].content: missing field `type`",
            "missing field `content`",
            r#"{"error":{"message":"messages[1].content: missing field","param":"tools"}}"#,
            // The problem belongs to another field.
            "messages[0].content: too long; tools[0].function: missing field `name`",
            "messages[2].tool_calls[0].function: missing field `content`",
            "tools[0].function.parameters.properties.input1.content: invalid type: map",
            "tools[0].function.parameters.properties.input[1].content: invalid type: map",
        ] {
            assert!(!http(422, body).rejects_transcript_edit(true), "{body}");
        }
    }

    #[test]
    fn a_stream_failure_rejects_an_edit_only_for_unpaired_calls() {
        let stream = |code: Option<&str>, body: &str| {
            ModelError::new(ModelErrorKind::StreamFailure {
                code: code.map(str::to_string),
                body: body.into(),
                retry_after: None,
            })
        };
        let unpaired = "No tool output found for function call call_1.";
        for code in ["validation_error", "invalid_request_error", "400"] {
            assert!(stream(Some(code), unpaired).rejects_transcript_edit(false));
            assert!(!stream(Some(code), "bad request").rejects_transcript_edit(true));
        }
        assert!(!stream(Some("server_error"), unpaired).rejects_transcript_edit(true));
        // A specific code does not hide the validation type, for the transport retries either.
        let typed = |code: &str| {
            let body = json!({"type": "response.failed", "response": {"error": {
                "type": "invalid_request_error", "code": code, "message": unpaired}}});
            stream(Some(code), &body.to_string())
        };
        use barehand_core::retry::RetryErrorClass;
        let specific = typed("invalid_value");
        assert!(specific.rejects_transcript_edit(false));
        assert!(specific.reports_unpaired_tool_calls());
        assert_eq!(retry::classify(&specific.kind), RetryErrorClass::Fatal);
        // Chat Completions hosts may put the error into the choice, nested or flat.
        let error = json!({"type": "invalid_request_error", "code": "invalid_value",
            "param": "tools[0].function", "message": unpaired});
        let mut flat = error.clone();
        flat["index"] = json!(0);
        flat["finish_reason"] = json!("error");
        for choice in [json!({"index": 0, "error": error}), flat] {
            let other = json!({"index": 1, "error": {"type": "server_error", "param": "input"}});
            let body = json!({"choices": [other, choice]}).to_string();
            let err = stream(Some("invalid_value"), &body);
            assert_eq!(retry::classify(&err.kind), RetryErrorClass::Fatal, "{body}");
            assert!(err.reports_unpaired_tool_calls(), "{body}");
            assert!(err.names_request_parameter(), "{body}");
        }
        for code in ["rate_limit_exceeded", "server_error", "503"] {
            let transient = typed(code);
            assert!(!transient.rejects_transcript_edit(false), "{code}");
            assert_ne!(retry::classify(&transient.kind), RetryErrorClass::Fatal);
        }
        assert!(!stream(None, unpaired).rejects_transcript_edit(true));
    }

    #[test]
    fn only_errors_about_the_sent_history_give_an_unsent_edit_its_own_request() {
        for e in [
            http(400, "bad request"),
            http(400, "context_length_exceeded"),
            http(413, "too large"),
            http(422, "Model does not support vision input"),
            http(422, "messages[1].content: invalid type: map"),
            http(
                400,
                r#"{"error":{"message":"cannot load image","param":"url"}}"#,
            ),
        ] {
            assert!(e.blames_history(), "{e}");
        }
        for e in [
            http(400, "max_tokens: 9 > 5"),
            http(
                400,
                "Your credit balance is too low to process image requests",
            ),
            http(
                422,
                r#"{"error":{"message":"unknown field `image`","param":"tools[0]"}}"#,
            ),
            http(422, "unprocessable"),
            http(429, "rate_limit_exceeded"),
            http(500, "image"),
        ] {
            assert!(!e.blames_history(), "{e}");
        }
    }

    #[test]
    fn rate_limits_are_not_overflows() {
        assert!(!http(429, "rate_limit_exceeded: request too large").is_context_overflow());
        assert!(!http(413, "rate limit exceeded").is_context_overflow());
    }
}
