//! OpenAI Responses provider: request building, wire sanitization, the SSE
//! state machine, non-stream validation, digesting, and call pairing.

use std::collections::{BTreeMap, HashSet};
use std::time::SystemTime;

use reqwest::header::{ACCEPT, AUTHORIZATION, CONTENT_TYPE, RETRY_AFTER};
use serde_json::{Map, Value, json};

use super::client::{LazyClient, is_loopback_api_base};
use super::retry::{
    Observer, ResponseStarted, Retried, parse_retry_after, retry_after_ms_from_body, run_with_retry,
};
use super::sse::{SseError, SseFrame, SseReader};
use super::{
    Digest, ModelError, ModelErrorKind, NormalizedResponse, ResponseStatus, SendContext,
    StreamEvent, ToolCall, Usage, canonicalize_json, is_tool_item, map_effort, send_billable,
};
use crate::config::{Config, ProviderKind};
use crate::headers::custom_headers;
use crate::images::{materialize_path_image, wrap_bare_image_item};

/// Why a cut-off tool call must not run.
pub const CUT_OFF_REASON: &str = "response cut off before tool arguments completed";

/// Longest wait for a non-streamed reply (headers arrive only once generation ends).
const NON_STREAM_WAIT: std::time::Duration = std::time::Duration::from_secs(3600);

const UNANSWERED_CALL_OUTPUT: &str =
    "[harness] tool call was interrupted before it produced a result";

pub struct ResponsesProvider {
    client: LazyClient,
    api_key: Option<String>,
}

impl ResponsesProvider {
    pub fn new(client: impl Into<LazyClient>, api_key: Option<String>) -> Self {
        Self {
            client: client.into(),
            api_key,
        }
    }

    pub(crate) fn client(&self) -> &LazyClient {
        &self.client
    }

    /// Send one request through the unified retry loop.
    pub async fn send(&self, ctx: &mut SendContext<'_>) -> Retried<NormalizedResponse> {
        self.send_with(ctx, false).await
    }

    /// [`Self::send`], or with `single` one HTTP request at most.
    pub(crate) async fn send_with(
        &self,
        ctx: &mut SendContext<'_>,
        single: bool,
    ) -> Retried<NormalizedResponse> {
        // Request prep reads, hashes and encodes images; skip it when cancelled.
        if ctx.cancel.is_cancelled() {
            return Retried {
                result: Err(ModelError::cancelled()),
                retry_sleep: std::time::Duration::ZERO,
                last_attempt_after: std::time::Duration::ZERO,
            };
        }
        let headers = match custom_headers(ctx.cfg, ProviderKind::OpenaiResponses) {
            Ok(h) => h,
            Err(e) => {
                return Retried {
                    result: Err(ModelError::new(ModelErrorKind::InvalidConfig {
                        message: e.to_string(),
                    })),
                    retry_sleep: std::time::Duration::ZERO,
                    last_attempt_after: std::time::Duration::ZERO,
                };
            }
        };
        let body = build_body(ctx);
        let bytes = match serde_json::to_vec(&body) {
            Ok(b) => b,
            Err(e) => {
                return Retried {
                    result: Err(ModelError::new(ModelErrorKind::JsonDecode {
                        message: format!("cannot serialize request: {e}"),
                    })),
                    retry_sleep: std::time::Duration::ZERO,
                    last_attempt_after: std::time::Duration::ZERO,
                };
            }
        };
        if let Some(trace) = ctx.trace.as_deref_mut() {
            // A trace failure must never fail the model call.
            let _ = trace.record_value(&body, &bytes);
        }

        let cfg = ctx.cfg;
        let api_base = cfg.effective_api_base().trim_end_matches('/').to_string();
        let url = format!("{api_base}/responses");
        let loopback = is_loopback_api_base(&api_base);
        let session_id = cfg
            .prompt_cache_key
            .then(|| hyphenate_uuid(&ctx.meta.cache_key));
        let retry_cfg = ctx.retry_config(single);
        let cancel = ctx.cancel.clone();
        let observer = ctx.observer;
        let on_abandoned = ctx.on_abandoned;
        // `request_extra` may override `stream`, so read the final body.
        let stream = body
            .get("stream")
            .and_then(Value::as_bool)
            .unwrap_or(cfg.stream);
        let idle = std::time::Duration::from_millis(cfg.stream_idle_timeout_ms);
        // A non-stream server sends nothing until generation finishes, so the
        // idle bound would cap total generation time. Use a long bound instead
        // (the user can still cancel).
        let first_byte_wait = if stream { idle } else { NON_STREAM_WAIT };

        run_with_retry(&retry_cfg, observer, &cancel, async |started| {
            let attempt = async {
                let client = self.client.get().await?;
                let mut req = client
                    .post(&url)
                    .header(CONTENT_TYPE, "application/json")
                    .header(
                        ACCEPT,
                        if stream {
                            "text/event-stream"
                        } else {
                            "application/json"
                        },
                    )
                    .body(bytes.clone());
                if let Some(key) = &self.api_key {
                    req = req.header(AUTHORIZATION, format!("Bearer {key}"));
                }
                if let Some(id) = &session_id {
                    req = req.header("session_id", id);
                }
                // Last, so a custom header replaces a generated one with the same name.
                req = req.headers(headers.clone());
                // A header timeout happens before any stream exists: it is a
                // transient request failure, not a stream interruption.
                let (resp, billable) =
                    send_billable(req, first_byte_wait, loopback, on_abandoned).await?;
                let status = resp.status();
                if !status.is_success() {
                    billable.settle();
                    let retry_after = resp
                        .headers()
                        .get(RETRY_AFTER)
                        .and_then(|v| v.to_str().ok())
                        .and_then(|v| parse_retry_after(v, SystemTime::now()));
                    // The status is already known; a failed body read must not
                    // replace it with a retryable transport error.
                    let body = match tokio::time::timeout(idle, resp.text()).await {
                        Ok(Ok(text)) => text,
                        Ok(Err(e)) => format!("failed to read error body: {}", e.without_url()),
                        Err(_) => format!("failed to read error body: stalled for {idle:?}"),
                    };
                    let retry_after = retry_after.or_else(|| retry_after_ms_from_body(&body));
                    return Err(ModelError::new(ModelErrorKind::HttpStatus {
                        status: status.as_u16(),
                        body,
                        retry_after,
                    }));
                }
                let is_sse = match content_kind(resp.headers().get(CONTENT_TYPE)) {
                    Some(kind) => kind == ContentKind::Sse,
                    None => stream,
                };
                let parsed = if is_sse {
                    read_stream(resp, cfg, &cancel, observer, &started).await?
                } else {
                    let bytes = within(first_byte_wait, "response body", resp.bytes())
                        .await?
                        .map_err(|e| {
                            ModelError::new(ModelErrorKind::StreamInterrupted {
                                message: format!("reading response body: {}", e.without_url()),
                            })
                        })?;
                    let parsed = parse_non_stream(&bytes)?;
                    if let Some(obs) = observer {
                        obs(StreamEvent::Completed);
                    }
                    parsed
                };
                billable.settle();
                Ok(parsed)
            };
            // Here and not at the end, so that a retry reports it too.
            attempt
                .await
                .map_err(|e: ModelError| e.with_sent_images(&body))
        })
        .await
    }

    /// Items the loop appends to the transcript, the runnable tool calls, and
    /// the visible reply text.
    ///
    /// On `Incomplete`, only unfinished or truncated `function_call` items
    /// (status other than `completed`, or arguments that are not valid JSON)
    /// get an `invalid_reason`; earlier completed calls stay runnable.
    pub fn digest(resp: &NormalizedResponse, keep_reasoning_items: bool) -> Digest {
        let empty = Vec::new();
        let output = resp.output.as_array().unwrap_or(&empty);
        let incomplete = resp.status == ResponseStatus::Incomplete;
        let mut items = Vec::new();
        let mut tool_calls = Vec::new();
        let mut reply_text = String::new();
        for item in output {
            match item_type(item) {
                Some("reasoning") if !keep_reasoning_items => continue,
                Some("function_call") => {
                    let arguments = item.get("arguments").and_then(Value::as_str).unwrap_or("");
                    let truncated = incomplete
                        && (item.get("status").and_then(Value::as_str) != Some("completed")
                            || serde_json::from_str::<Value>(arguments).is_err());
                    tool_calls.push(ToolCall {
                        call_id: str_field(item, "call_id"),
                        name: str_field(item, "name"),
                        arguments_json: arguments.to_string(),
                        invalid_reason: truncated.then(|| CUT_OFF_REASON.to_string()),
                    });
                }
                Some("message") => {
                    for part in item
                        .get("content")
                        .and_then(Value::as_array)
                        .into_iter()
                        .flatten()
                    {
                        if item_type(part) == Some("output_text")
                            && let Some(text) = part.get("text").and_then(Value::as_str)
                        {
                            reply_text.push_str(text);
                        }
                    }
                }
                _ => {}
            }
            items.push(item.clone());
        }
        Digest {
            items,
            tool_calls,
            reply_text,
        }
    }

    /// Add a placeholder `function_call_output` right after the contiguous run
    /// of `function_call` / `function_call_output` items holding each call that
    /// no later output answers. Calls are matched to later outputs across the
    /// whole transcript; orphaned earlier outputs answer nothing. Order is
    /// preserved and the result is a fixed point.
    pub fn pair_calls(items: &[Value]) -> Vec<Value> {
        let open = open_call_positions(items);
        let mut next = 0;
        let mut out = Vec::with_capacity(items.len() + open.len());
        for (i, item) in items.iter().enumerate() {
            out.push(item.clone());
            let run_ends = is_call_item(item) && !items.get(i + 1).is_some_and(is_call_item);
            if run_ends {
                while next < open.len() && open[next].0 <= i {
                    out.push(json!({
                        "type": "function_call_output",
                        "call_id": open[next].1,
                        "output": UNANSWERED_CALL_OUTPUT,
                    }));
                    next += 1;
                }
            }
        }
        out
    }
}

/// Replace every image part with a text placeholder, in place, and return how many were
/// replaced. Covers image items, message `content` parts and `function_call_output.output`
/// parts. The placeholder names the image's path when it has one.
pub fn strip_images(items: &mut [Value]) -> usize {
    fn is_image(v: &Value) -> bool {
        matches!(item_type(v), Some("image" | "input_image" | "image_url"))
    }
    fn placeholder(v: &Value) -> Value {
        let what = v
            .get("path")
            .and_then(Value::as_str)
            .map_or("an image".to_string(), |p| format!("image {p}"));
        json!({
            "type": "input_text",
            "text": format!("[harness] {what} was removed: the API rejected image data"),
        })
    }
    let mut count = 0;
    for item in items {
        if is_image(item) {
            // A bare image item becomes a user message so it still has a valid shape.
            *item = json!({"type": "message", "role": "user", "content": [placeholder(item)]});
            count += 1;
            continue;
        }
        let Some(obj) = item.as_object_mut() else {
            continue;
        };
        for key in ["content", "output"] {
            if let Some(Value::Array(parts)) = obj.get_mut(key) {
                for part in parts {
                    if is_image(part) {
                        *part = placeholder(part);
                        count += 1;
                    }
                }
            }
        }
    }
    count
}

/// Remove every `reasoning` item and return how many were removed.
pub fn strip_reasoning(items: &mut Vec<Value>) -> usize {
    let before = items.len();
    items.retain(|i| item_type(i) != Some("reasoning"));
    before - items.len()
}

/// Await `fut`, failing as an interrupted stream if nothing arrives within `idle`.
pub(super) async fn within<T>(
    idle: std::time::Duration,
    what: &str,
    fut: impl Future<Output = T>,
) -> Result<T, ModelError> {
    tokio::time::timeout(idle, fut).await.map_err(|_| {
        ModelError::new(ModelErrorKind::StreamInterrupted {
            message: format!("no {what} received for {idle:?}"),
        })
    })
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum ContentKind {
    Sse,
    Json,
}

/// Decoder implied by a response `Content-Type`; `None` if absent or unrecognized.
pub(super) fn content_kind(value: Option<&reqwest::header::HeaderValue>) -> Option<ContentKind> {
    let text = value?.to_str().ok()?;
    let essence = text.split(';').next()?.trim().to_ascii_lowercase();
    if essence == "text/event-stream" {
        Some(ContentKind::Sse)
    } else if essence == "application/json" || essence.ends_with("+json") {
        Some(ContentKind::Json)
    } else {
        None
    }
}

/// `call_id`s of `function_call` items with no later `function_call_output`
/// anywhere in the transcript. Empty after [`ResponsesProvider::pair_calls`].
pub fn open_calls(items: &[Value]) -> Vec<String> {
    open_call_positions(items)
        .into_iter()
        .map(|(_, id)| id)
        .collect()
}

fn is_call_item(item: &Value) -> bool {
    matches!(
        item_type(item),
        Some("function_call" | "function_call_output")
    )
}

/// `(index, call_id)` of each call not answered by a later output, in
/// transcript order. An output only answers calls that precede it, and one
/// output answers every earlier call with the same id. Linear in `items`.
fn open_call_positions(items: &[Value]) -> Vec<(usize, String)> {
    // Reverse pass: which calls have a later output with their id.
    let mut later_outputs: HashSet<&str> = HashSet::new();
    let mut unanswered = vec![false; items.len()];
    for (i, item) in items.iter().enumerate().rev() {
        let Some(id) = item.get("call_id").and_then(Value::as_str) else {
            continue;
        };
        match item_type(item) {
            Some("function_call_output") => {
                later_outputs.insert(id);
            }
            Some("function_call") => unanswered[i] = !later_outputs.contains(id),
            _ => {}
        }
    }
    // Forward pass: a repeat of an unanswered id in the same run shares one
    // placeholder.
    let mut open = Vec::new();
    let mut in_run: HashSet<&str> = HashSet::new();
    for (i, item) in items.iter().enumerate() {
        if !is_call_item(item) {
            in_run.clear();
        } else if unanswered[i]
            && let Some(id) = item.get("call_id").and_then(Value::as_str)
            && in_run.insert(id)
        {
            open.push((i, id.to_string()));
        }
    }
    open
}

fn item_type(item: &Value) -> Option<&str> {
    item.get("type").and_then(Value::as_str)
}

fn str_field(item: &Value, key: &str) -> String {
    item.get(key)
        .and_then(Value::as_str)
        .unwrap_or_default()
        .to_string()
}

/// Session header value: the 32-hex cache key as a hyphenated UUID.
pub(super) fn hyphenate_uuid(cache_key: &str) -> String {
    uuid::Uuid::parse_str(cache_key)
        .map(|u| u.hyphenated().to_string())
        .unwrap_or_else(|_| cache_key.to_string())
}

// ---------------------------------------------------------------------------
// Request building
// ---------------------------------------------------------------------------

/// The final wire body. `tools` and `instructions` pass through untouched;
/// only `input` items are sanitized and canonicalized.
pub fn build_body(ctx: &SendContext<'_>) -> Value {
    let cfg = ctx.cfg;
    let mut body = Map::new();
    body.insert("model".into(), json!(cfg.effective_model()));
    body.insert("instructions".into(), json!(ctx.system_prompt));
    body.insert("input".into(), Value::Array(wire_items(ctx)));
    body.insert("tools".into(), Value::Array(ctx.tools.to_vec()));
    // Meaningless without tools, and an API may reject it then. `request_extra` is merged
    // last, so its `tools` are the ones sent.
    let has_tools = match cfg.request_extra.get("tools") {
        Some(tools) => tools.as_array().is_some_and(|t| !t.is_empty()),
        None => !ctx.tools.is_empty(),
    };
    if has_tools {
        body.insert("parallel_tool_calls".into(), json!(cfg.parallel_tool_calls));
    }
    let mut reasoning = Map::new();
    reasoning.insert(
        "effort".into(),
        json!(map_effort(
            ProviderKind::OpenaiResponses,
            &cfg.reasoning_effort
        )),
    );
    if let Some(summary) = &cfg.reasoning_summary {
        reasoning.insert("summary".into(), json!(summary));
    }
    body.insert("reasoning".into(), Value::Object(reasoning));
    body.insert("store".into(), json!(false));
    body.insert("include".into(), json!(["reasoning.encrypted_content"]));
    body.insert("stream".into(), json!(cfg.stream));
    if let Some(n) = cfg.max_output_tokens {
        body.insert("max_output_tokens".into(), json!(n));
    }
    if let Some(tier) = &cfg.service_tier {
        body.insert("service_tier".into(), json!(tier));
    }
    if let Some(retention) = &cfg.prompt_cache_retention {
        body.insert("prompt_cache_retention".into(), json!(retention));
    }
    if cfg.prompt_cache_key {
        body.insert("prompt_cache_key".into(), json!(ctx.meta.cache_key));
    }
    for (k, v) in &cfg.request_extra {
        body.insert(k.clone(), v.clone());
    }
    Value::Object(body)
}

/// Sanitize a clone of the transcript items for the wire.
fn wire_items(ctx: &SendContext<'_>) -> Vec<Value> {
    let max_bytes = ctx.cfg.max_image_bytes();
    ctx.items
        .iter()
        .filter_map(|item| {
            let mut item = wrap_bare_image_item(item);
            match item_type(&item) {
                Some("reasoning") => {
                    let has_payload = item
                        .get("encrypted_content")
                        .and_then(Value::as_str)
                        .is_some_and(|s| !s.is_empty());
                    if !has_payload {
                        return None;
                    }
                    strip_id(&mut item);
                }
                Some("message" | "function_call") => strip_id(&mut item),
                _ => {}
            }
            materialize_images(&mut item, ctx, max_bytes);
            Some(canonicalize_json(&item))
        })
        .collect()
}

fn strip_id(item: &mut Value) {
    if let Some(obj) = item.as_object_mut() {
        obj.remove("id");
    }
}

/// Replace `path` image blocks inside `content` / `output` arrays with
/// `input_image` blocks.
fn materialize_images(item: &mut Value, ctx: &SendContext<'_>, max_bytes: usize) {
    let Some(obj) = item.as_object_mut() else {
        return;
    };
    for key in ["content", "output"] {
        let Some(Value::Array(blocks)) = obj.get_mut(key) else {
            continue;
        };
        for block in blocks {
            let is_path_image = item_type(block) == Some("image")
                && (block.get("path").is_some() || block.get("snapshot").is_some());
            if is_path_image {
                *block = materialize_path_image(
                    block,
                    ctx.images_dir,
                    ctx.workdir,
                    ProviderKind::OpenaiResponses,
                    max_bytes,
                );
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Streaming
// ---------------------------------------------------------------------------

async fn read_stream(
    resp: reqwest::Response,
    cfg: &Config,
    cancel: &tokio_util::sync::CancellationToken,
    observer: Observer<'_>,
    started: &ResponseStarted,
) -> Result<NormalizedResponse, ModelError> {
    let idle = std::time::Duration::from_millis(cfg.stream_idle_timeout_ms);
    let mut reader = SseReader::new(Box::pin(resp.bytes_stream()), idle, cancel.clone());
    let mut state = StreamState {
        no_tools: cfg.no_tools,
        ..StreamState::default()
    };
    loop {
        let frame = match reader.next_frame().await {
            Ok(Some(frame)) => frame,
            Ok(None) => {
                return Err(ModelError::new(ModelErrorKind::StreamInterrupted {
                    message: "stream ended before a terminal event".into(),
                }));
            }
            Err(SseError::Cancelled) => return Err(ModelError::cancelled()),
            Err(SseError::Stream(e)) => {
                return Err(ModelError::new(ModelErrorKind::StreamInterrupted {
                    message: format!("stream error: {}", e.without_url()),
                }));
            }
            Err(e) => {
                return Err(ModelError::new(ModelErrorKind::StreamInterrupted {
                    message: e.to_string(),
                }));
            }
        };
        started.mark();
        if let Some(done) = state.on_frame(&frame, observer)? {
            if let Some(obs) = observer {
                obs(StreamEvent::Completed);
            }
            return Ok(done);
        }
    }
}

/// Accumulates `output_item.done` items until a terminal event arrives.
#[derive(Default)]
struct StreamState {
    done: BTreeMap<usize, Value>,
    added: BTreeMap<usize, Value>,
    arguments: BTreeMap<usize, String>,
    no_tools: bool,
}

impl StreamState {
    /// Handle one frame; `Some` once a terminal event produced the response.
    fn on_frame(
        &mut self,
        frame: &SseFrame,
        observer: Observer<'_>,
    ) -> Result<Option<NormalizedResponse>, ModelError> {
        if frame.data.trim() == "[DONE]" {
            return Ok(None);
        }
        let data: Value = serde_json::from_str(&frame.data).map_err(|e| {
            ModelError::new(ModelErrorKind::JsonDecode {
                message: format!("invalid SSE event: {e}"),
            })
        })?;
        let kind = data
            .get("type")
            .and_then(Value::as_str)
            .or(frame.event.as_deref())
            .unwrap_or_default();
        let emit = |ev: StreamEvent| {
            if let Some(obs) = observer {
                obs(ev);
            }
        };
        let index = data
            .get("output_index")
            .and_then(Value::as_u64)
            .map(|i| i as usize);
        match kind {
            "response.output_text.delta" => {
                if let Some(d) = data.get("delta").and_then(Value::as_str) {
                    emit(StreamEvent::TextDelta(d.to_string()));
                }
            }
            "response.reasoning_summary_text.delta" | "response.reasoning_text.delta" => {
                if let Some(d) = data.get("delta").and_then(Value::as_str) {
                    emit(StreamEvent::ReasoningDelta(d.to_string()));
                }
            }
            "response.reasoning_summary_part.done" => emit(StreamEvent::ReasoningPartDone),
            "response.output_item.added" => {
                if let (Some(i), Some(item)) = (index, data.get("item")) {
                    self.added.insert(i, item.clone());
                }
            }
            "response.function_call_arguments.delta" => {
                if let (Some(i), Some(d)) = (index, data.get("delta").and_then(Value::as_str)) {
                    self.arguments.entry(i).or_default().push_str(d);
                }
            }
            "response.output_item.done" => {
                if let (Some(i), Some(item)) = (index, data.get("item")) {
                    self.done.insert(i, item.clone());
                }
            }
            "response.completed" => {
                return Ok(Some(self.finish(&data, ResponseStatus::Completed)));
            }
            "response.incomplete" => {
                return Ok(Some(self.finish(&data, ResponseStatus::Incomplete)));
            }
            "response.failed" => {
                let err = data.pointer("/response/error");
                return Err(stream_failure(err, &frame.data));
            }
            "error" => {
                let err = data.get("error").filter(|e| e.is_object()).or(Some(&data));
                return Err(stream_failure(err, &frame.data));
            }
            _ => {}
        }
        Ok(None)
    }

    fn finish(&mut self, data: &Value, status: ResponseStatus) -> NormalizedResponse {
        let response = data.get("response").unwrap_or(&Value::Null);
        let mut items = std::mem::take(&mut self.done);
        // The terminal event carries the full output; fill any gaps from it.
        if let Some(output) = response.get("output").and_then(Value::as_array) {
            // Array position equals `output_index` as long as the server never
            // skips indices.
            for (i, item) in output.iter().enumerate() {
                items.entry(i).or_insert_with(|| item.clone());
            }
        }
        // A call that started but never finished is kept (cut off) so the loop
        // can answer it with an error rather than silently losing it.
        if status == ResponseStatus::Incomplete {
            for (i, item) in &self.added {
                if item_type(item) != Some("function_call") || items.contains_key(i) {
                    continue;
                }
                let mut item = item.clone();
                if let (Some(obj), Some(args)) = (item.as_object_mut(), self.arguments.get(i)) {
                    obj.insert("arguments".into(), json!(args));
                }
                if let Some(obj) = item.as_object_mut() {
                    obj.insert("status".into(), json!("incomplete"));
                }
                items.insert(*i, item);
            }
        }
        // With `no_tools` any tool item seen must reach the guard in the loop, even one that
        // never finished or whose index another item took: the response is rejected whole.
        if self.no_tools {
            let output = response.get("output").and_then(Value::as_array);
            let seen = output.into_iter().flatten().enumerate();
            for (i, item) in seen.chain(self.added.iter().map(|(i, item)| (*i, item))) {
                if is_tool_item(item) {
                    items.insert(i, item.clone());
                }
            }
        }
        build_response(
            response,
            Value::Array(items.into_values().collect()),
            status,
        )
    }
}

fn stream_failure(err: Option<&Value>, body: &str) -> ModelError {
    let text = |key: &str| {
        err.and_then(|e| e.get(key))
            .and_then(Value::as_str)
            .map(str::to_string)
    };
    // A flat `error` event is its own error object, so its `type` is the event's name.
    let code = text("code").or_else(|| text("type").filter(|t| t != "error"));
    ModelError::new(ModelErrorKind::StreamFailure {
        code,
        body: body.to_string(),
        retry_after: retry_after_ms_from_body(body),
    })
}

// ---------------------------------------------------------------------------
// Non-stream validation and normalization
// ---------------------------------------------------------------------------

/// Validate a non-streamed reply. Non-object JSON, or a `status` that is
/// neither `completed` nor `incomplete`, or a non-array `output`, is
/// `StreamInterrupted`; a non-null `error` is `StreamFailure`.
pub fn parse_non_stream(bytes: &[u8]) -> Result<NormalizedResponse, ModelError> {
    let text = String::from_utf8_lossy(bytes);
    let value: Value = serde_json::from_slice(bytes).map_err(|e| {
        ModelError::new(ModelErrorKind::JsonDecode {
            message: e.to_string(),
        })
    })?;
    let interrupted = |message: &str| {
        ModelError::new(ModelErrorKind::StreamInterrupted {
            message: message.to_string(),
        })
    };
    let Some(obj) = value.as_object() else {
        return Err(interrupted("response is not a JSON object"));
    };
    if let Some(err) = obj.get("error").filter(|e| !e.is_null()) {
        return Err(stream_failure(Some(err), &text));
    }
    let status = match obj.get("status").and_then(Value::as_str) {
        Some("failed") => return Err(stream_failure(None, &text)),
        Some("completed") => ResponseStatus::Completed,
        Some("incomplete") => ResponseStatus::Incomplete,
        other => {
            return Err(interrupted(&format!(
                "response status is {}",
                other.unwrap_or("missing")
            )));
        }
    };
    let Some(output) = obj.get("output").filter(|o| o.is_array()) else {
        return Err(interrupted("response output is not an array"));
    };
    Ok(build_response(&value, output.clone(), status))
}

fn build_response(response: &Value, output: Value, status: ResponseStatus) -> NormalizedResponse {
    let incomplete_details = response
        .get("incomplete_details")
        .filter(|v| !v.is_null())
        .cloned();
    let stop_reason = incomplete_details
        .as_ref()
        .and_then(|d| d.get("reason"))
        .and_then(Value::as_str)
        .map(str::to_string);
    NormalizedResponse {
        usage: parse_usage(response.get("usage")),
        model: response
            .get("model")
            .and_then(Value::as_str)
            .map(str::to_string),
        status,
        incomplete_details,
        refusal: find_refusal(&output),
        stop_reason,
        output,
    }
}

fn parse_usage(usage: Option<&Value>) -> Usage {
    let n = |ptr: &str| {
        usage
            .and_then(|u| u.pointer(ptr))
            .and_then(Value::as_u64)
            .unwrap_or(0)
    };
    Usage {
        // Both counts must be present: `usage: {}` is not a priced call.
        reported: usage.is_some_and(|u| {
            u.get("input_tokens").is_some_and(Value::is_u64)
                && u.get("output_tokens").is_some_and(Value::is_u64)
        }),
        input_tokens: n("/input_tokens"),
        cached_tokens: n("/input_tokens_details/cached_tokens"),
        output_tokens: n("/output_tokens"),
        reasoning_tokens: n("/output_tokens_details/reasoning_tokens"),
        ..Usage::default()
    }
}

fn find_refusal(output: &Value) -> Option<Value> {
    output
        .as_array()?
        .iter()
        .filter_map(|item| item.get("content").and_then(Value::as_array))
        .flatten()
        .find(|part| item_type(part) == Some("refusal"))
        .cloned()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_stream_failure_without_a_code_takes_the_error_type_not_the_event_name() {
        for (err, want) in [
            (json!({"code": "c", "type": "t"}), Some("c")),
            (json!({"code": null, "type": "t"}), Some("t")),
            (json!({"code": null, "type": "error"}), None),
        ] {
            let got = stream_failure(Some(&err), "body");
            let ModelErrorKind::StreamFailure { code, .. } = got.kind else {
                panic!("{got:?}");
            };
            assert_eq!(code.as_deref(), want, "{err}");
        }
    }
}
