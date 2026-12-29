//! Anthropic Messages provider: request building, wire sanitization, 4-slot cache
//! breakpoints, the SSE state machine, non-stream validation, digesting, and call pairing.

use std::collections::{BTreeMap, HashSet};
use std::sync::Mutex;
use std::time::SystemTime;

use barehand_core::cache_points::{select_cache_breakpoints, validate_ttl_order};
use barehand_core::types::{CacheTtl, WireIdx};
use reqwest::StatusCode;
use reqwest::header::{ACCEPT, AUTHORIZATION, CONTENT_TYPE, HeaderMap, RETRY_AFTER, USER_AGENT};
use serde_json::{Map, Value, json};

use super::client::{LazyClient, is_loopback_api_base};
use super::responses::{ContentKind, content_kind, within};
use super::retry::{
    Observer, ResponseStarted, Retried, parse_retry_after, retry_after_ms_from_body, run_with_retry,
};
use super::sse::{SseError, SseFrame, SseReader};
use super::{
    Digest, ModelError, ModelErrorKind, NormalizedResponse, ResponseStatus, SendContext,
    StreamEvent, ToolCall, Usage, canonicalize_json, error_detail, send_billable, vertex,
};
use crate::auth::AuthError;
use crate::config::{
    Config, ConfigError, GOOGLE_ADC, ProviderKind, base_model, claude_version,
    default_max_output_tokens, min_cache_tokens,
};
use crate::google_auth::{GoogleAuth, Token};
use crate::headers::custom_headers;
use crate::images::{materialize_path_image, materialize_unless_cancelled, wrap_bare_image_item};

/// Why a cut-off tool call must not run.
pub const CUT_OFF_REASON: &str = "response cut off before tool input completed";

const ANTHROPIC_VERSION: &str = "2023-06-01";

/// Longest wait for a non-streamed reply (headers arrive only once generation ends).
const NON_STREAM_WAIT: std::time::Duration = std::time::Duration::from_secs(3600);

const UNANSWERED_CALL_OUTPUT: &str =
    "[harness] tool call was interrupted before it produced a result";

/// Rough characters per token, matching the transcript store's estimate.
const CHARS_PER_TOKEN: usize = 4;

/// Smallest `thinking.budget_tokens` the API accepts.
const MIN_BUDGET_TOKENS: u64 = 1024;

pub struct AnthropicProvider {
    client: LazyClient,
    credentials: Credentials,
    /// Instead of the address of Vertex AI.
    #[cfg(test)]
    vertex_base: Option<String>,
}

enum Credentials {
    ApiKey(Option<String>),
    /// For Vertex AI and nothing else.
    Google(Box<GoogleAuth>),
}

impl AnthropicProvider {
    pub fn new(client: impl Into<LazyClient>, api_key: Option<String>) -> Self {
        Self {
            client: client.into(),
            credentials: Credentials::ApiKey(api_key),
            #[cfg(test)]
            vertex_base: None,
        }
    }

    /// For Claude on Vertex AI. Finds the Google credentials, but sends nothing. `client` must
    /// be one that [`LazyClient::new`] made, because it must not follow a redirect with the
    /// access token.
    pub(crate) fn vertex(client: LazyClient) -> Result<Self, AuthError> {
        let google = GoogleAuth::new(client.clone())?;
        Ok(Self {
            client,
            credentials: Credentials::Google(Box::new(google)),
            #[cfg(test)]
            vertex_base: None,
        })
    }

    /// Takes the server at `base` for both Vertex AI and Google's token endpoint (at `/token`).
    #[cfg(test)]
    pub(crate) fn vertex_for_test(credentials: std::path::PathBuf, base: &str) -> Self {
        let client = LazyClient::new(base);
        let token_url = format!("{base}/token");
        let google = GoogleAuth::for_test(client.clone(), credentials, token_url);
        Self {
            client,
            credentials: Credentials::Google(Box::new(google)),
            vertex_base: Some(base.to_string()),
        }
    }

    /// The URL of a request, after a check that the credentials may go there.
    fn url(&self, cfg: &Config, headers: &HeaderMap, stream: bool) -> Result<String, ConfigError> {
        let invalid = |message: String| Err(ConfigError::Validation(message));
        match (&self.credentials, cfg.auth == GOOGLE_ADC) {
            (Credentials::ApiKey(_), false) => {
                let api_base = cfg.effective_api_base();
                return Ok(format!("{}/v1/messages", api_base.trim_end_matches('/')));
            }
            (Credentials::Google(_), true) => {}
            _ => {
                return invalid(format!(
                    "auth {GOOGLE_ADC:?} does not go with the credentials of this provider"
                ));
            }
        }
        vertex::check_headers(headers)?;
        let base = cfg.effective_api_base();
        #[cfg(test)]
        if let Some(base) = &self.vertex_base {
            return vertex::request_url(cfg, base, stream);
        }
        let url = vertex::request_url(cfg, &base, stream)?;
        if !vertex::takes_token(&url) {
            return invalid("this is not an address of Vertex AI".to_string());
        }
        Ok(url)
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
        let cancelled = || Retried {
            result: Err(ModelError::cancelled()),
            retry_sleep: std::time::Duration::ZERO,
            last_attempt_after: std::time::Duration::ZERO,
        };
        if ctx.cancel.is_cancelled() {
            return cancelled();
        }
        let headers = match custom_headers(ctx.cfg, ProviderKind::Anthropic) {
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
        let (images_dir, workdir) = (ctx.images_dir.to_path_buf(), ctx.workdir.to_path_buf());
        let max_bytes = ctx.cfg.max_image_bytes();
        let cancel = ctx.cancel.clone();
        let image = move |block: &Value| {
            materialize_unless_cancelled(
                block,
                &images_dir,
                &workdir,
                ProviderKind::Anthropic,
                max_bytes,
                &|| cancel.is_cancelled(),
            )
        };
        let Ok(prepared) = with_native_images(ctx, image).await else {
            return cancelled();
        };
        let body = build_body(&SendContext {
            items: prepared.as_deref().unwrap_or(ctx.items),
            trace: None,
            cancel: ctx.cancel.clone(),
            ..*ctx
        });
        drop(prepared);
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
        let cfg = ctx.cfg;
        // `request_extra` may override `stream`, so read the final body.
        let stream = body
            .get("stream")
            .and_then(Value::as_bool)
            .unwrap_or(cfg.stream);
        let url = match self.url(cfg, &headers, stream) {
            Ok(url) => url,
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
        if let Some(trace) = ctx.trace.as_deref_mut() {
            // A trace failure must never fail the model call.
            let _ = trace.record_value(&body, &bytes);
        }

        let loopback = is_loopback_api_base(&url);
        let retry_cfg = ctx.retry_config(single);
        let cancel = ctx.cancel.clone();
        let observer = ctx.observer;
        let on_abandoned = ctx.on_abandoned;
        let ttl = cfg.cache_ttl;
        let idle = std::time::Duration::from_millis(cfg.stream_idle_timeout_ms);
        let first_byte_wait = if stream { idle } else { NON_STREAM_WAIT };
        let user_agent = format!("barehand/{}", env!("CARGO_PKG_VERSION"));

        // A new token was asked for after an HTTP 401. That is done once, whatever else a retry is for.
        let mut renewed = false;
        run_with_retry(&retry_cfg, observer, &cancel, async |started| {
            let client = self.client.get().await?;
            let request = |token: Option<&Token>| {
                let mut req = client.post(&url).header(CONTENT_TYPE, "application/json");
                if token.is_none() {
                    // Vertex AI has it in the body.
                    req = req.header("anthropic-version", ANTHROPIC_VERSION);
                }
                req = req
                    .header(USER_AGENT, &user_agent)
                    .header(
                        ACCEPT,
                        if stream {
                            "text/event-stream"
                        } else {
                            "application/json"
                        },
                    )
                    .body(bytes.clone());
                match (&self.credentials, token) {
                    (Credentials::ApiKey(Some(key)), _) => req = req.header("x-api-key", key),
                    (_, Some(token)) => {
                        req = req.header(AUTHORIZATION, token.bearer.clone());
                        if let Some(project) = &token.quota_project {
                            req = req.header("x-goog-user-project", project.clone());
                        }
                    }
                    _ => {}
                }
                // Last, so a custom header replaces a generated one with the same name.
                req.headers(headers.clone())
            };
            // The last access token that was sent.
            let used = Mutex::new(None::<Token>);
            let attempt = async {
                let mut token = match &self.credentials {
                    Credentials::ApiKey(_) => None,
                    Credentials::Google(google) => Some(google.token().await?),
                };
                let send = |req| send_billable(req, first_byte_wait, loopback, on_abandoned);
                used.lock().unwrap().clone_from(&token);
                let (mut resp, mut billable) = send(request(token.as_ref())).await?;
                if let (Credentials::Google(google), Some(refused)) = (&self.credentials, &token)
                    && resp.status() == StatusCode::UNAUTHORIZED
                {
                    google.forget(refused).await;
                    if !single && !renewed {
                        renewed = true;
                        billable.settle();
                        let new = google.token().await?;
                        *used.lock().unwrap() = Some(new.clone());
                        (resp, billable) = send(request(Some(&new))).await?;
                        if resp.status() == StatusCode::UNAUTHORIZED {
                            google.forget(&new).await;
                        }
                        token = Some(new);
                    }
                }
                let status = resp.status();
                if !status.is_success() {
                    billable.settle();
                    let retry_after = resp
                        .headers()
                        .get(RETRY_AFTER)
                        .and_then(|v| v.to_str().ok())
                        .and_then(|v| parse_retry_after(v, SystemTime::now()));
                    let body = match tokio::time::timeout(idle, resp.text()).await {
                        Ok(Ok(text)) => text,
                        Ok(Err(e)) => format!("failed to read error body: {}", e.without_url()),
                        Err(_) => format!("failed to read error body: stalled for {idle:?}"),
                    };
                    if token.is_some() && status == StatusCode::UNAUTHORIZED {
                        let tried = if renewed { "a new" } else { "the" };
                        return Err(ModelError::new(ModelErrorKind::AuthMissing {
                            message: format!(
                                "Vertex AI refused {tried} access token for the Google \
                                 credentials (HTTP 401): {}",
                                error_detail(&body)
                            ),
                        }));
                    }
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
                    read_stream(resp, cfg, &cancel, observer, &started, ttl).await?
                } else {
                    let bytes = within(first_byte_wait, "response body", resp.bytes())
                        .await?
                        .map_err(|e| {
                            ModelError::new(ModelErrorKind::StreamInterrupted {
                                message: format!("reading response body: {}", e.without_url()),
                            })
                        })?;
                    let parsed = parse_non_stream(&bytes, ttl)?;
                    if let Some(obs) = observer {
                        obs(StreamEvent::Completed);
                    }
                    parsed
                };
                billable.settle();
                Ok(parsed)
            };
            // Here and not at the end, so that a retry reports it too.
            attempt.await.map_err(|e: ModelError| {
                let e = e.with_sent_images(&body);
                match &*used.lock().unwrap() {
                    // The server may have quoted it.
                    Some(token) => e.map_text(|text| token.redact(text)),
                    None => e,
                }
            })
        })
        .await
    }

    /// Items the loop appends to the transcript (one `assistant` message), the runnable
    /// tool calls, and the visible reply text.
    ///
    /// Thinking blocks are kept when `keep_reasoning_items` is set, and always when the reply
    /// calls a tool (the API requires them back on the next request). On `Incomplete`, only
    /// the `tool_use` blocks recorded as unfinished get an `invalid_reason`; earlier
    /// completed calls stay runnable.
    pub fn digest(resp: &NormalizedResponse, keep_reasoning_items: bool) -> Digest {
        let empty = Vec::new();
        let output = resp.output.as_array().unwrap_or(&empty);
        let unfinished: HashSet<&str> = resp
            .incomplete_details
            .as_ref()
            .and_then(|d| d.get("unfinished_tool_use"))
            .and_then(Value::as_array)
            .into_iter()
            .flatten()
            .filter_map(Value::as_str)
            .collect();
        let has_tool_use = output.iter().any(|b| block_type(b) == Some("tool_use"));
        let mut content = Vec::new();
        let mut tool_calls = Vec::new();
        let mut reply_text = String::new();
        for block in output {
            match block_type(block) {
                Some("thinking" | "redacted_thinking")
                    if !(keep_reasoning_items || has_tool_use) =>
                {
                    continue;
                }
                Some("text") => {
                    let text = block.get("text").and_then(Value::as_str).unwrap_or("");
                    if text.trim().is_empty() {
                        continue;
                    }
                    reply_text.push_str(text);
                }
                Some("tool_use") => {
                    let id = str_field(block, "id");
                    let input = block.get("input").cloned().unwrap_or_else(|| json!({}));
                    let truncated = unfinished.contains(id.as_str());
                    tool_calls.push(ToolCall {
                        arguments_json: serde_json::to_string(&input)
                            .unwrap_or_else(|_| "{}".into()),
                        name: str_field(block, "name"),
                        invalid_reason: truncated.then(|| CUT_OFF_REASON.to_string()),
                        call_id: id,
                    });
                }
                _ => {}
            }
            content.push(block.clone());
        }
        let items = if content.is_empty() {
            Vec::new()
        } else {
            vec![json!({"role": "assistant", "content": content})]
        };
        Digest {
            items,
            tool_calls,
            reply_text,
        }
    }

    /// Answer every `tool_use` that its immediately following `user` message leaves open.
    ///
    /// When that message already holds `tool_result` blocks (a partial recovery), the missing
    /// synthetic results (`is_error: true`) join it, after its last `tool_result`; otherwise a
    /// new `user` message follows the `assistant` message. The result is a fixed point.
    pub fn pair_calls(items: &[Value]) -> Vec<Value> {
        let mut out: Vec<Value> = Vec::with_capacity(items.len());
        let mut i = 0;
        while i < items.len() {
            let item = &items[i];
            out.push(item.clone());
            let ids = tool_use_ids(item);
            i += 1;
            if ids.is_empty() {
                continue;
            }
            let next = items.get(i);
            let answered = consecutive_user_result_ids(items, i);
            let missing: Vec<Value> = ids
                .iter()
                .filter(|id| !answered.contains(*id))
                .map(|id| synthetic_result(id))
                .collect();
            if missing.is_empty() {
                continue;
            }
            match next {
                Some(user) if has_tool_result(user) => {
                    let mut merged = user.clone();
                    insert_results(&mut merged, missing);
                    out.push(merged);
                    i += 1;
                }
                _ => out.push(json!({"role": "user", "content": missing})),
            }
        }
        out
    }
}

/// Replace every image block with a text placeholder, in place, and return how many were
/// replaced. Covers bare image items, message `content` blocks and `tool_result.content`.
pub fn strip_images(items: &mut [Value]) -> usize {
    fn placeholder(v: &Value) -> Value {
        let what = v
            .get("path")
            .and_then(Value::as_str)
            .map_or("an image".to_string(), |p| format!("image {p}"));
        json!({
            "type": "text",
            "text": format!("[harness] {what} was removed: the API rejected image data"),
        })
    }
    fn strip_blocks(blocks: &mut [Value]) -> usize {
        let mut count = 0;
        for block in blocks {
            if block_type(block) == Some("image") {
                *block = placeholder(block);
                count += 1;
            } else if block_type(block) == Some("tool_result")
                && let Some(Value::Array(inner)) = block.get_mut("content")
            {
                count += strip_blocks(inner);
            }
        }
        count
    }
    let mut count = 0;
    for item in items {
        if block_type(item) == Some("image") && item.get("role").is_none() {
            *item = json!({"role": "user", "content": [placeholder(item)]});
            count += 1;
        } else if let Some(Value::Array(blocks)) = item.get_mut("content") {
            count += strip_blocks(blocks);
        }
    }
    count
}

/// Remove every `thinking` and `redacted_thinking` block (and any message that leaves empty)
/// and return how many blocks were removed.
pub fn strip_reasoning(items: &mut Vec<Value>) -> usize {
    let mut count = 0;
    for item in items.iter_mut() {
        if let Some(Value::Array(blocks)) = item.get_mut("content") {
            let before = blocks.len();
            blocks.retain(|b| !matches!(block_type(b), Some("thinking" | "redacted_thinking")));
            count += before - blocks.len();
        }
    }
    items.retain(
        |item| !matches!(item.get("content"), Some(Value::Array(blocks)) if blocks.is_empty()),
    );
    count
}

/// `tool_use` ids with no `tool_result` in the immediately following `user` turn
/// (including consecutive `user` messages, which Anthropic combines), in transcript order.
/// Empty after [`AnthropicProvider::pair_calls`].
pub fn open_calls(items: &[Value]) -> Vec<String> {
    let mut open = Vec::new();
    for (i, item) in items.iter().enumerate() {
        let ids = tool_use_ids(item);
        if ids.is_empty() {
            continue;
        }
        let answered = consecutive_user_result_ids(items, i + 1);
        open.extend(ids.into_iter().filter(|id| !answered.contains(id)));
    }
    open
}

/// All `tool_result` ids across the contiguous run of `role: "user"` messages starting at
/// `start`.
fn consecutive_user_result_ids(items: &[Value], start: usize) -> HashSet<String> {
    let mut answered = HashSet::new();
    for msg in &items[start..] {
        if msg.get("role").and_then(Value::as_str) != Some("user") {
            break;
        }
        answered.extend(result_ids(msg));
    }
    answered
}

/// The transcript message that answers `call_id`.
pub fn tool_result_message(call_id: &str, output: &str) -> Value {
    json!({
        "role": "user",
        "content": [{"type": "tool_result", "tool_use_id": call_id, "content": output}],
    })
}

/// A `user` message holding `parts` as text blocks.
pub fn user_message(parts: &[&str]) -> Value {
    json!({
        "role": "user",
        "content": parts
            .iter()
            .map(|t| json!({"type": "text", "text": t}))
            .collect::<Vec<_>>(),
    })
}

/// Put `result` (from [`tool_result_message`]) where `call_id`'s answer belongs: in the
/// `user` message after the `assistant` message that made the call, joining the results
/// already there. Appends when no message made the call.
pub fn insert_tool_result(items: &mut Vec<Value>, call_id: &str, result: Value) {
    let Some(at) = items
        .iter()
        .rposition(|i| tool_use_ids(i).iter().any(|id| id == call_id))
    else {
        items.push(result);
        return;
    };
    let blocks: Vec<Value> = result
        .get("content")
        .and_then(Value::as_array)
        .cloned()
        .unwrap_or_default();
    match items.get_mut(at + 1) {
        Some(next) if has_tool_result(next) => insert_results(next, blocks),
        _ => items.insert(at + 1, result),
    }
}

fn synthetic_result(id: &str) -> Value {
    json!({
        "type": "tool_result",
        "tool_use_id": id,
        "is_error": true,
        "content": UNANSWERED_CALL_OUTPUT,
    })
}

/// Add `results` to `message`'s content right after its last `tool_result` block (they must
/// precede any other block in the message).
fn insert_results(message: &mut Value, results: Vec<Value>) {
    let Some(Value::Array(blocks)) = message.get_mut("content") else {
        return;
    };
    let at = blocks
        .iter()
        .rposition(|b| block_type(b) == Some("tool_result"))
        .map_or(0, |p| p + 1);
    for (offset, r) in results.into_iter().enumerate() {
        blocks.insert(at + offset, r);
    }
}

fn is_role(item: &Value, role: &str) -> bool {
    item.get("role").and_then(Value::as_str) == Some(role)
}

fn tool_use_ids(item: &Value) -> Vec<String> {
    if !is_role(item, "assistant") {
        return Vec::new();
    }
    item.get("content")
        .and_then(Value::as_array)
        .into_iter()
        .flatten()
        .filter(|b| block_type(b) == Some("tool_use"))
        .filter_map(|b| b.get("id").and_then(Value::as_str))
        .map(str::to_string)
        .collect()
}

fn result_ids(item: &Value) -> HashSet<String> {
    if !is_role(item, "user") {
        return HashSet::new();
    }
    item.get("content")
        .and_then(Value::as_array)
        .into_iter()
        .flatten()
        .filter(|b| block_type(b) == Some("tool_result"))
        .filter_map(|b| b.get("tool_use_id").and_then(Value::as_str))
        .map(str::to_string)
        .collect()
}

fn has_tool_result(item: &Value) -> bool {
    is_role(item, "user")
        && item
            .get("content")
            .and_then(Value::as_array)
            .is_some_and(|c| c.iter().any(|b| block_type(b) == Some("tool_result")))
}

fn block_type(block: &Value) -> Option<&str> {
    block.get("type").and_then(Value::as_str)
}

fn str_field(item: &Value, key: &str) -> String {
    item.get(key)
        .and_then(Value::as_str)
        .unwrap_or_default()
        .to_string()
}

// ---------------------------------------------------------------------------
// Request building
// ---------------------------------------------------------------------------

/// How the model takes a thinking budget.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ThinkingMode {
    /// `thinking: {"type": "adaptive"}` plus `output_config.effort` (Claude 4.6+ and 5.x).
    Adaptive,
    /// `thinking: {"type": "enabled", "budget_tokens": N}` (Claude 3.7 to 4.5).
    Budget,
    /// The model has no extended thinking (or is not a recognized Claude ID).
    None,
}

pub fn thinking_mode(model: &str) -> ThinkingMode {
    let lower = model.to_ascii_lowercase();
    match claude_version(model) {
        Some(v) if v >= (4, 6) => ThinkingMode::Adaptive,
        Some(v) if v >= (3, 7) => ThinkingMode::Budget,
        Some(_) => ThinkingMode::None,
        // An unversioned Claude alias ("claude-opus-latest") is current.
        None if lower.contains("claude-") => ThinkingMode::Adaptive,
        None => ThinkingMode::None,
    }
}

/// Whether thinking cannot be turned off: the model rejects `thinking: {"type": "disabled"}`
/// and thinks when the field is left out. See "Thinking types by model" in
/// https://platform.claude.com/docs/en/build-with-claude/thinking/reference/configuration
/// (checked 2026-12-22).
pub fn always_thinks(model: &str) -> bool {
    let m = base_model(model).to_ascii_lowercase();
    if m.starts_with("claude-fable") || m.starts_with("claude-mythos") {
        return true;
    }
    (m.starts_with("claude-opus") || m.starts_with("claude-sonnet"))
        && claude_version(model).is_some_and(|v| v >= (5, 5))
}

/// Whether the model thinks when the field is left out, but accepts
/// `thinking: {"type": "disabled"}`. Same source as [`always_thinks`]. Only known models: an
/// unknown one could reject the field.
pub fn thinks_unless_disabled(model: &str) -> bool {
    let m = base_model(model).to_ascii_lowercase();
    match claude_version(model) {
        Some((5, 0)) => m.starts_with("claude-opus") || m.starts_with("claude-sonnet"),
        Some((5, 5)) => m.starts_with("claude-haiku"),
        _ => false,
    }
}

/// Whether the configured effort asks for no thinking.
pub fn is_effort_off(effort: &str) -> bool {
    matches!(effort, "off" | "none")
}

/// Whether the model accepts `output_config.effort: "xhigh"`.
fn accepts_xhigh(model: &str) -> bool {
    claude_version(model).is_some_and(|v| v >= (4, 7))
}

fn effort_for(model: &str, effort: &str) -> String {
    match effort {
        "xhigh" if !accepts_xhigh(model) => "high".to_string(),
        // OpenAI spellings.
        "minimal" => "low".to_string(),
        other => other.to_string(),
    }
}

fn budget_for(effort: &str, max_tokens: u64) -> Option<u64> {
    let wanted = match effort {
        "low" | "minimal" => 1024,
        "medium" => 4096,
        "high" => 8192,
        _ => 24_576,
    };
    // `budget_tokens` must stay under `max_tokens`, leaving room for the answer.
    let budget = wanted.min(max_tokens / 4 * 3);
    (budget >= MIN_BUDGET_TOKENS).then_some(budget)
}

fn cache_control_obj(ttl: CacheTtl) -> Value {
    match ttl {
        CacheTtl::FiveMin => json!({"type": "ephemeral"}),
        CacheTtl::OneHour => json!({"type": "ephemeral", "ttl": "1h"}),
    }
}

/// The final wire body. `tools` and `system` keep their authored order; only `messages` are
/// sanitized and canonicalized.
pub fn build_body(ctx: &SendContext<'_>) -> Value {
    let cfg = ctx.cfg;
    let vertex = cfg.uses_vertex();
    let model = if vertex {
        // `request_extra.model` goes into the URL, so it cannot be the alias of a gateway.
        cfg.request_model()
    } else {
        cfg.effective_model()
    };
    let stream = cfg
        .request_extra
        .get("stream")
        .and_then(Value::as_bool)
        .unwrap_or(cfg.stream);
    let max_tokens = cfg
        .max_output_tokens
        .unwrap_or_else(|| default_max_output_tokens(model, stream));
    let tools: Vec<Value> = ctx.tools.iter().map(wire_tool).collect();

    let mut wire = wire_messages(ctx, &|block| {
        materialize_path_image(
            block,
            ctx.images_dir,
            ctx.workdir,
            ProviderKind::Anthropic,
            cfg.max_image_bytes(),
        )
    });
    let final_tools = cfg
        .request_extra
        .get("tools")
        .cloned()
        .unwrap_or_else(|| Value::Array(tools));
    let final_system = cfg
        .request_extra
        .get("system")
        .cloned()
        .unwrap_or_else(|| json!(ctx.system_prompt));
    let mut prefix_ttls = tool_cache_ttls(&final_tools);
    prefix_ttls.extend(system_cache_ttls(&final_system));
    let explicit_top_ttl = cfg
        .request_extra
        .get("cache_control")
        .and_then(parse_cache_ttl);
    let add_top_level = apply_cache_points(
        cfg,
        model,
        &final_system,
        &final_tools,
        &mut wire.messages,
        &wire.transcript_to_wire,
        &ctx.meta.cache_anchors,
        &prefix_ttls,
        explicit_top_ttl,
    );

    let mut body = Map::new();
    if vertex {
        // The URL has the model.
        body.insert("anthropic_version".into(), json!(vertex::ANTHROPIC_VERSION));
    } else {
        body.insert("model".into(), json!(model));
    }
    body.insert("max_tokens".into(), json!(max_tokens));
    body.insert("system".into(), final_system);
    body.insert("messages".into(), Value::Array(wire.messages));
    let has_tools = final_tools.as_array().is_some_and(|a| !a.is_empty());
    if has_tools || cfg.request_extra.contains_key("tools") {
        body.insert("tools".into(), final_tools);
        if has_tools && !cfg.parallel_tool_calls {
            body.insert(
                "tool_choice".into(),
                json!({"type": "auto", "disable_parallel_tool_use": true}),
            );
        }
    }
    body.insert("stream".into(), json!(stream));
    let model = cfg.thinking_model();
    let mut effort = cfg.reasoning_effort.as_str();
    if is_effort_off(effort) && always_thinks(model) {
        // The least thinking these models allow. Without it they think at their default effort.
        effort = "low";
    }
    if is_effort_off(effort) {
        if thinks_unless_disabled(model) {
            // Without `output_config`: Opus 5 and Haiku 5.5 reject this at `xhigh` and `max`, and
            // their default effort is lower.
            body.insert("thinking".into(), json!({"type": "disabled"}));
        }
    } else {
        match thinking_mode(model) {
            ThinkingMode::Adaptive => {
                body.insert("thinking".into(), json!({"type": "adaptive"}));
                body.insert(
                    "output_config".into(),
                    json!({"effort": effort_for(model, effort)}),
                );
            }
            ThinkingMode::Budget => {
                if let Some(budget) = budget_for(effort, max_tokens) {
                    body.insert(
                        "thinking".into(),
                        json!({"type": "enabled", "budget_tokens": budget}),
                    );
                }
            }
            ThinkingMode::None => {}
        }
    }
    if add_top_level {
        body.insert("cache_control".into(), cache_control_obj(cfg.cache_ttl));
    }
    if let Some(tier) = &cfg.service_tier {
        body.insert("service_tier".into(), json!(tier));
    }
    for (k, v) in &cfg.request_extra {
        if !(vertex && k == "model") {
            body.insert(k.clone(), v.clone());
        }
    }
    Value::Object(body)
}

/// The harness declares tools in the Responses shape; Anthropic wants `input_schema`.
/// Tools already in Anthropic's shape (and server tools) pass through unchanged.
fn wire_tool(tool: &Value) -> Value {
    let Some(obj) = tool.as_object() else {
        return tool.clone();
    };
    if obj.get("type").and_then(Value::as_str) != Some("function")
        || !obj.contains_key("parameters")
    {
        return tool.clone();
    }
    let mut out = Map::new();
    for (k, v) in obj {
        match k.as_str() {
            "type" | "strict" => {}
            "parameters" => {
                out.insert("input_schema".into(), v.clone());
            }
            _ => {
                out.insert(k.clone(), v.clone());
            }
        }
    }
    Value::Object(out)
}

/// Top-level `cache_control` markers attached to tool definitions (in order), ignoring any
/// schema properties inside `input_schema`.
fn tool_cache_ttls(tools: &Value) -> Vec<CacheTtl> {
    tools
        .as_array()
        .into_iter()
        .flatten()
        .filter_map(|tool| tool.get("cache_control").and_then(parse_cache_ttl))
        .collect()
}

/// Top-level `cache_control` markers attached to `system` blocks (in order).
fn system_cache_ttls(system: &Value) -> Vec<CacheTtl> {
    match system {
        Value::Array(blocks) => blocks
            .iter()
            .filter_map(|b| b.get("cache_control").and_then(parse_cache_ttl))
            .collect(),
        Value::Object(_) => system
            .get("cache_control")
            .and_then(parse_cache_ttl)
            .into_iter()
            .collect(),
        _ => Vec::new(),
    }
}

pub(crate) fn parse_cache_ttl(v: &Value) -> Option<CacheTtl> {
    let obj = v.as_object()?;
    match obj.get("ttl").and_then(Value::as_str) {
        Some("1h") => Some(CacheTtl::OneHour),
        _ => Some(CacheTtl::FiveMin),
    }
}

struct Wire {
    messages: Vec<Value>,
    /// Wire index of each transcript item, or `None` when it was dropped.
    transcript_to_wire: Vec<Option<usize>>,
}

/// The wire index of each transcript item, or `None` for one that is not sent.
#[cfg(feature = "cli")]
pub(crate) fn wire_indices(ctx: &SendContext<'_>) -> Vec<Option<usize>> {
    // Which messages are sent does not depend on what is in an image, so none is read.
    wire_messages(ctx, &|_| json!({"type": "text", "text": "image"})).transcript_to_wire
}

/// The items of `ctx` with the native blocks that `image` makes for their `path` images, or
/// `None` if they have none. Works on a thread of its own, since a large image can take seconds
/// the first time. If that fails, the result is `None` too, and [`build_body`] does the work.
/// Does not wait for the thread once `ctx` is cancelled, which is the only error.
async fn with_native_images(
    ctx: &SendContext<'_>,
    image: impl Fn(&Value) -> Value + Send + 'static,
) -> Result<Option<Vec<Value>>, ModelError> {
    if !ctx.items.iter().any(has_path_image) {
        return Ok(None);
    }
    let mut items: Vec<Value> = ctx.items.iter().map(wrap_bare_image_item).collect();
    let cancel = ctx.cancel.clone();
    let (done, result) = tokio::sync::oneshot::channel();
    // Not `spawn_blocking`: the runtime would wait for it at exit.
    let worker = std::thread::Builder::new()
        .name("images".into())
        .spawn(move || {
            let blocks = items
                .iter_mut()
                .filter_map(|item| item.get_mut("content")?.as_array_mut())
                .flatten();
            for block in blocks {
                materialize_images(block, &|b| {
                    // Nobody waits for the result any more.
                    if cancel.is_cancelled() {
                        return b.clone();
                    }
                    image(b)
                });
            }
            let _ = done.send(items);
        });
    if worker.is_err() {
        return Ok(None);
    }
    tokio::select! {
        biased;
        () = ctx.cancel.cancelled() => Err(ModelError::cancelled()),
        items = result => Ok(items.ok()),
    }
}

/// Whether [`materialize_images`] has something to replace in `item`.
fn has_path_image(item: &Value) -> bool {
    is_path_image(item)
        || item
            .get("content")
            .and_then(Value::as_array)
            .is_some_and(|blocks| blocks.iter().any(has_path_image))
}

/// Sanitize a clone of the transcript items for the wire. `image` makes the block that is sent
/// for a `path` image block.
fn wire_messages(ctx: &SendContext<'_>, image: &dyn Fn(&Value) -> Value) -> Wire {
    let mut messages = Vec::with_capacity(ctx.items.len());
    let mut transcript_to_wire = Vec::with_capacity(ctx.items.len());
    for item in ctx.items {
        match wire_message(item, ctx, image) {
            Some(msg) => {
                transcript_to_wire.push(Some(messages.len()));
                messages.push(msg);
            }
            None => transcript_to_wire.push(None),
        }
    }
    Wire {
        messages,
        transcript_to_wire,
    }
}

fn wire_message(
    item: &Value,
    ctx: &SendContext<'_>,
    image: &dyn Fn(&Value) -> Value,
) -> Option<Value> {
    let mut msg = wrap_bare_image_item(item);
    let obj = msg.as_object_mut()?;
    // Never a mid-conversation `system` message: fold it into a `user` turn.
    let role = match obj.get("role").and_then(Value::as_str)? {
        r @ ("user" | "assistant") => r.to_string(),
        "system" | "developer" => "user".to_string(),
        _ => return None,
    };
    obj.insert("role".into(), json!(role));
    let blocks = match obj.remove("content")? {
        Value::String(s) => vec![json!({"type": "text", "text": s})],
        Value::Array(a) => a,
        _ => return None,
    };
    let blocks: Vec<Value> = blocks
        .into_iter()
        .filter(keep_block)
        .map(|mut b| {
            materialize_images(&mut b, image);
            b
        })
        .collect();
    // The request has no `tools`, and some endpoints reject tool blocks without them.
    let blocks = if ctx.cfg.no_tools {
        blocks.into_iter().flat_map(flatten_tool_block).collect()
    } else {
        blocks
    };
    if blocks.is_empty() {
        return None;
    }
    obj.insert("content".into(), Value::Array(blocks));
    strip_cache_control_keys(&mut msg);
    Some(canonicalize_json(&msg))
}

/// Rewrites a tool call or result of an earlier turn as text, provider-hosted ones
/// (`server_tool_use`, `web_search_tool_result`, ...) included, and drops `citations`, which
/// may point at such results. The call id stays in both labels, since parallel results may
/// come in any order. Images of a `tool_result` are kept. Other blocks pass through.
fn flatten_tool_block(mut block: Value) -> Vec<Value> {
    let text = |s: String| json!({"type": "text", "text": s});
    let kind = block_type(&block).unwrap_or_default().to_string();
    if matches!(
        kind.as_str(),
        "tool_use" | "server_tool_use" | "mcp_tool_use"
    ) {
        // Sorted here: `canonicalize_json` cannot reach inside the string later.
        let input = block
            .get("input")
            .map_or_else(String::new, |i| canonicalize_json(i).to_string());
        return vec![text(format!(
            "[earlier tool call {}: {} {input}]",
            str_field(&block, "id"),
            str_field(&block, "name")
        ))];
    }
    if !kind.ends_with("tool_result") {
        if kind == "text"
            && let Some(obj) = block.as_object_mut()
        {
            obj.remove("citations");
        }
        return vec![block];
    }
    let content = block.get("content").unwrap_or(&Value::Null);
    let failed = block.get("is_error").and_then(Value::as_bool) == Some(true)
        || block_type(content).is_some_and(|t| t.ends_with("_error"));
    let label = format!(
        "[earlier tool {} for {}]",
        if failed { "error" } else { "result" },
        str_field(&block, "tool_use_id")
    );
    match content {
        Value::String(s) => vec![text(format!("{label}\n{s}"))],
        // Hosted results sit in `assistant` messages, which take no images or documents.
        Value::Array(parts) if kind != "tool_result" => {
            let lines: Vec<String> = parts.iter().map(hosted_part_text).collect();
            vec![text(format!("{label}\n{}", lines.join("\n")))]
        }
        Value::Array(parts) => std::iter::once(text(label))
            .chain(parts.iter().filter(|b| keep_block(b)).cloned())
            .collect(),
        Value::Object(_) => vec![text(format!("{label}\n{}", hosted_part_text(content)))],
        _ => vec![text(label)],
    }
}

/// One part of a hosted result as text: its `text`, else its JSON without the encrypted
/// fields only the provider can read.
fn hosted_part_text(part: &Value) -> String {
    if block_type(part) == Some("text") {
        return str_field(part, "text");
    }
    let mut part = canonicalize_json(part);
    if let Some(obj) = part.as_object_mut() {
        obj.retain(|key, _| !key.starts_with("encrypted_"));
    }
    part.to_string()
}

/// Whether a block may be sent: unsigned `thinking`, empty `redacted_thinking`, and blank
/// `text` blocks are rejected by the API.
fn keep_block(block: &Value) -> bool {
    let non_empty = |key: &str| {
        block
            .get(key)
            .and_then(Value::as_str)
            .is_some_and(|s| !s.is_empty())
    };
    match block_type(block) {
        Some("thinking") => non_empty("signature"),
        Some("redacted_thinking") => non_empty("data"),
        Some("text") => block
            .get("text")
            .and_then(Value::as_str)
            .is_some_and(|s| !s.trim().is_empty()),
        _ => true,
    }
}

fn is_path_image(block: &Value) -> bool {
    block_type(block) == Some("image")
        && block.get("source").is_none()
        && (block.get("path").is_some() || block.get("snapshot").is_some())
}

/// Replace `path` image blocks (also inside `tool_result.content`) with what `image` returns.
fn materialize_images(block: &mut Value, image: &dyn Fn(&Value) -> Value) {
    if is_path_image(block) {
        *block = image(block);
    } else if block_type(block) == Some("tool_result")
        && let Some(Value::Array(inner)) = block.get_mut("content")
    {
        for b in inner {
            materialize_images(b, image);
        }
    }
}

/// Remove `cache_control` keys at any depth. A `tool_use` block's `input` is the model's own
/// data and is left alone.
fn strip_cache_control_keys(value: &mut Value) {
    match value {
        Value::Object(map) => {
            map.remove("cache_control");
            let is_tool_use = map.get("type").and_then(Value::as_str) == Some("tool_use");
            for (k, v) in map.iter_mut() {
                if is_tool_use && k == "input" {
                    continue;
                }
                strip_cache_control_keys(v);
            }
        }
        Value::Array(items) => items.iter_mut().for_each(strip_cache_control_keys),
        _ => {}
    }
}

fn contains_cache_control(value: &Value) -> bool {
    match value {
        Value::Object(map) => {
            map.contains_key("cache_control") || map.values().any(contains_cache_control)
        }
        Value::Array(items) => items.iter().any(contains_cache_control),
        _ => false,
    }
}

/// Whether wire message `msg` may carry a breakpoint on its last block.
fn is_cacheable(msg: &Value) -> bool {
    if !(is_role(msg, "user") || is_role(msg, "assistant")) {
        return false;
    }
    let Some(last) = msg
        .get("content")
        .and_then(Value::as_array)
        .and_then(|c| c.last())
    else {
        return false;
    };
    if !last.is_object() {
        return false;
    }
    let blank_text = block_type(last) == Some("text")
        && last
            .get("text")
            .and_then(Value::as_str)
            .is_none_or(|t| t.trim().is_empty());
    !(matches!(block_type(last), Some("thinking" | "redacted_thinking")) || blank_text)
        && !contains_cache_control(msg)
}

/// Choose and attach up to 3 explicit message breakpoints and report whether the caller
/// should also attach the automatic top-level `cache_control` marker. `prefix_ttls` holds
/// the TTLs of markers already attached to `tools` and `system` in request order.
#[allow(clippy::too_many_arguments)]
fn apply_cache_points(
    cfg: &Config,
    model: &str,
    system: &Value,
    tools: &Value,
    messages: &mut [Value],
    transcript_to_wire: &[Option<usize>],
    anchors: &[usize],
    prefix_ttls: &[CacheTtl],
    explicit_top_ttl: Option<CacheTtl>,
) -> bool {
    let used = prefix_ttls.len();
    let want_top_level = explicit_top_ttl.is_none() && used < 4;
    let cacheable: Vec<bool> = messages.iter().map(is_cacheable).collect();
    let sticky_eligible = messages.first().is_some_and(|first| {
        let system_len = system
            .as_str()
            .map(str::len)
            .unwrap_or_else(|| serde_json::to_string(system).map_or(0, |s| s.len()));
        let chars = system_len
            + serde_json::to_string(tools).map_or(0, |s| s.len())
            + serde_json::to_string(first).map_or(0, |s| s.len());
        (chars / CHARS_PER_TOKEN) as u64 >= min_cache_tokens(cfg, model)
    });
    let picked = select_cache_breakpoints(
        messages.len(),
        &cacheable,
        used,
        sticky_eligible,
        cfg.cache_stride,
        anchors,
        transcript_to_wire,
    );
    // Validate the complete breakpoint sequence (existing tool/system markers, selected
    // message breakpoints, and any trailing top-level marker) against Anthropic's
    // 1h-before-5m rule.
    let mut slots: Vec<(WireIdx, CacheTtl)> = prefix_ttls
        .iter()
        .enumerate()
        .map(|(i, ttl)| (WireIdx(i), *ttl))
        .collect();
    for WireIdx(i) in &picked {
        slots.push((WireIdx(used + *i), cfg.cache_ttl));
    }
    if let Some(ttl) = explicit_top_ttl.or_else(|| want_top_level.then_some(cfg.cache_ttl)) {
        slots.push((WireIdx(used + messages.len()), ttl));
    }
    if !validate_ttl_order(&slots) {
        return false;
    }
    let marker = cache_control_obj(cfg.cache_ttl);
    for WireIdx(i) in picked {
        let Some(msg) = messages.get_mut(i) else {
            continue;
        };
        if let Some(Value::Object(last)) = msg
            .get_mut("content")
            .and_then(Value::as_array_mut)
            .and_then(|c| c.last_mut())
        {
            last.insert("cache_control".into(), marker.clone());
        }
        *msg = canonicalize_json(msg);
    }
    want_top_level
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
    ttl: CacheTtl,
) -> Result<NormalizedResponse, ModelError> {
    let idle = std::time::Duration::from_millis(cfg.stream_idle_timeout_ms);
    let mut reader = SseReader::new(Box::pin(resp.bytes_stream()), idle, cancel.clone());
    let mut state = StreamState::new(ttl);
    loop {
        let frame = match reader.next_frame().await {
            Ok(Some(frame)) => frame,
            Ok(None) => {
                return Err(ModelError::new(ModelErrorKind::StreamInterrupted {
                    message: "stream ended before message_stop".into(),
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

struct BlockState {
    block: Value,
    partial_json: String,
    stopped: bool,
}

/// Accumulates content blocks until `message_stop` arrives.
struct StreamState {
    ttl: CacheTtl,
    blocks: BTreeMap<usize, BlockState>,
    model: Option<String>,
    usage: Map<String, Value>,
    stop_reason: Option<String>,
    stop_details: Option<Value>,
}

impl StreamState {
    fn new(ttl: CacheTtl) -> Self {
        Self {
            ttl,
            blocks: BTreeMap::new(),
            model: None,
            usage: Map::new(),
            stop_reason: None,
            stop_details: None,
        }
    }

    fn merge_usage(&mut self, usage: Option<&Value>) {
        if let Some(Value::Object(u)) = usage {
            for (k, v) in u {
                if !v.is_null() {
                    self.usage.insert(k.clone(), v.clone());
                }
            }
        }
    }

    /// Handle one frame; `Some` once `message_stop` produced the response.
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
            .get("index")
            .and_then(Value::as_u64)
            .map(|i| i as usize);
        match kind {
            "message_start" => {
                let message = data.get("message").unwrap_or(&Value::Null);
                self.model = message
                    .get("model")
                    .and_then(Value::as_str)
                    .map(str::to_string);
                self.merge_usage(message.get("usage"));
            }
            "content_block_start" => {
                if let (Some(i), Some(block)) = (index, data.get("content_block")) {
                    self.blocks.insert(
                        i,
                        BlockState {
                            block: block.clone(),
                            partial_json: String::new(),
                            stopped: false,
                        },
                    );
                }
            }
            "content_block_delta" => {
                if let (Some(i), Some(delta)) = (index, data.get("delta"))
                    && let Some(state) = self.blocks.get_mut(&i)
                {
                    apply_delta(state, delta, &emit);
                }
            }
            "content_block_stop" => {
                if let Some(i) = index
                    && let Some(state) = self.blocks.get_mut(&i)
                {
                    state.stopped = true;
                    if block_type(&state.block) == Some("thinking") {
                        emit(StreamEvent::ReasoningPartDone);
                    }
                }
            }
            "message_delta" => {
                let delta = data.get("delta").unwrap_or(&Value::Null);
                if let Some(reason) = delta.get("stop_reason").and_then(Value::as_str) {
                    self.stop_reason = Some(reason.to_string());
                }
                if let Some(details) = delta.get("stop_details").filter(|d| !d.is_null()) {
                    self.stop_details = Some(details.clone());
                }
                self.merge_usage(data.get("usage"));
            }
            "message_stop" => {
                let reason = self
                    .stop_reason
                    .clone()
                    .filter(|r| !r.is_empty())
                    .ok_or_else(|| {
                        ModelError::new(ModelErrorKind::StreamInterrupted {
                            message: "message_stop arrived without a stop_reason".into(),
                        })
                    })?;
                return Ok(Some(self.finish(reason)));
            }
            "error" => {
                let err = data.get("error").filter(|e| e.is_object()).or(Some(&data));
                return Err(stream_failure(err, &frame.data));
            }
            _ => {}
        }
        Ok(None)
    }

    fn finish(&mut self, stop_reason: String) -> NormalizedResponse {
        let mut output = Vec::new();
        let mut unfinished = Vec::new();
        for state in std::mem::take(&mut self.blocks).into_values() {
            let (block, cut_off) = finalize_block(state);
            if cut_off && let Some(id) = block.get("id").and_then(Value::as_str) {
                unfinished.push(id.to_string());
            }
            output.push(block);
        }
        build_response(
            Value::Array(output),
            unfinished,
            &Value::Object(std::mem::take(&mut self.usage)),
            self.model.take(),
            stop_reason,
            self.stop_details.take(),
            self.ttl,
        )
    }
}

fn apply_delta(state: &mut BlockState, delta: &Value, emit: &dyn Fn(StreamEvent)) {
    let append = |block: &mut Value, key: &str, text: &str| {
        if let Some(obj) = block.as_object_mut() {
            let current = obj.entry(key).or_insert_with(|| json!(""));
            if let Value::String(s) = current {
                s.push_str(text);
            }
        }
    };
    match delta.get("type").and_then(Value::as_str) {
        Some("text_delta") => {
            if let Some(t) = delta.get("text").and_then(Value::as_str) {
                append(&mut state.block, "text", t);
                emit(StreamEvent::TextDelta(t.to_string()));
            }
        }
        Some("thinking_delta") => {
            if let Some(t) = delta.get("thinking").and_then(Value::as_str) {
                append(&mut state.block, "thinking", t);
                emit(StreamEvent::ReasoningDelta(t.to_string()));
            }
        }
        Some("signature_delta") => {
            if let Some(s) = delta.get("signature").and_then(Value::as_str) {
                append(&mut state.block, "signature", s);
            }
        }
        Some("input_json_delta") => {
            if let Some(j) = delta.get("partial_json").and_then(Value::as_str) {
                state.partial_json.push_str(j);
            }
        }
        _ => {}
    }
}

/// The finished block, and whether it is a `tool_use` that was cut off (never stopped, or its
/// accumulated input is not a complete JSON object).
fn finalize_block(state: BlockState) -> (Value, bool) {
    let BlockState {
        mut block,
        partial_json,
        stopped,
    } = state;
    let is_call = matches!(
        block_type(&block),
        Some("tool_use" | "server_tool_use" | "mcp_tool_use")
    );
    if !is_call {
        return (block, false);
    }
    let mut cut_off = !stopped;
    let input = if partial_json.trim().is_empty() {
        match block.get("input") {
            Some(v) if v.is_object() => v.clone(),
            _ => {
                cut_off = true;
                json!({})
            }
        }
    } else {
        match serde_json::from_str::<Value>(&partial_json) {
            Ok(v) if v.is_object() => v,
            _ => {
                cut_off = true;
                json!({})
            }
        }
    };
    if let Some(obj) = block.as_object_mut() {
        obj.insert("input".into(), input);
    }
    let cut_off = cut_off && block_type(&block) == Some("tool_use");
    (block, cut_off)
}

fn stream_failure(err: Option<&Value>, body: &str) -> ModelError {
    let code = err
        .and_then(|e| e.get("type"))
        .and_then(Value::as_str)
        .map(str::to_string);
    ModelError::new(ModelErrorKind::StreamFailure {
        code,
        body: body.to_string(),
        retry_after: retry_after_ms_from_body(body),
    })
}

// ---------------------------------------------------------------------------
// Non-stream validation and normalization
// ---------------------------------------------------------------------------

/// Validate a non-streamed reply. Non-object JSON, a `type` other than `message`, a
/// non-array `content`, or a missing `stop_reason` is `StreamInterrupted`; an `error`
/// object is `StreamFailure`.
pub fn parse_non_stream(bytes: &[u8], ttl: CacheTtl) -> Result<NormalizedResponse, ModelError> {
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
    if obj.get("type").and_then(Value::as_str) == Some("error")
        || obj.get("error").is_some_and(|e| !e.is_null())
    {
        return Err(stream_failure(obj.get("error"), &text));
    }
    if obj.get("type").and_then(Value::as_str) != Some("message") {
        return Err(interrupted("response type is not message"));
    }
    let Some(content) = obj.get("content").and_then(Value::as_array) else {
        return Err(interrupted("response content is not an array"));
    };
    let Some(stop_reason) = obj
        .get("stop_reason")
        .and_then(Value::as_str)
        .filter(|r| !r.is_empty())
    else {
        return Err(interrupted("response has no stop_reason"));
    };
    // A non-streamed reply carries no per-block stop events. When it hit `max_tokens`, a
    // trailing `tool_use` may be cut short, and a call whose input is not an object is.
    let cut_off_tail = stop_reason == "max_tokens";
    let last = content.len().saturating_sub(1);
    let unfinished: Vec<String> = content
        .iter()
        .enumerate()
        .filter(|(_, b)| block_type(b) == Some("tool_use"))
        .filter(|(i, b)| {
            (cut_off_tail && *i == last) || !b.get("input").is_some_and(Value::is_object)
        })
        .filter_map(|(_, b)| b.get("id").and_then(Value::as_str).map(str::to_string))
        .collect();
    let content: Vec<Value> = content
        .iter()
        .cloned()
        .map(|mut b| {
            if block_type(&b) == Some("tool_use")
                && !b.get("input").is_some_and(Value::is_object)
                && let Some(o) = b.as_object_mut()
            {
                o.insert("input".into(), json!({}));
            }
            b
        })
        .collect();
    Ok(build_response(
        Value::Array(content),
        unfinished,
        obj.get("usage").unwrap_or(&Value::Null),
        obj.get("model").and_then(Value::as_str).map(str::to_string),
        stop_reason.to_string(),
        obj.get("stop_details").filter(|d| !d.is_null()).cloned(),
        ttl,
    ))
}

fn build_response(
    output: Value,
    unfinished_tool_use: Vec<String>,
    usage: &Value,
    model: Option<String>,
    stop_reason: String,
    stop_details: Option<Value>,
    ttl: CacheTtl,
) -> NormalizedResponse {
    // Only a `max_tokens` cutoff (or a full context window) is incomplete. A refusal is a
    // finished reply that the loop handles before digesting.
    let incomplete = matches!(
        stop_reason.as_str(),
        "max_tokens" | "model_context_window_exceeded"
    );
    let refusal = (stop_reason == "refusal").then(|| {
        let mut r = json!({"type": "refusal", "stop_reason": "refusal"});
        if let (Some(d), Some(o)) = (&stop_details, r.as_object_mut()) {
            o.insert("stop_details".into(), d.clone());
        }
        r
    });
    NormalizedResponse {
        output,
        usage: parse_usage(usage, ttl),
        model,
        status: if incomplete {
            ResponseStatus::Incomplete
        } else {
            ResponseStatus::Completed
        },
        incomplete_details: (incomplete || !unfinished_tool_use.is_empty())
            .then(|| json!({"reason": stop_reason, "unfinished_tool_use": unfinished_tool_use})),
        refusal,
        stop_reason: Some(stop_reason),
    }
}

/// Anthropic reports uncached input apart from cache reads and writes; the normalized
/// `input_tokens` is the sum of the three.
fn parse_usage(usage: &Value, ttl: CacheTtl) -> Usage {
    let get = |v: &Value, key: &str| v.get(key).and_then(Value::as_u64);
    let raw_input = get(usage, "input_tokens");
    let output = get(usage, "output_tokens");
    let cache_read = get(usage, "cache_read_input_tokens").unwrap_or(0);
    let breakdown = usage.get("cache_creation").filter(|c| c.is_object());
    let (write_5m, write_1h) = match breakdown {
        Some(c)
            if get(c, "ephemeral_5m_input_tokens").is_some()
                || get(c, "ephemeral_1h_input_tokens").is_some() =>
        {
            (
                get(c, "ephemeral_5m_input_tokens").unwrap_or(0),
                get(c, "ephemeral_1h_input_tokens").unwrap_or(0),
            )
        }
        _ => {
            let total = get(usage, "cache_creation_input_tokens").unwrap_or(0);
            match ttl {
                CacheTtl::FiveMin => (total, 0),
                CacheTtl::OneHour => (0, total),
            }
        }
    };
    let write = write_5m + write_1h;
    Usage {
        reported: raw_input.is_some() && output.is_some(),
        input_tokens: raw_input.unwrap_or(0) + cache_read + write,
        cached_tokens: cache_read,
        cache_write_tokens: write,
        cache_write_5m_tokens: write_5m,
        cache_write_1h_tokens: write_1h,
        output_tokens: output.unwrap_or(0),
        reasoning_tokens: 0,
        reported_cost_usd: None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The runtime has one thread, so this also shows that the image is made on another.
    #[tokio::test]
    async fn a_cancelled_request_does_not_wait_for_an_image() {
        let cfg = Config::default();
        let meta = crate::config::Meta::new(String::new(), String::new(), 0.0, None);
        let image = json!({"type": "image", "path": "a.png"});
        let items = [json!({"role": "user", "content": [image.clone(), image]})];
        let cancel = tokio_util::sync::CancellationToken::new();
        let ctx = SendContext {
            cfg: &cfg,
            meta: &meta,
            system_prompt: "",
            tools: &[],
            items: &items,
            workdir: std::path::Path::new(""),
            images_dir: std::path::Path::new(""),
            trace: None,
            observer: None,
            on_abandoned: None,
            cancel: cancel.clone(),
        };
        let (started, mut has_started) = tokio::sync::mpsc::unbounded_channel();
        let (finish, may_finish) = std::sync::mpsc::channel::<()>();
        let make = move |block: &Value| {
            started.send(()).unwrap();
            may_finish.recv().unwrap();
            block.clone()
        };
        let (prepared, ()) = tokio::join!(with_native_images(&ctx, make), async {
            has_started.recv().await.unwrap();
            cancel.cancel();
        });
        // The worker still waits here.
        assert!(prepared.unwrap_err().is_cancelled());
        finish.send(()).unwrap();
        // It ends without starting the second image, and drops its sender.
        assert_eq!(has_started.recv().await, None);
    }

    #[test]
    fn models_that_cannot_turn_thinking_off() {
        for (model, want) in [
            ("claude-opus-5-6", true),
            ("claude-sonnet-5-6", true),
            ("us.anthropic.claude-sonnet-5-6", true),
            ("claude-opus-5-5", true),
            ("claude-sonnet-5-5", true),
            ("claude-fable-5", true),
            ("claude-mythos-preview", true),
            ("claude-haiku-5-5", false),
            ("claude-opus-5", false),
            ("claude-sonnet-5", false),
            ("claude-opus-4-8", false),
            ("gpt-5.4", false),
        ] {
            assert_eq!(always_thinks(model), want, "{model}");
        }
    }

    #[test]
    fn models_that_think_unless_disabled() {
        for (model, want) in [
            ("claude-opus-5", true),
            ("claude-opus-5-20260724", true),
            ("claude-sonnet-5", true),
            ("us.anthropic.claude-sonnet-5", true),
            ("claude-haiku-5-5", true),
            ("anthropic/claude-haiku-5-5", true),
            ("claude-opus-5-5", false),
            ("claude-sonnet-5-5", false),
            ("claude-sonnet-5-6", false),
            ("claude-fable-5", false),
            ("claude-mythos-5", false),
            ("claude-opus-4-8", false),
            ("claude-haiku-4-5", false),
            ("claude-opus-latest", false),
            ("gpt-5.4", false),
        ] {
            assert_eq!(thinks_unless_disabled(model), want, "{model}");
        }
    }

    #[test]
    fn thinking_modes_follow_the_model_generation() {
        for (model, want) in [
            ("claude-sonnet-4-6", ThinkingMode::Adaptive),
            ("claude-opus-4-6", ThinkingMode::Adaptive),
            ("claude-opus-4-7", ThinkingMode::Adaptive),
            ("claude-sonnet-5-6", ThinkingMode::Adaptive),
            ("claude-opus-5-6", ThinkingMode::Adaptive),
            ("claude-opus-5", ThinkingMode::Adaptive),
            ("claude-fable-5-2", ThinkingMode::Adaptive),
            ("claude-sonnet-4-5-20250929", ThinkingMode::Budget),
            ("claude-haiku-4-5", ThinkingMode::Budget),
            ("claude-opus-4-1", ThinkingMode::Budget),
            ("claude-opus-4-20250514", ThinkingMode::Budget),
            ("claude-3-7-sonnet-20250219", ThinkingMode::Budget),
            ("claude-3-5-sonnet-20241022", ThinkingMode::None),
            (
                "us.anthropic.claude-sonnet-4-6-v1:0",
                ThinkingMode::Adaptive,
            ),
            // On Vertex AI.
            ("claude-opus-4-7@default", ThinkingMode::Adaptive),
            ("claude-haiku-4-5@20251001", ThinkingMode::Budget),
            ("claude-opus-4@20250514", ThinkingMode::Budget),
            ("claude-3-5-haiku@20241022", ThinkingMode::None),
            ("gpt-5.4", ThinkingMode::None),
        ] {
            assert_eq!(thinking_mode(model), want, "{model}");
        }
    }

    #[test]
    fn budget_stays_under_max_tokens() {
        assert_eq!(budget_for("high", 64_000), Some(8192));
        assert_eq!(budget_for("max", 16_000), Some(12_000));
        assert_eq!(budget_for("low", 64_000), Some(1024));
        assert_eq!(budget_for("high", 1200), None);
    }

    #[test]
    fn usage_prefers_the_ttl_breakdown() {
        let u = parse_usage(
            &json!({
                "input_tokens": 10,
                "output_tokens": 5,
                "cache_read_input_tokens": 100,
                "cache_creation_input_tokens": 70,
                "cache_creation": {"ephemeral_5m_input_tokens": 20, "ephemeral_1h_input_tokens": 50},
            }),
            CacheTtl::FiveMin,
        );
        assert_eq!(
            (
                u.input_tokens,
                u.cache_write_5m_tokens,
                u.cache_write_1h_tokens
            ),
            (180, 20, 50)
        );
        let u = parse_usage(
            &json!({"input_tokens": 1, "output_tokens": 1, "cache_creation_input_tokens": 7}),
            CacheTtl::OneHour,
        );
        assert_eq!((u.cache_write_5m_tokens, u.cache_write_1h_tokens), (0, 7));
        assert!(!parse_usage(&json!({}), CacheTtl::FiveMin).reported);
    }
}
