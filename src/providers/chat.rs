//! OpenAI Chat Completions provider, for OpenAI and the many compatible hosts: request
//! building, per-host wire sanitization, the SSE state machine, non-stream validation,
//! digesting, and call pairing.

use std::collections::{BTreeMap, BTreeSet, HashSet};
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, SystemTime};

use barehand_core::types::CacheTtl;
use reqwest::Url;
use reqwest::header::{ACCEPT, AUTHORIZATION, CONTENT_TYPE, RETRY_AFTER};
use serde_json::{Map, Value, json};

use super::client::{LazyClient, is_loopback_api_base};
use super::responses::{ContentKind, content_kind, hyphenate_uuid, within};
use super::retry::{
    Observer, ResponseStarted, Retried, parse_retry_after, retry_after_ms_from_body, run_with_retry,
};
use super::sse::{SseError, SseFrame, SseReader};
use super::{
    Digest, ModelError, ModelErrorKind, NormalizedResponse, ResponseStatus, SendContext,
    StreamEvent, ToolCall, Usage, canonicalize_json, map_effort, send_billable,
};
use crate::config::{Config, ProviderKind, base_model};
use crate::headers::custom_headers;
use crate::images::materialize_path_image;
use crate::session::sha256_hex;

/// Why a cut-off tool call must not run.
pub const CUT_OFF_REASON: &str = "response cut off before tool arguments completed";

/// Longest wait for a non-streamed reply (headers arrive only once generation ends).
const NON_STREAM_WAIT: Duration = Duration::from_secs(3600);

/// How long to wait for the usage chunk and `[DONE]` once `finish_reason` arrived. The reply
/// is complete by then, so a server that never closes the stream must not stall the turn.
const AFTER_FINISH_WAIT: Duration = Duration::from_secs(10);

const UNANSWERED_CALL_OUTPUT: &str =
    "[harness] tool call was interrupted before it produced a result";

/// Sent between a `tool` and a `user` message, which Mistral rejects back to back.
const MISTRAL_BRIDGE: &str = "Understood.";

/// Key that carries tool arguments that are not a JSON object (as in `convert.rs`).
const RAW_ARGS: &str = "_raw_arguments";

/// The `assistant` fields that hold reasoning, in the spellings hosts use.
const REASONING_FIELDS: [&str; 3] = ["reasoning_content", "reasoning", "reasoning_details"];

pub struct ChatProvider {
    client: LazyClient,
    api_key: Option<String>,
    /// Set once the endpoint rejected `stream_options`; later requests leave it out.
    no_stream_options: AtomicBool,
}

impl ChatProvider {
    pub fn new(client: impl Into<LazyClient>, api_key: Option<String>) -> Self {
        Self {
            client: client.into(),
            api_key,
            no_stream_options: AtomicBool::new(false),
        }
    }

    pub(crate) fn rejects_stream_options(&self) -> bool {
        self.no_stream_options.load(Ordering::SeqCst)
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
        let failed = |err: ModelError| Retried {
            result: Err(err),
            retry_sleep: Duration::ZERO,
            last_attempt_after: Duration::ZERO,
        };
        // Request prep reads, hashes and encodes images; skip it when cancelled.
        if ctx.cancel.is_cancelled() {
            return failed(ModelError::cancelled());
        }
        let headers = match custom_headers(ctx.cfg, ProviderKind::OpenaiChat) {
            Ok(h) => h,
            Err(e) => {
                return failed(ModelError::new(ModelErrorKind::InvalidConfig {
                    message: e.to_string(),
                }));
            }
        };
        // Found out by an earlier process that used the session.
        if ctx.meta.stream_options_rejected_by.as_ref() == Some(&ctx.cfg.cache_backend()) {
            self.no_stream_options.store(true, Ordering::SeqCst);
        }
        let mut body = build_body(ctx, self.no_stream_options.load(Ordering::SeqCst));
        let mut bytes = match serde_json::to_vec(&body) {
            Ok(b) => b,
            Err(e) => {
                return failed(ModelError::new(ModelErrorKind::JsonDecode {
                    message: format!("cannot serialize request: {e}"),
                }));
            }
        };
        let retry_cfg = ctx.retry_config(single);
        let mut trace = ctx.trace.as_deref_mut();
        if let Some(trace) = trace.as_deref_mut() {
            // A trace failure must never fail the model call.
            let _ = trace.record_value(&body, &bytes);
        }

        let cfg = ctx.cfg;
        let api_base = cfg.effective_api_base().trim_end_matches('/').to_string();
        let call = Call {
            cfg,
            url: format!("{api_base}/chat/completions"),
            loopback: is_loopback_api_base(&api_base),
            session_id: (cfg.prompt_cache_key && Host::of(cfg) == Host::OpenRouter)
                .then(|| hyphenate_uuid(&ctx.meta.cache_key)),
            headers,
            // `request_extra` may override `stream`, so read the final body.
            stream: body
                .get("stream")
                .and_then(Value::as_bool)
                .unwrap_or(cfg.stream),
            cancel: ctx.cancel.clone(),
            observer: ctx.observer,
            on_abandoned: ctx.on_abandoned,
        };

        let mut retried =
            run_with_retry(&retry_cfg, call.observer, &call.cancel, async |started| {
                let err = match self.attempt(&call, &bytes, &started).await {
                    Ok(resp) => return Ok(resp),
                    // Here and not at the end, so that a retry reports it too.
                    Err(err) => err.with_sent_images(&body),
                };
                // Only the generated field can be dropped: one from `request_extra` stays.
                if single
                    || !rejects_stream_options(&err)
                    || body.get("stream_options").is_none()
                    || cfg.request_extra.contains_key("stream_options")
                {
                    return Err(err);
                }
                self.no_stream_options.store(true, Ordering::SeqCst);
                if let Some(obj) = body.as_object_mut() {
                    obj.shift_remove("stream_options");
                }
                let Ok(retry_bytes) = serde_json::to_vec(&body) else {
                    return Err(err);
                };
                bytes = retry_bytes;
                if let Some(trace) = trace.as_deref_mut() {
                    let _ = trace.record_value(&body, &bytes);
                }
                self.attempt(&call, &bytes, &started)
                    .await
                    .map_err(|e| e.with_sent_images(&body))
            })
            .await;
        if let Ok(resp) = &mut retried.result
            && let Some(Value::Array(new)) = resp.output.get_mut("tool_calls")
        {
            let used = ctx.items.iter().flat_map(calls);
            rename_repeated_ids(new, used.map(|tc| str_field(tc, "id")).collect());
        }
        retried
    }

    /// One HTTP request and its parsed reply.
    async fn attempt(
        &self,
        call: &Call<'_>,
        bytes: &[u8],
        started: &ResponseStarted,
    ) -> Result<NormalizedResponse, ModelError> {
        let cfg = call.cfg;
        let idle = Duration::from_millis(cfg.stream_idle_timeout_ms);
        let first_byte_wait = if call.stream { idle } else { NON_STREAM_WAIT };
        let client = self.client.get().await?;
        let mut req = client
            .post(&call.url)
            .header(CONTENT_TYPE, "application/json")
            .header(
                ACCEPT,
                if call.stream {
                    "text/event-stream"
                } else {
                    "application/json"
                },
            )
            .body(bytes.to_vec());
        if let Some(key) = &self.api_key {
            req = req.header(AUTHORIZATION, format!("Bearer {key}"));
        }
        if let Some(id) = &call.session_id {
            req = req.header("x-session-id", id);
        }
        // Last, so a custom header replaces a generated one with the same name.
        req = req.headers(call.headers.clone());
        let (resp, billable) =
            send_billable(req, first_byte_wait, call.loopback, call.on_abandoned).await?;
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
            let retry_after = retry_after.or_else(|| retry_after_ms_from_body(&body));
            return Err(ModelError::new(ModelErrorKind::HttpStatus {
                status: status.as_u16(),
                body,
                retry_after,
            }));
        }
        let is_sse = match content_kind(resp.headers().get(CONTENT_TYPE)) {
            Some(kind) => kind == ContentKind::Sse,
            None => call.stream,
        };
        let parsed = if is_sse {
            read_stream(resp, call, started).await?
        } else {
            let bytes = within(first_byte_wait, "response body", resp.bytes())
                .await?
                .map_err(|e| interrupted(format!("reading response body: {}", e.without_url())))?;
            parse_non_stream(&bytes, cfg.cache_ttl)?
        };
        if let Some(obs) = call.observer {
            obs(StreamEvent::Completed);
        }
        billable.settle();
        Ok(parsed)
    }

    /// The `assistant` message the loop appends to the transcript, the tool calls, and the
    /// visible reply text.
    ///
    /// Reasoning fields are kept when `keep_reasoning_items` is set, and always when the reply
    /// calls a tool (interleaved-reasoning hosts require them back). On `Incomplete`, only
    /// calls whose arguments are not a complete JSON object get an `invalid_reason`; earlier
    /// completed calls stay runnable.
    pub fn digest(resp: &NormalizedResponse, keep_reasoning_items: bool) -> Digest {
        let mut message = resp.output.clone();
        let tool_calls: Vec<ToolCall> = calls(&message)
            .iter()
            .map(|tc| {
                let arguments = tc
                    .pointer("/function/arguments")
                    .and_then(Value::as_str)
                    .unwrap_or("");
                let truncated =
                    resp.status == ResponseStatus::Incomplete && !is_json_object(arguments);
                ToolCall {
                    call_id: str_field(tc, "id"),
                    name: tc
                        .pointer("/function/name")
                        .and_then(Value::as_str)
                        .unwrap_or_default()
                        .to_string(),
                    arguments_json: arguments.to_string(),
                    invalid_reason: truncated.then(|| CUT_OFF_REASON.to_string()),
                }
            })
            .collect();
        if !keep_reasoning_items && tool_calls.is_empty() {
            remove_reasoning(&mut message);
        }
        let reply_text = message.get("content").map(content_text).unwrap_or_default();
        let items = if is_empty_assistant(&message) {
            Vec::new()
        } else {
            vec![message]
        };
        Digest {
            items,
            tool_calls,
            reply_text,
        }
    }

    /// Answer every tool call that the run of `tool` messages right after its `assistant`
    /// message leaves open, at the end of that run. The result is a fixed point.
    pub fn pair_calls(items: &[Value]) -> Vec<Value> {
        let mut out = Vec::with_capacity(items.len());
        let mut i = 0;
        while i < items.len() {
            let run = tool_run(items, i);
            out.extend(items[i..run].iter().cloned());
            out.extend(
                unanswered(items, i, run)
                    .iter()
                    .map(|id| tool_result_message(id, UNANSWERED_CALL_OUTPUT)),
            );
            i = run;
        }
        out
    }
}

/// What every attempt of one `send` shares.
struct Call<'a> {
    cfg: &'a Config,
    url: String,
    loopback: bool,
    session_id: Option<String>,
    headers: reqwest::header::HeaderMap,
    stream: bool,
    cancel: tokio_util::sync::CancellationToken,
    observer: Observer<'a>,
    on_abandoned: super::Abandoned<'a>,
}

fn rejects_stream_options(err: &ModelError) -> bool {
    matches!(
        &err.kind,
        ModelErrorKind::HttpStatus { status: 400 | 422, body, .. }
            if body.contains("stream_options")
    )
}

fn interrupted(message: impl Into<String>) -> ModelError {
    ModelError::new(ModelErrorKind::StreamInterrupted {
        message: message.into(),
    })
}

// ---------------------------------------------------------------------------
// Transcript helpers
// ---------------------------------------------------------------------------

/// The end of the run that starts at `start`: that item, plus the `tool` messages right
/// after it when it is an `assistant` message.
fn tool_run(items: &[Value], start: usize) -> usize {
    let mut end = start + 1;
    if is_role(&items[start], "assistant") {
        while items.get(end).is_some_and(|i| is_role(i, "tool")) {
            end += 1;
        }
    }
    end
}

/// Ids of the calls in `items[start]` that no `tool` message in `items[start + 1..end]` answers.
/// Ids repeat across turns on some hosts, so only the message's own run counts.
fn unanswered(items: &[Value], start: usize, end: usize) -> Vec<String> {
    if !is_role(&items[start], "assistant") {
        return Vec::new();
    }
    let mut answered: HashSet<&str> = items[start + 1..end]
        .iter()
        .filter_map(|i| i.get("tool_call_id").and_then(Value::as_str))
        .collect();
    calls(&items[start])
        .iter()
        .filter_map(|tc| tc.get("id").and_then(Value::as_str))
        .filter(|id| answered.insert(id))
        .map(str::to_string)
        .collect()
}

/// Ids of tool calls with no `tool` message in the run right after their `assistant` message,
/// in transcript order. Empty after [`ChatProvider::pair_calls`].
pub fn open_calls(items: &[Value]) -> Vec<String> {
    (0..items.len())
        .flat_map(|i| unanswered(items, i, tool_run(items, i)))
        .collect()
}

/// The transcript message that answers `call_id`.
pub fn tool_result_message(call_id: &str, output: &str) -> Value {
    json!({"role": "tool", "tool_call_id": call_id, "content": output})
}

/// A `user` message: plain text for one part, text parts otherwise.
pub fn user_message(parts: &[&str]) -> Value {
    match parts {
        [text] => json!({"role": "user", "content": text}),
        _ => json!({
            "role": "user",
            "content": parts.iter().map(|t| text_part(t)).collect::<Vec<_>>(),
        }),
    }
}

/// Put `result` after the `tool` messages that follow the `assistant` message which made the
/// call. Appends when no message made it.
pub fn insert_tool_result(items: &mut Vec<Value>, call_id: &str, result: Value) {
    let at = items
        .iter()
        .rposition(|i| {
            is_role(i, "assistant")
                && calls(i)
                    .iter()
                    .any(|tc| tc.get("id").and_then(Value::as_str) == Some(call_id))
        })
        .map_or(items.len(), |start| tool_run(items, start));
    items.insert(at, result);
}

/// Replace every image part with a text placeholder, in place, and return how many were
/// replaced. `tool` messages are skipped: their images never reach the wire.
pub fn strip_images(items: &mut [Value]) -> usize {
    fn placeholder(v: &Value) -> Value {
        let what = v
            .get("path")
            .and_then(Value::as_str)
            .map_or("an image".to_string(), |p| format!("image {p}"));
        text_part(&format!(
            "[harness] {what} was removed: the API rejected image data"
        ))
    }
    let mut count = 0;
    for item in items {
        if is_image(item) && item.get("role").is_none() {
            *item = json!({"role": "user", "content": [placeholder(item)]});
            count += 1;
        } else if !is_role(item, "tool")
            && let Some(Value::Array(parts)) = item.get_mut("content")
        {
            for part in parts.iter_mut().filter(|p| is_image(p)) {
                *part = placeholder(part);
                count += 1;
            }
        }
    }
    count
}

/// Remove the reasoning fields of every `assistant` message (and any message that leaves
/// empty) and return how many messages had some.
pub fn strip_reasoning(items: &mut Vec<Value>) -> usize {
    let mut count = 0;
    items.retain_mut(|item| {
        if !is_role(item, "assistant") || !remove_reasoning(item) {
            return true;
        }
        count += 1;
        !is_empty_assistant(item)
    });
    count
}

fn remove_reasoning(message: &mut Value) -> bool {
    let Some(obj) = message.as_object_mut() else {
        return false;
    };
    let before = obj.len();
    obj.retain(|k, _| !REASONING_FIELDS.contains(&k.as_str()));
    obj.len() != before
}

/// Whether an `assistant` message carries nothing: no text, call, refusal or reasoning.
fn is_empty_assistant(message: &Value) -> bool {
    let blank = |v: &Value| match v {
        Value::Null => true,
        Value::String(s) => s.is_empty(),
        Value::Array(a) => a.is_empty(),
        _ => false,
    };
    let empty_content = message.get("content").is_none_or(|c| match c {
        Value::Array(parts) => parts
            .iter()
            .all(|p| kind(p) == Some("text") && p.get("text").and_then(Value::as_str) == Some("")),
        other => blank(other),
    });
    empty_content
        && calls(message).is_empty()
        && message.get("refusal").is_none_or(blank)
        && REASONING_FIELDS
            .iter()
            .all(|k| message.get(k).is_none_or(blank))
}

fn calls(message: &Value) -> &[Value] {
    message
        .get("tool_calls")
        .and_then(Value::as_array)
        .map_or(&[], Vec::as_slice)
}

fn is_role(item: &Value, role: &str) -> bool {
    item.get("role").and_then(Value::as_str) == Some(role)
}

fn kind(part: &Value) -> Option<&str> {
    part.get("type").and_then(Value::as_str)
}

fn is_image(part: &Value) -> bool {
    matches!(kind(part), Some("image" | "image_url" | "input_image"))
}

fn is_json_object(text: &str) -> bool {
    serde_json::from_str::<Value>(text).is_ok_and(|v| v.is_object())
}

fn text_part(text: &str) -> Value {
    json!({"type": "text", "text": text})
}

fn str_field(item: &Value, key: &str) -> String {
    item.get(key)
        .and_then(Value::as_str)
        .unwrap_or_default()
        .to_string()
}

/// The text of a `content` value: the string itself, or its text parts.
fn content_text(content: &Value) -> String {
    match content {
        Value::String(s) => s.clone(),
        Value::Array(parts) => parts
            .iter()
            .filter(|p| kind(p) == Some("text"))
            .filter_map(|p| p.get("text").and_then(Value::as_str))
            .collect(),
        _ => String::new(),
    }
}

// ---------------------------------------------------------------------------
// Hosts and models
// ---------------------------------------------------------------------------

/// Endpoints whose request schema differs from the generic one.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Host {
    /// `api.openai.com` and Azure OpenAI.
    OpenAi,
    OpenRouter,
    Mistral,
    DeepSeek,
    Moonshot,
    Zhipu,
    DashScope,
    Gemini,
    Xai,
    Generic,
}

impl Host {
    fn of(cfg: &Config) -> Self {
        let host = Url::parse(&cfg.effective_api_base())
            .ok()
            .and_then(|u| u.host_str().map(str::to_ascii_lowercase))
            .unwrap_or_default();
        let under = |domain: &str| {
            host.strip_suffix(domain)
                .is_some_and(|sub| sub.is_empty() || sub.ends_with('.'))
        };
        if under("openai.com") || under("openai.azure.com") {
            Self::OpenAi
        } else if under("openrouter.ai") {
            Self::OpenRouter
        } else if under("mistral.ai") {
            Self::Mistral
        } else if under("deepseek.com") {
            Self::DeepSeek
        } else if under("moonshot.ai") || under("moonshot.cn") {
            Self::Moonshot
        } else if under("z.ai") || under("bigmodel.cn") {
            Self::Zhipu
        } else if under("aliyuncs.com") {
            Self::DashScope
        } else if under("generativelanguage.googleapis.com") {
            Self::Gemini
        } else if under("x.ai") {
            Self::Xai
        } else {
            Self::Generic
        }
    }
}

/// DeepSeek, Kimi and GLM reject a tool-call turn that lacks `reasoning_content`.
fn needs_reasoning_backfill(host: Host, model: &str) -> bool {
    let model = model.to_ascii_lowercase();
    matches!(host, Host::DeepSeek | Host::Moonshot | Host::Zhipu)
        || ["deepseek", "kimi", "glm"]
            .iter()
            .any(|family| model.contains(family))
}

/// Whether reasoning fields go back to the host: `send_reasoning` when set, else only where
/// interleaved reasoning is expected (other servers may reject unknown `assistant` fields).
fn sends_reasoning(cfg: &Config, host: Host) -> bool {
    cfg.send_reasoning.unwrap_or_else(|| {
        host == Host::OpenRouter || needs_reasoning_backfill(host, cfg.request_model())
    })
}

/// The fields that set the reasoning effort on this host and model; empty when it has no such
/// control or would reject one.
fn effort_fields(
    host: Host,
    model: &str,
    effort: &str,
    has_tools: bool,
) -> Vec<(&'static str, Value)> {
    let model = base_model(model).to_ascii_lowercase();
    let off = matches!(effort, "off" | "none");
    // Tops out at "high".
    let basic = match effort {
        "minimal" => "low",
        "xhigh" | "max" => "high",
        other => other,
    };
    let toggle = json!({"type": if off { "disabled" } else { "enabled" }});
    match host {
        Host::OpenRouter => {
            let effort = if off {
                "none".to_string()
            } else {
                map_effort(ProviderKind::OpenaiChat, effort)
            };
            vec![("reasoning", json!({"effort": effort}))]
        }
        Host::DeepSeek if off => vec![("thinking", toggle)],
        Host::DeepSeek => {
            let level = match effort {
                "xhigh" | "max" => "max",
                _ => "high",
            };
            vec![("thinking", toggle), ("reasoning_effort", json!(level))]
        }
        Host::Moonshot | Host::Zhipu => vec![("thinking", toggle)],
        Host::DashScope => vec![("enable_thinking", json!(!off))],
        // Most models here reject the field; set it through `request_extra`.
        Host::Mistral | Host::Xai => Vec::new(),
        // Only 2.5 Flash can turn thinking off; the lowest level is the closest elsewhere.
        Host::Gemini if off && !model.contains("2.5-flash") => {
            vec![("reasoning_effort", json!("low"))]
        }
        Host::Gemini if off => vec![("reasoning_effort", json!("none"))],
        Host::Gemini => vec![("reasoning_effort", json!(basic))],
        Host::OpenAi | Host::Generic => {
            let non_reasoning = ["gpt-3.5", "gpt-4", "chatgpt-"]
                .iter()
                .any(|p| model.starts_with(p))
                || model.starts_with("gpt-5-chat");
            if non_reasoning {
                Vec::new()
            } else if is_openai_reasoning(&model) {
                if has_tools && tools_need_no_reasoning(&model) {
                    // Explicit, since later models reason by default.
                    vec![("reasoning_effort", json!("none"))]
                } else if !off {
                    let effort = map_effort(ProviderKind::OpenaiChat, effort);
                    vec![("reasoning_effort", json!(effort))]
                } else if model.starts_with("gpt-5.") {
                    vec![("reasoning_effort", json!("none"))]
                } else {
                    // The first GPT-5 and the o-series have no "none".
                    Vec::new()
                }
            } else if model.starts_with("gpt-oss") && !off {
                vec![("reasoning_effort", json!(basic))]
            } else {
                // Servers such as Ollama answer HTTP 400 for a model that cannot reason; set
                // the field through `request_extra` for one that can.
                Vec::new()
            }
        }
    }
}

/// From GPT-5.4 on, OpenAI's Chat Completions takes function tools only with an effort of
/// "none" (<https://developers.openai.com/api/docs/guides/migrate-to-responses>).
fn tools_need_no_reasoning(base: &str) -> bool {
    let Some(version) = base.strip_prefix("gpt-").and_then(|r| r.split('-').next()) else {
        return false;
    };
    let (major, minor) = version.split_once('.').unwrap_or((version, "0"));
    match (major.parse::<u32>(), minor.parse::<u32>()) {
        (Ok(major), Ok(minor)) => (major, minor) >= (5, 4),
        _ => false,
    }
}

/// OpenAI's hosted reasoning models (`gpt-5` and later, the o-series), not `gpt-oss`.
fn is_openai_reasoning(base: &str) -> bool {
    let digit_after = |prefix: &str| {
        base.strip_prefix(prefix)
            .and_then(|r| r.chars().next())
            .and_then(|c| c.to_digit(10))
    };
    digit_after("gpt-").is_some_and(|d| d >= 5) || digit_after("o").is_some()
}

// ---------------------------------------------------------------------------
// Request building
// ---------------------------------------------------------------------------

/// The final wire body. `tools` keep their authored order; only `messages` are sanitized and
/// canonicalized.
pub fn build_body(ctx: &SendContext<'_>, no_stream_options: bool) -> Value {
    let cfg = ctx.cfg;
    let host = Host::of(cfg);
    let extra = |keys: &[&str]| keys.iter().any(|k| cfg.request_extra.contains_key(*k));
    let stream = cfg
        .request_extra
        .get("stream")
        .and_then(Value::as_bool)
        .unwrap_or(cfg.stream);

    let mut body = Map::new();
    body.insert("model".into(), json!(cfg.effective_model()));
    body.insert("messages".into(), Value::Array(wire_messages(ctx, host)));
    if !ctx.tools.is_empty() {
        body.insert(
            "tools".into(),
            Value::Array(ctx.tools.iter().map(wire_tool).collect()),
        );
    }
    // `request_extra` is merged last, so its `tools` are the ones sent. `true` is the default
    // everywhere, and some models reject the field.
    let has_tools = match cfg.request_extra.get("tools") {
        Some(tools) => tools.as_array().is_some_and(|t| !t.is_empty()),
        None => !ctx.tools.is_empty(),
    };
    if has_tools && !cfg.parallel_tool_calls {
        body.insert("parallel_tool_calls".into(), json!(false));
    }
    body.insert("stream".into(), json!(stream));
    if stream && !no_stream_options {
        body.insert("stream_options".into(), json!({"include_usage": true}));
    }
    // Two spellings of the same setting in one request are an error on several hosts, so any
    // spelling in `request_extra` replaces the generated one.
    if !extra(&[
        "reasoning_effort",
        "reasoning",
        "thinking",
        "enable_thinking",
    ]) {
        for (key, value) in
            effort_fields(host, cfg.request_model(), &cfg.reasoning_effort, has_tools)
        {
            body.insert(key.into(), value);
        }
    }
    if let Some(n) = cfg.max_output_tokens
        && !extra(&["max_tokens", "max_completion_tokens"])
    {
        let openai = host == Host::OpenAi
            || (host == Host::Generic
                && is_openai_reasoning(&base_model(cfg.request_model()).to_ascii_lowercase()));
        let key = if openai {
            "max_completion_tokens"
        } else {
            "max_tokens"
        };
        body.insert(key.into(), json!(n));
    }
    if let Some(tier) = &cfg.service_tier {
        body.insert("service_tier".into(), json!(tier));
    }
    if let Some(retention) = &cfg.prompt_cache_retention {
        body.insert("prompt_cache_retention".into(), json!(retention));
    }
    if cfg.prompt_cache_key && matches!(host, Host::OpenAi | Host::Moonshot) {
        body.insert("prompt_cache_key".into(), json!(ctx.meta.cache_key));
    }
    for (k, v) in &cfg.request_extra {
        body.insert(k.clone(), v.clone());
    }
    Value::Object(body)
}

/// The harness declares tools in the flat Responses shape; Chat nests them under `function`.
/// Tools already in Chat's shape pass through unchanged.
fn wire_tool(tool: &Value) -> Value {
    let Some(obj) = tool.as_object() else {
        return tool.clone();
    };
    if kind(tool) != Some("function") || obj.contains_key("function") {
        return tool.clone();
    }
    let function: Map<String, Value> = obj
        .iter()
        .filter(|(k, _)| k.as_str() != "type")
        .map(|(k, v)| (k.clone(), v.clone()))
        .collect();
    json!({"type": "function", "function": function})
}

/// The wire index of each transcript item, or `None` for one that is not sent. Not for Mistral,
/// where more messages are added.
#[cfg(feature = "cli")]
pub(crate) fn wire_indices(ctx: &SendContext<'_>) -> Vec<Option<usize>> {
    let host = Host::of(ctx.cfg);
    // The system prompt comes first.
    let mut next = 1;
    ctx.items
        .iter()
        .map(|item| {
            wire_message(item, ctx, host).map(|_| {
                next += 1;
                next - 1
            })
        })
        .collect()
}

/// Sanitize a clone of the transcript items for the wire, behind the system prompt.
fn wire_messages(ctx: &SendContext<'_>, host: Host) -> Vec<Value> {
    let mut messages = Vec::with_capacity(ctx.items.len() + 1);
    messages.push(json!({"role": "system", "content": ctx.system_prompt}));
    messages.extend(
        ctx.items
            .iter()
            .filter_map(|item| wire_message(item, ctx, host)),
    );
    if host == Host::Mistral {
        remap_mistral_ids(&mut messages);
        messages = bridge_tool_to_user(messages);
    }
    if sends_cache_markers(ctx.cfg) {
        mark_cache_breakpoints(&mut messages, ctx.cfg.cache_ttl);
    }
    messages.iter().map(canonicalize_json).collect()
}

/// Whether requests carry Anthropic cache markers with `cache_ttl`.
pub(crate) fn sends_cache_markers(cfg: &Config) -> bool {
    Host::of(cfg) == Host::OpenRouter && is_claude(cfg.request_model())
}

fn is_claude(model: &str) -> bool {
    let model = model.to_ascii_lowercase();
    model.contains("anthropic/") || model.contains("claude")
}

fn wire_message(item: &Value, ctx: &SendContext<'_>, host: Host) -> Option<Value> {
    let mut msg = if is_image(item) && item.get("role").is_none() {
        json!({"role": "user", "content": [item]})
    } else {
        item.clone()
    };
    // An item without a role is not a message: leave it for the API to reject, which rolls
    // the edit back with a note instead of silently losing it.
    let Some(role) = msg.get("role").and_then(Value::as_str).map(str::to_string) else {
        return Some(msg);
    };
    let obj = msg.as_object_mut()?;
    obj.remove("cache_control");
    if role == "tool" {
        let text = obj.get("content").map(flatten_tool_content);
        let text = text.unwrap_or_default();
        if ctx.cfg.no_tools {
            // The request has no `tools`, and some servers reject tool messages without them.
            let id = str_field(&msg, "tool_call_id");
            return Some(user_message(&[&format!(
                "[earlier tool result for {id}]\n{text}"
            )]));
        }
        obj.insert("content".into(), json!(text));
        return Some(msg);
    }
    if let Some(Value::Array(parts)) = obj.get_mut("content") {
        let max_bytes = ctx.cfg.max_image_bytes();
        for part in parts.iter_mut() {
            *part = wire_part(part, ctx, max_bytes);
        }
        // Many compatible servers accept only string content for plain text.
        if let Some(text) = plain_text(parts) {
            obj.insert("content".into(), json!(text));
        }
    }
    match role.as_str() {
        "assistant" => wire_assistant(msg, ctx.cfg, host),
        // Only the prompt is a `system` message: several chat templates reject a later one.
        "system" | "developer" => {
            obj.insert("role".into(), json!("user"));
            Some(msg)
        }
        _ => Some(msg),
    }
}

/// The joined text of `parts` when all of them are plain text parts.
fn plain_text(parts: &[Value]) -> Option<String> {
    let texts: Option<Vec<&str>> = parts
        .iter()
        .map(|p| {
            let plain = kind(p) == Some("text") && p.as_object().is_some_and(|o| o.len() == 2);
            plain.then(|| p.get("text").and_then(Value::as_str))?
        })
        .collect();
    texts.filter(|t| !t.is_empty()).map(|t| t.join("\n"))
}

/// One content part in Chat's schema: `path` images become data URLs, and the image and text
/// shapes of the other two APIs become Chat's. Anything else passes through.
fn wire_part(part: &Value, ctx: &SendContext<'_>, max_bytes: usize) -> Value {
    if let Some(text) = part.as_str() {
        return text_part(text);
    }
    let is_path_image = kind(part) == Some("image")
        && part.get("source").is_none()
        && part.get("image_url").is_none()
        && (part.get("path").is_some() || part.get("snapshot").is_some());
    let mut out = if is_path_image {
        materialize_path_image(
            part,
            ctx.images_dir,
            ctx.workdir,
            ProviderKind::OpenaiChat,
            max_bytes,
        )
    } else if is_image(part) {
        native_image(part).unwrap_or_else(|| part.clone())
    } else if matches!(kind(part), Some("input_text" | "output_text")) {
        text_part(part.get("text").and_then(Value::as_str).unwrap_or_default())
    } else {
        part.clone()
    };
    if let Some(obj) = out.as_object_mut() {
        obj.remove("cache_control");
    }
    out
}

/// `{"type": "image_url", "image_url": {"url": ...}}` from a wrapper that holds the URL or the
/// bytes somewhere else. `None` when there is neither.
fn native_image(part: &Value) -> Option<Value> {
    let wrapper = part.get("image_url");
    let source = part.get("source");
    let field = |v: Option<&Value>, key: &str| {
        v.and_then(|v| v.get(key))
            .and_then(Value::as_str)
            .map(str::to_string)
    };
    let url = wrapper
        .and_then(Value::as_str)
        .map(str::to_string)
        .or_else(|| field(wrapper, "url"))
        .or_else(|| field(source, "url"))
        .or_else(|| {
            let (media, data) = (field(source, "media_type")?, field(source, "data")?);
            Some(format!("data:{media};base64,{data}"))
        })?;
    let mut image = json!({"url": url});
    if let Some(detail) = field(wrapper, "detail").or_else(|| field(Some(part), "detail")) {
        image["detail"] = json!(detail);
    }
    Some(json!({"type": "image_url", "image_url": image}))
}

/// A `tool` message's content as plain text (the API takes nothing else).
fn flatten_tool_content(content: &Value) -> String {
    match content {
        Value::String(s) => s.clone(),
        Value::Null => String::new(),
        Value::Array(parts) => {
            let texts: Vec<String> = parts.iter().map(tool_part_text).collect();
            texts.join("\n")
        }
        other => tool_part_text(other),
    }
}

fn tool_part_text(part: &Value) -> String {
    let is_text = matches!(kind(part), Some("text" | "input_text" | "output_text"));
    let text = if is_text {
        part.get("text")
    } else {
        Some(part)
    };
    if let Some(text) = text.and_then(Value::as_str) {
        return text.to_string();
    }
    if is_image(part) {
        let what = part
            .get("path")
            .and_then(Value::as_str)
            .map_or(String::new(), |p| format!(" {p}"));
        return format!(
            "[harness] image{what} not sent: tool results hold text only (put it in a user message)"
        );
    }
    // Sorted here: `canonicalize_json` cannot reach inside the string later.
    canonicalize_json(part).to_string()
}

fn wire_assistant(mut msg: Value, cfg: &Config, host: Host) -> Option<Value> {
    if !sends_reasoning(cfg, host) {
        remove_reasoning(&mut msg);
    }
    if is_empty_assistant(&msg) {
        return None;
    }
    let has_calls = !calls(&msg).is_empty();
    let reasoning = msg.get("reasoning").and_then(Value::as_str);
    let backfill = (has_calls
        && sends_reasoning(cfg, host)
        && needs_reasoning_backfill(host, cfg.request_model())
        && !msg.get("reasoning_content").is_some_and(Value::is_string))
    .then(|| match host {
        // OpenRouter translates `reasoning` and `reasoning_details` itself.
        Host::OpenRouter if reasoning.is_some() || msg.get("reasoning_details").is_some() => None,
        _ => Some(reasoning.unwrap_or_default().to_string()),
    })
    .flatten();
    let obj = msg.as_object_mut()?;
    if let Some(text) = backfill {
        obj.insert("reasoning_content".into(), json!(text));
    }
    // Output-only or empty fields that stricter servers reject on input.
    obj.retain(|k, v| !v.is_null() && k != "annotations");
    let content = obj.entry("content").or_insert_with(|| json!(""));
    if matches!(content, Value::Array(parts) if parts.is_empty()) {
        *content = json!("");
    }
    // OpenAI and Mistral reject unknown keys; elsewhere a gateway may front Gemini, which
    // requires its `thought_signature` back.
    let strict = matches!(host, Host::OpenAi | Host::Mistral);
    if strict {
        obj.remove("extra_content");
    }
    if !has_calls {
        obj.remove("tool_calls");
        return Some(msg);
    }
    if cfg.no_tools {
        return Some(calls_as_text(msg));
    }
    if let Some(Value::Array(calls)) = obj.get_mut("tool_calls") {
        for call in calls.iter_mut().filter_map(Value::as_object_mut) {
            if strict {
                call.remove("extra_content");
            }
            if let Some(Value::Object(function)) = call.get_mut("function") {
                let arguments = wire_arguments(function.get("arguments"));
                function.insert("arguments".into(), json!(arguments));
            }
        }
    }
    Some(msg)
}

/// Tool arguments as a string holding a JSON object. A call cut off mid-arguments stays in the
/// transcript, and hosts that parse the arguments would reject every later request over it.
fn wire_arguments(arguments: Option<&Value>) -> String {
    match arguments {
        Some(Value::String(s)) if is_json_object(s) => s.clone(),
        Some(Value::String(s)) if !s.trim().is_empty() => json!({RAW_ARGS: s}).to_string(),
        Some(v @ Value::Object(_)) => canonicalize_json(v).to_string(),
        _ => "{}".to_string(),
    }
}

/// Rewrites the calls of an earlier turn as text, for a request that offers no tools.
fn calls_as_text(mut msg: Value) -> Value {
    let lines: Vec<String> = calls(&msg)
        .iter()
        .map(|tc| {
            let arguments = wire_arguments(tc.pointer("/function/arguments"));
            let name = tc.pointer("/function/name").and_then(Value::as_str);
            format!(
                "[earlier tool call {}: {} {arguments}]",
                str_field(tc, "id"),
                name.unwrap_or_default(),
            )
        })
        .collect();
    let lines = lines.join("\n");
    if let Some(obj) = msg.as_object_mut() {
        obj.remove("tool_calls");
        match obj.get_mut("content") {
            Some(Value::Array(parts)) => parts.push(text_part(&lines)),
            Some(Value::String(s)) if !s.is_empty() => {
                s.push('\n');
                s.push_str(&lines);
            }
            _ => {
                obj.insert("content".into(), json!(lines));
            }
        }
    }
    msg
}

/// A deterministic, collision-free map from tool call ids to Mistral's 9 alphanumeric
/// characters. Ids that already fit map to themselves.
pub fn mistral_ids<'a>(ids: impl IntoIterator<Item = &'a str>) -> BTreeMap<String, String> {
    let fits = |id: &str| id.len() == 9 && id.bytes().all(|b| b.is_ascii_alphanumeric());
    let (valid, other): (Vec<&str>, Vec<&str>) = ids.into_iter().partition(|id| fits(id));
    let mut map: BTreeMap<String, String> = BTreeMap::new();
    let mut taken: BTreeSet<String> = BTreeSet::new();
    for id in valid {
        map.insert(id.to_string(), id.to_string());
        taken.insert(id.to_string());
    }
    for id in other {
        if map.contains_key(id) {
            continue;
        }
        let mut seed = id.to_string();
        let short = loop {
            let short = sha256_hex(seed.as_bytes())[..9].to_string();
            if taken.insert(short.clone()) {
                break short;
            }
            seed.push('#');
        };
        map.insert(id.to_string(), short);
    }
    map
}

fn remap_mistral_ids(messages: &mut [Value]) {
    let map = mistral_ids(messages.iter().flat_map(|m| {
        calls(m)
            .iter()
            .filter_map(|tc| tc.get("id").and_then(Value::as_str))
            .chain(m.get("tool_call_id").and_then(Value::as_str))
    }));
    let remap = |id: Option<&mut Value>| {
        if let Some(id) = id
            && let Some(short) = id.as_str().and_then(|s| map.get(s))
        {
            *id = json!(short);
        }
    };
    for message in messages {
        remap(message.get_mut("tool_call_id"));
        if let Some(Value::Array(calls)) = message.get_mut("tool_calls") {
            calls.iter_mut().for_each(|tc| remap(tc.get_mut("id")));
        }
    }
}

/// Insert an `assistant` message wherever a `user` message directly follows a `tool` message.
fn bridge_tool_to_user(messages: Vec<Value>) -> Vec<Value> {
    let mut out: Vec<Value> = Vec::with_capacity(messages.len());
    for message in messages {
        if is_role(&message, "user") && out.last().is_some_and(|m| is_role(m, "tool")) {
            out.push(json!({"role": "assistant", "content": MISTRAL_BRIDGE}));
        }
        out.push(message);
    }
    out
}

/// Mark message 0 and the last message that can carry a marker, for Claude behind OpenRouter.
fn mark_cache_breakpoints(messages: &mut [Value], ttl: CacheTtl) {
    let marker = match ttl {
        CacheTtl::FiveMin => json!({"type": "ephemeral"}),
        CacheTtl::OneHour => json!({"type": "ephemeral", "ttl": "1h"}),
    };
    if let Some((first, rest)) = messages.split_first_mut() {
        mark(first, &marker);
        for message in rest.iter_mut().rev() {
            if mark(message, &marker) {
                break;
            }
        }
    }
}

/// Put `marker` on the last non-blank text part of `message`. False when it has none.
fn mark(message: &mut Value, marker: &Value) -> bool {
    let Some(content) = message.get_mut("content") else {
        return false;
    };
    if let Value::String(text) = content {
        *content = json!([text_part(text)]);
        if mark_last_text(content, marker) {
            return true;
        }
        // Blank text takes no marker: restore the string.
        *content = json!(content_text(content));
        return false;
    }
    mark_last_text(content, marker)
}

fn mark_last_text(content: &mut Value, marker: &Value) -> bool {
    let part = content.as_array_mut().and_then(|parts| {
        parts.iter_mut().rev().find(|p| {
            kind(p) == Some("text")
                && p.get("text")
                    .and_then(Value::as_str)
                    .is_some_and(|t| !t.trim().is_empty())
        })
    });
    match part.and_then(Value::as_object_mut) {
        Some(part) => {
            part.insert("cache_control".into(), marker.clone());
            true
        }
        None => false,
    }
}

// ---------------------------------------------------------------------------
// Streaming
// ---------------------------------------------------------------------------

async fn read_stream(
    resp: reqwest::Response,
    call: &Call<'_>,
    started: &ResponseStarted,
) -> Result<NormalizedResponse, ModelError> {
    let idle = Duration::from_millis(call.cfg.stream_idle_timeout_ms);
    let mut reader = SseReader::new(Box::pin(resp.bytes_stream()), idle, call.cancel.clone());
    let mut state = StreamState::default();
    loop {
        // Once `finish_reason` arrived the reply is whole: whatever ends the stream after
        // that, only the usage can be missing.
        let finished = state.finish_reason.is_some();
        let next = if finished {
            match tokio::time::timeout(AFTER_FINISH_WAIT, reader.next_frame()).await {
                Ok(next) => next,
                Err(_) => break,
            }
        } else {
            reader.next_frame().await
        };
        let frame = match next {
            Ok(Some(frame)) => frame,
            Err(SseError::Cancelled) => return Err(ModelError::cancelled()),
            _ if finished => break,
            Ok(None) => {
                return Err(interrupted("stream ended before finish_reason or [DONE]"));
            }
            Err(SseError::Stream(e)) => {
                return Err(interrupted(format!("stream error: {}", e.without_url())));
            }
            Err(e) => return Err(interrupted(e.to_string())),
        };
        started.mark();
        if frame.data.trim() == "[DONE]" {
            break;
        }
        match state.on_frame(&frame, call.observer) {
            Ok(()) => {}
            Err(_) if finished => break,
            Err(e) => return Err(e),
        }
    }
    Ok(state.finish(call.cfg.cache_ttl, call.observer))
}

/// Accumulates the deltas of the first choice until the stream ends.
#[derive(Default)]
struct StreamState {
    content: String,
    refusal: String,
    /// `reasoning_content` and `reasoning`, each under the name it arrived with.
    reasoning: BTreeMap<&'static str, String>,
    in_reasoning: bool,
    reasoning_details: Vec<Value>,
    /// Vendor data on the message itself, such as a Gemini `thought_signature`.
    extra_content: Option<Value>,
    tool_calls: Vec<(Option<u64>, Map<String, Value>)>,
    model: Option<String>,
    usage: Option<Value>,
    finish_reason: Option<String>,
}

impl StreamState {
    fn on_frame(&mut self, frame: &SseFrame, observer: Observer<'_>) -> Result<(), ModelError> {
        let data: Value = serde_json::from_str(&frame.data).map_err(|e| {
            ModelError::new(ModelErrorKind::JsonDecode {
                message: format!("invalid SSE event: {e}"),
            })
        })?;
        if let Some(err) = error_of(&data) {
            return Err(stream_failure(err, &frame.data));
        }
        if frame.event.as_deref() == Some("error") {
            return Err(stream_failure(&data, &frame.data));
        }
        if self.model.is_none() {
            self.model = data
                .get("model")
                .and_then(Value::as_str)
                .filter(|m| !m.is_empty())
                .map(str::to_string);
        }
        let choice = data
            .get("choices")
            .and_then(Value::as_array)
            .into_iter()
            .flatten()
            .find(|c| c.get("index").and_then(Value::as_u64).unwrap_or(0) == 0);
        // Moonshot reports usage inside the choice.
        let usage = [Some(&data), choice]
            .into_iter()
            .flatten()
            .find_map(|v| v.get("usage").filter(|u| u.is_object()));
        if let Some(usage) = usage {
            self.usage = Some(usage.clone());
        }
        let Some(choice) = choice else {
            return Ok(());
        };
        if let Some(err) = error_of(choice) {
            return Err(stream_failure(err, &frame.data));
        }
        if let Some(delta) = choice.get("delta") {
            self.on_delta(delta, observer);
        }
        if let Some(reason) = finish_reason(choice) {
            if reason == "error" {
                return Err(stream_failure(choice, &frame.data));
            }
            self.finish_reason = Some(reason);
        }
        Ok(())
    }

    fn on_delta(&mut self, delta: &Value, observer: Observer<'_>) {
        let (text, thinking) = match delta.get("content") {
            Some(Value::String(s)) => (s.clone(), String::new()),
            Some(Value::Array(parts)) => split_content_parts(parts),
            _ => Default::default(),
        };
        // Some gateways send the same text under both names; show it once.
        let mut shown = thinking.clone();
        if !thinking.is_empty() {
            self.append_reasoning("reasoning_content", &thinking);
        }
        for key in ["reasoning_content", "reasoning"] {
            if let Some(s) = delta.get(key).and_then(Value::as_str)
                && !s.is_empty()
            {
                self.append_reasoning(key, s);
                if shown.is_empty() {
                    shown = s.to_string();
                }
            }
        }
        for detail in delta
            .get("reasoning_details")
            .and_then(Value::as_array)
            .into_iter()
            .flatten()
        {
            merge_detail(&mut self.reasoning_details, detail);
        }
        if !shown.is_empty() {
            self.in_reasoning = true;
            emit(observer, StreamEvent::ReasoningDelta(shown));
        }
        let calls = calls(delta);
        if !text.is_empty() || !calls.is_empty() {
            self.end_reasoning(observer);
        }
        if !text.is_empty() {
            self.content.push_str(&text);
            emit(observer, StreamEvent::TextDelta(text));
        }
        if let Some(s) = delta.get("refusal").and_then(Value::as_str) {
            self.refusal.push_str(s);
        }
        if let Some(extra) = delta.get("extra_content").filter(|v| !v.is_null()) {
            self.extra_content = Some(extra.clone());
        }
        for (position, call) in calls.iter().enumerate() {
            self.merge_call(call, position);
        }
    }

    fn append_reasoning(&mut self, key: &'static str, text: &str) {
        self.reasoning.entry(key).or_default().push_str(text);
    }

    fn end_reasoning(&mut self, observer: Observer<'_>) {
        if std::mem::take(&mut self.in_reasoning) {
            emit(observer, StreamEvent::ReasoningPartDone);
        }
    }

    /// Add one `tool_calls` delta, at `position` in its array, to the call it belongs to.
    fn merge_call(&mut self, delta: &Value, position: usize) {
        let Some(delta) = delta.as_object() else {
            return;
        };
        let index = delta.get("index").and_then(Value::as_u64);
        let id = delta
            .get("id")
            .and_then(Value::as_str)
            .filter(|s| !s.is_empty());
        let function = delta.get("function").and_then(Value::as_object);
        let named = function
            .and_then(|f| f.get("name"))
            .and_then(Value::as_str)
            .is_some_and(|n| !n.is_empty());
        let at = match index {
            Some(_) => self.tool_calls.iter().rposition(|(i, _)| *i == index),
            // Without an index: the call with this id, else the last one. Entries of one array
            // are separate calls, so a later entry never continues the one before it.
            None => self
                .tool_calls
                .iter()
                .rposition(|(_, c)| id.is_some() && c.get("id").and_then(Value::as_str) == id)
                .or(if position == 0 {
                    self.tool_calls.len().checked_sub(1)
                } else {
                    None
                }),
        }
        // Some servers give every parallel call index 0, or none: a new id with a name starts
        // a new call.
        .filter(|&at| {
            let current = self.tool_calls[at].1.get("id").and_then(Value::as_str);
            !(named && id.is_some() && current.is_some() && current != id)
        });
        let at = at.unwrap_or_else(|| {
            self.tool_calls.push((index, Map::new()));
            self.tool_calls.len() - 1
        });
        let call = &mut self.tool_calls[at].1;
        for (key, value) in delta {
            match key.as_str() {
                "index" => {}
                "function" => {
                    let target = call.entry("function").or_insert_with(|| json!({}));
                    if let (Some(function), Some(target)) = (function, target.as_object_mut()) {
                        merge_function(target, function);
                    }
                }
                // Vendor fields (Gemini `extra_content`, ...) are kept as they came.
                _ if value.is_null() || value.as_str() == Some("") => {}
                _ => {
                    call.insert(key.clone(), value.clone());
                }
            }
        }
    }

    fn finish(mut self, ttl: CacheTtl, observer: Observer<'_>) -> NormalizedResponse {
        self.end_reasoning(observer);
        let mut message = Map::new();
        message.insert("role".into(), json!("assistant"));
        message.insert(
            "content".into(),
            if self.content.is_empty() {
                Value::Null
            } else {
                json!(self.content)
            },
        );
        for (key, text) in self.reasoning {
            message.insert(key.into(), json!(text));
        }
        if !self.reasoning_details.is_empty() {
            message.insert("reasoning_details".into(), json!(self.reasoning_details));
        }
        if !self.refusal.is_empty() {
            message.insert("refusal".into(), json!(self.refusal));
        }
        if let Some(extra) = self.extra_content {
            message.insert("extra_content".into(), extra);
        }
        if !self.tool_calls.is_empty() {
            let calls: Vec<Value> = self
                .tool_calls
                .into_iter()
                .map(|(_, call)| Value::Object(call))
                .collect();
            message.insert("tool_calls".into(), Value::Array(calls));
        }
        build_response(
            message,
            self.usage.as_ref(),
            self.model,
            self.finish_reason,
            ttl,
        )
    }
}

fn emit(observer: Observer<'_>, event: StreamEvent) {
    if let Some(obs) = observer {
        obs(event);
    }
}

/// A choice's `finish_reason`; some servers send `""` on every chunk before the last.
fn finish_reason(choice: &Value) -> Option<String> {
    choice
        .get("finish_reason")
        .and_then(Value::as_str)
        .filter(|r| !r.is_empty())
        .map(str::to_string)
}

/// `(text, thinking)` of content sent as parts, as Mistral's reasoning models do.
fn split_content_parts(parts: &[Value]) -> (String, String) {
    let thinking = parts
        .iter()
        .filter(|p| kind(p) == Some("thinking"))
        .filter_map(|p| p.get("thinking"))
        .map(content_text)
        .collect();
    let text = parts
        .iter()
        .filter(|p| kind(p) == Some("text"))
        .filter_map(|p| p.get("text").and_then(Value::as_str))
        .collect();
    (text, thinking)
}

/// Add one `reasoning_details` delta to the entry with the same index, type and id: text
/// grows, every other field (`signature`, `format`, unknown ones) is kept as it came.
fn merge_detail(details: &mut Vec<Value>, delta: &Value) {
    let same = |entry: &Value, key: &str| match (entry.get(key), delta.get(key)) {
        (Some(a), Some(b)) => a == b || a.is_null() || b.is_null(),
        // A later chunk may leave out the id, but never the index or type.
        (a, b) => key == "id" || (a.is_none() && b.is_none()),
    };
    let entry = if delta.get("index").is_some() {
        details
            .iter_mut()
            .rfind(|d| same(d, "index") && same(d, "type") && same(d, "id"))
    } else {
        details
            .last_mut()
            .filter(|d| same(d, "index") && same(d, "type") && same(d, "id"))
    };
    let (Some(entry), Some(delta_obj)) = (entry.and_then(Value::as_object_mut), delta.as_object())
    else {
        details.push(delta.clone());
        return;
    };
    for (key, value) in delta_obj {
        match (key.as_str(), entry.get_mut(key), value) {
            (_, Some(_), Value::Null) => {}
            ("text" | "summary" | "data", Some(Value::String(have)), Value::String(more)) => {
                have.push_str(more);
            }
            _ => {
                entry.insert(key.clone(), value.clone());
            }
        }
    }
}

fn merge_function(target: &mut Map<String, Value>, delta: &Map<String, Value>) {
    for (key, value) in delta {
        match (key.as_str(), value) {
            (_, Value::Null) => {}
            ("name" | "arguments", Value::String(more)) => {
                let have = target.entry(key.clone()).or_insert_with(|| json!(""));
                if let Value::String(have) = have {
                    // Some servers repeat the whole name in every chunk.
                    if key == "arguments" || have != more {
                        have.push_str(more);
                    }
                }
            }
            ("arguments", other) => {
                target.insert(key.clone(), json!(other.to_string()));
            }
            _ => {
                target.insert(key.clone(), value.clone());
            }
        }
    }
}

/// The error a payload carries: a non-null `error`, or the payload itself when it is an
/// `{"object": "error"}`.
fn error_of(data: &Value) -> Option<&Value> {
    if data.get("object").and_then(Value::as_str) == Some("error") {
        return Some(data);
    }
    data.get("error").filter(|e| !e.is_null())
}

fn stream_failure(err: &Value, body: &str) -> ModelError {
    // OpenRouter's `code` is the upstream HTTP status.
    let text = |key: &str| match err.get(key)? {
        Value::String(s) => Some(s.clone()),
        Value::Number(n) => Some(n.to_string()),
        _ => None,
    };
    ModelError::new(ModelErrorKind::StreamFailure {
        code: text("code").or_else(|| text("type")),
        body: body.to_string(),
        retry_after: retry_after_ms_from_body(body),
    })
}

// ---------------------------------------------------------------------------
// Non-stream validation and normalization
// ---------------------------------------------------------------------------

/// Validate a non-streamed reply. Non-object JSON, a `choices[0].message` that is not an
/// object, or a missing `finish_reason` is `StreamInterrupted`; an `error` is `StreamFailure`.
pub fn parse_non_stream(bytes: &[u8], ttl: CacheTtl) -> Result<NormalizedResponse, ModelError> {
    let text = String::from_utf8_lossy(bytes);
    let value: Value = serde_json::from_slice(bytes).map_err(|e| {
        ModelError::new(ModelErrorKind::JsonDecode {
            message: e.to_string(),
        })
    })?;
    if !value.is_object() {
        return Err(interrupted("response is not a JSON object"));
    }
    if let Some(err) = error_of(&value) {
        return Err(stream_failure(err, &text));
    }
    let choice = value.pointer("/choices/0").unwrap_or(&Value::Null);
    if let Some(err) = error_of(choice) {
        return Err(stream_failure(err, &text));
    }
    let Some(message) = choice.get("message").and_then(Value::as_object) else {
        return Err(interrupted("response has no choices[0].message"));
    };
    let Some(reason) = finish_reason(choice) else {
        return Err(interrupted("response has no finish_reason"));
    };
    if reason == "error" {
        return Err(stream_failure(choice, &text));
    }
    let mut message = message.clone();
    message.insert("role".into(), json!("assistant"));
    // `refusal: null`, `annotations: []` and the like are noise in the transcript.
    message
        .retain(|k, v| k == "content" || !(v.is_null() || v.as_array().is_some_and(Vec::is_empty)));
    Ok(build_response(
        message,
        value.get("usage").or_else(|| choice.get("usage")),
        value
            .get("model")
            .and_then(Value::as_str)
            .map(str::to_string),
        Some(reason),
        ttl,
    ))
}

fn build_response(
    mut message: Map<String, Value>,
    usage: Option<&Value>,
    model: Option<String>,
    finish_reason: Option<String>,
    ttl: CacheTtl,
) -> NormalizedResponse {
    if let Some(Value::Array(calls)) = message.get_mut("tool_calls") {
        normalize_calls(calls);
    }
    let refusal = message
        .get("refusal")
        .and_then(Value::as_str)
        .filter(|r| !r.is_empty())
        .map(|r| json!({"type": "refusal", "refusal": r}));
    // "model_length" is Mistral's name for a full context window.
    let incomplete = matches!(finish_reason.as_deref(), Some("length" | "model_length"));
    NormalizedResponse {
        output: Value::Object(message),
        usage: parse_usage(usage, ttl),
        model,
        status: if incomplete {
            ResponseStatus::Incomplete
        } else {
            ResponseStatus::Completed
        },
        incomplete_details: incomplete.then(|| json!({"reason": finish_reason})),
        refusal,
        stop_reason: finish_reason,
    }
}

/// Give every call an id that is neither empty, in `used`, nor taken by an earlier call. Some
/// servers send none, or start again at `call_0` every turn; crash recovery looks calls up by
/// id in the whole transcript, so a reused one would hide an interrupted command.
fn rename_repeated_ids(calls: &mut [Value], mut used: HashSet<String>) {
    for call in calls.iter_mut().filter_map(Value::as_object_mut) {
        let id = call.get("id").and_then(Value::as_str).unwrap_or("").trim();
        if id.is_empty() || !used.insert(id.to_string()) {
            let id = format!("call_{}", uuid::Uuid::new_v4().simple());
            call.insert("id".into(), json!(id));
        }
    }
}

/// Give every call a usable shape: no streaming `index`, string arguments, and its own id.
fn normalize_calls(calls: &mut [Value]) {
    rename_repeated_ids(calls, HashSet::new());
    for call in calls.iter_mut().filter_map(Value::as_object_mut) {
        call.shift_remove("index");
        call.entry("type").or_insert_with(|| json!("function"));
        if let Some(Value::Object(function)) = call.get_mut("function") {
            let arguments = match function.get("arguments") {
                Some(Value::String(s)) => s.clone(),
                None | Some(Value::Null) => String::new(),
                Some(other) => other.to_string(),
            };
            function.insert("arguments".into(), json!(arguments));
        }
    }
}

/// `prompt_tokens` already includes cached and cache-write tokens.
fn parse_usage(usage: Option<&Value>, ttl: CacheTtl) -> Usage {
    let n = |ptr: &str| usage.and_then(|u| u.pointer(ptr)).and_then(Value::as_u64);
    let (input, output) = (n("/prompt_tokens"), n("/completion_tokens"));
    // Gemini and xAI leave reasoning out of `completion_tokens` but bill it as output; it
    // shows only in the total.
    let billed_output = n("/total_tokens")
        .unwrap_or(0)
        .saturating_sub(input.unwrap_or(0))
        .max(output.unwrap_or(0));
    let cached = n("/prompt_tokens_details/cached_tokens")
        // DeepSeek, then Moonshot.
        .or_else(|| n("/prompt_cache_hit_tokens"))
        .or_else(|| n("/cached_tokens"))
        .unwrap_or(0);
    let write = n("/prompt_tokens_details/cache_write_tokens").unwrap_or(0);
    let (write_5m, write_1h) = match ttl {
        CacheTtl::FiveMin => (write, 0),
        CacheTtl::OneHour => (0, write),
    };
    Usage {
        reported: input.is_some() && output.is_some(),
        input_tokens: input.unwrap_or(0),
        cached_tokens: cached,
        cache_write_tokens: write,
        cache_write_5m_tokens: write_5m,
        cache_write_1h_tokens: write_1h,
        output_tokens: billed_output,
        reasoning_tokens: n("/completion_tokens_details/reasoning_tokens").unwrap_or(0),
        // OpenRouter reports what it charged, in USD.
        reported_cost_usd: usage
            .and_then(|u| u.get("cost"))
            .and_then(Value::as_f64)
            .filter(|c| c.is_finite() && *c >= 0.0),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn cfg(api_base: &str, model: &str) -> Config {
        Config {
            provider: ProviderKind::OpenaiChat,
            api_base: Some(api_base.into()),
            model: Some(model.into()),
            ..Config::default()
        }
    }

    #[test]
    fn hosts_match_whole_domain_labels() {
        for (base, want) in [
            ("https://api.openai.com/v1", Host::OpenAi),
            ("https://me.openai.azure.com/openai/v1", Host::OpenAi),
            ("https://openrouter.ai/api/v1", Host::OpenRouter),
            ("https://api.mistral.ai/v1", Host::Mistral),
            ("https://api.deepseek.com", Host::DeepSeek),
            ("https://api.z.ai/api/paas/v4", Host::Zhipu),
            ("https://api.x.ai/v1", Host::Xai),
            ("https://notopenrouter.ai/v1", Host::Generic),
            ("https://openrouter.ai.evil.test/v1", Host::Generic),
            ("http://localhost:8000/v1", Host::Generic),
        ] {
            assert_eq!(Host::of(&cfg(base, "m")), want, "{base}");
        }
    }

    #[test]
    fn effort_follows_host_and_model() {
        let e = |v: Value| vec![("reasoning_effort", v)];
        for (host, model, effort, want) in [
            (Host::OpenAi, "gpt-5.4", "max", e(json!("xhigh"))),
            (Host::OpenAi, "gpt-5.4", "off", e(json!("none"))),
            (Host::OpenAi, "o3", "off", vec![]),
            (Host::OpenAi, "gpt-4.1", "high", vec![]),
            (Host::Generic, "openai/gpt-5.4", "max", e(json!("xhigh"))),
            (Host::Generic, "gpt-oss-120b", "max", e(json!("high"))),
            (Host::Generic, "gpt-oss", "minimal", e(json!("low"))),
            (Host::Generic, "gpt-oss", "none", vec![]),
            (Host::Generic, "llama", "high", vec![]),
            (Host::Gemini, "gemini-3-pro", "max", e(json!("high"))),
            (Host::Mistral, "mistral-large", "high", vec![]),
            (
                Host::OpenRouter,
                "x/y",
                "max",
                vec![("reasoning", json!({"effort": "xhigh"}))],
            ),
            (
                Host::OpenRouter,
                "x/y",
                "off",
                vec![("reasoning", json!({"effort": "none"}))],
            ),
            (
                Host::DeepSeek,
                "deepseek-chat",
                "max",
                vec![
                    ("thinking", json!({"type": "enabled"})),
                    ("reasoning_effort", json!("max")),
                ],
            ),
            (
                Host::Zhipu,
                "glm-5",
                "off",
                vec![("thinking", json!({"type": "disabled"}))],
            ),
            (
                Host::DashScope,
                "qwen3",
                "low",
                vec![("enable_thinking", json!(true))],
            ),
        ] {
            assert_eq!(
                effort_fields(host, model, effort, false),
                want,
                "{host:?} {model} {effort}"
            );
        }
    }

    #[test]
    fn usage_covers_vendor_spellings() {
        let u = |v: Value| parse_usage(Some(&v), CacheTtl::OneHour);
        let openrouter = u(json!({
            "prompt_tokens": 100, "completion_tokens": 10, "total_tokens": 110, "cost": 0.25,
            "prompt_tokens_details": {"cached_tokens": 60, "cache_write_tokens": 30},
            "completion_tokens_details": {"reasoning_tokens": 4},
        }));
        assert_eq!(
            (openrouter.input_tokens, openrouter.cached_tokens),
            (100, 60)
        );
        assert_eq!(openrouter.cache_write_1h_tokens, 30);
        assert_eq!(openrouter.reasoning_tokens, 4);
        assert_eq!(openrouter.reported_cost_usd, Some(0.25));
        let deepseek = u(json!({
            "prompt_tokens": 9, "completion_tokens": 1, "prompt_cache_hit_tokens": 8,
        }));
        assert_eq!((deepseek.cached_tokens, deepseek.output_tokens), (8, 1));
        // Reasoning billed as output but counted only in the total.
        let gemini = u(json!({"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 40}));
        assert_eq!(gemini.output_tokens, 30);
        assert!(!u(json!({})).reported);
        assert!(!parse_usage(None, CacheTtl::FiveMin).reported);
    }
}
