//! Hub-and-spoke transcript conversion between the three provider schemas.
//!
//! The Responses item schema is the hub: `convert(items, src, dst)` lifts `items` from `src`
//! into Responses items, then lowers them into `dst`. Both steps work on raw
//! `serde_json::Value`s, never on rigid structs.
//!
//! What it does on a switch:
//! - drops reasoning that cannot cross APIs (Responses `reasoning` items, Anthropic
//!   `thinking` and `redacted_thinking` blocks, Chat reasoning fields) and `cache_control`;
//! - turns what only the old provider knows, such as web searches it ran, into text;
//! - maps `developer` and `system` roles to `user`;
//! - remaps tool call ids through a deterministic bijection for Anthropic;
//! - hoists images in tool results into a `user` message after the results for Responses and
//!   Chat, which take string tool outputs;
//! - leaves `{"type": "image", "path": ...}` blocks (and their `snapshot`) untouched.

use std::collections::{BTreeMap, BTreeSet};

use serde_json::{Map, Value, json};

use crate::config::ProviderKind;
use crate::images::wrap_bare_image_item;

/// Key under which tool arguments that are not a JSON object ride in an Anthropic `input`.
const RAW_ARGS: &str = "_raw_arguments";
const MAX_ANTHROPIC_ID: usize = 64;
/// Where Chat hosts put the reasoning of a reply.
const CHAT_REASONING: [&str; 3] = ["reasoning_content", "reasoning", "reasoning_details"];

/// Converts a transcript from `src`'s schema to `dst`'s. Same-API conversion is a copy.
pub fn convert(items: &[Value], src: ProviderKind, dst: ProviderKind) -> Vec<Value> {
    if src == dst {
        return items.to_vec();
    }
    // The providers accept an image without a message around it.
    let items: Vec<Value> = items.iter().map(wrap_bare_image_item).collect();
    let mut hub = to_hub(&items, src);
    name_missing_ids(&mut hub);
    if dst == ProviderKind::Anthropic {
        remap_ids(&mut hub);
    }
    from_hub(&hub, dst)
}

/// The provider whose schema `item` is written in, if something in it occurs in only one and
/// `format`'s provider does not take it.
fn foreign_format(item: &Value, format: ProviderKind) -> Option<ProviderKind> {
    use ProviderKind::{Anthropic, OpenaiChat, OpenaiResponses};
    let native = match ty(item) {
        Some("message" | "reasoning" | "function_call" | "function_call_output") => {
            Some(OpenaiResponses)
        }
        // Of an API feature this module knows nothing about.
        Some(_) => None,
        None if role(item) == Some("tool")
            || item.get("tool_calls").is_some_and(Value::is_array)
            || CHAT_REASONING
                .iter()
                .any(|key| item.get(key).is_some_and(|v| !v.is_null())) =>
        {
            Some(OpenaiChat)
        }
        // A message can have parts that several providers take, so all of them count.
        None => raw_parts(item).find_map(|part| {
            let native = match ty(part)? {
                // Mistral's Chat replies have a list there, Anthropic's a string.
                "thinking" if part.get("thinking").is_some_and(Value::is_array) => OpenaiChat,
                "tool_use" | "tool_result" | "thinking" | "redacted_thinking" => Anthropic,
                // The Chat provider rewrites the text and image parts of the others.
                _ if format == OpenaiChat => return None,
                "input_text" | "output_text" | "input_image" => OpenaiResponses,
                "image" if part.get("source").is_some() => Anthropic,
                "image_url" => OpenaiChat,
                _ => return None,
            };
            (native != format).then_some(native)
        }),
    };
    native.filter(|native| *native != format)
}

fn raw_parts(item: &Value) -> impl Iterator<Item = &Value> {
    let parts = item.get("content").and_then(Value::as_array);
    parts.into_iter().flatten()
}

/// Says which of `items` is in another schema than `format`'s, if one is.
pub(crate) fn foreign_item(items: &[Value], format: ProviderKind) -> Option<String> {
    items.iter().enumerate().find_map(|(i, item)| {
        if let Some(other) = foreign_format(item, format) {
            return Some(format!(
                "item {i} is in the format of the provider {}, but the session uses {}",
                other.name(),
                format.name()
            ));
        }
        // Both other schemas have such parts, and the Responses API rejects them.
        let text = format == ProviderKind::OpenaiResponses
            && ty(item).is_none()
            && raw_parts(item).any(|part| ty(part) == Some("text"));
        text.then(|| {
            format!(
                "item {i} has a part of the type text, but the session uses {}, where it is \
                 input_text or output_text",
                format.name()
            )
        })
    })
}

/// Gives each call or output without a `call_id` its own synthetic one, so unrelated items
/// with no id never pair up under a shared empty id.
fn name_missing_ids(hub: &mut [Value]) {
    let mut n = 0usize;
    for item in hub.iter_mut() {
        if matches!(ty(item), Some("function_call" | "function_call_output"))
            && item
                .get("call_id")
                .and_then(Value::as_str)
                .is_none_or(str::is_empty)
        {
            n += 1;
            item["call_id"] = json!(format!("missing_id_{n}"));
        }
    }
}

/// A deterministic bijection from every tool call id to an id matching `[A-Za-z0-9_-]{1,64}`.
///
/// Ids that are already valid map to themselves. Each other id is sanitized (invalid
/// characters become `_`, then truncated) and, when that is taken, gets a numeric suffix
/// until it is free, in order of first appearance. Distinct inputs never share an output.
pub fn bijective_ids<'a>(ids: impl IntoIterator<Item = &'a str>) -> BTreeMap<String, String> {
    let mut ordered: Vec<&str> = Vec::new();
    let mut seen = BTreeSet::new();
    for id in ids {
        if seen.insert(id) {
            ordered.push(id);
        }
    }
    let valid = |s: &str| {
        !s.is_empty()
            && s.len() <= MAX_ANTHROPIC_ID
            && s.chars()
                .all(|c| c.is_ascii_alphanumeric() || c == '_' || c == '-')
    };
    let mut map = BTreeMap::new();
    let mut taken = BTreeSet::new();
    for id in ordered.iter().filter(|id| valid(id)) {
        map.insert((*id).to_string(), (*id).to_string());
        taken.insert((*id).to_string());
    }
    for id in ordered.iter().filter(|id| !valid(id)) {
        let base: String = id
            .chars()
            .map(|c| {
                if c.is_ascii_alphanumeric() || c == '_' || c == '-' {
                    c
                } else {
                    '_'
                }
            })
            .collect();
        let base = if base.is_empty() {
            "call".to_string()
        } else {
            base
        };
        let mut n = 0usize;
        let out = loop {
            let suffix = if n == 0 {
                String::new()
            } else {
                format!("_{n}")
            };
            let keep = MAX_ANTHROPIC_ID - suffix.len();
            let cand: String = base.chars().take(keep).collect::<String>() + &suffix;
            if !taken.contains(&cand) {
                break cand;
            }
            n += 1;
        };
        taken.insert(out.clone());
        map.insert((*id).to_string(), out);
    }
    map
}

/// Rewrites `call_id` on hub `function_call` and `function_call_output` items.
fn remap_ids(hub: &mut [Value]) {
    let map = bijective_ids(
        hub.iter()
            .filter(|i| matches!(ty(i), Some("function_call" | "function_call_output")))
            .filter_map(|i| i.get("call_id").and_then(Value::as_str)),
    );
    for item in hub.iter_mut() {
        if let Some(id) = item.get("call_id").and_then(Value::as_str)
            && let Some(new) = map.get(id)
        {
            item["call_id"] = json!(new);
        }
    }
}

fn ty(v: &Value) -> Option<&str> {
    v.get("type").and_then(Value::as_str)
}

fn role(v: &Value) -> Option<&str> {
    v.get("role").and_then(Value::as_str)
}

fn is_path_image(v: &Value) -> bool {
    ty(v) == Some("image") && (v.get("path").is_some() || v.get("snapshot").is_some())
}

/// Says which part of `items` holds content that would be lost in another provider's schema: an
/// image or a file that only the old provider can look up, or a history it encrypted.
pub(crate) fn unconvertible(items: &[Value]) -> Option<String> {
    fn find(v: &Value) -> Option<&str> {
        let kind = ty(v).unwrap_or_default();
        let lost = match kind {
            "image" | "input_image" | "image_url" => image_url(v).is_none(),
            "input_file" | "file" | "document" | "container_upload" | "input_audio"
            | "video_url" => true,
            _ => kind.contains("compaction") && v.get("encrypted_content").is_some(),
        };
        if lost {
            return Some(kind);
        }
        ["content", "output"]
            .iter()
            .filter_map(|key| v.get(key).and_then(Value::as_array))
            .flatten()
            .find_map(find)
    }
    items.iter().enumerate().find_map(|(i, item)| {
        let kind = find(item)?;
        Some(format!(
            "item {i} has content of the type {kind} that only the current provider can use; \
             remove it, or replace an image by {{\"type\": \"image\", \"path\": \"<file>\"}}"
        ))
    })
}

/// `v`, which has no counterpart in another schema, as text. Without what is encrypted: only the
/// provider that wrote it can read that.
fn as_text(v: &Value) -> String {
    fn readable(v: &Value) -> Value {
        match v {
            Value::Object(o) => o
                .iter()
                .filter(|(key, _)| !key.starts_with("encrypted_") && *key != "cache_control")
                .map(|(key, v)| (key.clone(), readable(v)))
                .collect(),
            Value::Array(a) => a.iter().map(readable).collect(),
            v => v.clone(),
        }
    }
    format!("[harness] from the previous provider: {}", readable(v))
}

/// Adds the text of `item` to `hub`. Not between a call and its output, which have to stay
/// together.
fn push_as_text(hub: &mut Vec<Value>, item: &Value) {
    let is = |i: &Value, kind| ty(i) == Some(kind);
    let run = hub
        .iter()
        .rposition(|i| !is(i, "function_call") && !is(i, "function_call_output"))
        .map_or(0, |last| last + 1);
    let count = |kind| hub[run..].iter().filter(|i| is(i, kind)).count();
    let open = count("function_call") > count("function_call_output");
    let at = if open { run } else { hub.len() };
    let part = text_part("assistant", &as_text(item));
    hub.insert(at, hub_message("assistant", vec![part]));
}

/// `user` for every non-assistant role: only Responses has a `developer` role.
fn norm_role(r: &str) -> &'static str {
    if r == "assistant" {
        "assistant"
    } else {
        "user"
    }
}

fn text_part(role: &str, text: &str) -> Value {
    let t = if role == "assistant" {
        "output_text"
    } else {
        "input_text"
    };
    json!({"type": t, "text": text})
}

fn hub_message(role: &str, content: Vec<Value>) -> Value {
    json!({"type": "message", "role": role, "content": content})
}

// ----- lift into the hub -----

fn to_hub(items: &[Value], src: ProviderKind) -> Vec<Value> {
    match src {
        ProviderKind::OpenaiResponses => responses_to_hub(items),
        ProviderKind::Anthropic => anthropic_to_hub(items),
        ProviderKind::OpenaiChat => chat_to_hub(items),
    }
}

/// Responses to Responses: normalizes roles and drops what cannot transfer.
fn responses_to_hub(items: &[Value]) -> Vec<Value> {
    let mut out = Vec::new();
    for item in items {
        match ty(item) {
            Some("reasoning") => {}
            Some("function_call") => out.push(hub_call(
                item.get("call_id").and_then(Value::as_str).unwrap_or(""),
                item.get("name").and_then(Value::as_str).unwrap_or(""),
                item.get("arguments"),
            )),
            Some("function_call_output") => {
                let output = match item.get("output") {
                    Some(Value::Array(parts)) => {
                        Value::Array(parts.iter().filter_map(|p| hub_part("user", p)).collect())
                    }
                    Some(Value::String(s)) => json!(s),
                    Some(other) if !other.is_null() => json!(other.to_string()),
                    _ => json!(""),
                };
                out.push(hub_output(
                    item.get("call_id").and_then(Value::as_str).unwrap_or(""),
                    output,
                ));
            }
            Some("message") | None if item.get("role").is_some() => {
                let r = norm_role(role(item).unwrap_or("user"));
                let content = content_parts(r, item.get("content"));
                out.push(hub_message(r, content));
            }
            Some("image" | "input_image") => {
                if let Some(p) = hub_part("user", item) {
                    out.push(hub_message("user", vec![p]));
                }
            }
            Some(_) => push_as_text(&mut out, item),
            None => {}
        }
    }
    out
}

fn hub_call(id: &str, name: &str, arguments: Option<&Value>) -> Value {
    let args = match arguments {
        Some(Value::String(s)) => s.clone(),
        Some(Value::Null) | None => "{}".to_string(),
        Some(other) => other.to_string(),
    };
    json!({"type": "function_call", "call_id": id, "name": name, "arguments": args})
}

fn hub_output(id: &str, output: Value) -> Value {
    json!({"type": "function_call_output", "call_id": id, "output": output})
}

/// Content (string or parts) into hub parts for `role`.
fn content_parts(role: &str, content: Option<&Value>) -> Vec<Value> {
    match content {
        Some(Value::String(s)) if !s.is_empty() => vec![text_part(role, s)],
        Some(Value::Array(parts)) => parts.iter().filter_map(|p| hub_part(role, p)).collect(),
        _ => Vec::new(),
    }
}

/// The URL of an image part of any schema, or its `path` part. `None` for one that only its
/// provider can look up.
fn image_url(p: &Value) -> Option<Value> {
    if is_path_image(p) {
        return Some(strip_cache(p));
    }
    let url = match ty(p)? {
        "input_image" => p.get("image_url")?.as_str()?.to_string(),
        "image_url" => match p.get("image_url")? {
            Value::String(s) => s.clone(),
            o => o.get("url")?.as_str()?.to_string(),
        },
        "image" => {
            let src = p.get("source")?;
            match src.get("type").and_then(Value::as_str) {
                Some("base64") => format!(
                    "data:{};base64,{}",
                    src.get("media_type").and_then(Value::as_str)?,
                    src.get("data").and_then(Value::as_str)?
                ),
                Some("url") => src.get("url").and_then(Value::as_str)?.to_string(),
                _ => return None,
            }
        }
        _ => return None,
    };
    if ty(p) == Some("input_image") {
        return Some(strip_cache(p));
    }
    Some(json!({"type": "input_image", "image_url": url}))
}

/// One content part of any schema as a hub part. `None` drops it (reasoning, empty text). What
/// has no counterpart becomes text: see [`unconvertible`].
fn hub_part(role: &str, p: &Value) -> Option<Value> {
    if let Some(s) = p.as_str() {
        return (!s.is_empty()).then(|| text_part(role, s));
    }
    if is_path_image(p) {
        return Some(strip_cache(p));
    }
    match ty(p)? {
        "input_text" | "output_text" | "text" => {
            let t = p.get("text").and_then(Value::as_str)?;
            (!t.is_empty()).then(|| text_part(role, t))
        }
        "refusal" => {
            let t = p.get("refusal").and_then(Value::as_str)?;
            (!t.is_empty()).then(|| text_part(role, t))
        }
        "input_image" | "image_url" | "image" => {
            Some(image_url(p).unwrap_or_else(|| text_part(role, &as_text(p))))
        }
        "thinking" | "redacted_thinking" | "reasoning" => None,
        _ => Some(text_part(role, &as_text(p))),
    }
}

fn strip_cache(v: &Value) -> Value {
    let mut v = v.clone();
    if let Some(o) = v.as_object_mut() {
        o.remove("cache_control");
    }
    v
}

fn anthropic_to_hub(items: &[Value]) -> Vec<Value> {
    let mut out = Vec::new();
    for msg in items {
        let r = norm_role(role(msg).unwrap_or("user"));
        match msg.get("content") {
            Some(Value::Array(blocks)) => {
                let mut parts: Vec<Value> = Vec::new();
                let flush = |parts: &mut Vec<Value>, out: &mut Vec<Value>| {
                    if !parts.is_empty() {
                        out.push(hub_message(r, std::mem::take(parts)));
                    }
                };
                for b in blocks {
                    match ty(b) {
                        Some("tool_use") => {
                            flush(&mut parts, &mut out);
                            let input = b.get("input").cloned().unwrap_or_else(|| json!({}));
                            let args = match input.as_object() {
                                Some(o)
                                    if o.len() == 1
                                        && o.get(RAW_ARGS).is_some_and(Value::is_string) =>
                                {
                                    o[RAW_ARGS].as_str().unwrap_or("{}").to_string()
                                }
                                _ => input.to_string(),
                            };
                            out.push(hub_call(
                                b.get("id").and_then(Value::as_str).unwrap_or(""),
                                b.get("name").and_then(Value::as_str).unwrap_or(""),
                                Some(&Value::String(args)),
                            ));
                        }
                        Some("tool_result") => {
                            flush(&mut parts, &mut out);
                            let output = match b.get("content") {
                                Some(Value::Array(inner)) => Value::Array(
                                    inner.iter().filter_map(|p| hub_part("user", p)).collect(),
                                ),
                                Some(Value::String(s)) => json!(s),
                                _ => json!(""),
                            };
                            out.push(hub_output(
                                b.get("tool_use_id").and_then(Value::as_str).unwrap_or(""),
                                output,
                            ));
                        }
                        Some("thinking" | "redacted_thinking") => {}
                        // Searches the provider ran, for example.
                        Some(kind)
                            if kind.ends_with("_tool_use") || kind.ends_with("_tool_result") =>
                        {
                            flush(&mut parts, &mut out);
                            push_as_text(&mut out, b);
                        }
                        _ => {
                            if let Some(p) = hub_part(r, b) {
                                parts.push(p);
                            }
                        }
                    }
                }
                flush(&mut parts, &mut out);
            }
            other => {
                let parts = content_parts(r, other);
                if !parts.is_empty() {
                    out.push(hub_message(r, parts));
                }
            }
        }
    }
    out
}

fn chat_to_hub(items: &[Value]) -> Vec<Value> {
    let mut out = Vec::new();
    for msg in items {
        match role(msg) {
            Some("tool") => {
                let output = match msg.get("content") {
                    Some(Value::Array(parts)) => {
                        Value::Array(parts.iter().filter_map(|p| hub_part("user", p)).collect())
                    }
                    Some(Value::String(s)) => json!(s),
                    _ => json!(""),
                };
                out.push(hub_output(
                    msg.get("tool_call_id")
                        .and_then(Value::as_str)
                        .unwrap_or(""),
                    output,
                ));
            }
            Some(r) => {
                let r = norm_role(r);
                let parts = content_parts(r, msg.get("content"));
                if !parts.is_empty() {
                    out.push(hub_message(r, parts));
                }
                if let Some(Value::Array(calls)) = msg.get("tool_calls") {
                    for c in calls {
                        let f = c.get("function");
                        out.push(hub_call(
                            c.get("id").and_then(Value::as_str).unwrap_or(""),
                            f.and_then(|f| f.get("name"))
                                .and_then(Value::as_str)
                                .unwrap_or(""),
                            f.and_then(|f| f.get("arguments")),
                        ));
                    }
                }
            }
            None => {}
        }
    }
    out
}

// ----- lower from the hub -----

fn from_hub(hub: &[Value], dst: ProviderKind) -> Vec<Value> {
    match dst {
        ProviderKind::OpenaiResponses => hub_to_responses(hub),
        ProviderKind::Anthropic => hub_to_anthropic(hub),
        ProviderKind::OpenaiChat => hub_to_chat(hub),
    }
}

/// The text of a tool output, with images split off for hoisting.
fn split_output(output: &Value) -> (String, Vec<Value>) {
    match output {
        Value::Array(parts) => {
            let mut text = Vec::new();
            let mut images = Vec::new();
            for p in parts {
                match ty(p) {
                    Some("input_text" | "output_text") => {
                        if let Some(t) = p.get("text").and_then(Value::as_str) {
                            text.push(t.to_string());
                        }
                    }
                    _ => images.push(p.clone()),
                }
            }
            (text.join("\n"), images)
        }
        Value::String(s) => (s.clone(), Vec::new()),
        _ => (String::new(), Vec::new()),
    }
}

/// The follow-up `user` message that carries images pulled out of tool results.
fn hoisted_message(images: Vec<(String, Vec<Value>)>) -> Value {
    let mut content = Vec::new();
    for (id, imgs) in images {
        content.push(json!({
            "type": "input_text",
            "text": format!("[harness] images returned by tool call {id}:"),
        }));
        content.extend(imgs);
    }
    hub_message("user", content)
}

/// Emits `item` and, when it closes a run of outputs, the hoisted image message. `emit`
/// receives each lowered hub item in order.
fn hoist_outputs(hub: &[Value]) -> Vec<Value> {
    let mut out: Vec<Value> = Vec::new();
    let mut pending: Vec<(String, Vec<Value>)> = Vec::new();
    for item in hub {
        if ty(item) == Some("function_call_output") {
            let (text, images) = split_output(item.get("output").unwrap_or(&Value::Null));
            let id = item.get("call_id").and_then(Value::as_str).unwrap_or("");
            if !images.is_empty() {
                pending.push((id.to_string(), images));
            }
            out.push(hub_output(id, json!(text)));
            continue;
        }
        if !pending.is_empty() {
            out.push(hoisted_message(std::mem::take(&mut pending)));
        }
        out.push(item.clone());
    }
    if !pending.is_empty() {
        out.push(hoisted_message(pending));
    }
    out
}

fn hub_to_responses(hub: &[Value]) -> Vec<Value> {
    hoist_outputs(hub)
}

fn hub_to_chat(hub: &[Value]) -> Vec<Value> {
    let hub = hoist_outputs(hub);
    let mut out: Vec<Value> = Vec::new();
    let mut i = 0;
    while i < hub.len() {
        let item = &hub[i];
        match ty(item) {
            Some("function_call_output") => {
                out.push(json!({
                    "role": "tool",
                    "tool_call_id": item["call_id"],
                    "content": item["output"],
                }));
                i += 1;
            }
            Some("message") if role(item) == Some("user") => {
                let content = chat_content(item.get("content"));
                // Chat rejects empty content, so a message with nothing left is skipped.
                if content.as_array().is_none_or(|a| !a.is_empty()) {
                    out.push(json!({"role": "user", "content": content}));
                }
                i += 1;
            }
            _ => {
                // An assistant turn: its text and the calls that follow it.
                let mut texts: Vec<String> = Vec::new();
                let mut calls: Vec<Value> = Vec::new();
                while i < hub.len() {
                    let it = &hub[i];
                    match ty(it) {
                        Some("message") if role(it) == Some("assistant") && calls.is_empty() => {
                            texts.extend(parts_text(it.get("content")));
                        }
                        Some("function_call") => calls.push(json!({
                            "id": it["call_id"],
                            "type": "function",
                            "function": {"name": it["name"], "arguments": it["arguments"]},
                        })),
                        _ => break,
                    }
                    i += 1;
                }
                let mut msg = Map::new();
                msg.insert("role".into(), json!("assistant"));
                let text = texts.join("\n");
                msg.insert(
                    "content".into(),
                    if text.is_empty() {
                        Value::Null
                    } else {
                        json!(text)
                    },
                );
                if !calls.is_empty() {
                    msg.insert("tool_calls".into(), Value::Array(calls));
                }
                if msg["content"].is_null() && !msg.contains_key("tool_calls") {
                    continue;
                }
                out.push(Value::Object(msg));
            }
        }
    }
    out
}

fn parts_text(content: Option<&Value>) -> Vec<String> {
    match content {
        Some(Value::Array(parts)) => parts
            .iter()
            .filter_map(|p| p.get("text").and_then(Value::as_str).map(str::to_string))
            .collect(),
        Some(Value::String(s)) => vec![s.clone()],
        _ => Vec::new(),
    }
}

/// Chat user content: a plain string for text only, otherwise parts.
fn chat_content(content: Option<&Value>) -> Value {
    let parts: Vec<&Value> = match content {
        Some(Value::Array(p)) => p.iter().collect(),
        _ => Vec::new(),
    };
    if !parts.is_empty() && parts.iter().all(|p| ty(p) == Some("input_text")) {
        return json!(parts_text(content).join("\n"));
    }
    Value::Array(
        parts
            .into_iter()
            .map(|p| match ty(p) {
                Some("input_text" | "output_text") => {
                    json!({"type": "text", "text": p["text"]})
                }
                Some("input_image") if !is_path_image(p) => {
                    json!({"type": "image_url", "image_url": {"url": p["image_url"]}})
                }
                _ => p.clone(),
            })
            .collect(),
    )
}

/// Adjacent same-role messages merge. User-first and strict alternation are not enforced: a
/// transcript that starts with an assistant turn is left to request-time repair.
fn hub_to_anthropic(hub: &[Value]) -> Vec<Value> {
    let mut out: Vec<Value> = Vec::new();
    let mut push = |r: &str, blocks: Vec<Value>| {
        if blocks.is_empty() {
            return;
        }
        if let Some(last) = out.last_mut()
            && role(last) == Some(r)
            && let Some(Value::Array(existing)) = last.get_mut("content")
        {
            existing.extend(blocks);
            return;
        }
        out.push(json!({"role": r, "content": blocks}));
    };
    for item in hub {
        match ty(item) {
            Some("message") => {
                let r = norm_role(role(item).unwrap_or("user"));
                let blocks = item
                    .get("content")
                    .and_then(Value::as_array)
                    .map(|p| p.iter().filter_map(anthropic_block).collect())
                    .unwrap_or_default();
                push(r, blocks);
            }
            Some("function_call") => {
                let raw = item
                    .get("arguments")
                    .and_then(Value::as_str)
                    .unwrap_or("{}");
                let input = match serde_json::from_str::<Value>(raw) {
                    Ok(v) if v.is_object() => v,
                    _ => json!({RAW_ARGS: raw}),
                };
                push(
                    "assistant",
                    vec![json!({
                        "type": "tool_use",
                        "id": item["call_id"],
                        "name": item["name"],
                        "input": input,
                    })],
                );
            }
            Some("function_call_output") => {
                let content = match item.get("output") {
                    Some(Value::Array(parts)) => {
                        Value::Array(parts.iter().filter_map(anthropic_block).collect())
                    }
                    Some(s) => s.clone(),
                    None => json!(""),
                };
                push(
                    "user",
                    vec![json!({
                        "type": "tool_result",
                        "tool_use_id": item["call_id"],
                        "content": content,
                    })],
                );
            }
            _ => {}
        }
    }
    // `tool_result` blocks must lead their user message.
    for msg in &mut out {
        if role(msg) == Some("user")
            && let Some(Value::Array(blocks)) = msg.get_mut("content")
        {
            blocks.sort_by_key(|b| ty(b) != Some("tool_result"));
        }
    }
    out
}

fn anthropic_block(p: &Value) -> Option<Value> {
    if is_path_image(p) {
        return Some(p.clone());
    }
    match ty(p)? {
        "input_text" | "output_text" => Some(json!({"type": "text", "text": p["text"]})),
        "input_image" => {
            let url = p.get("image_url").and_then(Value::as_str)?;
            let source = match url
                .strip_prefix("data:")
                .and_then(|r| r.split_once(";base64,"))
            {
                Some((media, data)) => {
                    json!({"type": "base64", "media_type": media, "data": data})
                }
                None => json!({"type": "url", "url": url}),
            };
            Some(json!({"type": "image", "source": source}))
        }
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn items_of_another_schema_are_recognized() {
        use ProviderKind::{Anthropic, OpenaiChat, OpenaiResponses};
        let history = [
            json!({"type": "message", "role": "user",
                   "content": [{"type": "input_text", "text": "q"}]}),
            json!({"type": "function_call", "call_id": "c", "name": "bash", "arguments": "{}"}),
            json!({"type": "function_call_output", "call_id": "c", "output": "o"}),
        ];
        let all = [OpenaiResponses, Anthropic, OpenaiChat];
        for written in all {
            let items = convert(&history, OpenaiResponses, written);
            for format in all {
                let found = foreign_item(&items, format);
                assert_eq!(found.is_some(), written != format, "{written:?} {format:?}");
            }
        }
        // A history of text only, as the Anthropic provider writes it.
        let text = [json!({"role": "user", "content": [{"type": "text", "text": "q"}]})];
        assert!(foreign_item(&text, OpenaiResponses).is_some());
        assert_eq!(foreign_item(&text, Anthropic), None);
        assert_eq!(foreign_item(&text, OpenaiChat), None);
        // The Chat provider rewrites these parts, so an edit may have them.
        for part in [
            json!({"type": "input_text", "text": "q"}),
            json!({"type": "input_image", "image_url": "data:image/png;base64,AA=="}),
            json!({"type": "image", "source": {"type": "url", "url": "https://a.b/c.png"}}),
        ] {
            let items = [json!({"role": "user", "content": [part]})];
            assert_eq!(foreign_item(&items, OpenaiChat), None, "{items:?}");
        }
        // The reply of a Chat host, without a tool call.
        for key in CHAT_REASONING {
            let reply = [json!({"role": "assistant", "content": "a", key: "why"})];
            assert!(foreign_item(&reply, Anthropic).is_some(), "{key}");
            assert!(foreign_item(&reply, OpenaiResponses).is_some(), "{key}");
            assert_eq!(foreign_item(&reply, OpenaiChat), None, "{key}");
        }
        let thinking = |v: Value| {
            [json!({"role": "assistant", "content": [{"type": "thinking", "thinking": v}]})]
        };
        let (chat, anthropic) = (
            thinking(json!([{"type": "text", "text": "t"}])),
            thinking(json!("t")),
        );
        assert_eq!(foreign_item(&chat, OpenaiChat), None);
        assert!(foreign_item(&chat, Anthropic).is_some());
        assert_eq!(foreign_item(&anthropic, Anthropic), None);
        assert!(foreign_item(&anthropic, OpenaiChat).is_some());
        // A part of the current schema does not hide one of another.
        let source = json!({"type": "image", "source": {"type": "url", "url": "https://a.b/c"}});
        let url = json!({"type": "image_url", "image_url": {"url": "https://a.b/c"}});
        for parts in [[&source, &url], [&url, &source]] {
            let items = [json!({"role": "user", "content": parts})];
            assert!(foreign_item(&items, Anthropic).is_some(), "{items:?}");
        }
        // Valid for all of them.
        let neutral = [
            json!({"role": "user", "content": "q"}),
            json!({"role": "user", "content": [{"type": "image", "path": "a.png"}]}),
        ];
        for format in all {
            assert_eq!(foreign_item(&neutral, format), None);
        }
    }

    #[test]
    fn a_bare_image_keeps_its_snapshot() {
        use ProviderKind::{Anthropic, OpenaiChat, OpenaiResponses};
        let image = json!({"type": "image", "path": "a.png", "snapshot": "s.png"});
        for src in [Anthropic, OpenaiChat, OpenaiResponses] {
            for dst in [Anthropic, OpenaiChat, OpenaiResponses] {
                let items = convert(std::slice::from_ref(&image), src, dst);
                let kept = if src == dst {
                    &items[0]
                } else {
                    &items[0]["content"][0]
                };
                assert_eq!(kept, &image, "{src:?} {dst:?}");
            }
        }
    }

    #[test]
    fn what_a_provider_ran_itself_becomes_text() {
        use ProviderKind::{Anthropic, OpenaiChat, OpenaiResponses};
        let anthropic = [
            json!({"role": "user", "content": "q"}),
            json!({"role": "assistant", "content": [
                {"type": "tool_use", "id": "c", "name": "bash", "input": {}},
                {"type": "server_tool_use", "id": "s", "name": "web_search",
                 "input": {"query": "the query"}},
                {"type": "web_search_tool_result", "tool_use_id": "s", "content": [
                    {"type": "web_search_result", "url": "https://a.b", "title": "the title",
                     "encrypted_content": "OPAQUE"}]},
            ]}),
            json!({"role": "user", "content": [
                {"type": "tool_result", "tool_use_id": "c", "content": "o"}]}),
        ];
        let responses = [
            json!({"type": "function_call", "call_id": "c", "name": "bash", "arguments": "{}"}),
            json!({"type": "web_search_call", "id": "s", "status": "completed",
                   "action": {"type": "search", "query": "the query", "title": "the title"}}),
            json!({"type": "function_call_output", "call_id": "c", "output": "o"}),
        ];
        for (items, src, dst) in [
            (&anthropic[..], Anthropic, OpenaiChat),
            (&anthropic[..], Anthropic, OpenaiResponses),
            (&responses[..], OpenaiResponses, OpenaiChat),
            (&responses[..], OpenaiResponses, Anthropic),
        ] {
            assert_eq!(unconvertible(items), None);
            let out = convert(items, src, dst);
            let text = json!(out).to_string();
            for part in ["the query", "the title"] {
                assert!(text.contains(part), "{src:?} {dst:?}: {text}");
            }
            assert!(!text.contains("OPAQUE"), "{text}");
            assert_eq!(foreign_item(&out, dst), None);
            // The result still follows its call.
            let call = &out[out.len() - 2];
            let call = match dst {
                OpenaiResponses => &call["call_id"],
                OpenaiChat => &call["tool_calls"][0]["id"],
                Anthropic => &call["content"].as_array().unwrap().last().unwrap()["id"],
            };
            assert_eq!(call, "c", "{src:?} {dst:?}: {text}");
        }
    }

    #[test]
    fn content_only_one_provider_can_look_up_is_found() {
        let user = |part: Value| [json!({"role": "user", "content": [part]})];
        for part in [
            json!({"type": "input_image", "file_id": "f"}),
            json!({"type": "input_image", "file_id": "f", "image_url": null}),
            json!({"type": "image", "source": {"type": "file", "file_id": "f"}}),
            json!({"type": "input_file", "file_id": "f"}),
            json!({"type": "document", "source": {"type": "file", "file_id": "f"}}),
            json!({"type": "tool_result", "tool_use_id": "c", "content": [
                {"type": "image", "source": {"type": "file", "file_id": "f"}}]}),
        ] {
            assert!(unconvertible(&user(part.clone())).is_some(), "{part}");
        }
        let compacted = json!({"type": "compaction", "encrypted_content": "x"});
        assert!(unconvertible(&[compacted]).is_some());
        for part in [
            json!({"type": "input_image", "image_url": "https://a.b/c"}),
            json!({"type": "image", "path": "a.png"}),
            json!({"type": "image_url", "image_url": {"url": "https://a.b/c"}}),
            json!({"type": "thinking", "thinking": "t"}),
        ] {
            assert_eq!(unconvertible(&user(part.clone())), None, "{part}");
        }
    }

    #[test]
    fn bijection_keeps_distinct_ids_distinct() {
        let m = bijective_ids(["call.1", "call:1", "call_1"]);
        let mut out: Vec<_> = m.values().collect();
        out.sort();
        out.dedup();
        assert_eq!(out.len(), 3);
        assert_eq!(m["call_1"], "call_1");
    }
}
