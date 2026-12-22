//! Which prompt-cache entries of a session are still alive, derived from the call trace and the
//! journal. Nothing of it is stored. The design is in `docs/cache-awareness.md` ("Live cache
//! entries for edits").
//!
//! Only providers with explicit breakpoints (`cache_control`) have entries here. The result is an
//! estimate: a provider can drop an entry early. It assumes that reading a longer prefix does not
//! refresh the shorter entries inside it, which is not verified. If that is wrong, there are more
//! live entries than reported.

use std::collections::{BTreeMap, BTreeSet};

use serde_json::{Map, Value};

use crate::calltrace::{CachePoint, CallTraceError, PathSegment, RequestRecord, TraceReader};
use crate::config::cache_ttl_secs;
use crate::providers::anthropic::parse_cache_ttl;
use crate::session::sha256_hex;

/// How many positions the provider looks at for an entry, from a breakpoint backwards and with the
/// breakpoint as the first.
const LOOKBACK: usize = 20;
/// What an image counts as when sizes are compared, instead of the length of its base64 text.
const IMAGE_WEIGHT: usize = 6_000;
/// The request fields besides the messages that an entry depends on.
const FRAME_FIELDS: [&str; 9] = [
    "model",
    "system",
    "instructions",
    "tools",
    "thinking",
    "output_config",
    "tool_choice",
    "reasoning",
    "reasoning_effort",
];

/// Those of them that only the cached messages depend on. The tools and the system prompt stay
/// cached when one of these changes.
const MESSAGE_FIELDS: [&str; 2] = ["thinking", "tool_choice"];

/// A request that the provider accepted.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AcceptedCall {
    /// Its index in the call trace.
    pub request: usize,
    /// No later than when it was sent (Unix seconds).
    pub sent_at: f64,
    /// All input tokens, cached or not.
    pub input_tokens: u64,
    /// The input tokens that were read from the cache or written to it.
    pub cached_tokens: u64,
    /// The model does not cache a prefix with fewer tokens.
    pub min_cache_tokens: u64,
}

/// A cache entry that has not expired.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LiveEntry {
    /// The last request that set a breakpoint there.
    pub request: usize,
    /// The last message of the prefix, as an index into the messages of `request`. `None` if the
    /// prefix ends before the first message.
    pub message: Option<usize>,
    /// The size of the prefix. An estimate if no request ended there.
    pub prefix_tokens: u64,
    pub secs_left: f64,
    /// The last accepted request starts with this prefix. If not, the history was edited since,
    /// and going on from there cannot read the entry.
    pub in_history: bool,
}

/// The accepted requests that `journal` (the bytes of `log/journal.jsonl`) lists. `min_tokens`
/// gives the smallest prefix a model caches. Lines that cannot be read are skipped, such as one
/// that is being written.
pub fn accepted_calls(journal: &[u8], min_tokens: impl Fn(&str) -> u64) -> Vec<AcceptedCall> {
    let mut calls: Vec<AcceptedCall> = Vec::new();
    for line in journal.split(|&b| b == b'\n') {
        let Ok(event) = serde_json::from_slice::<Value>(line) else {
            continue;
        };
        if event["kind"] != "model_call" {
            continue;
        }
        let (Some(request), Some(ts)) = (event["request"].as_u64(), event["ts"].as_f64()) else {
            continue;
        };
        let request = request as usize;
        // A trace that was lost numbers its requests anew: the earlier calls are not in it.
        while calls.last().is_some_and(|last| last.request >= request) {
            calls.pop();
        }
        let tokens = |key: &str| event[key].as_u64().unwrap_or(0);
        calls.push(AcceptedCall {
            request,
            sent_at: ts - event["latency_s"].as_f64().unwrap_or(0.0).max(0.0),
            input_tokens: tokens("input_tokens"),
            cached_tokens: tokens("cached_tokens") + tokens("cache_write_tokens"),
            min_cache_tokens: min_tokens(event["request_model"].as_str().unwrap_or_default()),
        });
    }
    calls
}

/// The cache entries alive at `now`, shortest prefix first. `accepted` lists the requests in
/// `trace` that the provider accepted, in order; others are ignored. An accepted request with a
/// breakpoint at a prefix makes an entry with the TTL of the breakpoint, or starts the timer of a
/// live one again, which keeps the TTL it was made with.
pub fn live_entries(
    trace: &TraceReader,
    accepted: &[AcceptedCall],
    now: f64,
) -> Result<Vec<LiveEntry>, CallTraceError> {
    let prefixes = Prefixes::read(trace)?;
    let history = accepted
        .iter()
        .rev()
        .find_map(|call| prefixes.sent.get(call.request)?.as_ref());
    let on_path = history.map(|sent| (sent, prefixes.path(sent.end)));
    let mut live: Vec<(usize, LiveEntry)> = prefixes
        .entries(accepted)
        .into_iter()
        .filter(|entry| now < entry.expires_at)
        .map(|entry| {
            let live = LiveEntry {
                request: entry.call.request,
                message: entry.mark.message,
                prefix_tokens: entry.tokens,
                secs_left: (entry.expires_at - now).min(entry.expires_at - entry.call.sent_at),
                in_history: on_path
                    .as_ref()
                    .is_some_and(|(sent, path)| prefixes.starts_with(sent, path, &entry)),
            };
            (prefixes.nodes[entry.mark.node].depth, live)
        })
        .collect();
    live.sort_by_key(|(depth, entry)| (*depth, entry.request));
    Ok(live.into_iter().map(|(_, entry)| entry).collect())
}

/// Why a request with an edited history read less from the cache than the entry nearest before the
/// edit holds.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MissCause {
    /// That entry had expired.
    Expired,
    /// It was alive, but too far before every breakpoint of the request.
    OutOfLookback,
    /// No request had left an entry that this one could read, whatever the time.
    NoEntry,
    /// None of these: an entry in reach was not read.
    Unexpected,
}

/// A cache miss of a request with an edited history.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct EditMiss {
    pub cause: MissCause,
    /// The size of the longest prefix an entry was ever made for, alive or not.
    pub nearest_tokens: Option<u64>,
    /// The size of the longest one that the request should have read.
    pub live_tokens: Option<u64>,
}

/// Explains why `request`, sent at `sent_at`, read only `cached_tokens` from the cache. `accepted`
/// lists the accepted requests, of which those before `request` count. `None` if it read what the
/// nearest entry held (at least half of it, as the sizes are estimates), or if its provider caches
/// without breakpoints, so that nothing is known about the entries.
pub fn explain_edit_miss(
    trace: &TraceReader,
    accepted: &[AcceptedCall],
    request: usize,
    sent_at: f64,
    cached_tokens: u64,
) -> Result<Option<EditMiss>, CallTraceError> {
    let prefixes = Prefixes::read(trace)?;
    let end = accepted.partition_point(|call| call.request < request);
    let Some(Some(sent)) = prefixes.sent.get(request) else {
        return Ok(None);
    };
    if sent.marks.is_empty() || end == 0 {
        return Ok(None);
    }
    let path = prefixes.path(sent.end);
    let mut before = prefixes.entries(&accepted[..end]);
    before.retain(|entry| prefixes.starts_with(sent, &path, entry));
    before.sort_by_key(|entry| prefixes.nodes[entry.mark.node].depth);
    let alive = |entry: &Entry| sent_at < entry.expires_at;
    let in_reach = |entry: &Entry| {
        sent.marks
            .iter()
            .any(|mark| prefixes.reaches(mark.node, entry.mark.node))
    };
    let nearest = before.last();
    let live = before.iter().rev().find(|e| alive(e) && in_reach(e));
    let missed = |entry: &Entry| cached_tokens < entry.tokens.div_ceil(2);
    let cause = match (nearest, live) {
        (_, Some(live)) if missed(live) => MissCause::Unexpected,
        (Some(nearest), _) if !missed(nearest) => return Ok(None),
        (Some(nearest), _) if alive(nearest) => MissCause::OutOfLookback,
        (Some(_), _) => MissCause::Expired,
        (None, _) if cached_tokens == 0 => MissCause::NoEntry,
        (None, _) => return Ok(None),
    };
    Ok(Some(EditMiss {
        cause,
        nearest_tokens: nearest.map(|e| e.tokens),
        live_tokens: live.map(|e| e.tokens),
    }))
}

/// A list of messages that some request started with. Equal lists are the same node.
struct Node {
    parent: usize,
    /// The number of messages.
    depth: usize,
    /// The size of the messages in [`weight`].
    weight: usize,
    /// The number of positions that count for [`LOOKBACK`].
    positions: usize,
    last_kind: BlockKind,
    /// Whether one of the messages has an image.
    has_image: bool,
    /// Whether it has nothing but the system prompt, which Chat sends as a message.
    system_only: bool,
}

/// The empty list.
const ROOT: usize = 0;

#[derive(Clone, Copy, PartialEq, Eq)]
enum BlockKind {
    ToolUse,
    ToolResult,
    Other,
}

/// A breakpoint.
#[derive(Clone, Copy)]
struct Mark {
    message: Option<usize>,
    node: usize,
    ttl_s: f64,
}

struct Sent {
    /// Which of the different [`FRAME_FIELDS`] it has, and whether it has images: the first one
    /// that is added, or the last one that is removed, anywhere in a request makes the provider
    /// cache all messages anew.
    frame: usize,
    /// The same for a prefix that ends with the system prompt or before: without images and
    /// [`MESSAGE_FIELDS`].
    system_frame: usize,
    /// Its whole list of messages.
    end: usize,
    marks: Vec<Mark>,
}

struct Entry {
    frame: usize,
    mark: Mark,
    /// The last one that made or read it.
    call: AcceptedCall,
    expires_at: f64,
    tokens: u64,
}

/// The requests of a trace as paths in a tree of messages, so that equal prefixes are found
/// without comparing them.
struct Prefixes {
    nodes: Vec<Node>,
    /// The size of each frame in [`weight`].
    frames: Vec<usize>,
    /// By trace index. `None` for a request that was stored as raw bytes.
    sent: Vec<Option<Sent>>,
}

impl Prefixes {
    fn read(trace: &TraceReader) -> Result<Self, CallTraceError> {
        let mut nodes = vec![Node {
            parent: ROOT,
            depth: 0,
            weight: 0,
            positions: 0,
            last_kind: BlockKind::Other,
            has_image: false,
            system_only: true,
        }];
        let mut children: BTreeMap<(usize, String), usize> = BTreeMap::new();
        // Keys by blob hash, and frame numbers by key.
        let mut item_keys: BTreeMap<&str, String> = BTreeMap::new();
        let mut frame_of: BTreeMap<(&str, Option<&str>, bool), (usize, usize)> = BTreeMap::new();
        let mut frame_keys: BTreeMap<String, usize> = BTreeMap::new();
        let mut frames = Vec::new();
        let mut path: Vec<usize> = Vec::new();
        let mut sent = Vec::with_capacity(trace.len());
        for (index, record) in trace.records().iter().enumerate() {
            if record.raw.is_some() {
                path.clear();
                sent.push(None);
                continue;
            }
            if record.keep > path.len() {
                return Err(CallTraceError::InvalidDelta {
                    index,
                    keep: record.keep,
                    prev_len: path.len(),
                });
            }
            path.truncate(record.keep);
            for sha in &record.add {
                let parent = path.last().copied().unwrap_or(ROOT);
                let known = item_keys
                    .get(sha.as_str())
                    .and_then(|key| children.get(&(parent, key.clone())));
                let node = match known {
                    Some(&node) => node,
                    None => {
                        let item = normalized(trace.blob_value(index, sha)?);
                        let key = sha256_hex(&serde_json::to_vec(&item)?);
                        item_keys.insert(sha, key.clone());
                        *children.entry((parent, key)).or_insert_with(|| {
                            nodes.push(Node::after(parent, &nodes[parent], &item));
                            nodes.len() - 1
                        })
                    }
                };
                path.push(node);
            }
            let items_key = record.items_key.as_deref();
            let images = nodes[path.last().copied().unwrap_or(ROOT)].has_image;
            let (frame, system_frame) =
                match frame_of.get(&(record.frame.as_str(), items_key, images)) {
                    Some(&known) => known,
                    None => {
                        let mut fields = trace.blob_value(index, &record.frame)?;
                        if let Value::Object(map) = &mut fields {
                            map.retain(|key, _| FRAME_FIELDS.contains(&key.as_str()));
                        }
                        let mut number = |scope: &str, fields: &Value| {
                            let key = format!("{scope} {items_key:?} {fields}");
                            *frame_keys.entry(key).or_insert_with(|| {
                                frames.push(weight(fields));
                                frames.len() - 1
                            })
                        };
                        let scope = if images { "with images" } else { "messages" };
                        let frame = number(scope, &fields);
                        if let Value::Object(map) = &mut fields {
                            map.retain(|key, _| !MESSAGE_FIELDS.contains(&key.as_str()));
                        }
                        let both = (frame, number("system", &fields));
                        frame_of.insert((&record.frame, items_key, images), both);
                        both
                    }
                };
            sent.push(Some(Sent {
                frame,
                system_frame,
                end: path.last().copied().unwrap_or(ROOT),
                marks: marks(record, &path),
            }));
        }
        Ok(Self {
            nodes,
            frames,
            sent,
        })
    }

    /// What an entry of `sent` at `node` depends on besides the messages.
    fn frame(&self, sent: &Sent, node: usize) -> usize {
        if self.nodes[node].system_only {
            sent.system_frame
        } else {
            sent.frame
        }
    }

    /// Whether `sent`, whose messages are `path`, starts with the prefix of `entry`.
    fn starts_with(&self, sent: &Sent, path: &BTreeSet<usize>, entry: &Entry) -> bool {
        path.contains(&entry.mark.node) && self.frame(sent, entry.mark.node) == entry.frame
    }

    /// `node` and every shorter list it starts with.
    fn path(&self, mut node: usize) -> BTreeSet<usize> {
        let mut path = BTreeSet::from([ROOT]);
        while node != ROOT {
            path.insert(node);
            node = self.nodes[node].parent;
        }
        path
    }

    /// Whether a breakpoint at the end of `mark` finds an entry at the end of `entry`, if both are
    /// prefixes of one request.
    fn reaches(&self, mark: usize, entry: usize) -> bool {
        let (mark, entry) = (&self.nodes[mark], &self.nodes[entry]);
        mark.depth >= entry.depth && mark.positions - entry.positions < LOOKBACK
    }

    /// Every entry that `calls` made, expired or not.
    fn entries(&self, calls: &[AcceptedCall]) -> Vec<Entry> {
        struct Timer {
            mark: Mark,
            call: AcceptedCall,
            ttl_s: f64,
            expires_at: f64,
        }
        let mut last: BTreeMap<(usize, usize), Timer> = BTreeMap::new();
        // The exact size of the prefixes that were a whole request.
        let mut sizes: BTreeMap<(usize, usize), u64> = BTreeMap::new();
        for call in calls {
            let Some(Some(sent)) = self.sent.get(call.request) else {
                continue;
            };
            // Nothing was cached, or it is not known.
            if call.cached_tokens == 0 {
                continue;
            }
            sizes.insert((self.frame(sent, sent.end), sent.end), call.input_tokens);
            for mark in &sent.marks {
                let key = (self.frame(sent, mark.node), mark.node);
                let made = (mark.ttl_s, call.sent_at + mark.ttl_s);
                let (ttl_s, expires_at) = match last.get(&key) {
                    // Reading an entry does not change its TTL. Whether a breakpoint with a
                    // shorter TTL starts the longer timer again is not documented, so only what
                    // is certain counts.
                    Some(old) if call.sent_at < old.expires_at => (
                        old.ttl_s,
                        old.expires_at.max(call.sent_at + old.ttl_s.min(mark.ttl_s)),
                    ),
                    _ => made,
                };
                last.insert(
                    key,
                    Timer {
                        mark: *mark,
                        call: *call,
                        ttl_s,
                        expires_at,
                    },
                );
            }
        }
        last.into_iter()
            .filter_map(|((frame, node), timer)| {
                let Timer {
                    mark,
                    call,
                    expires_at,
                    ..
                } = timer;
                let end = self.sent.get(call.request)?.as_ref()?.end;
                let tokens = self.tokens(&sizes, frame, node, (end, call.input_tokens));
                (tokens >= call.min_cache_tokens).then_some(Entry {
                    frame,
                    mark,
                    call,
                    expires_at,
                    tokens,
                })
            })
            .collect()
    }

    /// The size of the prefix `node`, which the request `whole` (its messages and its size) starts
    /// with. Between two prefixes of known size, tokens are taken to be spread like [`weight`].
    fn tokens(
        &self,
        sizes: &BTreeMap<(usize, usize), u64>,
        frame: usize,
        node: usize,
        whole: (usize, u64),
    ) -> u64 {
        let weight = |node: usize| self.frames[frame] + self.nodes[node].weight;
        let mut below = node;
        let (low_weight, low) = loop {
            if let Some(&tokens) = sizes.get(&(frame, below)) {
                break (weight(below), tokens);
            }
            if below == ROOT {
                break (0, 0);
            }
            below = self.nodes[below].parent;
        };
        let (high_weight, high) = (weight(whole.0), whole.1);
        let span = high_weight.saturating_sub(low_weight);
        if span == 0 {
            return low;
        }
        let part = (weight(node) - low_weight) as f64 / span as f64;
        low + (high.saturating_sub(low) as f64 * part) as u64
    }
}

impl Node {
    fn after(parent: usize, before: &Node, item: &Value) -> Self {
        let mut node = Node {
            parent,
            depth: before.depth + 1,
            weight: before.weight + weight(item),
            positions: before.positions,
            last_kind: before.last_kind,
            has_image: before.has_image || has_image(&item["content"]),
            system_only: before.system_only && item["role"] == "system",
        };
        let mut add = |kind: BlockKind| {
            // Consecutive tool calls count as one, and so do consecutive results.
            if kind == BlockKind::Other || kind != node.last_kind {
                node.positions += 1;
            }
            node.last_kind = kind;
        };
        if item["role"] == "tool" {
            add(BlockKind::ToolResult);
            return node;
        }
        match &item["content"] {
            Value::Array(blocks) => blocks.iter().for_each(|block| {
                add(match block["type"].as_str() {
                    Some("tool_use") => BlockKind::ToolUse,
                    Some("tool_result") => BlockKind::ToolResult,
                    _ => BlockKind::Other,
                });
            }),
            Value::Null => {}
            _ => add(BlockKind::Other),
        }
        for _ in item["tool_calls"].as_array().into_iter().flatten() {
            add(BlockKind::ToolUse);
        }
        node
    }
}

/// The breakpoints of a request whose messages are `path`.
fn marks(record: &RequestRecord, path: &[usize]) -> Vec<Mark> {
    use PathSegment::{Index, Key};
    let items_key = record.items_key.as_deref();
    let mark = |point: &CachePoint| {
        let ttl = parse_cache_ttl(&point.value)?;
        let message = match point.path.as_slice() {
            // The last message that can be cached, which is the last one.
            [] => path.len().checked_sub(1),
            [Key(key), Index(message), Key(content), Index(_)]
                if Some(key.as_str()) == items_key && content == "content" =>
            {
                Some(*message)
            }
            [Key(key), Index(_)] if key == "tools" || key == "system" => None,
            // A field of that name in a tool call or a tool schema.
            _ => return None,
        };
        let node = match message {
            Some(message) => *path.get(message)?,
            None => ROOT,
        };
        Some(Mark {
            message,
            node,
            ttl_s: cache_ttl_secs(ttl) as f64,
        })
    };
    record.cache_points.iter().filter_map(mark).collect()
}

/// `item` with a single text part as a plain string. In Chat requests only a message with a
/// breakpoint has the longer form, and the provider treats both alike.
fn normalized(mut item: Value) -> Value {
    if let Some(content) = item.get_mut("content")
        && let Value::Array(parts) = content
        && let [Value::Object(part)] = parts.as_mut_slice()
        && part.len() == 2
        && part.get("type").and_then(Value::as_str) == Some("text")
        && let Some(Value::String(text)) = part.get_mut("text")
    {
        *content = Value::String(std::mem::take(text));
    }
    item
}

fn is_image(block: &Map<String, Value>) -> bool {
    matches!(
        block.get("type").and_then(Value::as_str),
        Some("image" | "image_url")
    )
}

/// Whether the `content` of a message, or of a tool result in it, has an image.
fn has_image(content: &Value) -> bool {
    content
        .as_array()
        .into_iter()
        .flatten()
        .any(|block| block.as_object().is_some_and(is_image) || has_image(&block["content"]))
}

/// Roughly the length of `value` as JSON, but an image counts [`IMAGE_WEIGHT`].
fn weight(value: &Value) -> usize {
    match value {
        Value::String(text) => text.len() + 2,
        Value::Array(items) => items.iter().map(weight).sum::<usize>() + 2,
        Value::Object(map) if is_image(map) => IMAGE_WEIGHT,
        Value::Object(map) => map.iter().map(|(k, v)| k.len() + 4 + weight(v)).sum(),
        _ => 4,
    }
}
