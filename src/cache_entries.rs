//! Which prompt-cache entries of a session are still alive, derived from the call trace and the
//! journal. Nothing of it is stored. The design is in `docs/cache-awareness.md` ("Live cache
//! entries for edits").
//!
//! Only providers with explicit breakpoints (`cache_control`) have entries here. The result is an
//! estimate: a provider can drop an entry early. Reading a prefix also refreshes the shorter
//! entries inside it, which a live test with a control entry that nothing read has confirmed
//! (2026-12-22, `claude-sonnet-5-6`).

use std::collections::{BTreeMap, BTreeSet, btree_map};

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
/// The request fields besides the tools, the system prompt, and the messages that an entry
/// depends on.
const FRAME_FIELDS: [&str; 7] = [
    "model",
    "instructions",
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
    /// The input tokens that were read from the cache or written to it. An entry is only known for
    /// a request with some.
    pub cached_tokens: u64,
    /// Those of them that were read: the length of the prefix it found.
    pub read_tokens: u64,
    /// The model does not cache a prefix with fewer tokens.
    pub min_cache_tokens: u64,
}

/// A cache entry that has not expired.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LiveEntry {
    /// The last request that set a breakpoint there.
    pub request: usize,
    /// The message in which the prefix ends, as an index into the messages of `request`. `None` if
    /// it ends before the first message.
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
///
/// Those for another model or backend (`Config::cache_backend`) than the last one count as not
/// cached, since that one cannot read their entries. The trace does not say which backend a request
/// went to, nor always the model: Vertex AI has it in the URL.
pub fn accepted_calls(journal: &[u8], min_tokens: impl Fn(&str) -> u64) -> Vec<AcceptedCall> {
    let mut calls: Vec<AcceptedCall> = Vec::new();
    // The model and the backend of each call.
    let mut caches: Vec<(String, Option<String>)> = Vec::new();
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
        // A trace that was lost, or lost its end, numbers its requests anew. How many of the
        // earlier calls it still has is not known: a request of the same number may be another
        // one, which was rejected.
        if calls.last().is_some_and(|last| last.request >= request) {
            calls.clear();
            caches.clear();
        }
        let model = event["request_model"].as_str().unwrap_or_default();
        let tokens = |key: &str| event[key].as_u64().unwrap_or(0);
        calls.push(AcceptedCall {
            request,
            sent_at: ts - event["latency_s"].as_f64().unwrap_or(0.0).max(0.0),
            input_tokens: tokens("input_tokens"),
            cached_tokens: tokens("cached_tokens") + tokens("cache_write_tokens"),
            read_tokens: tokens("cached_tokens"),
            min_cache_tokens: min_tokens(model),
        });
        let backend = event["backend"].as_str().map(str::to_string);
        caches.push((model.to_string(), backend));
    }
    let Some((last_model, last_backend)) = caches.last() else {
        return calls;
    };
    for (call, (model, backend)) in calls.iter_mut().zip(&caches) {
        // Older versions did not record it.
        let known = backend.is_some() && last_backend.is_some();
        if model != last_model || (known && backend != last_backend) {
            call.cached_tokens = 0;
            call.read_tokens = 0;
        }
    }
    calls
}

/// The cache entries alive at `now`, shortest prefix first. `accepted` lists the requests in
/// `trace` that the provider accepted, in order; others are ignored. An accepted request with a
/// breakpoint at a prefix makes an entry with the TTL of the breakpoint, or starts the timer of a
/// live one again, which keeps the TTL it was made with. So does one that read a longer prefix,
/// for the live entries that are certainly inside what it read.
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
                secs_left: (entry.expires_at - now).min(entry.expires_at - entry.used_at),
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

/// The content of a request up to some block: tools, then the blocks of the system prompt, then
/// those of the messages. Equal content is the same node.
struct Node {
    parent: usize,
    /// The number of [`Piece`]s.
    depth: usize,
    /// The size in [`weight`].
    weight: usize,
    /// The number of positions that count for [`LOOKBACK`].
    positions: usize,
    last_kind: BlockKind,
    /// Whether it has nothing but tools and the system prompt, which Chat sends as a message.
    system_only: bool,
}

/// No content.
const ROOT: usize = 0;

#[derive(Clone, Copy, PartialEq, Eq)]
enum BlockKind {
    ToolUse,
    ToolResult,
    Other,
}

/// What one [`Node`] adds to its parent: a tool, a block of the system prompt or of a message, or
/// the fields of a message that come after its content.
struct Piece {
    /// Tells apart pieces with different content.
    key: String,
    weight: usize,
    kinds: Vec<BlockKind>,
    has_image: bool,
    system_only: bool,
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
    /// Its whole content.
    end: usize,
    marks: Vec<Mark>,
}

struct Entry {
    frame: usize,
    mark: Mark,
    /// The last one with a breakpoint there.
    call: AcceptedCall,
    /// When the last request was sent that made or read it, also inside a longer prefix.
    used_at: f64,
    expires_at: f64,
    tokens: u64,
}

/// The requests of a trace as paths in a tree of blocks, so that equal prefixes are found without
/// comparing them.
struct Prefixes {
    nodes: Vec<Node>,
    /// By trace index. `None` for a request that was stored as raw bytes.
    sent: Vec<Option<Sent>>,
}

/// The nodes of a trace, while it is read.
struct Tree {
    nodes: Vec<Node>,
    children: BTreeMap<(usize, String), usize>,
}

impl Tree {
    /// The node of `piece` behind `parent`. `data` is what the trace took out of the piece.
    fn add(&mut self, parent: usize, piece: &Piece, data: Option<&String>) -> usize {
        let key = match data {
            None => piece.key.clone(),
            Some(data) => format!("{} {data}", piece.key),
        };
        let nodes = &mut self.nodes;
        *self.children.entry((parent, key)).or_insert_with(|| {
            nodes.push(Node::after(parent, &nodes[parent], piece));
            nodes.len() - 1
        })
    }
}

/// What a request has before its messages.
struct Preamble {
    /// The nodes of its tools and of the blocks of its system prompt.
    tools: Vec<usize>,
    system: Vec<usize>,
    end: usize,
    /// The other [`FRAME_FIELDS`].
    fields: Value,
}

/// Where a breakpoint is.
enum Place {
    End,
    Tool(usize),
    System(usize),
    /// A block of a message.
    Block(usize, usize),
}

impl Prefixes {
    fn read(trace: &TraceReader) -> Result<Self, CallTraceError> {
        let mut tree = Tree {
            nodes: vec![Node {
                parent: ROOT,
                depth: 0,
                weight: 0,
                positions: 0,
                last_kind: BlockKind::Other,
                system_only: true,
            }],
            children: BTreeMap::new(),
        };
        let mut pieces: BTreeMap<&str, Vec<Piece>> = BTreeMap::new();
        // By the hash of the frame and what the trace took out of it.
        let mut preambles: BTreeMap<(&str, String), Preamble> = BTreeMap::new();
        let mut frames: BTreeMap<String, usize> = BTreeMap::new();
        // Of the last request: its messages, what the trace took out of them, their nodes, and the
        // node before them.
        let mut shas: Vec<&str> = Vec::new();
        let mut data: BTreeMap<(usize, usize), String> = BTreeMap::new();
        let mut path: Vec<Vec<usize>> = Vec::new();
        let mut start = ROOT;
        let mut sent = Vec::with_capacity(trace.len());
        for (index, record) in trace.records().iter().enumerate() {
            if record.raw.is_some() {
                shas.clear();
                path.clear();
                data.clear();
                sent.push(None);
                continue;
            }
            if record.keep > shas.len() {
                return Err(CallTraceError::InvalidDelta {
                    index,
                    keep: record.keep,
                    prev_len: shas.len(),
                });
            }
            shas.truncate(record.keep);
            shas.extend(record.add.iter().map(String::as_str));
            for sha in &record.add {
                if !pieces.contains_key(sha.as_str()) {
                    pieces.insert(sha, message_pieces(trace.blob_value(index, sha)?));
                }
            }

            let taken = TakenOut::of(record);
            let preamble = match preambles.entry((&record.frame, taken.frame)) {
                btree_map::Entry::Occupied(known) => known.into_mut(),
                btree_map::Entry::Vacant(new) => {
                    let fields = trace.blob_value(index, &record.frame)?;
                    new.insert(Preamble::read(&mut tree, fields, &taken.preamble))
                }
            };

            // The leading messages that are the same as in the last request.
            let mut same = record.keep.min(path.len());
            if preamble.end != start {
                same = 0;
            }
            for (&(message, block), text) in &data {
                if taken.messages.get(&(message, block)) != Some(text) {
                    same = same.min(message);
                }
            }
            for (&(message, block), text) in &taken.messages {
                if data.get(&(message, block)) != Some(text) {
                    same = same.min(message);
                }
            }
            start = preamble.end;
            data = taken.messages;
            path.truncate(same);
            for (message, sha) in shas.iter().enumerate().skip(same) {
                let mut node = last_node(&path, start);
                let mut blocks = Vec::new();
                for (block, piece) in pieces[sha].iter().enumerate() {
                    node = tree.add(node, piece, data.get(&(message, block)));
                    blocks.push(node);
                }
                path.push(blocks);
            }

            let images = shas
                .iter()
                .any(|sha| pieces[sha].iter().any(|p| p.has_image));
            let mut number = |scope: &str, fields: &Value| {
                let next = frames.len();
                let key = format!("{scope} {:?} {fields}", record.items_key);
                *frames.entry(key).or_insert(next)
            };
            let scope = if images { "with images" } else { "messages" };
            let frame = number(scope, &preamble.fields);
            let mut fields = preamble.fields.clone();
            if let Value::Object(map) = &mut fields {
                map.retain(|key, _| !MESSAGE_FIELDS.contains(&key.as_str()));
            }
            let system_frame = number("system", &fields);

            let end = last_node(&path, start);
            let marks = record.cache_points.iter().filter_map(|point| {
                let (place, ttl_s) = breakpoint(point, record.items_key.as_deref())?;
                let (message, node) = match place {
                    Place::End => (path.len().checked_sub(1), end),
                    Place::Tool(tool) => (None, *preamble.tools.get(tool)?),
                    Place::System(block) => (None, *preamble.system.get(block)?),
                    Place::Block(message, block) => {
                        (Some(message), *path.get(message)?.get(block)?)
                    }
                };
                Some(Mark {
                    message,
                    node,
                    ttl_s,
                })
            });
            sent.push(Some(Sent {
                frame,
                system_frame,
                end,
                marks: marks.collect(),
            }));
        }
        Ok(Self {
            nodes: tree.nodes,
            sent,
        })
    }

    /// What an entry of `sent` at `node` depends on besides the content.
    fn frame(&self, sent: &Sent, node: usize) -> usize {
        if self.nodes[node].system_only {
            sent.system_frame
        } else {
            sent.frame
        }
    }

    /// Whether `sent`, whose content is `path`, starts with the prefix of `entry`.
    fn starts_with(&self, sent: &Sent, path: &BTreeSet<usize>, entry: &Entry) -> bool {
        path.contains(&entry.mark.node) && self.frame(sent, entry.mark.node) == entry.frame
    }

    /// `node` and every shorter prefix it starts with.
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
            used_at: f64,
            ttl_s: f64,
            expires_at: f64,
        }
        impl Timer {
            /// Starts it again for a request sent at `sent_at` that read the entry through a
            /// breakpoint with the TTL `ttl_s`. Reading an entry does not change its TTL. Whether
            /// a breakpoint with a shorter TTL starts the longer timer again is not documented, so
            /// only what is certain counts.
            fn refresh(&mut self, sent_at: f64, ttl_s: f64) {
                self.used_at = sent_at;
                self.expires_at = self.expires_at.max(sent_at + self.ttl_s.min(ttl_s));
            }
        }
        let mut last: BTreeMap<(usize, usize), Timer> = BTreeMap::new();
        // The exact size of the prefixes that were a whole request.
        let mut sizes: BTreeMap<(usize, usize), u64> = BTreeMap::new();
        // By frame of the request and node: the size of the smallest request that starts with the
        // prefix, which has no more tokens than that.
        let mut at_most: BTreeMap<(usize, usize), u64> = BTreeMap::new();
        for call in calls {
            let Some(Some(sent)) = self.sent.get(call.request) else {
                continue;
            };
            // Nothing was cached, or it is not known.
            if call.cached_tokens == 0 {
                continue;
            }
            sizes.insert((self.frame(sent, sent.end), sent.end), call.input_tokens);
            let mut node = sent.end;
            loop {
                let size = at_most.entry((sent.frame, node)).or_insert(u64::MAX);
                // Then the prefixes of `node` have no larger one either.
                if *size <= call.input_tokens {
                    break;
                }
                *size = call.input_tokens;
                if node == ROOT {
                    break;
                }
                node = self.nodes[node].parent;
            }

            // The shorter entries inside the prefix that it read. How far that goes is only known
            // in tokens, so an entry counts if it cannot have more. Any breakpoint can be the one
            // that read.
            let shortest_ttl = sent.marks.iter().map(|m| m.ttl_s).min_by(f64::total_cmp);
            if let Some(ttl_s) = shortest_ttl
                && call.read_tokens > 0
            {
                let mut node = sent.end;
                while node != ROOT {
                    if let Some(timer) = last.get_mut(&(self.frame(sent, node), node))
                        && call.sent_at < timer.expires_at
                        && at_most[&(sent.frame, node)] <= call.read_tokens
                    {
                        timer.refresh(call.sent_at, ttl_s);
                    }
                    node = self.nodes[node].parent;
                }
            }
            for mark in &sent.marks {
                let key = (self.frame(sent, mark.node), mark.node);
                match last.get_mut(&key) {
                    Some(old) if call.sent_at < old.expires_at => {
                        old.refresh(call.sent_at, mark.ttl_s);
                        (old.mark, old.call) = (*mark, *call);
                    }
                    _ => {
                        last.insert(
                            key,
                            Timer {
                                mark: *mark,
                                call: *call,
                                used_at: call.sent_at,
                                ttl_s: mark.ttl_s,
                                expires_at: call.sent_at + mark.ttl_s,
                            },
                        );
                    }
                }
            }
        }
        last.into_iter()
            .filter_map(|((frame, node), timer)| {
                let Timer {
                    mark,
                    call,
                    used_at,
                    expires_at,
                    ..
                } = timer;
                let end = self.sent.get(call.request)?.as_ref()?.end;
                let tokens = self.tokens(&sizes, frame, node, (end, call.input_tokens));
                (tokens >= call.min_cache_tokens).then_some(Entry {
                    frame,
                    mark,
                    call,
                    used_at,
                    expires_at,
                    tokens,
                })
            })
            .collect()
    }

    /// The size of the prefix `node`, which the request `whole` (its content and its size) starts
    /// with. Between two prefixes of known size, tokens are taken to be spread like [`weight`].
    fn tokens(
        &self,
        sizes: &BTreeMap<(usize, usize), u64>,
        frame: usize,
        node: usize,
        whole: (usize, u64),
    ) -> u64 {
        let weight = |node: usize| self.nodes[node].weight;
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
    fn after(parent: usize, before: &Node, piece: &Piece) -> Self {
        let mut node = Node {
            parent,
            depth: before.depth + 1,
            weight: before.weight + piece.weight,
            positions: before.positions,
            last_kind: before.last_kind,
            system_only: before.system_only && piece.system_only,
        };
        for &kind in &piece.kinds {
            // Consecutive tool calls count as one, and so do consecutive results.
            if kind == BlockKind::Other || kind != node.last_kind {
                node.positions += 1;
            }
            node.last_kind = kind;
        }
        node
    }
}

/// The node behind the messages `path`, which start behind `start`.
fn last_node(path: &[Vec<usize>], start: usize) -> usize {
    path.last()
        .and_then(|blocks| blocks.last())
        .copied()
        .unwrap_or(start)
}

impl Preamble {
    /// Splits the frame of a request. `taken` is what the trace took out of its tools and system
    /// prompt.
    fn read(tree: &mut Tree, mut frame: Value, taken: &BTreeMap<(&str, usize), String>) -> Self {
        let mut node = ROOT;
        let mut add = |name: &'static str| {
            let blocks = match frame.get_mut(name).map(Value::take) {
                None => Vec::new(),
                Some(Value::Array(blocks)) => blocks,
                Some(whole) => vec![whole],
            };
            let blocks = blocks.into_iter().enumerate();
            blocks
                .map(|(index, block)| {
                    let block = plain_text(block);
                    let piece = Piece {
                        key: format!("{name} {}", hash(&block)),
                        weight: weight(&block),
                        kinds: vec![BlockKind::Other],
                        has_image: false,
                        system_only: true,
                    };
                    node = tree.add(node, &piece, taken.get(&(name, index)));
                    node
                })
                .collect()
        };
        let (tools, system) = (add("tools"), add("system"));
        if let Value::Object(map) = &mut frame {
            map.retain(|key, _| FRAME_FIELDS.contains(&key.as_str()));
        }
        Self {
            tools,
            system,
            end: node,
            fields: frame,
        }
    }
}

/// The parts of a message: one for each block of its content, and one for the fields behind it.
fn message_pieces(mut message: Value) -> Vec<Piece> {
    let role = message["role"].as_str().unwrap_or_default().to_string();
    let blocks = match message.get_mut("content").map(Value::take) {
        Some(Value::Array(blocks)) if !blocks.is_empty() => blocks,
        Some(content) => vec![content],
        None => vec![Value::Null],
    };
    let kind = |block: &Value| match block["type"].as_str() {
        _ if role == "tool" => BlockKind::ToolResult,
        Some("tool_use") => BlockKind::ToolUse,
        Some("tool_result") => BlockKind::ToolResult,
        _ => BlockKind::Other,
    };
    let mut pieces: Vec<Piece> = blocks
        .into_iter()
        .enumerate()
        .map(|(index, block)| {
            let has_image = has_image(&block);
            let kinds = match block {
                Value::Null => Vec::new(),
                _ => vec![kind(&block)],
            };
            let block = plain_text(block);
            // The first one starts the message.
            let start = if index == 0 { "message" } else { "block" };
            Piece {
                key: format!("{start} {role:?} {}", hash(&block)),
                weight: weight(&block),
                kinds,
                has_image,
                system_only: role == "system",
            }
        })
        .collect();
    if let Value::Object(rest) = &mut message {
        rest.retain(|key, _| key != "role" && key != "content");
        if !rest.is_empty() {
            let calls = message["tool_calls"].as_array().map_or(0, Vec::len);
            pieces.push(Piece {
                key: format!("rest {}", hash(&message)),
                weight: weight(&message),
                kinds: vec![BlockKind::ToolUse; calls],
                has_image: false,
                system_only: role == "system",
            });
        }
    }
    pieces
}

/// The `cache_control` fields of a request that are no breakpoints but data, such as an argument
/// of a tool call. The trace takes both out of the content that it stores.
struct TakenOut<'a> {
    /// All of those outside the messages.
    frame: String,
    /// Those in the tools and the system prompt, by field and index.
    preamble: BTreeMap<(&'a str, usize), String>,
    /// By message and block.
    messages: BTreeMap<(usize, usize), String>,
}

impl<'a> TakenOut<'a> {
    fn of(record: &'a RequestRecord) -> Self {
        use PathSegment::{Index, Key};
        let items_key = record.items_key.as_deref();
        let mut taken = Self {
            frame: String::new(),
            preamble: BTreeMap::new(),
            messages: BTreeMap::new(),
        };
        for point in &record.cache_points {
            if breakpoint(point, items_key).is_some() {
                continue;
            }
            let text = format!("{point:?};");
            match point.path.as_slice() {
                [Key(key), Index(message), rest @ ..] if Some(key.as_str()) == items_key => {
                    let block = match rest {
                        [Key(content), Index(block), ..] if content == "content" => *block,
                        // Before all of the message, which can only leave out entries.
                        _ => 0,
                    };
                    *taken.messages.entry((*message, block)).or_default() += &text;
                    continue;
                }
                [Key(key), Index(index), ..] => {
                    *taken.preamble.entry((key, *index)).or_default() += &text;
                }
                [Key(key), ..] => *taken.preamble.entry((key, 0)).or_default() += &text,
                _ => {}
            }
            taken.frame += &text;
        }
        taken
    }
}

/// The place and TTL of `point`, or `None` if it is not a breakpoint.
fn breakpoint(point: &CachePoint, items_key: Option<&str>) -> Option<(Place, f64)> {
    use PathSegment::{Index, Key};
    let ttl_s = cache_ttl_secs(parse_cache_ttl(&point.value)?) as f64;
    let place = match point.path.as_slice() {
        // The last block that can be cached, which is the last one.
        [] => Place::End,
        [Key(key), Index(message), Key(content), Index(block)]
            if Some(key.as_str()) == items_key && content == "content" =>
        {
            Place::Block(*message, *block)
        }
        [Key(key), Index(tool)] if key == "tools" => Place::Tool(*tool),
        [Key(key), Index(block)] if key == "system" => Place::System(*block),
        [Key(key)] if key == "system" => Place::System(0),
        _ => return None,
    };
    Some((place, ttl_s))
}

/// `block` as a string if it is only text. In Chat requests only a message with a breakpoint has
/// the longer form, and the provider treats both alike.
fn plain_text(mut block: Value) -> Value {
    if let Value::Object(map) = &mut block
        && map.len() == 2
        && map.get("type").and_then(Value::as_str) == Some("text")
        && let Some(Value::String(text)) = map.get_mut("text")
    {
        return Value::String(std::mem::take(text));
    }
    block
}

fn hash(value: &Value) -> String {
    sha256_hex(value.to_string().as_bytes())
}

fn is_image(block: &Map<String, Value>) -> bool {
    matches!(
        block.get("type").and_then(Value::as_str),
        Some("image" | "image_url")
    )
}

/// Whether `block` is an image, or a tool result with one.
fn has_image(block: &Value) -> bool {
    block.as_object().is_some_and(is_image)
        || block["content"]
            .as_array()
            .into_iter()
            .flatten()
            .any(has_image)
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
