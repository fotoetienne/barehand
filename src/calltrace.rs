//! External lossless call trace (`blobs.jsonl` + `requests.jsonl`) with
//! content-addressed deduplication, byte-exact request reconstruction across
//! moving `cache_control` markers, crash-tolerant reading, and wire-prefix
//! diffing for `unexpected_cache_miss` diagnostics.

use std::collections::{BTreeMap, BTreeSet};
use std::fs::{File, OpenOptions};
use std::io::{BufRead, BufReader, Write};
use std::path::{Path, PathBuf};

use base64::Engine as _;
use base64::engine::general_purpose::STANDARD as BASE64_STANDARD;
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};
use thiserror::Error;

use crate::session::sha256_hex;

const BLOBS_FILE: &str = "blobs.jsonl";
const REQUESTS_FILE: &str = "requests.jsonl";
const CACHE_CONTROL_KEY: &str = "cache_control";
const PRIMARY_PREFIX_FIELDS: [&str; 4] = ["model", "system", "instructions", "tools"];

/// Returns the default external trace directory (`<barehand_home>/trace/<session_id>`),
/// outside `$BAREHAND_SESSION`.
pub fn default_trace_dir(barehand_home: &Path, session_id: &str) -> PathBuf {
    barehand_home.join("trace").join(session_id)
}

#[derive(Debug, Error)]
pub enum CallTraceError {
    #[error("I/O error in call trace: {0}")]
    Io(#[from] std::io::Error),
    #[error("JSON error in call trace: {0}")]
    Json(#[from] serde_json::Error),
    #[error("corrupt record in {file} at line {line}: {message}")]
    CorruptLine {
        file: String,
        line: usize,
        message: String,
    },
    #[error("request index {index} out of range (trace has {len} requests)")]
    OutOfRange { index: usize, len: usize },
    #[error("missing blob {sha} referenced by request {index}")]
    MissingBlob { index: usize, sha: String },
    #[error("invalid delta in request {index}: keep={keep} exceeds previous item count {prev_len}")]
    InvalidDelta {
        index: usize,
        keep: usize,
        prev_len: usize,
    },
    #[error("invalid trace structure in request {index}: {message}")]
    InvalidStructure { index: usize, message: String },
    #[error("invalid base64 in raw blob {sha}: {message}")]
    InvalidBase64 { sha: String, message: String },
    #[error("request {index} SHA-256 mismatch: expected {expected}, reconstructed {actual}")]
    ShaMismatch {
        index: usize,
        expected: String,
        actual: String,
    },
    #[error("request {index} byte length mismatch: expected {expected}, reconstructed {actual}")]
    LengthMismatch {
        index: usize,
        expected: usize,
        actual: usize,
    },
}

/// One segment in a JSON path to an object carrying `"cache_control"`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(untagged)]
pub enum PathSegment {
    Key(String),
    Index(usize),
}

/// Exact location, key insertion index, and JSON value of a `"cache_control"` marker
/// stripped prior to prefix deduplication so moving markers never break prefix sharing
/// while still allowing byte-exact wire reconstruction.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CachePoint {
    pub path: Vec<PathSegment>,
    pub key_index: usize,
    pub value: Value,
}

/// One line in `requests.jsonl`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RequestRecord {
    /// Leading item count reused from the previous request.
    pub keep: usize,
    /// Content-addressed blob SHAs of stripped items appended after `keep`.
    pub add: Vec<String>,
    /// Content-addressed blob SHA of the stripped request frame (with the items
    /// array and all `"cache_control"` keys removed). Empty only when `raw` is set.
    pub frame: String,
    /// Recorded `"cache_control"` positions and values for byte-exact reinsertion.
    pub cache_points: Vec<CachePoint>,
    /// Lowercase hex SHA-256 of the exact wire bytes sent.
    pub sha: String,
    /// Exact byte length of the wire bytes sent.
    pub bytes: usize,
    /// Top-level items array key (`"messages"` or `"input"`), if present.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub items_key: Option<String>,
    /// Key insertion index of `items_key` inside the stripped top-level object.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub items_index: Option<usize>,
    /// Fallback raw-byte blob SHA used only when input bytes do not round-trip
    /// byte-identically through compact `serde_json::to_vec`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub raw: Option<String>,
}

/// Description of a truncated or malformed trailing line tolerated on read after a crash.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TruncatedLine {
    pub file: String,
    pub line: usize,
    pub bytes: usize,
    pub error: String,
}

/// Result of comparing two wire requests after recursively stripping `"cache_control"`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PrefixDiff {
    /// `true` when the cacheable prefix (frame fields + `items[0..prev_len]`) is
    /// byte-for-byte identical after recursively stripping `"cache_control"`.
    pub wire_prefix_identical: bool,
    /// First diverging non-item frame field (e.g. `"model"`, `"system"`,
    /// `"instructions"`, `"tools"`, or another frame key), if divergence happened
    /// outside the item list.
    pub first_diff_field: Option<String>,
    /// Index of the first diverging item in `"messages"` / `"input"` (`0..prev_len`),
    /// or `None` when identical or when divergence occurred in a frame field.
    pub first_diff_index: Option<usize>,
    /// First differing byte offset within the diverging component, or `None` when identical.
    pub first_diff_byte: Option<usize>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct BlobRecord {
    sha: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    raw_b64: Option<String>,
    #[serde(default)]
    value: Value,
}

#[derive(Debug, Clone)]
enum StoredBlob {
    Json(Value),
    Raw(Vec<u8>),
}

impl StoredBlob {
    fn from_record(rec: BlobRecord) -> Result<(String, Self), CallTraceError> {
        let sha = rec.sha;
        match rec.raw_b64 {
            Some(b64) => {
                let bytes =
                    BASE64_STANDARD
                        .decode(&b64)
                        .map_err(|err| CallTraceError::InvalidBase64 {
                            sha: sha.clone(),
                            message: err.to_string(),
                        })?;
                Ok((sha, Self::Raw(bytes)))
            }
            None => Ok((sha, Self::Json(rec.value))),
        }
    }

    fn as_value(&self) -> Result<Value, CallTraceError> {
        match self {
            Self::Json(v) => Ok(v.clone()),
            Self::Raw(bytes) => Ok(serde_json::from_slice(bytes)?),
        }
    }

    fn as_bytes(&self) -> Result<Vec<u8>, CallTraceError> {
        match self {
            Self::Json(v) => Ok(serde_json::to_vec(v)?),
            Self::Raw(bytes) => Ok(bytes.clone()),
        }
    }
}

/// Append-only external call trace writer storing deduplicated blobs in `blobs.jsonl`
/// and prefix-delta request records in `requests.jsonl`.
#[derive(Debug)]
pub struct CallTrace {
    dir: PathBuf,
    blobs_file: File,
    requests_file: File,
    known_blobs: BTreeSet<String>,
    prev_item_shas: Vec<String>,
    request_count: usize,
}

impl CallTrace {
    /// Opens (or creates) an external call trace under `dir`.
    ///
    /// If trace files already exist from a prior session run, loads existing blob keys
    /// and request delta state so subsequent writes continue deduplicating seamlessly.
    /// Any partial trailing line left by a previous crash is trimmed cleanly before
    /// appending new records.
    pub fn open(dir: impl AsRef<Path>) -> Result<Self, CallTraceError> {
        let dir = dir.as_ref().to_path_buf();
        std::fs::create_dir_all(&dir)?;

        let blobs_path = dir.join(BLOBS_FILE);
        let requests_path = dir.join(REQUESTS_FILE);

        let mut known_blobs = BTreeSet::new();
        if blobs_path.exists() {
            let parsed = read_jsonl_records::<BlobRecord>(&blobs_path, BLOBS_FILE)?;
            trim_or_terminate_for_append(&blobs_path, &parsed)?;
            for rec in parsed.records {
                known_blobs.insert(rec.sha);
            }
        }

        let mut prev_item_shas = Vec::new();
        let mut request_count = 0usize;
        if requests_path.exists() {
            let parsed = read_jsonl_records::<RequestRecord>(&requests_path, REQUESTS_FILE)?;
            trim_or_terminate_for_append(&requests_path, &parsed)?;
            for (idx, rec) in parsed.records.iter().enumerate() {
                apply_delta(&mut prev_item_shas, rec, idx)?;
            }
            request_count = parsed.records.len();
        }

        let blobs_file = open_private_append(&blobs_path)?;
        let requests_file = open_private_append(&requests_path)?;

        Ok(Self {
            dir,
            blobs_file,
            requests_file,
            known_blobs,
            prev_item_shas,
            request_count,
        })
    }

    /// Returns the trace directory path.
    pub fn dir(&self) -> &Path {
        &self.dir
    }

    /// Returns the number of requests recorded so far.
    pub fn len(&self) -> usize {
        self.request_count
    }

    /// Returns `true` if no requests have been recorded yet.
    pub fn is_empty(&self) -> bool {
        self.request_count == 0
    }

    /// Returns the number of distinct content-addressed blobs stored in `blobs.jsonl`.
    pub fn blob_count(&self) -> usize {
        self.known_blobs.len()
    }

    /// Records the exact wire request bytes `body`, returning the 0-based request index.
    ///
    /// Writes and flushes any new blobs to `blobs.jsonl` before appending and flushing
    /// the request delta record to `requests.jsonl`.
    pub fn record(&mut self, body: &[u8]) -> Result<usize, CallTraceError> {
        let parsed = serde_json::from_slice::<Value>(body).ok();
        match parsed {
            Some(val) => self.record_parsed(val, body),
            None => self.record_raw(body),
        }
    }

    /// Records a request when the caller already holds both the wire JSON `value` and
    /// its exact serialized bytes `body`. Returns the 0-based request index.
    pub fn record_value(&mut self, value: &Value, body: &[u8]) -> Result<usize, CallTraceError> {
        self.record_parsed(value.clone(), body)
    }

    fn record_parsed(&mut self, mut value: Value, body: &[u8]) -> Result<usize, CallTraceError> {
        // Verify that compact serde_json serialization of `value` reproduces `body`
        // byte-for-byte. Standard wire requests produced via `serde_json::to_vec` always
        // match; non-compact or non-object bodies safely fall back to storing raw bytes
        // so `TraceReader::body(n)` remains lossless for any byte slice.
        if !value.is_object() || serde_json::to_vec(&value)? != body {
            return self.record_raw(body);
        }

        let body_sha = sha256_hex(body);
        let mut path = Vec::new();
        let mut cache_points = Vec::new();
        extract_cache_points(&mut value, &mut path, &mut cache_points);

        let Value::Object(mut root_map) = value else {
            unreachable!("checked value.is_object() above");
        };

        let (items_key, items_index, items) = match find_items_key(&root_map) {
            Some((key, idx)) => {
                let Some(Value::Array(items)) = root_map.shift_remove(key) else {
                    unreachable!("find_items_key verified key holds Value::Array");
                };
                (Some(key.to_string()), Some(idx), Some(items))
            }
            None => (None, None, None),
        };

        let frame_value = Value::Object(root_map);
        let frame_bytes = serde_json::to_vec(&frame_value)?;
        let frame_sha = sha256_hex(&frame_bytes);

        let mut blobs_written = false;
        if !self.known_blobs.contains(&frame_sha) {
            self.append_json_blob(&frame_sha, &frame_value)?;
            blobs_written = true;
        }

        let (keep, add, next_item_shas) = match items {
            Some(items) => {
                let mut item_shas = Vec::with_capacity(items.len());
                let mut item_values = Vec::with_capacity(items.len());
                for item in items {
                    let bytes = serde_json::to_vec(&item)?;
                    item_shas.push(sha256_hex(&bytes));
                    item_values.push(item);
                }

                let keep = common_prefix_len(&self.prev_item_shas, &item_shas);
                let add = item_shas[keep..].to_vec();

                for (sha, item_val) in item_shas.iter().zip(item_values.iter()).skip(keep) {
                    if !self.known_blobs.contains(sha) {
                        self.append_json_blob(sha, item_val)?;
                        blobs_written = true;
                    }
                }
                (keep, add, item_shas)
            }
            None => (0, Vec::new(), Vec::new()),
        };

        if blobs_written {
            self.blobs_file.flush()?;
        }

        let record = RequestRecord {
            keep,
            add,
            frame: frame_sha,
            cache_points,
            sha: body_sha,
            bytes: body.len(),
            items_key,
            items_index,
            raw: None,
        };

        self.append_request_record(&record)?;
        self.prev_item_shas = next_item_shas;
        let idx = self.request_count;
        self.request_count += 1;
        Ok(idx)
    }

    fn record_raw(&mut self, body: &[u8]) -> Result<usize, CallTraceError> {
        let body_sha = sha256_hex(body);
        if !self.known_blobs.contains(&body_sha) {
            let rec = BlobRecord {
                sha: body_sha.clone(),
                raw_b64: Some(BASE64_STANDARD.encode(body)),
                value: Value::Null,
            };
            append_jsonl_line(&mut self.blobs_file, &rec)?;
            self.blobs_file.flush()?;
            self.known_blobs.insert(body_sha.clone());
        }

        let record = RequestRecord {
            keep: 0,
            add: Vec::new(),
            frame: String::new(),
            cache_points: Vec::new(),
            sha: body_sha.clone(),
            bytes: body.len(),
            items_key: None,
            items_index: None,
            raw: Some(body_sha),
        };
        self.append_request_record(&record)?;
        self.prev_item_shas.clear();
        let idx = self.request_count;
        self.request_count += 1;
        Ok(idx)
    }

    fn append_json_blob(&mut self, sha: &str, value: &Value) -> Result<(), CallTraceError> {
        let rec = BlobRecord {
            sha: sha.to_string(),
            raw_b64: None,
            value: value.clone(),
        };
        append_jsonl_line(&mut self.blobs_file, &rec)?;
        self.known_blobs.insert(sha.to_string());
        Ok(())
    }

    fn append_request_record(&mut self, record: &RequestRecord) -> Result<(), CallTraceError> {
        append_jsonl_line(&mut self.requests_file, record)?;
        self.requests_file.flush()?;
        Ok(())
    }
}

/// Reader and verifier for an external call trace directory.
#[derive(Debug)]
pub struct TraceReader {
    blobs: BTreeMap<String, StoredBlob>,
    requests: Vec<RequestRecord>,
    truncated_lines: Vec<TruncatedLine>,
}

impl TraceReader {
    /// Opens and indexes an external call trace directory.
    ///
    /// Tolerates and reports a truncated final line in `blobs.jsonl` or `requests.jsonl`
    /// without losing any earlier valid records. Mid-file corruption returns an error.
    pub fn open(dir: impl AsRef<Path>) -> Result<Self, CallTraceError> {
        let dir = dir.as_ref();
        if !dir.is_dir() {
            return Err(CallTraceError::Io(std::io::Error::new(
                std::io::ErrorKind::NotFound,
                format!("trace directory does not exist: {}", dir.display()),
            )));
        }

        let mut truncated_lines = Vec::new();
        let mut blobs = BTreeMap::new();
        let blobs_path = dir.join(BLOBS_FILE);
        if blobs_path.exists() {
            let parsed = read_jsonl_records::<BlobRecord>(&blobs_path, BLOBS_FILE)?;
            if let Some(trunc) = parsed.truncated {
                truncated_lines.push(trunc);
            }
            for rec in parsed.records {
                let (sha, blob) = StoredBlob::from_record(rec)?;
                blobs.entry(sha).or_insert(blob);
            }
        }

        let mut requests = Vec::new();
        let requests_path = dir.join(REQUESTS_FILE);
        if requests_path.exists() {
            let parsed = read_jsonl_records::<RequestRecord>(&requests_path, REQUESTS_FILE)?;
            if let Some(trunc) = parsed.truncated {
                truncated_lines.push(trunc);
            }
            requests = parsed.records;
        }

        Ok(Self {
            blobs,
            requests,
            truncated_lines,
        })
    }

    /// Number of valid recorded requests.
    pub fn len(&self) -> usize {
        self.requests.len()
    }

    /// Returns `true` if no valid requests were loaded.
    pub fn is_empty(&self) -> bool {
        self.requests.is_empty()
    }

    /// Number of distinct blobs loaded from `blobs.jsonl`.
    pub fn blob_count(&self) -> usize {
        self.blobs.len()
    }

    /// All loaded request delta records in call order.
    pub fn records(&self) -> &[RequestRecord] {
        &self.requests
    }

    /// Returns the delta record for request `n`.
    pub fn record(&self, n: usize) -> Result<&RequestRecord, CallTraceError> {
        self.requests.get(n).ok_or(CallTraceError::OutOfRange {
            index: n,
            len: self.requests.len(),
        })
    }

    /// Truncated trailing lines tolerated while loading `blobs.jsonl` / `requests.jsonl`.
    pub fn truncated_lines(&self) -> &[TruncatedLine] {
        &self.truncated_lines
    }

    /// Returns `true` if a truncated trailing line was encountered in any trace file.
    pub fn has_truncated_tail(&self) -> bool {
        !self.truncated_lines.is_empty()
    }

    /// Reconstructs the exact wire bytes sent for request `n`.
    pub fn body(&self, n: usize) -> Result<Vec<u8>, CallTraceError> {
        let target = self.record(n)?;
        if let Some(raw_sha) = &target.raw {
            let blob = self
                .blobs
                .get(raw_sha)
                .ok_or_else(|| CallTraceError::MissingBlob {
                    index: n,
                    sha: raw_sha.clone(),
                })?;
            return blob.as_bytes();
        }

        let mut item_shas: Vec<String> = Vec::new();
        for (idx, rec) in self.requests.iter().enumerate().take(n + 1) {
            apply_delta(&mut item_shas, rec, idx)?;
        }

        let frame_blob =
            self.blobs
                .get(&target.frame)
                .ok_or_else(|| CallTraceError::MissingBlob {
                    index: n,
                    sha: target.frame.clone(),
                })?;
        let mut root = frame_blob.as_value()?;

        if let Some(items_key) = &target.items_key {
            let mut items = Vec::with_capacity(item_shas.len());
            for sha in &item_shas {
                let blob = self
                    .blobs
                    .get(sha)
                    .ok_or_else(|| CallTraceError::MissingBlob {
                        index: n,
                        sha: sha.clone(),
                    })?;
                items.push(blob.as_value()?);
            }

            let Value::Object(map) = &mut root else {
                return Err(CallTraceError::InvalidStructure {
                    index: n,
                    message: "frame blob is not a JSON object".to_string(),
                });
            };
            let insert_idx = target.items_index.unwrap_or(map.len());
            if insert_idx > map.len() {
                return Err(CallTraceError::InvalidStructure {
                    index: n,
                    message: format!(
                        "items_index {insert_idx} out of bounds for frame with {} keys",
                        map.len()
                    ),
                });
            }
            insert_map_entry_at(map, insert_idx, items_key.clone(), Value::Array(items));
        }

        for cp in &target.cache_points {
            reinsert_cache_point(&mut root, cp, n)?;
        }

        Ok(serde_json::to_vec(&root)?)
    }

    /// Reconstructs request `n` and parses it as a `serde_json::Value` (preserving key order).
    pub fn body_value(&self, n: usize) -> Result<Value, CallTraceError> {
        let bytes = self.body(n)?;
        Ok(serde_json::from_slice(&bytes)?)
    }

    /// Reconstructs request `n` and verifies that both its byte length and SHA-256
    /// match the recorded metadata.
    pub fn check(&self, n: usize) -> Result<(), CallTraceError> {
        let record = self.record(n)?;
        let bytes = self.body(n)?;
        let actual_sha = sha256_hex(&bytes);
        if actual_sha != record.sha {
            return Err(CallTraceError::ShaMismatch {
                index: n,
                expected: record.sha.clone(),
                actual: actual_sha,
            });
        }
        if bytes.len() != record.bytes {
            return Err(CallTraceError::LengthMismatch {
                index: n,
                expected: record.bytes,
                actual: bytes.len(),
            });
        }
        Ok(())
    }

    /// Verifies byte-exact reconstruction for every valid request in the trace.
    pub fn check_all(&self) -> Result<(), CallTraceError> {
        for n in 0..self.requests.len() {
            self.check(n)?;
        }
        Ok(())
    }
}

/// Recursively clones `value` with all `"cache_control"` object keys removed at any
/// nesting depth, preserving the exact relative order of all remaining keys.
pub fn strip_cache_control(value: &Value) -> Value {
    match value {
        Value::Object(map) => {
            let mut out = Map::with_capacity(map.len());
            for (k, v) in map {
                if k == CACHE_CONTROL_KEY {
                    continue;
                }
                out.insert(k.clone(), strip_cache_control(v));
            }
            Value::Object(out)
        }
        Value::Array(arr) => Value::Array(arr.iter().map(strip_cache_control).collect()),
        other => other.clone(),
    }
}

/// Strips `"cache_control"` at any nesting depth from `prev` and `curr`, then compares
/// the cacheable wire prefix (`model`, `system`/`instructions`, `tools`, remaining frame
/// fields, and `items[0..prev_len]`) byte-for-byte.
///
/// Additional items appended after `prev_len` in `curr` are ignored, so an append-only
/// turn whose earlier prefix is byte-identical reports `wire_prefix_identical: true`.
pub fn diff_without_cache_control(prev: &Value, curr: &Value) -> PrefixDiff {
    let prev_clean = strip_cache_control(prev);
    let curr_clean = strip_cache_control(curr);

    let (Value::Object(prev_map), Value::Object(curr_map)) = (&prev_clean, &curr_clean) else {
        return diff_non_objects(&prev_clean, &curr_clean);
    };

    // 1. Compare the primary cache-prefix fields in spec order.
    for field in PRIMARY_PREFIX_FIELDS {
        let p_opt = prev_map.get(field).map(compact_bytes);
        let c_opt = curr_map.get(field).map(compact_bytes);
        if p_opt != c_opt {
            return PrefixDiff {
                wire_prefix_identical: false,
                first_diff_field: Some(field.to_string()),
                first_diff_index: None,
                first_diff_byte: Some(first_diff_byte_opt(p_opt.as_deref(), c_opt.as_deref())),
            };
        }
    }

    // 2. Compare presence and key name of the items list (`messages` or `input`).
    let prev_items_meta = find_items_key(prev_map);
    let curr_items_meta = find_items_key(curr_map);
    if prev_items_meta.map(|(k, _)| k) != curr_items_meta.map(|(k, _)| k) {
        let field = prev_items_meta
            .or(curr_items_meta)
            .map_or("frame", |(k, _)| k);
        return PrefixDiff {
            wire_prefix_identical: false,
            first_diff_field: Some(field.to_string()),
            first_diff_index: None,
            first_diff_byte: Some(0),
        };
    }

    // 3. Compare all remaining frame fields and frame key order (excluding the items array).
    let items_key = prev_items_meta.map(|(k, _)| k);
    let mut prev_frame = prev_map.clone();
    let mut curr_frame = curr_map.clone();
    if let Some(key) = items_key {
        prev_frame.shift_remove(key);
        curr_frame.shift_remove(key);
    }
    let prev_frame_bytes = compact_bytes(&Value::Object(prev_frame.clone()));
    let curr_frame_bytes = compact_bytes(&Value::Object(curr_frame.clone()));
    if prev_frame_bytes != curr_frame_bytes {
        for (k, pv) in &prev_frame {
            let p_bytes = compact_bytes(pv);
            let c_bytes = curr_frame.get(k).map(compact_bytes);
            if Some(&p_bytes) != c_bytes.as_ref() {
                return PrefixDiff {
                    wire_prefix_identical: false,
                    first_diff_field: Some(k.clone()),
                    first_diff_index: None,
                    first_diff_byte: Some(first_diff_byte_opt(Some(&p_bytes), c_bytes.as_deref())),
                };
            }
        }
        for (k, cv) in &curr_frame {
            if !prev_frame.contains_key(k) {
                let c_bytes = compact_bytes(cv);
                return PrefixDiff {
                    wire_prefix_identical: false,
                    first_diff_field: Some(k.clone()),
                    first_diff_index: None,
                    first_diff_byte: Some(first_diff_byte_opt(None, Some(&c_bytes))),
                };
            }
        }
        return PrefixDiff {
            wire_prefix_identical: false,
            first_diff_field: Some("frame".to_string()),
            first_diff_index: None,
            first_diff_byte: Some(first_differing_byte(&prev_frame_bytes, &curr_frame_bytes)),
        };
    }

    // 4. Verify the items key sits at the same position in the top-level object.
    if prev_items_meta != curr_items_meta {
        let field = items_key.unwrap_or("frame");
        return PrefixDiff {
            wire_prefix_identical: false,
            first_diff_field: Some(field.to_string()),
            first_diff_index: None,
            first_diff_byte: Some(0),
        };
    }

    // 5. Compare `items[0..prev_len]` byte-for-byte.
    if let Some(key) = items_key {
        let Some(Value::Array(prev_items)) = prev_map.get(key) else {
            unreachable!("find_items_key verified Value::Array");
        };
        let Some(Value::Array(curr_items)) = curr_map.get(key) else {
            unreachable!("find_items_key verified Value::Array");
        };

        for (idx, prev_item) in prev_items.iter().enumerate() {
            let Some(curr_item) = curr_items.get(idx) else {
                return PrefixDiff {
                    wire_prefix_identical: false,
                    first_diff_field: None,
                    first_diff_index: Some(idx),
                    first_diff_byte: Some(0),
                };
            };
            let p_bytes = compact_bytes(prev_item);
            let c_bytes = compact_bytes(curr_item);
            if p_bytes != c_bytes {
                return PrefixDiff {
                    wire_prefix_identical: false,
                    first_diff_field: None,
                    first_diff_index: Some(idx),
                    first_diff_byte: Some(first_differing_byte(&p_bytes, &c_bytes)),
                };
            }
        }
    }

    PrefixDiff {
        wire_prefix_identical: true,
        first_diff_field: None,
        first_diff_index: None,
        first_diff_byte: None,
    }
}

fn diff_non_objects(prev: &Value, curr: &Value) -> PrefixDiff {
    if let (Value::Array(prev_arr), Value::Array(curr_arr)) = (prev, curr) {
        for (idx, prev_item) in prev_arr.iter().enumerate() {
            let Some(curr_item) = curr_arr.get(idx) else {
                return PrefixDiff {
                    wire_prefix_identical: false,
                    first_diff_field: None,
                    first_diff_index: Some(idx),
                    first_diff_byte: Some(0),
                };
            };
            let p_bytes = compact_bytes(prev_item);
            let c_bytes = compact_bytes(curr_item);
            if p_bytes != c_bytes {
                return PrefixDiff {
                    wire_prefix_identical: false,
                    first_diff_field: None,
                    first_diff_index: Some(idx),
                    first_diff_byte: Some(first_differing_byte(&p_bytes, &c_bytes)),
                };
            }
        }
        return PrefixDiff {
            wire_prefix_identical: true,
            first_diff_field: None,
            first_diff_index: None,
            first_diff_byte: None,
        };
    }

    let p_bytes = compact_bytes(prev);
    let c_bytes = compact_bytes(curr);
    if p_bytes == c_bytes {
        PrefixDiff {
            wire_prefix_identical: true,
            first_diff_field: None,
            first_diff_index: None,
            first_diff_byte: None,
        }
    } else {
        PrefixDiff {
            wire_prefix_identical: false,
            first_diff_field: None,
            first_diff_index: None,
            first_diff_byte: Some(first_differing_byte(&p_bytes, &c_bytes)),
        }
    }
}

fn compact_bytes(value: &Value) -> Vec<u8> {
    serde_json::to_vec(value).unwrap_or_default()
}

fn first_differing_byte(a: &[u8], b: &[u8]) -> usize {
    a.iter()
        .zip(b.iter())
        .position(|(x, y)| x != y)
        .unwrap_or_else(|| a.len().min(b.len()))
}

fn first_diff_byte_opt(a: Option<&[u8]>, b: Option<&[u8]>) -> usize {
    match (a, b) {
        (Some(x), Some(y)) => first_differing_byte(x, y),
        _ => 0,
    }
}

fn find_items_key(map: &Map<String, Value>) -> Option<(&'static str, usize)> {
    for candidate in ["messages", "input"] {
        if let Some(idx) = map.keys().position(|k| k == candidate)
            && map.get(candidate).is_some_and(Value::is_array)
        {
            return Some((candidate, idx));
        }
    }
    None
}

fn common_prefix_len(prev: &[String], curr: &[String]) -> usize {
    prev.iter()
        .zip(curr.iter())
        .take_while(|(a, b)| a == b)
        .count()
}

fn apply_delta(
    item_shas: &mut Vec<String>,
    rec: &RequestRecord,
    idx: usize,
) -> Result<(), CallTraceError> {
    if rec.raw.is_some() {
        item_shas.clear();
        return Ok(());
    }
    if rec.keep > item_shas.len() {
        return Err(CallTraceError::InvalidDelta {
            index: idx,
            keep: rec.keep,
            prev_len: item_shas.len(),
        });
    }
    item_shas.truncate(rec.keep);
    item_shas.extend(rec.add.iter().cloned());
    Ok(())
}

fn extract_cache_points(value: &mut Value, path: &mut Vec<PathSegment>, out: &mut Vec<CachePoint>) {
    match value {
        Value::Object(map) => {
            if let Some(key_index) = map.keys().position(|k| k == CACHE_CONTROL_KEY)
                && let Some(cc_val) = map.shift_remove(CACHE_CONTROL_KEY)
            {
                out.push(CachePoint {
                    path: path.clone(),
                    key_index,
                    value: cc_val,
                });
            }
            for (k, v) in map.iter_mut() {
                path.push(PathSegment::Key(k.clone()));
                extract_cache_points(v, path, out);
                path.pop();
            }
        }
        Value::Array(arr) => {
            for (idx, v) in arr.iter_mut().enumerate() {
                path.push(PathSegment::Index(idx));
                extract_cache_points(v, path, out);
                path.pop();
            }
        }
        _ => {}
    }
}

fn insert_map_entry_at(map: &mut Map<String, Value>, index: usize, key: String, value: Value) {
    let old = std::mem::take(map);
    let mut rebuilt = Map::with_capacity(old.len() + 1);
    let mut inserted = false;
    for (i, (k, v)) in old.into_iter().enumerate() {
        if i == index {
            rebuilt.insert(key.clone(), value.clone());
            inserted = true;
        }
        rebuilt.insert(k, v);
    }
    if !inserted {
        rebuilt.insert(key, value);
    }
    *map = rebuilt;
}

fn reinsert_cache_point(
    root: &mut Value,
    cp: &CachePoint,
    request_idx: usize,
) -> Result<(), CallTraceError> {
    let mut cursor = root;
    for seg in &cp.path {
        cursor = match (cursor, seg) {
            (Value::Object(map), PathSegment::Key(k)) => {
                map.get_mut(k)
                    .ok_or_else(|| CallTraceError::InvalidStructure {
                        index: request_idx,
                        message: format!("cache_point key {k:?} not found"),
                    })?
            }
            (Value::Array(arr), PathSegment::Index(i)) => {
                arr.get_mut(*i)
                    .ok_or_else(|| CallTraceError::InvalidStructure {
                        index: request_idx,
                        message: format!("cache_point array index {i} out of bounds"),
                    })?
            }
            _ => {
                return Err(CallTraceError::InvalidStructure {
                    index: request_idx,
                    message: format!("cache_point path segment {seg:?} does not match value type"),
                });
            }
        };
    }

    let Value::Object(map) = cursor else {
        return Err(CallTraceError::InvalidStructure {
            index: request_idx,
            message: "cache_point target is not a JSON object".to_string(),
        });
    };
    if cp.key_index > map.len() {
        return Err(CallTraceError::InvalidStructure {
            index: request_idx,
            message: format!(
                "cache_point key_index {} out of bounds for object with {} keys",
                cp.key_index,
                map.len()
            ),
        });
    }
    insert_map_entry_at(
        map,
        cp.key_index,
        CACHE_CONTROL_KEY.to_string(),
        cp.value.clone(),
    );
    Ok(())
}

struct ParsedJsonl<T> {
    records: Vec<T>,
    truncated: Option<TruncatedLine>,
    /// Byte offset immediately after the last valid record (including its `\n` if present).
    valid_end_offset: u64,
    /// Whether the byte right before `valid_end_offset` is `\n` (or file is empty).
    ends_with_newline: bool,
}

fn read_jsonl_records<T: for<'de> Deserialize<'de>>(
    path: &Path,
    file_label: &str,
) -> Result<ParsedJsonl<T>, CallTraceError> {
    let file = File::open(path)?;
    let mut reader = BufReader::new(file);

    // Collect raw line slices with their byte end offsets so we know unambiguously
    // whether a malformed line is the final non-empty line in the file.
    let mut raw_lines: Vec<(usize, Vec<u8>, u64)> = Vec::new();
    let mut offset = 0u64;
    let mut line_num = 0usize;
    loop {
        let mut buf = Vec::new();
        let n = reader.read_until(b'\n', &mut buf)?;
        if n == 0 {
            break;
        }
        line_num += 1;
        offset += n as u64;
        raw_lines.push((line_num, buf, offset));
    }

    let last_non_empty_idx = raw_lines
        .iter()
        .rposition(|(_, bytes, _)| !strip_line_ending(bytes).is_empty());

    let mut records = Vec::new();
    let mut truncated = None;
    let mut valid_end_offset = 0u64;
    let mut ends_with_newline = true;

    for (idx, (lnum, bytes, end_offset)) in raw_lines.into_iter().enumerate() {
        let content = strip_line_ending(&bytes);
        if content.is_empty() {
            valid_end_offset = end_offset;
            ends_with_newline = bytes.ends_with(b"\n");
            continue;
        }

        match serde_json::from_slice::<T>(content) {
            Ok(rec) => {
                records.push(rec);
                valid_end_offset = end_offset;
                ends_with_newline = bytes.ends_with(b"\n");
            }
            Err(err) => {
                if Some(idx) == last_non_empty_idx {
                    truncated = Some(TruncatedLine {
                        file: file_label.to_string(),
                        line: lnum,
                        bytes: bytes.len(),
                        error: err.to_string(),
                    });
                    break;
                }
                return Err(CallTraceError::CorruptLine {
                    file: file_label.to_string(),
                    line: lnum,
                    message: err.to_string(),
                });
            }
        }
    }

    Ok(ParsedJsonl {
        records,
        truncated,
        valid_end_offset,
        ends_with_newline,
    })
}

fn strip_line_ending(bytes: &[u8]) -> &[u8] {
    let bytes = bytes.strip_suffix(b"\n").unwrap_or(bytes);
    bytes.strip_suffix(b"\r").unwrap_or(bytes)
}

fn trim_or_terminate_for_append<T>(
    path: &Path,
    parsed: &ParsedJsonl<T>,
) -> Result<(), CallTraceError> {
    if parsed.truncated.is_some() {
        let mut file = OpenOptions::new().write(true).open(path)?;
        file.set_len(parsed.valid_end_offset)?;
        if parsed.valid_end_offset > 0 && !parsed.ends_with_newline {
            let mut append = open_private_append(path)?;
            append.write_all(b"\n")?;
            append.flush()?;
        } else {
            file.flush()?;
        }
    } else if parsed.valid_end_offset > 0 && !parsed.ends_with_newline {
        let mut append = open_private_append(path)?;
        append.write_all(b"\n")?;
        append.flush()?;
    }
    Ok(())
}

fn open_private_append(path: &Path) -> Result<File, std::io::Error> {
    let mut opts = OpenOptions::new();
    opts.create(true).append(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        opts.mode(0o600);
    }
    let file = opts.open(path)?;
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        std::fs::set_permissions(path, std::fs::Permissions::from_mode(0o600))?;
    }
    Ok(file)
}

fn append_jsonl_line<T: Serialize>(file: &mut File, record: &T) -> Result<(), CallTraceError> {
    let mut line = serde_json::to_vec(record)?;
    line.push(b'\n');
    file.write_all(&line)?;
    Ok(())
}
