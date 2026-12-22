//! External lossless call trace (`blobs.jsonl` + `requests.jsonl`) with
//! content-addressed deduplication, byte-exact request reconstruction across
//! moving `cache_control` markers, crash-tolerant reading, and wire-prefix
//! diffing for `unexpected_cache_miss` diagnostics.

use std::collections::{BTreeMap, BTreeSet};
use std::fmt;
use std::fs::{File, OpenOptions, TryLockError};
use std::io::{BufRead, BufReader, Read, Write};
use std::path::{Component, Path, PathBuf};

use base64::Engine as _;
use base64::engine::general_purpose::STANDARD as BASE64_STANDARD;
use serde::de::{self, MapAccess, Visitor};
use serde::{Deserialize, Deserializer, Serialize};
use serde_json::{Map, Value};
use thiserror::Error;

use crate::session::sha256_hex;

const BLOBS_FILE: &str = "blobs.jsonl";
const REQUESTS_FILE: &str = "requests.jsonl";
const LOCK_FILE: &str = "trace.lock";
const CACHE_CONTROL_KEY: &str = "cache_control";
const PRIMARY_PREFIX_FIELDS: [&str; 4] = ["model", "system", "instructions", "tools"];
const ITEMS_KEYS: [&str; 2] = ["messages", "input"];
/// Anthropic parameters that are not part of the prefix, but a change of one drops the cached
/// messages.
const CACHE_PARAMETERS: [&str; 3] = ["thinking", "output_config", "tool_choice"];

/// Returns the default external trace directory (`<barehand_home>/trace/<session_id>`),
/// outside `$BAREHAND_SESSION`.
///
/// Callers must pass a validated single-segment session slug (such as a `SessionId`)
/// containing no path separators or `..` components.
pub fn default_trace_dir(barehand_home: &Path, session_id: &str) -> PathBuf {
    debug_assert!(
        {
            let mut components = Path::new(session_id).components();
            matches!(components.next(), Some(Component::Normal(_))) && components.next().is_none()
        },
        "session_id must be a single normal path segment, got {session_id:?}"
    );
    barehand_home.join("trace").join(session_id)
}

#[derive(Debug, Error)]
pub enum CallTraceError {
    #[error("call trace is currently locked by another writer")]
    TraceBusy,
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

impl PrefixDiff {
    const IDENTICAL: Self = Self {
        wire_prefix_identical: true,
        first_diff_field: None,
        first_diff_index: None,
        first_diff_byte: None,
    };
}

#[derive(Serialize)]
struct JsonBlobRef<'a> {
    sha: &'a str,
    value: &'a Value,
}

#[derive(Serialize)]
struct RawBlobRef<'a> {
    sha: &'a str,
    raw_b64: &'a str,
}

#[derive(Debug, Clone)]
enum BlobPayload {
    Json(Value),
    RawB64(String),
}

#[derive(Debug, Clone)]
struct BlobRecord {
    sha: String,
    payload: BlobPayload,
}

impl<'de> Deserialize<'de> for BlobRecord {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        struct BlobRecordVisitor;

        impl<'de> Visitor<'de> for BlobRecordVisitor {
            type Value = BlobRecord;

            fn expecting(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
                formatter.write_str(
                    "a blob record object with \"sha\" and either \"value\" or \"raw_b64\"",
                )
            }

            fn visit_map<A: MapAccess<'de>>(self, mut map: A) -> Result<Self::Value, A::Error> {
                let mut sha: Option<String> = None;
                let mut value: Option<Value> = None;
                let mut raw_b64: Option<String> = None;

                while let Some(key) = map.next_key::<String>()? {
                    match key.as_str() {
                        "sha" => {
                            if sha.is_some() {
                                return Err(de::Error::duplicate_field("sha"));
                            }
                            sha = Some(map.next_value()?);
                        }
                        "value" => {
                            if value.is_some() {
                                return Err(de::Error::duplicate_field("value"));
                            }
                            value = Some(map.next_value()?);
                        }
                        "raw_b64" => {
                            if raw_b64.is_some() {
                                return Err(de::Error::duplicate_field("raw_b64"));
                            }
                            raw_b64 = Some(map.next_value()?);
                        }
                        _ => {
                            let _ = map.next_value::<de::IgnoredAny>()?;
                        }
                    }
                }

                let sha = sha.ok_or_else(|| de::Error::missing_field("sha"))?;
                let payload = match (raw_b64, value) {
                    (Some(b64), None) => BlobPayload::RawB64(b64),
                    (None, Some(v)) => BlobPayload::Json(v),
                    (Some(_), Some(_)) => {
                        return Err(de::Error::custom(
                            "blob record cannot specify both \"raw_b64\" and \"value\"",
                        ));
                    }
                    (None, None) => {
                        return Err(de::Error::custom(
                            "blob record must specify either \"value\" or \"raw_b64\"",
                        ));
                    }
                };

                Ok(BlobRecord { sha, payload })
            }
        }

        deserializer.deserialize_map(BlobRecordVisitor)
    }
}

#[derive(Debug, Clone)]
enum StoredBlob {
    Json(Value),
    Raw(Vec<u8>),
}

impl StoredBlob {
    fn from_record(rec: BlobRecord) -> Result<(String, Self), CallTraceError> {
        let sha = rec.sha;
        match rec.payload {
            BlobPayload::RawB64(b64) => {
                let bytes =
                    BASE64_STANDARD
                        .decode(&b64)
                        .map_err(|err| CallTraceError::InvalidBase64 {
                            sha: sha.clone(),
                            message: err.to_string(),
                        })?;
                Ok((sha, Self::Raw(bytes)))
            }
            BlobPayload::Json(v) => Ok((sha, Self::Json(v))),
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

#[derive(Debug, Clone)]
struct CachedItem {
    sha: String,
    value: Option<Value>,
}

/// The request later ones are compared with, see [`CallTrace::set_baseline`].
#[derive(Debug, Clone)]
struct Baseline {
    request: usize,
    frame_sha: String,
    /// `items_key` and `items_index` of its [`RequestRecord`].
    items_at: (Option<String>, Option<usize>),
    item_count: usize,
    /// How many of its leading items every request since has kept.
    kept: usize,
}

/// Append-only external call trace writer storing deduplicated blobs in `blobs.jsonl`
/// and prefix-delta request records in `requests.jsonl`.
///
/// Holds an exclusive advisory file lock on `trace.lock` for its lifetime so two live
/// writers can never interleave divergent prefix-delta state or request indices.
/// `trace.lock` is never unlinked on `Drop`, preserving POSIX inode locking semantics.
#[derive(Debug)]
pub struct CallTrace {
    dir: PathBuf,
    _lock: TraceLock,
    blobs_file: File,
    requests_file: File,
    known_blobs: BTreeSet<String>,
    /// Subset of `known_blobs` stored as raw bytes. Reusing one of these as a structured
    /// frame or item requires the reader to parse the raw bytes back into a `Value`.
    raw_blobs: BTreeSet<String>,
    prev_frame: Option<(String, Value)>,
    prev_items: Vec<CachedItem>,
    /// `items_key` and `items_index` of the last request recorded here, unless it is raw.
    prev_items_at: Option<(Option<String>, Option<usize>)>,
    baseline: Option<Baseline>,
    request_count: usize,
    last_items_hashed: usize,
}

impl CallTrace {
    /// Opens (or creates) an external call trace under `dir`.
    ///
    /// Acquires an exclusive non-blocking advisory lock on `trace.lock` before reading
    /// or mutating trace files, returning `CallTraceError::TraceBusy` if another writer
    /// currently owns the directory.
    ///
    /// If trace files already exist from a prior session run, streams and validates
    /// existing blob keys and request delta state (including referential integrity)
    /// before trimming any partial trailing line left by a previous crash so subsequent
    /// writes continue deduplicating seamlessly.
    pub fn open(dir: impl AsRef<Path>) -> Result<Self, CallTraceError> {
        let dir = dir.as_ref().to_path_buf();
        std::fs::create_dir_all(&dir)?;
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            std::fs::set_permissions(&dir, std::fs::Permissions::from_mode(0o700))?;
        }

        let lock = acquire_trace_lock(&dir)?;

        let blobs_path = dir.join(BLOBS_FILE);
        let requests_path = dir.join(REQUESTS_FILE);

        let mut known_blobs = BTreeSet::new();
        let mut raw_blobs = BTreeSet::new();
        let blobs_summary = read_jsonl_stream::<BlobRecord>(&blobs_path, BLOBS_FILE, |rec| {
            if let BlobPayload::RawB64(b64) = &rec.payload {
                BASE64_STANDARD
                    .decode(b64)
                    .map_err(|err| CallTraceError::InvalidBase64 {
                        sha: rec.sha.clone(),
                        message: err.to_string(),
                    })?;
                raw_blobs.insert(rec.sha.clone());
            }
            known_blobs.insert(rec.sha);
            Ok(())
        })?;

        let mut prev_item_shas = Vec::new();
        let mut request_count = 0usize;
        let requests_summary =
            read_jsonl_stream::<RequestRecord>(&requests_path, REQUESTS_FILE, |rec| {
                let idx = request_count;
                if let Some(raw_sha) = &rec.raw {
                    if !known_blobs.contains(raw_sha) {
                        return Err(CallTraceError::MissingBlob {
                            index: idx,
                            sha: raw_sha.clone(),
                        });
                    }
                } else {
                    if !known_blobs.contains(&rec.frame) {
                        return Err(CallTraceError::MissingBlob {
                            index: idx,
                            sha: rec.frame.clone(),
                        });
                    }
                    for sha in &rec.add {
                        if !known_blobs.contains(sha) {
                            return Err(CallTraceError::MissingBlob {
                                index: idx,
                                sha: sha.clone(),
                            });
                        }
                    }
                }
                apply_delta_owned(&mut prev_item_shas, &rec, idx)?;
                request_count += 1;
                Ok(())
            })?;

        // Only mutate disk after both files have been validated under the lock.
        let blobs_file = open_private_append_repaired(&blobs_path, blobs_summary.as_ref())?;
        let requests_file =
            open_private_append_repaired(&requests_path, requests_summary.as_ref())?;

        let prev_items = prev_item_shas
            .into_iter()
            .map(|sha| CachedItem { sha, value: None })
            .collect();

        Ok(Self {
            dir,
            _lock: lock,
            blobs_file,
            requests_file,
            known_blobs,
            raw_blobs,
            prev_frame: None,
            prev_items,
            prev_items_at: None,
            baseline: None,
            request_count,
            last_items_hashed: 0,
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

    /// Returns how many individual item blobs were serialized and hashed during the
    /// most recent `record` / `record_value` call.
    pub fn last_items_hashed(&self) -> usize {
        self.last_items_hashed
    }

    /// Records the exact wire request bytes `body`, returning the 0-based request index.
    ///
    /// Writes and flushes (with `sync_data`) any new blobs to `blobs.jsonl` before
    /// appending and flushing the request delta record to `requests.jsonl`. Partial
    /// write errors roll back the file length so subsequent calls on the same handle
    /// never create mid-file corruption.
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
        let frame_sha = match &self.prev_frame {
            Some((prev_sha, prev_val)) if values_wire_identical(prev_val, &frame_value) => {
                prev_sha.clone()
            }
            _ => {
                let frame_bytes = serde_json::to_vec(&frame_value)?;
                sha256_hex(&frame_bytes)
            }
        };

        if !self.raw_blob_reusable_as_value(&frame_sha, &frame_value)? {
            return self.record_raw(body);
        }

        let mut new_blobs_buf = Vec::new();
        let mut batch_shas = BTreeSet::new();
        if !self.known_blobs.contains(&frame_sha) && batch_shas.insert(frame_sha.clone()) {
            let valid = serialize_and_validate_jsonl_line::<_, BlobRecord>(
                &mut new_blobs_buf,
                &JsonBlobRef {
                    sha: &frame_sha,
                    value: &frame_value,
                },
            )?;
            if !valid {
                return self.record_raw(body);
            }
        }

        let mut items_hashed = 0usize;
        let mut upgraded_prefix: Vec<(usize, Value)> = Vec::new();
        let mut next_suffix: Vec<CachedItem> = Vec::new();
        let (keep, add) = match items {
            Some(items) => {
                let mut iter = items.into_iter();
                let mut keep = 0usize;
                // A diverging item hashed during the prefix scan carries its SHA into
                // the add loop so it is not serialized and hashed a second time.
                let mut diverged: Option<(Value, Option<String>)> = None;

                while keep < self.prev_items.len() {
                    let Some(item) = iter.next() else {
                        break;
                    };
                    let matched = match &self.prev_items[keep].value {
                        Some(prev_val) => values_wire_identical(prev_val, &item),
                        None => {
                            let bytes = serde_json::to_vec(&item)?;
                            items_hashed += 1;
                            let sha = sha256_hex(&bytes);
                            if sha == self.prev_items[keep].sha {
                                upgraded_prefix.push((keep, item));
                                keep += 1;
                                continue;
                            }
                            diverged = Some((item, Some(sha)));
                            break;
                        }
                    };
                    if matched {
                        keep += 1;
                    } else {
                        diverged = Some((item, None));
                        break;
                    }
                }

                let mut add = Vec::new();
                for (item, known_sha) in diverged.into_iter().chain(iter.map(|item| (item, None))) {
                    let sha = match known_sha {
                        Some(sha) => sha,
                        None => {
                            let bytes = serde_json::to_vec(&item)?;
                            items_hashed += 1;
                            sha256_hex(&bytes)
                        }
                    };
                    if !self.raw_blob_reusable_as_value(&sha, &item)? {
                        return self.record_raw(body);
                    }
                    if !self.known_blobs.contains(&sha) && batch_shas.insert(sha.clone()) {
                        let valid = serialize_and_validate_jsonl_line::<_, BlobRecord>(
                            &mut new_blobs_buf,
                            &JsonBlobRef {
                                sha: &sha,
                                value: &item,
                            },
                        )?;
                        if !valid {
                            return self.record_raw(body);
                        }
                    }
                    add.push(sha.clone());
                    next_suffix.push(CachedItem {
                        sha,
                        value: Some(item),
                    });
                }

                (keep, add)
            }
            None => (0, Vec::new()),
        };

        let items_at = (items_key.clone(), items_index);
        let record = RequestRecord {
            keep,
            add,
            frame: frame_sha.clone(),
            cache_points,
            sha: body_sha,
            bytes: body.len(),
            items_key,
            items_index,
            raw: None,
        };

        // Validate that the serialized RequestRecord envelope can be parsed back before
        // committing either blobs.jsonl or requests.jsonl (catches deeply nested
        // cache_control values that would exceed serde_json's recursion limit).
        let mut req_buf = Vec::new();
        if !serialize_and_validate_jsonl_line::<_, RequestRecord>(&mut req_buf, &record)? {
            return self.record_raw(body);
        }

        if !new_blobs_buf.is_empty() {
            write_all_or_rollback(&mut self.blobs_file, &new_blobs_buf, true)?;
            self.known_blobs.extend(batch_shas);
        }

        write_all_or_rollback(&mut self.requests_file, &req_buf, false)?;
        for (idx, val) in upgraded_prefix {
            self.prev_items[idx].value = Some(val);
        }
        self.prev_items.truncate(keep);
        self.prev_items.extend(next_suffix);
        self.prev_frame = Some((frame_sha, frame_value));
        self.prev_items_at = Some(items_at);
        if let Some(baseline) = &mut self.baseline {
            baseline.kept = baseline.kept.min(keep);
        }
        self.last_items_hashed = items_hashed;
        let idx = self.request_count;
        self.request_count += 1;
        Ok(idx)
    }

    fn record_raw(&mut self, body: &[u8]) -> Result<usize, CallTraceError> {
        let body_sha = sha256_hex(body);
        if !self.known_blobs.contains(&body_sha) {
            let b64 = BASE64_STANDARD.encode(body);
            let mut buf = Vec::new();
            serialize_jsonl_line(
                &mut buf,
                &RawBlobRef {
                    sha: &body_sha,
                    raw_b64: &b64,
                },
            )?;
            write_all_or_rollback(&mut self.blobs_file, &buf, true)?;
            self.known_blobs.insert(body_sha.clone());
            self.raw_blobs.insert(body_sha.clone());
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
        let mut req_buf = Vec::new();
        serialize_jsonl_line(&mut req_buf, &record)?;
        write_all_or_rollback(&mut self.requests_file, &req_buf, false)?;
        self.prev_items.clear();
        self.prev_items_at = None;
        self.baseline = None;
        self.last_items_hashed = 0;
        let idx = self.request_count;
        self.request_count += 1;
        Ok(idx)
    }

    /// Makes the last recorded request the one that [`Self::diff_last`] can compare with later
    /// ones from memory.
    pub fn set_baseline(&mut self) {
        self.baseline = match (&self.prev_frame, &self.prev_items_at) {
            (Some((frame_sha, _)), Some(items_at)) => Some(Baseline {
                request: self.request_count - 1,
                frame_sha: frame_sha.clone(),
                items_at: items_at.clone(),
                item_count: self.prev_items.len(),
                kept: self.prev_items.len(),
            }),
            _ => None,
        };
    }

    /// [`diff_requests`] of request `prev` and the last one. Reads no file when `prev` is the
    /// baseline and its prefix is unchanged, whatever the length of the trace.
    pub fn diff_last(&self, prev: usize) -> Result<PrefixDiff, CallTraceError> {
        if let Some(b) = &self.baseline
            && b.request == prev
            && b.kept == b.item_count
            && self.prev_items_at.as_ref() == Some(&b.items_at)
            && self.prev_frame.as_ref().map(|(sha, _)| sha) == Some(&b.frame_sha)
        {
            return Ok(PrefixDiff::IDENTICAL);
        }
        diff_requests(&self.dir, prev, self.request_count.saturating_sub(1))
    }

    /// Returns `false` if `sha` names a raw blob that `TraceReader` could not parse back
    /// into `value` (for example, a body beyond `serde_json`'s recursion limit stored raw
    /// by an earlier call). Structured blobs and unknown SHAs always return `true`.
    fn raw_blob_reusable_as_value(&self, sha: &str, value: &Value) -> Result<bool, CallTraceError> {
        if !self.raw_blobs.contains(sha) {
            return Ok(true);
        }
        let bytes = serde_json::to_vec(value)?;
        Ok(serde_json::from_slice::<Value>(&bytes).is_ok())
    }
}

/// Compares requests `prev` and `curr` of the trace in `dir` like
/// [`diff_without_cache_control`], but only what decides whether the cache is hit: the model,
/// the system prompt, the tools, the items, and Anthropic's `thinking`, `output_config` and
/// `tool_choice`. A field such as `max_output_tokens` is not a difference.
/// Safe while a [`CallTrace`] has the trace open.
///
/// The trace stores content hashes of the requests without `cache_control`, so an identical
/// prefix is recognised from `requests.jsonl` alone. Only a real difference loads the blobs.
pub fn diff_requests(
    dir: impl AsRef<Path>,
    prev: usize,
    curr: usize,
) -> Result<PrefixDiff, CallTraceError> {
    let dir = dir.as_ref();
    let mut records: Vec<RequestRecord> = Vec::new();
    read_jsonl_stream::<RequestRecord>(&dir.join(REQUESTS_FILE), REQUESTS_FILE, |rec| {
        records.push(rec);
        Ok(())
    })?;
    let items_of = |n: usize| -> Result<Vec<&str>, CallTraceError> {
        let mut shas = Vec::new();
        for (idx, rec) in records.iter().enumerate().take(n + 1) {
            apply_delta_borrowed(&mut shas, rec, idx)?;
        }
        Ok(shas)
    };
    if let (Some(p), Some(c)) = (records.get(prev), records.get(curr))
        && p.raw.is_none()
        && c.raw.is_none()
        && (&p.frame, &p.items_key, p.items_index) == (&c.frame, &c.items_key, c.items_index)
        && items_of(curr)?.starts_with(&items_of(prev)?)
    {
        return Ok(PrefixDiff::IDENTICAL);
    }
    let reader = TraceReader::open(dir)?;
    let cached_part = |n: usize| -> Result<Value, CallTraceError> {
        let mut body = reader.body_value(n)?;
        if let Value::Object(map) = &mut body {
            map.retain(|key, _| {
                let key = key.as_str();
                PRIMARY_PREFIX_FIELDS.contains(&key)
                    || ITEMS_KEYS.contains(&key)
                    || CACHE_PARAMETERS.contains(&key)
            });
        }
        Ok(body)
    };
    Ok(diff_without_cache_control(
        &cached_part(prev)?,
        &cached_part(curr)?,
    ))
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
    ///
    /// Loads `requests.jsonl` before `blobs.jsonl`. A writer syncs every blob before
    /// appending the request that references it, so a request appended while the reader
    /// is scanning is either excluded or has all its blobs present.
    pub fn open(dir: impl AsRef<Path>) -> Result<Self, CallTraceError> {
        Self::open_inner(dir.as_ref(), || {})
    }

    fn open_inner(dir: &Path, after_requests: impl FnOnce()) -> Result<Self, CallTraceError> {
        let meta = std::fs::metadata(dir)?;
        if !meta.is_dir() {
            return Err(CallTraceError::Io(std::io::Error::new(
                std::io::ErrorKind::NotADirectory,
                format!("trace path is not a directory: {}", dir.display()),
            )));
        }

        let mut requests = Vec::new();
        let requests_path = dir.join(REQUESTS_FILE);
        let requests_truncated =
            read_jsonl_stream::<RequestRecord>(&requests_path, REQUESTS_FILE, |rec| {
                requests.push(rec);
                Ok(())
            })?
            .and_then(|summary| summary.truncated);

        after_requests();

        let mut blobs = BTreeMap::new();
        let blobs_path = dir.join(BLOBS_FILE);
        let blobs_truncated = read_jsonl_stream::<BlobRecord>(&blobs_path, BLOBS_FILE, |rec| {
            let (sha, blob) = StoredBlob::from_record(rec)?;
            blobs.entry(sha).or_insert(blob);
            Ok(())
        })?
        .and_then(|summary| summary.truncated);

        let truncated_lines = blobs_truncated
            .into_iter()
            .chain(requests_truncated)
            .collect();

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

        let mut item_shas: Vec<&str> = Vec::new();
        for (idx, rec) in self.requests.iter().enumerate().take(n + 1) {
            apply_delta_borrowed(&mut item_shas, rec, idx)?;
        }
        self.reconstruct(n, target, &item_shas)
    }

    /// Builds the wire bytes for structured request `n` from its record and the item
    /// SHAs in effect after applying its delta.
    fn reconstruct(
        &self,
        n: usize,
        target: &RequestRecord,
        item_shas: &[&str],
    ) -> Result<Vec<u8>, CallTraceError> {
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
            for sha in item_shas {
                let blob = self
                    .blobs
                    .get(*sha)
                    .ok_or_else(|| CallTraceError::MissingBlob {
                        index: n,
                        sha: (*sha).to_string(),
                    })?;
                items.push(blob.as_value()?);
            }

            let Value::Object(map) = &mut root else {
                return Err(CallTraceError::InvalidStructure {
                    index: n,
                    message: "frame blob is not a JSON object".to_string(),
                });
            };
            if map.contains_key(items_key) {
                return Err(CallTraceError::InvalidStructure {
                    index: n,
                    message: format!("frame already contains items key {items_key:?}"),
                });
            }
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
        self.checked_body(n).map(|_| ())
    }

    /// [`Self::body`], but an error unless [`Self::check`] passes.
    pub fn checked_body(&self, n: usize) -> Result<Vec<u8>, CallTraceError> {
        let bytes = self.body(n)?;
        verify_bytes(n, self.record(n)?, &bytes)?;
        Ok(bytes)
    }

    /// The value stored as `sha`, which request `index` refers to.
    pub(crate) fn blob_value(&self, index: usize, sha: &str) -> Result<Value, CallTraceError> {
        self.blobs
            .get(sha)
            .ok_or_else(|| CallTraceError::MissingBlob {
                index,
                sha: sha.to_string(),
            })?
            .as_value()
    }

    /// Verifies byte-exact reconstruction for every valid request in the trace.
    ///
    /// Makes one forward pass over the deltas, so cost grows linearly with the number
    /// of requests rather than replaying from request 0 for each one.
    pub fn check_all(&self) -> Result<(), CallTraceError> {
        let mut item_shas: Vec<&str> = Vec::new();
        for (n, rec) in self.requests.iter().enumerate() {
            apply_delta_borrowed(&mut item_shas, rec, n)?;
            let bytes = match &rec.raw {
                Some(_) => self.body(n)?,
                None => self.reconstruct(n, rec, &item_shas)?,
            };
            verify_bytes(n, rec, &bytes)?;
        }
        Ok(())
    }
}

fn verify_bytes(n: usize, record: &RequestRecord, bytes: &[u8]) -> Result<(), CallTraceError> {
    let actual_sha = sha256_hex(bytes);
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

/// Recursively clones `value` with all `"cache_control"` object keys removed at any
/// nesting depth, preserving the exact relative order of all remaining keys.
///
/// This also removes `"cache_control"` keys that belong to user data rather than
/// provider cache markers, such as a property in a tool `input_schema` or a field in a
/// `tool_use.input` object. `diff_without_cache_control` therefore cannot see a change to
/// such a field. The trace itself stays lossless because `CachePoint` records every
/// stripped key.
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
    let prev_frame_bytes = compact_map_bytes(&prev_frame);
    let curr_frame_bytes = compact_map_bytes(&curr_frame);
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

fn compact_map_bytes(map: &Map<String, Value>) -> Vec<u8> {
    serde_json::to_vec(map).unwrap_or_default()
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
    for candidate in ITEMS_KEYS {
        if let Some(idx) = map.keys().position(|k| k == candidate)
            && map.get(candidate).is_some_and(Value::is_array)
        {
            return Some((candidate, idx));
        }
    }
    None
}

/// Returns `true` iff `a` and `b` serialize to identical compact JSON bytes via
/// `serde_json::to_vec` (strict key order and exact number variant/bit equality).
fn values_wire_identical(a: &Value, b: &Value) -> bool {
    match (a, b) {
        (Value::Null, Value::Null) => true,
        (Value::Bool(x), Value::Bool(y)) => x == y,
        (Value::Number(x), Value::Number(y)) => {
            if let (Some(xu), Some(yu)) = (x.as_u64(), y.as_u64()) {
                xu == yu
            } else if let (Some(xi), Some(yi)) = (x.as_i64(), y.as_i64()) {
                xi == yi
            } else if let (Some(xf), Some(yf)) = (x.as_f64(), y.as_f64()) {
                x.is_f64() && y.is_f64() && xf.to_bits() == yf.to_bits()
            } else {
                false
            }
        }
        (Value::String(x), Value::String(y)) => x == y,
        (Value::Array(xs), Value::Array(ys)) => {
            xs.len() == ys.len()
                && xs
                    .iter()
                    .zip(ys.iter())
                    .all(|(x, y)| values_wire_identical(x, y))
        }
        (Value::Object(xm), Value::Object(ym)) => {
            xm.len() == ym.len()
                && xm
                    .iter()
                    .zip(ym.iter())
                    .all(|((xk, xv), (yk, yv))| xk == yk && values_wire_identical(xv, yv))
        }
        _ => false,
    }
}

fn apply_delta_owned(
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

fn apply_delta_borrowed<'a>(
    item_shas: &mut Vec<&'a str>,
    rec: &'a RequestRecord,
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
    item_shas.extend(rec.add.iter().map(String::as_str));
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
    let mut pending = Some((key, value));
    for (i, (k, v)) in old.into_iter().enumerate() {
        if i == index
            && let Some((pk, pv)) = pending.take()
        {
            rebuilt.insert(pk, pv);
        }
        rebuilt.insert(k, v);
    }
    if let Some((pk, pv)) = pending {
        rebuilt.insert(pk, pv);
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
    if map.contains_key(CACHE_CONTROL_KEY) {
        return Err(CallTraceError::InvalidStructure {
            index: request_idx,
            message: "cache_point target already contains \"cache_control\"".to_string(),
        });
    }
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

struct JsonlSummary {
    truncated: Option<TruncatedLine>,
    /// Byte offset immediately after the last valid record (including its `\n` if present).
    valid_end_offset: u64,
    /// Whether the byte right before `valid_end_offset` is `\n` (or file is empty).
    ends_with_newline: bool,
}

fn read_jsonl_stream<T: for<'de> Deserialize<'de>>(
    path: &Path,
    file_label: &str,
    on_record: impl FnMut(T) -> Result<(), CallTraceError>,
) -> Result<Option<JsonlSummary>, CallTraceError> {
    let file = match File::open(path) {
        Ok(file) => file,
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => return Ok(None),
        Err(err) => return Err(CallTraceError::Io(err)),
    };
    // Bound the scan to the length at open time. A concurrent writer may append a line
    // in several short writes; without the bound, a fragment read at a temporary EOF
    // would be classified as a truncated tail, and its continuation would then look
    // like mid-file corruption.
    let len = file.metadata()?.len();
    read_jsonl_bounded(file, len, file_label, on_record).map(Some)
}

fn read_jsonl_bounded<T: for<'de> Deserialize<'de>>(
    source: impl Read,
    len: u64,
    file_label: &str,
    mut on_record: impl FnMut(T) -> Result<(), CallTraceError>,
) -> Result<JsonlSummary, CallTraceError> {
    let mut reader = BufReader::new(source.take(len));

    let mut buf = Vec::new();
    let mut offset = 0u64;
    let mut line_num = 0usize;
    let mut valid_end_offset = 0u64;
    let mut ends_with_newline = true;
    let mut pending_error: Option<TruncatedLine> = None;

    loop {
        buf.clear();
        let n = reader.read_until(b'\n', &mut buf)?;
        if n == 0 {
            break;
        }
        line_num += 1;
        offset += n as u64;

        let content = strip_line_ending(&buf);
        if content.is_empty() {
            if pending_error.is_none() {
                valid_end_offset = offset;
                ends_with_newline = buf.ends_with(b"\n");
            }
            continue;
        }

        if let Some(prev_err) = pending_error.take() {
            return Err(CallTraceError::CorruptLine {
                file: prev_err.file,
                line: prev_err.line,
                message: prev_err.error,
            });
        }

        match serde_json::from_slice::<T>(content) {
            Ok(rec) => {
                on_record(rec)?;
                valid_end_offset = offset;
                ends_with_newline = buf.ends_with(b"\n");
            }
            Err(err) => {
                pending_error = Some(TruncatedLine {
                    file: file_label.to_string(),
                    line: line_num,
                    bytes: buf.len(),
                    error: err.to_string(),
                });
            }
        }
    }

    Ok(JsonlSummary {
        truncated: pending_error,
        valid_end_offset,
        ends_with_newline,
    })
}

fn strip_line_ending(bytes: &[u8]) -> &[u8] {
    let bytes = bytes.strip_suffix(b"\n").unwrap_or(bytes);
    bytes.strip_suffix(b"\r").unwrap_or(bytes)
}

fn open_private_append_repaired(
    path: &Path,
    summary: Option<&JsonlSummary>,
) -> Result<File, CallTraceError> {
    let mut file = open_private_append(path)?;
    if let Some(summary) = summary {
        let mut modified = false;
        if summary.truncated.is_some() {
            file.set_len(summary.valid_end_offset)?;
            modified = true;
        }
        if summary.valid_end_offset > 0 && !summary.ends_with_newline {
            file.write_all(b"\n")?;
            modified = true;
        }
        if modified {
            file.sync_data()?;
        }
    }
    Ok(file)
}

/// The locked `trace.lock`.
#[derive(Debug)]
struct TraceLock(File);

impl Drop for TraceLock {
    /// Unlocks before the file is closed, for the same reason as `SessionLock`.
    fn drop(&mut self) {
        // If this fails, closing the file still releases the lock.
        let _ = self.0.unlock();
    }
}

fn acquire_trace_lock(dir: &Path) -> Result<TraceLock, CallTraceError> {
    let lock_path = dir.join(LOCK_FILE);
    let mut opts = OpenOptions::new();
    opts.create(true).read(true).write(true).truncate(false);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        opts.mode(0o600);
    }
    let file = opts.open(&lock_path)?;
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        file.set_permissions(std::fs::Permissions::from_mode(0o600))?;
    }
    match file.try_lock() {
        Ok(()) => Ok(TraceLock(file)),
        Err(TryLockError::WouldBlock) => Err(CallTraceError::TraceBusy),
        Err(TryLockError::Error(err)) => Err(CallTraceError::Io(err)),
    }
}

fn open_private_append(path: &Path) -> Result<File, std::io::Error> {
    let mut opts = OpenOptions::new();
    opts.create(true).write(true).append(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        opts.mode(0o600);
    }
    let file = opts.open(path)?;
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        file.set_permissions(std::fs::Permissions::from_mode(0o600))?;
    }
    Ok(file)
}

fn serialize_jsonl_line<T: Serialize>(buf: &mut Vec<u8>, record: &T) -> Result<(), CallTraceError> {
    serde_json::to_writer(&mut *buf, record)?;
    buf.push(b'\n');
    Ok(())
}

/// Serializes `record` as one JSONL line into `buf` and verifies it deserializes back as `D`.
/// Returns `Ok(false)` (leaving `buf` unchanged) if deserialization fails, for example when a
/// deeply nested payload wrapped in an envelope exceeds `serde_json`'s recursion limit.
fn serialize_and_validate_jsonl_line<T: Serialize, D: for<'de> Deserialize<'de>>(
    buf: &mut Vec<u8>,
    record: &T,
) -> Result<bool, CallTraceError> {
    let start = buf.len();
    serde_json::to_writer(&mut *buf, record)?;
    if serde_json::from_slice::<D>(&buf[start..]).is_err() {
        buf.truncate(start);
        return Ok(false);
    }
    buf.push(b'\n');
    Ok(true)
}

fn write_all_or_rollback(
    file: &mut File,
    buf: &[u8],
    sync_data: bool,
) -> Result<(), std::io::Error> {
    let prev_len = file.metadata()?.len();
    if let Err(err) = file.write_all(buf).and_then(|()| file.flush()) {
        let _ = file.set_len(prev_len);
        return Err(err);
    }
    if sync_data && let Err(err) = file.sync_data() {
        let _ = file.set_len(prev_len);
        return Err(err);
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    /// Yields `first`, then one temporary EOF, then `rest`, like a file that a writer
    /// extends between two reads.
    struct GrowingSource {
        chunks: Vec<Vec<u8>>,
    }

    impl Read for GrowingSource {
        fn read(&mut self, out: &mut [u8]) -> std::io::Result<usize> {
            let Some(chunk) = self.chunks.first_mut() else {
                return Ok(0);
            };
            let n = chunk.len().min(out.len());
            out[..n].copy_from_slice(&chunk[..n]);
            chunk.drain(..n);
            if chunk.is_empty() {
                self.chunks.remove(0);
            }
            Ok(n)
        }
    }

    #[test]
    fn scan_bounded_to_initial_length_ignores_append_completed_mid_read() {
        let line1 = br#"{"sha":"a","value":1}"#.to_vec();
        let first = [line1.as_slice(), b"\n{\"sha\":\"b\",\"val"].concat();
        let rest = b"ue\":2}\n".to_vec();
        let source = || GrowingSource {
            chunks: vec![first.clone(), Vec::new(), rest.clone()],
        };

        // Unbounded, the continuation after the temporary EOF reads as corruption.
        let unbounded =
            read_jsonl_bounded::<BlobRecord>(source(), u64::MAX, BLOBS_FILE, |_| Ok(()));
        assert!(matches!(
            unbounded,
            Err(CallTraceError::CorruptLine { line: 2, .. })
        ));

        // Bounded to the length at open time, the fragment is a truncated tail.
        let mut count = 0;
        let summary =
            read_jsonl_bounded::<BlobRecord>(source(), first.len() as u64, BLOBS_FILE, |_| {
                count += 1;
                Ok(())
            })
            .expect("bounded scan");
        assert_eq!(count, 1);
        assert_eq!(summary.valid_end_offset, line1.len() as u64 + 1);
        assert_eq!(summary.truncated.map(|t| t.line), Some(2));
    }

    #[test]
    fn a_dropped_trace_is_free_although_a_copy_of_its_lock_is_open() {
        let dir = tempfile::TempDir::new().unwrap();
        let trace = CallTrace::open(dir.path()).unwrap();
        // Like the copy in a child that was forked and has not called exec yet.
        let copy = trace._lock.0.try_clone().unwrap();
        assert!(matches!(
            CallTrace::open(dir.path()),
            Err(CallTraceError::TraceBusy)
        ));
        drop(trace);
        CallTrace::open(dir.path()).unwrap();
        drop(copy);
    }

    #[test]
    fn reader_ignores_request_appended_after_request_scan() {
        let tmp = tempfile::TempDir::new().expect("tempdir");
        let dir = tmp.path().join("trace");
        let mut trace = CallTrace::open(&dir).expect("open writer");

        let first = json!({"model": "m", "messages": [{"role": "user", "content": "a"}]});
        trace
            .record(&serde_json::to_vec(&first).expect("first"))
            .expect("record first");

        // Append a request that needs a new item blob after the reader has scanned
        // requests.jsonl but before it scans blobs.jsonl.
        let second = json!({
            "model": "m",
            "messages": [
                {"role": "user", "content": "a"},
                {"role": "assistant", "content": "b"}
            ]
        });
        let second_bytes = serde_json::to_vec(&second).expect("second");
        let reader = TraceReader::open_inner(&dir, || {
            trace.record(&second_bytes).expect("record second");
        })
        .expect("open reader");

        assert_eq!(reader.len(), 1);
        reader.check_all().expect("loaded requests reconstruct");

        let reader = TraceReader::open(&dir).expect("reopen reader");
        assert_eq!(reader.len(), 2);
        reader.check_all().expect("both requests reconstruct");
    }
}
