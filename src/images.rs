//! Immutable image snapshotting and the provider wire materializer.
//!
//! `{"type": "image", "path": p}` blocks are pinned to `.state/images/<sha256>.<ext>` so later
//! edits or deletions of `p` never change earlier turns or bust the prompt cache. This module
//! has no CLI-only dependencies.

use std::io::Read;
use std::path::{Path, PathBuf};

use barehand_core::images::{ImageMime, sniff_image_mime};
use base64::Engine;
use base64::engine::general_purpose::STANDARD;
use serde_json::{Map, Value, json};

use crate::config::ProviderKind;
use crate::providers::vertex;
use crate::session::{sha256_hex, write_bytes_atomic};
use crate::shrink::smaller_copy;

/// Counts reported to the transcript store after a snapshot pass.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct SnapshotSummary {
    /// Blocks successfully pinned to `.state/images/`.
    pub snapshotted: usize,
    /// Blocks that recorded `snapshot.error`.
    pub failed: usize,
}

impl SnapshotSummary {
    pub fn total(&self) -> usize {
        self.snapshotted + self.failed
    }
}

/// The size limit of `path` images, as the size of the file, for `provider` at `api_base` when
/// `image_max_bytes` is unset.
///
/// Anthropic's limit is for the base64-encoded image: 10 MB on the Claude API and on Vertex AI, and
/// 5 MB on Bedrock. Any other host gets the lower one, since its backend is unknown.
pub fn default_max_bytes(provider: ProviderKind, api_base: &str) -> usize {
    match provider {
        ProviderKind::Anthropic => {
            let high = reqwest::Url::parse(api_base).is_ok_and(|url| {
                url.host_str()
                    .is_some_and(|host| host == "api.anthropic.com" || vertex::is_host(host))
            });
            largest_file_encoded_in(if high { 10 } else { 5 } * 1024 * 1024)
        }
        ProviderKind::OpenaiResponses | ProviderKind::OpenaiChat => 20 * 1024 * 1024,
    }
}

/// The size of the largest file whose padded base64 encoding has at most `encoded` bytes.
fn largest_file_encoded_in(encoded: usize) -> usize {
    encoded / 4 * 3
}

/// The longest side of an image that `provider` documents, in pixels.
pub(crate) fn max_side(provider: ProviderKind) -> Option<u32> {
    match provider {
        ProviderKind::Anthropic => Some(8000),
        ProviderKind::OpenaiResponses | ProviderKind::OpenaiChat => None,
    }
}

pub(crate) struct Snapshot {
    sha256: String,
    ext: &'static str,
}

/// Walks `items` and snapshots every image block with a `path` whose `snapshot.path` differs.
///
/// A `snapshot.error` is permanent: a transient failure (for example a file that does not
/// exist yet) stays pinned until `path` changes or the `snapshot` field is removed. The
/// "image not sent" note tells the model how to retry.
///
/// `path` may be absolute or contain `..`. If it can originate from model output, the caller
/// is responsible for deciding whether a workdir allowlist is needed.
///
/// Handles bare top-level image items and image blocks in message `content`,
/// `tool_result.content`, and `function_call_output.output` arrays.
pub fn snapshot_path_images(
    items: &mut [Value],
    workdir: &Path,
    images_dir: &Path,
    max_bytes: usize,
) -> SnapshotSummary {
    let mut summary = SnapshotSummary::default();
    for item in items {
        walk(item, workdir, images_dir, max_bytes, &mut summary);
    }
    summary
}

/// Visits only recognized image-bearing locations: a bare image item, a message's `content`
/// array, a Responses `function_call_output.output` array, and Anthropic
/// `tool_result.content` arrays. Chat `role: "tool"` messages are flattened to text on the
/// wire, and tool-call arguments and other metadata are never touched.
fn walk(
    item: &mut Value,
    workdir: &Path,
    images_dir: &Path,
    max_bytes: usize,
    summary: &mut SnapshotSummary,
) {
    let Some(obj) = item.as_object_mut() else {
        return;
    };
    if is_path_image(obj) {
        snapshot_block(obj, workdir, images_dir, max_bytes, summary);
        return;
    }
    if obj.get("role").and_then(Value::as_str) == Some("tool") {
        return;
    }
    let key = if obj.get("type").and_then(Value::as_str) == Some("function_call_output") {
        "output"
    } else {
        "content"
    };
    if let Some(Value::Array(blocks)) = obj.get_mut(key) {
        walk_blocks(blocks, workdir, images_dir, max_bytes, summary);
    }
}

fn walk_blocks(
    blocks: &mut [Value],
    workdir: &Path,
    images_dir: &Path,
    max_bytes: usize,
    summary: &mut SnapshotSummary,
) {
    for block in blocks {
        let Some(obj) = block.as_object_mut() else {
            continue;
        };
        if is_path_image(obj) {
            snapshot_block(obj, workdir, images_dir, max_bytes, summary);
        } else if obj.get("type").and_then(Value::as_str) == Some("tool_result")
            && let Some(Value::Array(inner)) = obj.get_mut("content")
        {
            walk_blocks(inner, workdir, images_dir, max_bytes, summary);
        }
    }
}

fn is_path_image(obj: &Map<String, Value>) -> bool {
    obj.get("type").and_then(Value::as_str) == Some("image")
        && obj.get("path").is_some_and(Value::is_string)
}

fn snapshot_block(
    obj: &mut Map<String, Value>,
    workdir: &Path,
    images_dir: &Path,
    max_bytes: usize,
    summary: &mut SnapshotSummary,
) {
    let Some(path) = obj.get("path").and_then(Value::as_str).map(str::to_owned) else {
        return;
    };
    // Pinned means a well-formed snapshot of this exact path; malformed ones are re-taken.
    let pinned = obj.get("snapshot").is_some_and(|s| {
        s.get("path").and_then(Value::as_str) == Some(path.as_str())
            && (s.get("error").is_some_and(Value::is_string)
                || snapshot_file(s, Path::new("")).is_some())
    });
    if pinned {
        return;
    }
    let taken = take_snapshot(&path, workdir, images_dir, max_bytes);
    match taken {
        Ok(_) => summary.snapshotted += 1,
        Err(_) => summary.failed += 1,
    }
    obj.insert("snapshot".into(), snapshot_field(&path, taken));
}

fn snapshot_field(path: &str, taken: Result<Snapshot, String>) -> Value {
    match taken {
        Ok(s) => json!({"path": path, "sha256": s.sha256, "ext": s.ext}),
        Err(error) => json!({"path": path, "error": error}),
    }
}

/// The `path` block of an attached image, pinned to its snapshot, or to the reason why there is
/// none.
pub(crate) fn attachment_block(path: &str, stored: Result<Snapshot, String>) -> Value {
    json!({"type": "image", "path": path, "snapshot": snapshot_field(path, stored)})
}

fn take_snapshot(
    path: &str,
    workdir: &Path,
    images_dir: &Path,
    max_bytes: usize,
) -> Result<Snapshot, String> {
    let (bytes, mime) = read_validated(path, workdir, max_bytes)?;
    store_snapshot(&bytes, mime, images_dir)
}

pub(crate) fn store_snapshot(
    bytes: &[u8],
    mime: ImageMime,
    images_dir: &Path,
) -> Result<Snapshot, String> {
    let sha256 = sha256_hex(bytes);
    let ext = mime.ext();
    let target = images_dir.join(format!("{sha256}.{ext}"));
    // Skip the write only when the cached file already holds exactly these bytes; a missing,
    // truncated, or corrupt file is rewritten.
    if cache_matches(&target, &sha256, bytes.len()) {
        return Ok(Snapshot { sha256, ext });
    }
    write_bytes_atomic(&target, bytes).map_err(|e| format!("cannot store snapshot: {e}"))?;
    Ok(Snapshot { sha256, ext })
}

/// True when `target` is an independent regular file already holding exactly these bytes.
/// Symlinks and hard-linked files are refused so a cache entry can never alias the source
/// (overwriting the source would otherwise change the "immutable" snapshot).
fn cache_matches(target: &Path, sha256: &str, len: usize) -> bool {
    read_independent_file(target, len)
        .is_some_and(|existing| existing.len() == len && sha256_hex(&existing) == sha256)
}

/// The content of `file` if it is a regular file without other links and has at most `max_bytes`.
pub(crate) fn read_independent_file(file: &Path, max_bytes: usize) -> Option<Vec<u8>> {
    let meta = std::fs::symlink_metadata(file).ok()?;
    let fits = usize::try_from(meta.len()).is_ok_and(|len| len <= max_bytes);
    if !meta.is_file() || !fits || has_other_links(&meta) {
        return None;
    }
    // The file may have grown since `metadata`.
    let bytes = read_capped(file, max_bytes).ok()?;
    (bytes.len() <= max_bytes).then_some(bytes)
}

#[cfg(unix)]
fn has_other_links(meta: &std::fs::Metadata) -> bool {
    use std::os::unix::fs::MetadataExt;
    meta.nlink() != 1
}

#[cfg(not(unix))]
fn has_other_links(_meta: &std::fs::Metadata) -> bool {
    false
}

fn resolve(path: &str, workdir: &Path) -> Result<PathBuf, String> {
    if path.contains('\0') {
        return Err("path contains a NUL byte".into());
    }
    let p = Path::new(path);
    Ok(if p.is_absolute() {
        p.to_path_buf()
    } else {
        workdir.join(p)
    })
}

pub(crate) fn check_size(len: usize, max_bytes: usize) -> Result<(), String> {
    if len > max_bytes {
        Err(format!(
            "image is {len} bytes, over the {max_bytes} byte limit (`image_max_bytes`)"
        ))
    } else {
        Ok(())
    }
}

/// Reads at most `max_bytes + 1` bytes, so an oversized or growing file cannot exhaust
/// memory and callers can still detect that the limit was exceeded.
fn read_capped(path: &Path, max_bytes: usize) -> std::io::Result<Vec<u8>> {
    let cap = u64::try_from(max_bytes)
        .unwrap_or(u64::MAX)
        .saturating_add(1);
    let mut bytes = Vec::new();
    std::fs::File::open(path)?
        .take(cap)
        .read_to_end(&mut bytes)?;
    Ok(bytes)
}

/// Reads `path` from disk and validates it as a sendable image.
pub(crate) fn read_validated(
    path: &str,
    workdir: &Path,
    max_bytes: usize,
) -> Result<(Vec<u8>, ImageMime), String> {
    let resolved = resolve(path, workdir)?;
    let meta = std::fs::metadata(&resolved).map_err(|e| format!("cannot read {path}: {e}"))?;
    if !meta.is_file() {
        return Err(format!("{path} is not a regular file"));
    }
    if let Ok(len) = usize::try_from(meta.len()) {
        check_size(len, max_bytes).map_err(|e| format!("{path}: {e}"))?;
    }
    let file = std::fs::File::open(&resolved).map_err(|e| format!("cannot read {path}: {e}"))?;
    // Cap the read so a file growing after `metadata` cannot exhaust memory.
    let cap = u64::try_from(max_bytes)
        .unwrap_or(u64::MAX)
        .saturating_add(1);
    let mut bytes = Vec::new();
    file.take(cap)
        .read_to_end(&mut bytes)
        .map_err(|e| format!("cannot read {path}: {e}"))?;
    check_size(bytes.len(), max_bytes).map_err(|e| format!("{path}: {e}"))?;
    let mime = sniff_image_mime(&bytes)
        .ok_or_else(|| format!("{path} is not a PNG, JPEG, GIF, or WEBP image"))?;
    Ok((bytes, mime))
}

fn not_sent_text(provider: ProviderKind, reason: &str, cache_control: Option<&Value>) -> Value {
    let text_type = match provider {
        ProviderKind::OpenaiResponses => "input_text",
        ProviderKind::Anthropic | ProviderKind::OpenaiChat => "text",
    };
    let mut block = json!({
        "type": text_type,
        "text": format!(
            "[harness] image not sent: {reason} (change path or remove the snapshot field to retry)"
        ),
    });
    if let (Some(cc), Some(obj)) = (cache_control, block.as_object_mut()) {
        obj.insert("cache_control".into(), cc.clone());
    }
    block
}

/// Valid cached snapshot reference: lowercase 64-hex digest and a known extension.
/// The transcript is editable, so these fields must never reach a path unchecked.
pub(crate) fn snapshot_file(snapshot: &Value, images_dir: &Path) -> Option<(String, PathBuf)> {
    let sha = snapshot.get("sha256")?.as_str()?;
    let ext = snapshot.get("ext")?.as_str()?;
    let valid_sha = sha.len() == 64 && sha.bytes().all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f'));
    if !valid_sha || ImageMime::from_ext(ext).is_none() {
        return None;
    }
    Some((sha.to_owned(), images_dir.join(format!("{sha}.{ext}"))))
}

/// Encodes a path-based image block as the provider's native wire block.
///
/// Strips `snapshot` from the output, prefers the pinned `.state/images/` bytes, falls back
/// to `path` only when the snapshot file is missing, and re-checks `max_bytes` on every call.
/// Returns a `[harness] image not sent` text block when the image cannot be sent.
///
/// Falling back to the live `path` (snapshot file missing) can send different bytes than the
/// original turn and bust the prompt cache; callers wiring this up should surface that drift.
///
/// For Anthropic, an image with a side over 3000 pixels is replaced by a smaller copy, which is
/// kept in `images_dir`. Making it can take seconds, so do not call this on an async thread.
pub fn materialize_path_image(
    block: &Value,
    images_dir: &Path,
    workdir: &Path,
    provider: ProviderKind,
    max_bytes: usize,
) -> Value {
    materialize_unless_cancelled(block, images_dir, workdir, provider, max_bytes, &|| false)
}

/// [`materialize_path_image`]. If `cancelled` says so, the image may be left as large as it is.
pub(crate) fn materialize_unless_cancelled(
    block: &Value,
    images_dir: &Path,
    workdir: &Path,
    provider: ProviderKind,
    max_bytes: usize,
    cancelled: &dyn Fn() -> bool,
) -> Value {
    let cache_control = block.get("cache_control");
    match load_image_bytes(block, images_dir, workdir, max_bytes) {
        Ok((bytes, mime)) => {
            let smaller = match provider {
                ProviderKind::Anthropic => {
                    smaller_copy(&bytes, mime, images_dir, max_bytes, cancelled)
                }
                ProviderKind::OpenaiResponses | ProviderKind::OpenaiChat => None,
            };
            let (bytes, mime) = smaller.unwrap_or((bytes, mime));
            encode(provider, mime, &bytes, cache_control)
        }
        Err(reason) => not_sent_text(provider, &reason, cache_control),
    }
}

fn load_image_bytes(
    block: &Value,
    images_dir: &Path,
    workdir: &Path,
    max_bytes: usize,
) -> Result<(Vec<u8>, ImageMime), String> {
    let snapshot = block.get("snapshot");
    if let Some(reason) = snapshot
        .and_then(|s| s.get("error"))
        .and_then(Value::as_str)
    {
        return Err(reason.to_owned());
    }
    if let Some(snapshot) = snapshot
        && snapshot.get("sha256").is_some()
    {
        match snapshot_file(snapshot, images_dir) {
            None => return Err("snapshot field is malformed".into()),
            Some((sha, file)) => {
                // Only a missing cache file falls back to `path`. Any other state (corrupt,
                // unreadable, a directory or FIFO) must never be swapped for live disk bytes.
                // `symlink_metadata`: a symlinked cache entry may alias a mutable source file.
                match std::fs::symlink_metadata(&file) {
                    Err(e) if e.kind() == std::io::ErrorKind::NotFound => {}
                    Err(e) => return Err(format!("cannot read snapshot: {e}")),
                    Ok(meta) => {
                        if !meta.is_file() {
                            return Err("snapshot is not a regular file".into());
                        }
                        let bytes = read_capped(&file, max_bytes)
                            .map_err(|e| format!("cannot read snapshot: {e}"))?;
                        check_size(bytes.len(), max_bytes)?;
                        if sha256_hex(&bytes) != sha {
                            return Err("snapshot file is corrupt".into());
                        }
                        let mime =
                            sniff_image_mime(&bytes).ok_or("snapshot is not a supported image")?;
                        return Ok((bytes, mime));
                    }
                }
            }
        }
    }
    let path = block
        .get("path")
        .and_then(Value::as_str)
        .ok_or("image block has no path")?;
    read_validated(path, workdir, max_bytes)
}

fn encode(
    provider: ProviderKind,
    mime: ImageMime,
    bytes: &[u8],
    cache_control: Option<&Value>,
) -> Value {
    let b64 = STANDARD.encode(bytes);
    let mut block = match provider {
        ProviderKind::OpenaiResponses => json!({
            "type": "input_image",
            "image_url": format!("data:{};base64,{b64}", mime.mime()),
        }),
        ProviderKind::Anthropic => json!({
            "type": "image",
            "source": {"type": "base64", "media_type": mime.mime(), "data": b64},
        }),
        ProviderKind::OpenaiChat => json!({
            "type": "image_url",
            "image_url": {"url": format!("data:{};base64,{b64}", mime.mime())},
        }),
    };
    // Only Anthropic accepts `cache_control` on image blocks.
    if provider == ProviderKind::Anthropic
        && let (Some(cc), Some(obj)) = (cache_control, block.as_object_mut())
    {
        obj.insert("cache_control".into(), cc.clone());
    }
    block
}

/// Wraps a bare top-level `{"type": "image", ...}` item as a user message for the wire copy.
/// Any other item is returned unchanged.
pub fn wrap_bare_image_item(item: &Value) -> Value {
    if item.get("type").and_then(Value::as_str) == Some("image") && item.get("role").is_none() {
        json!({"role": "user", "content": [item]})
    } else {
        item.clone()
    }
}
