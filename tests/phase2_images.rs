//! Phase 2 image items: snapshotting, the wire materializer, and header dimension parsing.

use std::fs;
use std::path::Path;

use barehand::config::ProviderKind;
use barehand::core::images::parse_image_dimensions;
use barehand::images::{
    SnapshotSummary, default_max_bytes, materialize_path_image, snapshot_path_images,
    wrap_bare_image_item,
};
use base64::Engine;
use serde_json::{Value, json};
use tempfile::TempDir;

const MAX: usize = 20 * 1024 * 1024;

fn png(w: u32, h: u32, tag: u8) -> Vec<u8> {
    let mut v = vec![0x89, b'P', b'N', b'G', 0x0D, 0x0A, 0x1A, 0x0A, 0, 0, 0, 13];
    v.extend_from_slice(b"IHDR");
    v.extend_from_slice(&w.to_be_bytes());
    v.extend_from_slice(&h.to_be_bytes());
    v.extend_from_slice(&[8, 6, 0, 0, 0, tag]);
    v
}

fn gif(w: u16, h: u16) -> Vec<u8> {
    let mut v = b"GIF89a".to_vec();
    v.extend_from_slice(&w.to_le_bytes());
    v.extend_from_slice(&h.to_le_bytes());
    v.extend_from_slice(&[0, 0, 0]);
    v
}

fn riff(fourcc: &[u8; 4], payload: &[u8]) -> Vec<u8> {
    let mut v = b"RIFF".to_vec();
    v.extend_from_slice(&(12 + payload.len() as u32).to_le_bytes());
    v.extend_from_slice(b"WEBP");
    v.extend_from_slice(fourcc);
    v.extend_from_slice(&(payload.len() as u32).to_le_bytes());
    v.extend_from_slice(payload);
    v
}

fn jpeg_segment(marker: u8, payload: &[u8]) -> Vec<u8> {
    let mut v = vec![0xFF, marker];
    v.extend_from_slice(&((payload.len() + 2) as u16).to_be_bytes());
    v.extend_from_slice(payload);
    v
}

struct Env {
    dir: TempDir,
}

impl Env {
    fn new() -> Self {
        Self {
            dir: TempDir::new().unwrap(),
        }
    }
    fn work(&self) -> &Path {
        self.dir.path()
    }
    fn images(&self) -> std::path::PathBuf {
        self.dir.path().join(".state/images")
    }
    fn write(&self, name: &str, bytes: &[u8]) {
        fs::write(self.work().join(name), bytes).unwrap();
    }
    fn snap(&self, items: &mut [Value]) -> SnapshotSummary {
        snapshot_path_images(items, self.work(), &self.images(), MAX)
    }
    fn mat(&self, block: &Value, provider: ProviderKind, max: usize) -> Value {
        materialize_path_image(block, &self.images(), self.work(), provider, max)
    }
}

fn b64(bytes: &[u8]) -> String {
    base64::engine::general_purpose::STANDARD.encode(bytes)
}

fn is_unsent(v: &Value) -> bool {
    v["text"]
        .as_str()
        .is_some_and(|t| t.starts_with("[harness] image not sent: "))
}

#[test]
fn snapshot_pins_bytes_against_overwrite_and_delete() {
    let env = Env::new();
    let original = png(10, 20, 1);
    env.write("screen.png", &original);
    let mut items = vec![json!({"type": "image", "path": "screen.png"})];
    let summary = env.snap(&mut items);
    assert_eq!(
        summary,
        SnapshotSummary {
            snapshotted: 1,
            failed: 0
        }
    );

    let snap = &items[0]["snapshot"];
    let sha = snap["sha256"].as_str().unwrap();
    assert_eq!(sha.len(), 64);
    assert_eq!(snap["ext"], "png");
    assert_eq!(snap["path"], "screen.png");
    assert_eq!(
        fs::read(env.images().join(format!("{sha}.png"))).unwrap(),
        original
    );

    // Re-running is a no-op while snapshot.path == path.
    env.write("screen.png", &png(99, 99, 2));
    assert_eq!(env.snap(&mut items).total(), 0);

    let expect = format!("data:image/png;base64,{}", b64(&original));
    let out = env.mat(&items[0], ProviderKind::OpenaiResponses, MAX);
    assert_eq!(out, json!({"type": "input_image", "image_url": expect}));

    fs::remove_file(env.work().join("screen.png")).unwrap();
    let out = env.mat(&items[0], ProviderKind::OpenaiResponses, MAX);
    assert_eq!(out["image_url"], expect);
}

#[test]
fn materializes_each_provider_and_strips_snapshot() {
    let env = Env::new();
    let bytes = png(3, 3, 0);
    env.write("a.png", &bytes);
    let mut items =
        vec![json!({"type": "image", "path": "a.png", "cache_control": {"type": "ephemeral"}})];
    env.snap(&mut items);
    let data = format!("data:image/png;base64,{}", b64(&bytes));

    let a = env.mat(&items[0], ProviderKind::Anthropic, MAX);
    assert_eq!(
        a,
        json!({
            "type": "image",
            "source": {"type": "base64", "media_type": "image/png", "data": b64(&bytes)},
            "cache_control": {"type": "ephemeral"},
        })
    );
    let c = env.mat(&items[0], ProviderKind::OpenaiChat, MAX);
    assert_eq!(c, json!({"type": "image_url", "image_url": {"url": data}}));
    for out in [a, c, env.mat(&items[0], ProviderKind::OpenaiResponses, MAX)] {
        assert!(out.get("snapshot").is_none());
        assert!(out.get("path").is_none());
    }
}

#[test]
fn copied_block_with_new_path_or_removed_snapshot_resnapshots() {
    let env = Env::new();
    env.write("screen.png", &png(1, 1, 1));
    env.write("other.png", &png(2, 2, 2));
    let mut items = vec![json!({"type": "image", "path": "screen.png"})];
    env.snap(&mut items);
    let first_sha = items[0]["snapshot"]["sha256"].clone();

    // Model copies the block and edits `path` but leaves the stale snapshot.
    let mut copy = items[0].clone();
    copy["path"] = json!("other.png");
    let mut items2 = vec![copy];
    assert_eq!(env.snap(&mut items2).snapshotted, 1);
    assert_eq!(items2[0]["snapshot"]["path"], "other.png");
    assert_ne!(items2[0]["snapshot"]["sha256"], first_sha);

    // Removing `snapshot` takes a fresh snapshot of the current file contents.
    env.write("screen.png", &png(5, 5, 9));
    let mut items3 = vec![items[0].clone()];
    items3[0].as_object_mut().unwrap().remove("snapshot");
    assert_eq!(env.snap(&mut items3).snapshotted, 1);
    assert_ne!(items3[0]["snapshot"]["sha256"], first_sha);
}

#[test]
fn snapshots_nested_blocks() {
    let env = Env::new();
    env.write("n.png", &png(1, 2, 3));
    let mut items = vec![
        json!({"role": "user", "content": [{"type": "text", "text": "hi"}, {"type": "image", "path": "n.png"}]}),
        json!({"role": "user", "content": [{"type": "tool_result", "tool_use_id": "t", "content": [{"type": "image", "path": "n.png"}]}]}),
        json!({"type": "function_call_output", "output": "no image here", "path": "x"}),
    ];
    assert_eq!(env.snap(&mut items).snapshotted, 2);
    assert!(items[0]["content"][1]["snapshot"]["sha256"].is_string());
    assert!(items[1]["content"][0]["content"][0]["snapshot"]["sha256"].is_string());
    assert!(items[2].get("snapshot").is_none());
}

#[test]
fn failed_snapshot_stays_unsent_until_path_changes() {
    let env = Env::new();
    let mut items = vec![
        json!({"type": "image", "path": "missing.png", "cache_control": {"type": "ephemeral"}}),
    ];
    assert_eq!(
        env.snap(&mut items),
        SnapshotSummary {
            snapshotted: 0,
            failed: 1
        }
    );
    assert_eq!(items[0]["snapshot"]["path"], "missing.png");
    assert!(
        items[0]["snapshot"]["error"]
            .as_str()
            .unwrap()
            .contains("missing.png")
    );

    let out = env.mat(&items[0], ProviderKind::Anthropic, MAX);
    assert!(is_unsent(&out));
    assert!(
        out["text"]
            .as_str()
            .unwrap()
            .ends_with("(change path or remove the snapshot field to retry)")
    );
    assert_eq!(out["cache_control"], json!({"type": "ephemeral"}));
    assert_eq!(out["type"], "text");

    // Creating the file does not change anything.
    env.write("missing.png", &png(4, 4, 4));
    assert_eq!(env.snap(&mut items).total(), 0);
    assert!(is_unsent(&env.mat(
        &items[0],
        ProviderKind::OpenaiChat,
        MAX
    )));
    let r = env.mat(&items[0], ProviderKind::OpenaiResponses, MAX);
    assert_eq!(r["type"], "input_text");
    assert!(is_unsent(&r));

    // Removing `snapshot` retries.
    items[0].as_object_mut().unwrap().remove("snapshot");
    assert_eq!(env.snap(&mut items).snapshotted, 1);
    assert_eq!(
        env.mat(&items[0], ProviderKind::OpenaiChat, MAX)["type"],
        "image_url"
    );
}

#[test]
fn snapshot_rejects_bad_inputs() {
    let env = Env::new();
    env.write("notimg.png", b"definitely not an image");
    fs::create_dir(env.work().join("adir")).unwrap();
    env.write("big.png", &png(1, 1, 0));
    let mut items = vec![
        json!({"type": "image", "path": "notimg.png"}),
        json!({"type": "image", "path": "adir"}),
        json!({"type": "image", "path": "bad\u{0}nul.png"}),
    ];
    assert_eq!(env.snap(&mut items).failed, 3);
    for it in &items {
        assert!(it["snapshot"]["error"].is_string(), "{it}");
    }
    assert!(
        items[0]["snapshot"]["error"]
            .as_str()
            .unwrap()
            .contains("not a PNG")
    );
    assert!(
        items[1]["snapshot"]["error"]
            .as_str()
            .unwrap()
            .contains("not a regular file")
    );
    assert!(
        items[2]["snapshot"]["error"]
            .as_str()
            .unwrap()
            .contains("NUL")
    );
    assert!(!env.images().exists() || fs::read_dir(env.images()).unwrap().next().is_none());

    let mut over = vec![json!({"type": "image", "path": "big.png"})];
    let s = snapshot_path_images(&mut over, env.work(), &env.images(), 10);
    assert_eq!(s.failed, 1);
    assert!(
        over[0]["snapshot"]["error"]
            .as_str()
            .unwrap()
            .contains("limit")
    );
}

#[test]
fn absolute_paths_are_accepted() {
    let env = Env::new();
    env.write("abs.png", &png(1, 1, 7));
    let abs = env.work().join("abs.png");
    let mut items = vec![json!({"type": "image", "path": abs.to_str().unwrap()})];
    let other = TempDir::new().unwrap();
    let s = snapshot_path_images(&mut items, other.path(), &env.images(), MAX);
    assert_eq!(s.snapshotted, 1);
}

#[test]
fn deleted_cache_file_falls_back_to_path() {
    let env = Env::new();
    let bytes = png(8, 8, 5);
    env.write("p.png", &bytes);
    let mut items = vec![json!({"type": "image", "path": "p.png"})];
    env.snap(&mut items);
    let snap = &items[0]["snapshot"];
    let cached = env
        .images()
        .join(format!("{}.png", snap["sha256"].as_str().unwrap()));
    fs::remove_file(&cached).unwrap();

    let out = env.mat(&items[0], ProviderKind::OpenaiChat, MAX);
    assert_eq!(
        out["image_url"]["url"],
        format!("data:image/png;base64,{}", b64(&bytes))
    );

    // Both gone: not sent, with the retry hint.
    fs::remove_file(env.work().join("p.png")).unwrap();
    assert!(is_unsent(&env.mat(
        &items[0],
        ProviderKind::OpenaiChat,
        MAX
    )));
}

#[test]
fn corrupt_or_malformed_snapshot_never_trusts_cache() {
    let env = Env::new();
    let bytes = png(8, 8, 5);
    env.write("p.png", &bytes);
    let mut items = vec![json!({"type": "image", "path": "p.png"})];
    env.snap(&mut items);
    let sha = items[0]["snapshot"]["sha256"].as_str().unwrap().to_owned();
    // Tampered cache file: refused, never swapped for live `path` bytes.
    fs::write(env.images().join(format!("{sha}.png")), png(1, 1, 0)).unwrap();
    assert!(is_unsent(&env.mat(
        &items[0],
        ProviderKind::OpenaiChat,
        MAX
    )));

    // Path traversal through an edited snapshot is refused outright.
    env.write("secret.png", &png(1, 1, 0));
    let evil = json!({"type": "image", "path": "p.png",
        "snapshot": {"path": "p.png", "sha256": "../../secret", "ext": "png"}});
    assert!(is_unsent(&env.mat(&evil, ProviderKind::OpenaiChat, MAX)));
    let evil = json!({"type": "image", "path": "p.png",
        "snapshot": {"path": "p.png", "sha256": sha, "ext": "../x"}});
    assert!(is_unsent(&env.mat(&evil, ProviderKind::OpenaiChat, MAX)));
}

#[test]
fn the_default_limit_of_anthropic_is_for_the_encoded_image_and_follows_the_host() {
    let limit = |api_base| default_max_bytes(ProviderKind::Anthropic, api_base);
    let encoded = |size| base64::encoded_len(size, true).unwrap();
    for (api_base, mb) in [
        ("https://api.anthropic.com", 10),
        ("https://api.anthropic.com/", 10),
        ("https://API.Anthropic.com:443/v1", 10),
        ("https://aiplatform.googleapis.com", 10),
        ("https://aiplatform.eu.rep.googleapis.com", 10),
        ("https://us-east5-aiplatform.googleapis.com", 10),
        ("https://aiplatform.googleapis.com.example.org", 5),
        ("https://bedrock-runtime.us-east-1.amazonaws.com", 5),
        ("https://api.anthropic.com.example.org", 5),
        ("https://example.org/api.anthropic.com", 5),
        ("https://api.anthropic.com@example.org", 5),
        ("http://127.0.0.1:9", 5),
        ("no url", 5),
    ] {
        let max = limit(api_base);
        assert_eq!(encoded(max), mb * 1024 * 1024, "{api_base}");
        assert!(encoded(max + 1) > mb * 1024 * 1024, "{api_base}");
    }
    for provider in [ProviderKind::OpenaiResponses, ProviderKind::OpenaiChat] {
        for api_base in ["https://api.openai.com/v1", "https://api.anthropic.com"] {
            assert_eq!(default_max_bytes(provider, api_base), 20 * 1024 * 1024);
        }
    }
}

#[test]
fn max_bytes_rechecked_on_send() {
    let env = Env::new();
    let mut bytes = png(2, 2, 0);
    bytes.resize(5 * 1024 * 1024 + 1, 0);
    env.write("huge.png", &bytes);
    let mut items = vec![json!({"type": "image", "path": "huge.png"})];
    // Snapshotted under a roomy provider cap...
    assert_eq!(env.snap(&mut items).snapshotted, 1);
    assert!(items[0]["snapshot"]["sha256"].is_string());
    // ...is still sent there, but rejected under a tighter cap.
    assert_eq!(
        env.mat(&items[0], ProviderKind::OpenaiResponses, MAX)["type"],
        "input_image"
    );
    let out = env.mat(&items[0], ProviderKind::Anthropic, 5 * 1024 * 1024);
    assert!(is_unsent(&out), "{out}");
    assert!(out["text"].as_str().unwrap().contains("limit"));
}

#[test]
fn bare_image_items_wrap_into_user_messages() {
    let item =
        json!({"type": "image", "path": "a.png", "snapshot": {"path": "a.png", "error": "x"}});
    let wrapped = wrap_bare_image_item(&item);
    assert_eq!(wrapped, json!({"role": "user", "content": [item.clone()]}));
    let msg = json!({"role": "user", "content": []});
    assert_eq!(wrap_bare_image_item(&msg), msg);
    let call = json!({"type": "function_call", "name": "bash"});
    assert_eq!(wrap_bare_image_item(&call), call);
}

#[test]
fn dimensions_on_real_headers() {
    assert_eq!(
        parse_image_dimensions(&png(1920, 1080, 0)),
        Some((1920, 1080))
    );
    assert_eq!(parse_image_dimensions(&gif(64, 32)), Some((64, 32)));

    let mut lossy = vec![0x10, 0x02, 0x00, 0x9D, 0x01, 0x2A];
    lossy.extend_from_slice(&200u16.to_le_bytes());
    lossy.extend_from_slice(&100u16.to_le_bytes());
    assert_eq!(
        parse_image_dimensions(&riff(b"VP8 ", &lossy)),
        Some((200, 100))
    );

    let (w, h) = (1000u32, 700u32);
    let mut lossless = vec![0x2F];
    lossless.extend_from_slice(&((w - 1) | ((h - 1) << 14)).to_le_bytes());
    assert_eq!(
        parse_image_dimensions(&riff(b"VP8L", &lossless)),
        Some((w, h))
    );

    let mut ext = vec![0u8; 4];
    ext.extend_from_slice(&(4095u32).to_le_bytes()[..3]);
    ext.extend_from_slice(&(2047u32).to_le_bytes()[..3]);
    assert_eq!(
        parse_image_dimensions(&riff(b"VP8X", &ext)),
        Some((4096, 2048))
    );

    // JPEG with DHT, JPG, and DAC segments before SOF0.
    let mut jpeg = vec![0xFF, 0xD8];
    jpeg.extend(jpeg_segment(0xE0, b"JFIF\0\x01\x01\0\0\x01\0\x01\0\0"));
    jpeg.extend(jpeg_segment(0xC4, &[0x00; 17]));
    jpeg.extend(jpeg_segment(0xC8, &[0x00; 4]));
    jpeg.extend(jpeg_segment(0xCC, &[0x00; 2]));
    let mut sof = vec![8];
    sof.extend_from_slice(&480u16.to_be_bytes());
    sof.extend_from_slice(&640u16.to_be_bytes());
    sof.extend_from_slice(&[1, 1, 0x11, 0]);
    jpeg.extend(jpeg_segment(0xC0, &sof));
    assert_eq!(parse_image_dimensions(&jpeg), Some((640, 480)));
}

#[test]
fn tool_use_input_is_not_snapshotted_and_unpinned_snapshot_is_retaken() {
    let env = Env::new();
    env.write("q.png", &png(1, 1, 1));
    let tool = json!({"type": "tool_use", "id": "t", "input": {"type": "image", "path": "q.png"}});
    let mut items = vec![tool.clone()];
    assert_eq!(env.snap(&mut items).total(), 0);
    assert_eq!(items[0], tool);

    let mut items = vec![json!({"type": "image", "path": "q.png", "snapshot": {"path": "q.png"}})];
    assert_eq!(env.snap(&mut items).snapshotted, 1);
    assert!(items[0]["snapshot"]["sha256"].is_string());
}

#[test]
fn unreadable_cache_entry_is_unsent_not_live_path() {
    let env = Env::new();
    let bytes = png(8, 8, 5);
    env.write("p.png", &bytes);
    let mut items = vec![json!({"type": "image", "path": "p.png"})];
    env.snap(&mut items);
    let sha = items[0]["snapshot"]["sha256"].as_str().unwrap().to_owned();
    let cached = env.images().join(format!("{sha}.png"));
    // Cache entry replaced by a directory: not a missing file, so no fallback.
    fs::remove_file(&cached).unwrap();
    fs::create_dir(&cached).unwrap();
    let out = env.mat(&items[0], ProviderKind::OpenaiChat, MAX);
    assert!(is_unsent(&out), "{out}");
    assert!(out["text"].as_str().unwrap().contains("not a regular file"));
}

#[test]
fn oversized_cache_entry_is_rejected_by_limit() {
    let env = Env::new();
    let mut bytes = png(2, 2, 0);
    bytes.resize(4096, 0);
    env.write("p.png", &bytes);
    let mut items = vec![json!({"type": "image", "path": "p.png"})];
    env.snap(&mut items);
    let out = env.mat(&items[0], ProviderKind::Anthropic, 100);
    assert!(is_unsent(&out));
    assert!(out["text"].as_str().unwrap().contains("limit"));
}

#[test]
fn malformed_snapshot_is_retaken_and_existing_cache_is_kept() {
    let env = Env::new();
    let bytes = png(3, 4, 6);
    env.write("m.png", &bytes);
    let mut items = vec![json!({"type": "image", "path": "m.png",
        "snapshot": {"path": "m.png", "sha256": "nothex", "ext": "png"}})];
    assert_eq!(env.snap(&mut items).snapshotted, 1);
    let sha = items[0]["snapshot"]["sha256"].as_str().unwrap().to_owned();
    assert_eq!(sha.len(), 64);

    // Re-snapshotting identical bytes leaves a valid cache file untouched.
    let cached = env.images().join(format!("{sha}.png"));
    let before = fs::metadata(&cached).unwrap().modified().unwrap();
    items[0].as_object_mut().unwrap().remove("snapshot");
    assert_eq!(env.snap(&mut items).snapshotted, 1);
    assert_eq!(fs::metadata(&cached).unwrap().modified().unwrap(), before);

    // A corrupt cache file is repaired by the next snapshot.
    fs::write(&cached, b"junk").unwrap();
    items[0].as_object_mut().unwrap().remove("snapshot");
    env.snap(&mut items);
    assert_eq!(fs::read(&cached).unwrap(), bytes);
}

#[test]
fn unrecognized_locations_and_chat_tool_results_are_untouched() {
    let env = Env::new();
    env.write("t.png", &png(1, 1, 1));
    let img = json!({"type": "image", "path": "t.png"});
    let mut items = vec![
        json!({"role": "tool", "tool_call_id": "c", "content": [img.clone()]}),
        json!({"type": "function_call", "name": "x", "metadata": {"nested": img.clone()}}),
        json!({"type": "function_call_output", "call_id": "c", "output": [img.clone()]}),
    ];
    let before = items.clone();
    assert_eq!(env.snap(&mut items).snapshotted, 1);
    assert_eq!(items[0], before[0]);
    assert_eq!(items[1], before[1]);
    assert!(items[2]["output"][0]["snapshot"]["sha256"].is_string());
}

#[cfg(unix)]
#[test]
fn aliased_cache_entries_are_replaced_with_independent_copies() {
    let env = Env::new();
    let bytes = png(6, 6, 6);
    env.write("src.png", &bytes);
    let sha = {
        let mut probe = vec![json!({"type": "image", "path": "src.png"})];
        env.snap(&mut probe);
        probe[0]["snapshot"]["sha256"].as_str().unwrap().to_owned()
    };
    let cached = env.images().join(format!("{sha}.png"));

    for hard in [true, false] {
        fs::remove_file(&cached).unwrap();
        if hard {
            fs::hard_link(env.work().join("src.png"), &cached).unwrap();
        } else {
            std::os::unix::fs::symlink(env.work().join("src.png"), &cached).unwrap();
        }
        let mut items = vec![json!({"type": "image", "path": "src.png"})];
        assert_eq!(env.snap(&mut items).snapshotted, 1);
        // Overwriting the source must not change the snapshot.
        env.write("src.png", &png(9, 9, 9));
        assert_eq!(fs::read(&cached).unwrap(), bytes);
        let out = env.mat(&items[0], ProviderKind::OpenaiChat, MAX);
        assert_eq!(
            out["image_url"]["url"],
            format!("data:image/png;base64,{}", b64(&bytes))
        );
        env.write("src.png", &bytes);
    }
}

#[cfg(unix)]
#[test]
fn symlinked_cache_entry_is_not_a_pinned_snapshot() {
    let env = Env::new();
    let bytes = png(5, 5, 5);
    env.write("s.png", &bytes);
    let mut items = vec![json!({"type": "image", "path": "s.png"})];
    env.snap(&mut items);
    let sha = items[0]["snapshot"]["sha256"].as_str().unwrap().to_owned();
    let cached = env.images().join(format!("{sha}.png"));
    fs::remove_file(&cached).unwrap();
    std::os::unix::fs::symlink(env.work().join("s.png"), &cached).unwrap();
    let out = env.mat(&items[0], ProviderKind::OpenaiChat, MAX);
    assert!(is_unsent(&out), "{out}");
    assert!(out["text"].as_str().unwrap().contains("not a regular file"));
}

/// Real images, larger than Anthropic takes when a request has many.
mod smaller_copies {
    use super::*;
    use image::codecs::png::{CompressionType, FilterType, PngEncoder};
    use image::{DynamicImage, ImageFormat, Rgb, RgbImage, Rgba, RgbaImage};

    fn encoded(image: impl Into<DynamicImage>, format: ImageFormat) -> Vec<u8> {
        let mut out = std::io::Cursor::new(Vec::new());
        image.into().write_to(&mut out, format).unwrap();
        out.into_inner()
    }

    /// Left half red, right half blue.
    fn halves(w: u32, h: u32) -> RgbImage {
        RgbImage::from_fn(w, h, |x, _| {
            Rgb(if x < w / 2 { [255, 0, 0] } else { [0, 0, 255] })
        })
    }

    /// Does not compress.
    fn noise(w: u32, h: u32, alpha: u8) -> RgbaImage {
        let mut state = 1u32;
        RgbaImage::from_fn(w, h, |_, _| {
            state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            let [_, r, g, b] = state.to_le_bytes();
            Rgba([r, g, b, alpha])
        })
    }

    fn block(env: &Env, name: &str, bytes: &[u8]) -> Value {
        env.write(name, bytes);
        let mut items = [json!({"type": "image", "path": name})];
        assert_eq!(env.snap(&mut items).snapshotted, 1);
        let [item] = items;
        item
    }

    fn sent(wire: &Value) -> (String, Vec<u8>) {
        let source = &wire["source"];
        let data = source["data"].as_str().unwrap_or_else(|| panic!("{wire}"));
        (
            source["media_type"].as_str().unwrap().to_string(),
            base64::engine::general_purpose::STANDARD
                .decode(data)
                .unwrap(),
        )
    }

    fn files(env: &Env) -> Vec<String> {
        let mut names: Vec<String> = fs::read_dir(env.images())
            .unwrap()
            .map(|e| e.unwrap().file_name().into_string().unwrap())
            .collect();
        names.sort();
        names
    }

    #[test]
    fn each_format_is_shrunk_for_anthropic_only() {
        for (name, format, mime) in [
            ("a.png", ImageFormat::Png, "image/png"),
            ("a.gif", ImageFormat::Gif, "image/png"),
            // The encoder only writes lossless ones.
            ("a.webp", ImageFormat::WebP, "image/png"),
            ("a.jpg", ImageFormat::Jpeg, "image/jpeg"),
        ] {
            let env = Env::new();
            let original = encoded(halves(4000, 40), format);
            let block = block(&env, name, &original);
            let before = block.clone();
            let (sent_mime, copy) = sent(&env.mat(&block, ProviderKind::Anthropic, MAX));
            assert_eq!(sent_mime, mime, "{name}");
            let decoded = image::load_from_memory(&copy).unwrap().into_rgb8();
            assert_eq!(decoded.dimensions(), (3000, 30), "{name}");
            let near = |x, want: [u8; 3]| {
                let got = decoded.get_pixel(x, 15).0;
                (0..3).all(|i| got[i].abs_diff(want[i]) < 12)
            };
            assert!(near(300, [255, 0, 0]) && near(2700, [0, 0, 255]), "{name}");

            assert_eq!(block, before);
            let chat = env.mat(&block, ProviderKind::OpenaiChat, MAX);
            let url = chat["image_url"]["url"].as_str().unwrap();
            assert!(url.ends_with(&b64(&original)), "{name}");
            let responses = env.mat(&block, ProviderKind::OpenaiResponses, MAX);
            let url = responses["image_url"].as_str().unwrap();
            assert!(url.ends_with(&b64(&original)), "{name}");
        }
    }

    #[test]
    fn only_a_side_from_3001_to_8000_pixels_is_shrunk() {
        for (w, h, want) in [
            (3000, 3, (3000, 3)),
            (3001, 3, (3000, 3)),
            (2, 3001, (2, 3000)),
            (8000, 1, (3000, 1)),
            (8001, 1, (8001, 1)),
        ] {
            let env = Env::new();
            let original = encoded(halves(w, h), ImageFormat::Png);
            let block = block(&env, "a.png", &original);
            let (_, bytes) = sent(&env.mat(&block, ProviderKind::Anthropic, MAX));
            assert_eq!(parse_image_dimensions(&bytes), Some(want), "{w}x{h}");
            assert_eq!(bytes == original, (w, h) == want, "{w}x{h}");
        }
    }

    #[test]
    fn the_copy_is_kept_and_made_again_if_it_is_unusable() {
        let env = Env::new();
        let block = block(&env, "a.png", &encoded(halves(3300, 11), ImageFormat::Png));
        let first = env.mat(&block, ProviderKind::Anthropic, MAX);
        let sha = block["snapshot"]["sha256"].as_str().unwrap();
        assert_eq!(
            files(&env),
            [
                format!("{sha}.3000px.png"),
                format!("{sha}.3000px.png.sha256"),
                format!("{sha}.png")
            ]
        );

        // What is stored is what is sent, so it was not made again.
        let copy = env.images().join(format!("{sha}.3000px.png"));
        let other = encoded(halves(3000, 7), ImageFormat::Png);
        let digest = env.images().join(format!("{sha}.3000px.png.sha256"));
        let made = fs::read(&copy).unwrap();
        let made_digest = fs::read(&digest).unwrap();
        fs::write(&copy, &other).unwrap();
        fs::write(&digest, barehand::session::sha256_hex(&other)).unwrap();
        let (_, bytes) = sent(&env.mat(&block, ProviderKind::Anthropic, MAX));
        assert_eq!(bytes, other);

        // Also with an intact header, which has the dimensions.
        let mut flipped = made.clone();
        flipped[made.len() / 2] ^= 1;
        for damaged in [&b""[..], &made[..33], &made[..made.len() - 1], &flipped] {
            fs::write(&copy, damaged).unwrap();
            fs::write(&digest, &made_digest).unwrap();
            assert_eq!(env.mat(&block, ProviderKind::Anthropic, MAX), first);
            assert_eq!(fs::read(&copy).unwrap(), made);
        }
        for damaged in [&b""[..], b"text"] {
            fs::write(&digest, damaged).unwrap();
            assert_eq!(env.mat(&block, ProviderKind::Anthropic, MAX), first);
            assert_eq!(fs::read(&digest).unwrap(), made_digest);
        }
        fs::remove_file(&copy).unwrap();
        assert_eq!(env.mat(&block, ProviderKind::Anthropic, MAX), first);
    }

    #[cfg(unix)]
    #[test]
    fn a_copy_that_cannot_be_stored_is_sent() {
        let env = Env::new();
        let block = block(&env, "a.png", &encoded(halves(3300, 11), ImageFormat::Png));
        let sha = block["snapshot"]["sha256"].as_str().unwrap();
        // A directory in its place can be neither read nor replaced.
        fs::create_dir(env.images().join(format!("{sha}.3000px.png"))).unwrap();
        let first = env.mat(&block, ProviderKind::Anthropic, MAX);
        let (_, bytes) = sent(&first);
        assert_eq!(parse_image_dimensions(&bytes), Some((3000, 10)));
        assert_eq!(env.mat(&block, ProviderKind::Anthropic, MAX), first);
    }

    #[test]
    fn an_image_that_cannot_be_decoded_is_sent_as_it_is() {
        let env = Env::new();
        let mut cut = encoded(noise(3100, 20, 255), ImageFormat::Png);
        cut.truncate(cut.len() / 2);
        for (name, bytes) in [("header.png", png(4000, 4000, 0)), ("cut.png", cut)] {
            let block = block(&env, name, &bytes);
            let wire = env.mat(&block, ProviderKind::Anthropic, MAX);
            assert_eq!(sent(&wire).1, bytes, "{name}");
        }
        assert_eq!(files(&env).len(), 2);
    }

    #[test]
    fn the_copy_fits_the_size_limit() {
        // Few colors, so the file is small, but the pixels between them in the copy are not.
        let mut dots = noise(3700, 100, 255);
        for pixel in dots.pixels_mut() {
            pixel.0 = if pixel.0[2] < 128 {
                [0, 0, 0, 0]
            } else {
                [255; 4]
            };
        }
        let env = Env::new();
        let mut original = Vec::new();
        let encoder = PngEncoder::new_with_quality(
            &mut original,
            CompressionType::Default,
            FilterType::NoFilter,
        );
        dots.write_with_encoder(encoder).unwrap();
        let block = block(&env, "a.png", &original);
        let (mime, large) = sent(&env.mat(&block, ProviderKind::Anthropic, MAX));
        assert_eq!(mime, "image/png");
        assert!(large.len() > original.len());

        let (mime, copy) = sent(&env.mat(&block, ProviderKind::Anthropic, large.len() - 1));
        assert_eq!(mime, "image/jpeg");
        assert!(copy.len() < large.len());
        // Transparent areas are white, like the dots.
        let decoded = image::load_from_memory(&copy).unwrap().into_luma8();
        assert_eq!(decoded.dimensions(), (3000, 81));
        let sum: u64 = decoded.pixels().map(|p| u64::from(p.0[0])).sum();
        let mean = sum / (3000 * 81);
        assert!(mean > 250, "{mean}");
    }

    #[test]
    fn a_png_that_would_grow_a_lot_becomes_a_jpeg() {
        for (alpha, want) in [(255, "image/jpeg"), (254, "image/png")] {
            // Eight colors, so the file is small, but the copy has many more.
            let mut dots = noise(3700, 250, alpha);
            for pixel in dots.pixels_mut() {
                for channel in &mut pixel.0[..3] {
                    *channel = if *channel < 128 { 0 } else { 255 };
                }
            }
            let mut original = Vec::new();
            let encoder = PngEncoder::new_with_quality(
                &mut original,
                CompressionType::Default,
                FilterType::NoFilter,
            );
            dots.write_with_encoder(encoder).unwrap();
            let env = Env::new();
            let block = block(&env, "a.png", &original);
            let first = env.mat(&block, ProviderKind::Anthropic, MAX);
            let (mime, copy) = sent(&first);
            assert_eq!(mime, want);
            assert_eq!(parse_image_dimensions(&copy), Some((3000, 203)));
            if alpha == 254 {
                // Otherwise the opaque one would not have been over the fixed size either.
                assert!(copy.len() > original.len().max(1024 * 1024));
            }
            assert_eq!(env.mat(&block, ProviderKind::Anthropic, MAX), first);
        }
    }

    #[test]
    fn transparent_pixels_do_not_darken_the_edges_next_to_them() {
        let env = Env::new();
        let half = RgbaImage::from_fn(6000, 4, |x, _| {
            Rgba(if x < 3001 { [255; 4] } else { [0; 4] })
        });
        let block = block(&env, "a.png", &encoded(half, ImageFormat::Png));
        let (_, bytes) = sent(&env.mat(&block, ProviderKind::Anthropic, MAX));
        let copy = image::load_from_memory(&bytes).unwrap().into_rgba8();
        assert!(copy.pixels().any(|p| (60..200).contains(&p.0[3])));
        for pixel in copy.pixels().filter(|p| p.0[3] > 20) {
            assert!(pixel.0[..3].iter().all(|c| *c > 240), "{pixel:?}");
        }
    }

    #[test]
    fn a_lossy_webp_becomes_a_jpeg() {
        // 3100x31 pixels in one color, made with `cwebp -q 50`.
        let webp = base64::engine::general_purpose::STANDARD
            .decode(include_str!("fixtures/lossy_3100x31.webp.b64").trim())
            .unwrap();
        let env = Env::new();
        let block = block(&env, "a.webp", &webp);
        let (mime, bytes) = sent(&env.mat(&block, ProviderKind::Anthropic, MAX));
        assert_eq!(mime, "image/jpeg");
        assert_eq!(parse_image_dimensions(&bytes), Some((3000, 30)));
    }

    #[test]
    fn a_copy_has_8_bits_per_channel() {
        let env = Env::new();
        let deep = image::ImageBuffer::from_pixel(3100, 3, Rgb([65535u16, 32768, 0]));
        let block = block(&env, "a.png", &encoded(deep, ImageFormat::Png));
        let (_, bytes) = sent(&env.mat(&block, ProviderKind::Anthropic, MAX));
        let copy = image::load_from_memory(&bytes).unwrap();
        assert_eq!(copy.color(), image::ColorType::Rgb8);
        assert_eq!(copy.into_rgb8().get_pixel(9, 1).0, [255, 128, 0]);
    }

    #[test]
    fn exif_orientation_is_not_applied() {
        let env = Env::new();
        let jpeg = encoded(halves(3200, 16), ImageFormat::Jpeg);
        // An APP1 segment with orientation 6 (rotate by 90 degrees).
        let mut exif = b"Exif\0\0MM\0\x2a\0\0\0\x08\0\x01".to_vec();
        exif.extend_from_slice(&[0x01, 0x12, 0, 3, 0, 0, 0, 1, 0, 6, 0, 0, 0, 0, 0, 0]);
        let mut rotated = jpeg[..2].to_vec();
        rotated.extend(jpeg_segment(0xE1, &exif));
        rotated.extend_from_slice(&jpeg[2..]);
        let block = block(&env, "a.jpg", &rotated);
        let (_, bytes) = sent(&env.mat(&block, ProviderKind::Anthropic, MAX));
        assert_eq!(parse_image_dimensions(&bytes), Some((3000, 15)));
        assert!(!bytes.windows(4).any(|w| w == b"Exif"));
    }

    #[test]
    fn the_first_frame_of_an_animation_is_used() {
        use image::codecs::gif::GifEncoder;
        let env = Env::new();
        let mut gif = Vec::new();
        {
            let mut encoder = GifEncoder::new(&mut gif);
            for color in [[255, 0, 0, 255], [0, 0, 255, 255]] {
                let frame = RgbaImage::from_pixel(3100, 4, Rgba(color));
                encoder.encode_frame(image::Frame::new(frame)).unwrap();
            }
        }
        let block = block(&env, "a.gif", &gif);
        let (_, bytes) = sent(&env.mat(&block, ProviderKind::Anthropic, MAX));
        let decoded = image::load_from_memory(&bytes).unwrap().into_rgb8();
        let [r, _, b] = decoded.get_pixel(1500, 2).0;
        assert!(r > 240 && b < 15, "{r} {b}");
    }
}
