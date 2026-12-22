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
