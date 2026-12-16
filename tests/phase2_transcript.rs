//! Phase 2 transcript store: external edits, two-stage rollback, `start()` recovery,
//! crash injection between atomic renames, and a model-based state machine that checks the
//! invariants of `verification/tla/TranscriptLifecycle.tla` against real files.

use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

use barehand::config::Meta;
use barehand::session::{SessionError, sha256_hex};
use barehand::transcript::{
    CrashPoint, EditOutcome, ImageInfo, StartRecovery, TranscriptStore, viewed_images,
};
use proptest::prelude::*;
use serde_json::{Value, json};
use tempfile::TempDir;

const MAX: usize = 20 * 1024 * 1024;

fn user(t: &str) -> Value {
    json!({"role": "user", "content": t})
}

fn assistant(t: &str) -> Value {
    json!({"role": "assistant", "content": t})
}

struct Env {
    dir: TempDir,
    store: TranscriptStore,
    meta: Meta,
}

impl Env {
    /// A committed session holding `items`, with cache anchors at `anchors`.
    fn new(items: Vec<Value>, anchors: Vec<usize>) -> Self {
        let dir = TempDir::new().unwrap();
        let mut store = TranscriptStore::new(dir.path());
        let mut meta = Meta::new("s".into(), "k".into(), 0.0, None);
        meta.cache_anchors = anchors;
        store.items = items;
        store
            .commit(true, &mut meta, &dir.path().join(".state/meta.json"))
            .unwrap();
        Self { dir, store, meta }
    }

    fn standard() -> Self {
        Self::new(vec![user("a"), user("b"), user("c")], vec![1, 2, 3])
    }

    fn dir(&self) -> &Path {
        self.dir.path()
    }

    fn meta_path(&self) -> PathBuf {
        self.dir().join(".state/meta.json")
    }

    fn external_write(&self, items: &[Value]) {
        fs::write(
            self.dir().join("transcript.json"),
            serde_json::to_vec(&json!({ "items": items })).unwrap(),
        )
        .unwrap();
    }

    fn try_load(&mut self, when: &str) -> Result<EditOutcome, SessionError> {
        self.store
            .load_if_edited(&mut self.meta, self.dir.path(), MAX, when)
    }

    fn load(&mut self, when: &str) -> EditOutcome {
        self.try_load(when).unwrap()
    }

    fn commit(&mut self, good: bool) -> Result<(), SessionError> {
        let meta_path = self.meta_path();
        self.store.commit(good, &mut self.meta, &meta_path)
    }

    fn accept(&mut self) -> Result<(), SessionError> {
        let meta_path = self.meta_path();
        self.store.confirm_accepted(&mut self.meta, &meta_path)
    }

    fn last_good(&self) -> Vec<Value> {
        read_items(&self.store.last_good_path)
    }

    fn tail_file(&self) -> Vec<Value> {
        if self.store.pending_tail_path.exists() {
            read_items(&self.store.pending_tail_path)
        } else {
            Vec::new()
        }
    }

    fn disk_meta(&self) -> Meta {
        read_meta(&self.meta_path())
    }
}

fn read_items(path: &Path) -> Vec<Value> {
    let v: Value = serde_json::from_slice(&fs::read(path).unwrap()).unwrap();
    match v {
        Value::Array(a) => a,
        Value::Object(mut o) => match o.remove("items") {
            Some(Value::Array(a)) => a,
            other => panic!("no items array: {other:?}"),
        },
        other => panic!("unexpected {other:?}"),
    }
}

fn read_meta(path: &Path) -> Meta {
    serde_json::from_slice(&fs::read(path).unwrap()).unwrap()
}

/// Runs `start()` recovery for the session in `dir`, which also persists its result.
fn recover(store: &mut TranscriptStore, meta: &mut Meta, dir: &Path) -> StartRecovery {
    store
        .recover_on_start(meta, &dir.join(".state/meta.json"), dir, MAX)
        .unwrap()
}

fn adopted(outcome: EditOutcome) -> EditOutcome {
    assert!(
        matches!(outcome, EditOutcome::Adopted { .. }),
        "expected Adopted, got {outcome:?}"
    );
    outcome
}

fn png(w: u32, h: u32) -> Vec<u8> {
    let mut v = vec![0x89, b'P', b'N', b'G', 0x0D, 0x0A, 0x1A, 0x0A, 0, 0, 0, 13];
    v.extend_from_slice(b"IHDR");
    v.extend_from_slice(&w.to_be_bytes());
    v.extend_from_slice(&h.to_be_bytes());
    v.extend_from_slice(&[8, 6, 0, 0, 0, 1]);
    v
}

// ---------------------------------------------------------------------------------------
// save()
// ---------------------------------------------------------------------------------------

#[test]
fn save_format_and_last_good_promotion() {
    let mut env = Env::standard();
    let raw = fs::read_to_string(env.dir().join("transcript.json")).unwrap();
    assert!(
        raw.starts_with("{\n \"items\": [\n  {\n   \"role\""),
        "{raw}"
    );
    assert!(raw.ends_with("}\n"));
    assert_eq!(fs::read(&env.store.last_good_path).unwrap(), raw.as_bytes());
    assert_eq!(env.store.transcript_sha, sha256_hex(raw.as_bytes()));
    assert_eq!(env.store.saved_len, 3);
    assert_eq!(env.store.saved_bytes, raw.len());

    // good = false never promotes.
    env.store.items.push(user("d"));
    env.commit(false).unwrap();
    assert_eq!(env.last_good().len(), 3);

    // Pending edits never promote, even with good = true.
    env.meta.transcript_edit_pending = true;
    env.store.items.push(user("e"));
    env.commit(true).unwrap();
    assert_eq!(env.last_good().len(), 3);

    env.meta.transcript_edit_pending = false;
    env.commit(true).unwrap();
    assert_eq!(env.last_good().len(), 5);
}

#[cfg(unix)]
#[test]
fn last_good_is_replaced_by_rename_never_rewritten_in_place() {
    use std::os::unix::fs::MetadataExt;
    let mut env = Env::standard();
    let old_ino = fs::metadata(&env.store.last_good_path).unwrap().ino();
    let old_bytes = fs::read(&env.store.last_good_path).unwrap();
    // A second name for the old inode keeps seeing whatever an in-place rewrite would write.
    let alias = env.dir().join("last_good.alias");
    fs::hard_link(&env.store.last_good_path, &alias).unwrap();

    env.store.items.push(user("d"));
    env.commit(true).unwrap();

    assert_ne!(
        fs::metadata(&env.store.last_good_path).unwrap().ino(),
        old_ino,
        "last_good must be replaced via rename, not rewritten in place"
    );
    assert_eq!(fs::read(&alias).unwrap(), old_bytes);
    assert_eq!(env.last_good().len(), 4);
}

#[test]
fn inflight_roundtrip() {
    let env = Env::standard();
    assert_eq!(env.store.read_inflight().unwrap(), None);
    env.store.write_inflight(&[assistant("call")]).unwrap();
    assert_eq!(
        env.store.read_inflight().unwrap(),
        Some(vec![assistant("call")])
    );
    env.store.clear_inflight().unwrap();
    env.store.clear_inflight().unwrap();
    assert!(!env.store.inflight_path.exists());
}

// ---------------------------------------------------------------------------------------
// load_if_edited(): adoption, tails, anchors
// ---------------------------------------------------------------------------------------

#[test]
fn mid_turn_edit_persists_pending_tail_and_keeps_tail() {
    let mut env = Env::standard();
    env.meta.cache_anchors = vec![1, 2, 3];
    env.store.items.push(assistant("tool result"));
    env.external_write(&[user("a"), user("B"), user("c")]);

    let EditOutcome::Adopted {
        old_items,
        new_items,
        first_changed_idx,
        tail_kept,
        ..
    } = adopted(env.load("mid-turn"))
    else {
        unreachable!()
    };
    assert_eq!(old_items, vec![user("a"), user("b"), user("c")]);
    assert_eq!(new_items, vec![user("a"), user("B"), user("c")]);
    assert_eq!(first_changed_idx, 1);
    assert_eq!(tail_kept, 1);
    assert_eq!(env.tail_file(), vec![assistant("tool result")]);
    assert_eq!(
        env.store.items,
        vec![user("a"), user("B"), user("c"), assistant("tool result")]
    );
    assert!(env.meta.transcript_edit_pending);
    assert!(!env.meta.rollback_tried_with_tail);
    assert_eq!(env.meta.transcript_edits, 1);

    env.commit(true).unwrap();
    // The edit is unaccepted, so last_good still holds the original transcript.
    assert_eq!(env.last_good(), vec![user("a"), user("b"), user("c")]);
    assert_eq!(read_items(&env.store.path).len(), 4);
    assert!(env.disk_meta().transcript_edit_pending);
}

#[test]
fn between_turn_edit_writes_empty_tail_file() {
    let mut env = Env::standard();
    env.external_write(&[user("a")]);
    let EditOutcome::Adopted { tail_kept, .. } = adopted(env.load("between turns")) else {
        unreachable!()
    };
    assert_eq!(tail_kept, 0);
    assert_eq!(env.tail_file(), Vec::<Value>::new());
    assert!(env.store.pending_tail_path.exists());
}

#[test]
fn second_edit_and_queued_user_message_append_to_pending_tail() {
    let mut env = Env::standard();
    env.meta.cache_anchors = vec![1, 2, 3];
    env.store.items.push(assistant("t1"));
    env.external_write(&[user("a"), user("B"), user("c")]);
    adopted(env.load("mid-turn"));
    let prev = env.meta.prev_cache_anchors.clone();
    assert_eq!(prev, vec![1, 2, 3]);
    assert_eq!(env.meta.cache_anchors, vec![1]);

    // Second edit before the API call, with new unsaved output.
    env.store.items.push(assistant("t2"));
    env.external_write(&[user("a"), user("B"), user("C")]);
    adopted(env.load("mid-turn"));
    assert_eq!(env.tail_file(), vec![assistant("t1"), assistant("t2")]);
    // The pre-edit snapshot survives consecutive unconfirmed edits.
    assert_eq!(env.meta.prev_cache_anchors, prev);
    assert_eq!(env.meta.transcript_edits, 2);

    // A second edit with no new output leaves the tail alone.
    env.external_write(&[user("a"), user("X"), user("C")]);
    adopted(env.load("between turns"));
    assert_eq!(env.tail_file(), vec![assistant("t1"), assistant("t2")]);

    // A queued user message survives too.
    let queued = user("queued");
    env.store.append_pending_tail(&queued).unwrap();
    assert_eq!(
        env.tail_file(),
        vec![assistant("t1"), assistant("t2"), user("queued")]
    );
}

#[test]
fn edit_before_commit_does_not_lose_tail_on_second_edit() {
    // Second edit lands before the first adoption was saved: saved_len tracks the disk file.
    let mut env = Env::standard();
    env.store.items.push(assistant("t1"));
    env.external_write(&[user("a"), user("B"), user("c")]);
    adopted(env.load("mid-turn"));
    env.external_write(&[user("a"), user("B"), user("D")]);
    adopted(env.load("mid-turn"));
    assert_eq!(env.tail_file(), vec![assistant("t1")]);
    assert_eq!(
        env.store.items,
        vec![user("a"), user("B"), user("D"), assistant("t1")]
    );
}

#[test]
fn earlier_edit_prunes_anchors_in_item_coordinates() {
    let items: Vec<Value> = (0..6).map(|i| user(&format!("m{i}"))).collect();
    for (changed, expected) in [
        (0usize, vec![]),
        (2, vec![1]),
        (3, vec![1, 3]),
        (5, vec![1, 3, 5]),
    ] {
        let mut env = Env::new(items.clone(), vec![1, 3, 5, 6]);
        let mut edited = items.clone();
        edited[changed] = user("EDIT");
        env.external_write(&edited);
        let EditOutcome::Adopted {
            first_changed_idx, ..
        } = adopted(env.load("between turns"))
        else {
            unreachable!()
        };
        assert_eq!(first_changed_idx, changed);
        assert_eq!(env.meta.cache_anchors, expected, "edit at {changed}");
        assert_eq!(env.meta.prev_cache_anchors, vec![1, 3, 5, 6]);
    }
}

#[test]
fn truncating_and_appending_edits_report_first_changed_idx() {
    let mut env = Env::standard();
    env.external_write(&[user("a")]);
    let EditOutcome::Adopted {
        first_changed_idx, ..
    } = adopted(env.load("between turns"))
    else {
        unreachable!()
    };
    assert_eq!(first_changed_idx, 1);
    assert_eq!(env.meta.cache_anchors, vec![1]);

    let mut env = Env::standard();
    env.external_write(&[user("a"), user("b"), user("c"), user("d")]);
    let EditOutcome::Adopted {
        first_changed_idx, ..
    } = adopted(env.load("between turns"))
    else {
        unreachable!()
    };
    assert_eq!(first_changed_idx, 3);
    assert_eq!(env.meta.cache_anchors, vec![1, 2, 3]);
}

#[test]
fn grew_context_uses_tokens_then_bytes() {
    // Token estimates available: scaled by image-stripped length, plus 1500 per image.
    let mut env = Env::standard();
    env.store.context_est = Some(10_000);
    env.external_write(&[user("a"), user(&"x".repeat(4000)), user("c")]);
    let EditOutcome::Adopted {
        grew_context,
        tokens_before,
        tokens_after_est,
        ..
    } = adopted(env.load("between turns"))
    else {
        unreachable!()
    };
    assert!(grew_context);
    assert_eq!(tokens_before, Some(10_000));
    assert!(tokens_after_est.unwrap() > 10_000);
    assert!(env.meta.edit_grew_context);

    let mut env = Env::standard();
    env.store.context_est = Some(10_000);
    env.external_write(&[user("a")]);
    let EditOutcome::Adopted {
        grew_context,
        tokens_after_est,
        ..
    } = adopted(env.load("between turns"))
    else {
        unreachable!()
    };
    assert!(!grew_context);
    assert!(tokens_after_est.unwrap() < 10_000);
    assert!(!env.meta.edit_grew_context);

    // No token estimate: fall back to serialized bytes.
    let mut env = Env::standard();
    env.external_write(&[
        user("a"),
        user("b"),
        user("c"),
        user("a much longer message"),
    ]);
    let EditOutcome::Adopted {
        grew_context,
        tokens_before,
        ..
    } = adopted(env.load("between turns"))
    else {
        unreachable!()
    };
    assert_eq!(tokens_before, None);
    assert!(grew_context);

    let mut env = Env::standard();
    env.external_write(&[user("a")]);
    let EditOutcome::Adopted { grew_context, .. } = adopted(env.load("between turns")) else {
        unreachable!()
    };
    assert!(!grew_context);
}

#[test]
fn estimate_tokens_strips_image_payloads_and_counts_images() {
    let mut env = Env::standard();
    let base = env.store.estimate_tokens();
    let big = "A".repeat(100_000);
    env.store.items.push(json!({
        "type": "image",
        "path": "x.png",
        "source": {"type": "base64", "data": big},
    }));
    let with_image = env.store.estimate_tokens();
    assert!(with_image >= base + 1500);
    assert!(with_image < base + 1500 + 100, "payload must not count");
}

// ---------------------------------------------------------------------------------------
// NoOpReformat and Invalid
// ---------------------------------------------------------------------------------------

#[test]
fn whitespace_or_key_order_reformat_is_a_noop() {
    let mut env = Env::new(
        vec![json!({"role": "user", "content": "a", "z": 1}), user("b")],
        vec![1],
    );
    let sha_before = env.store.transcript_sha.clone();

    // Whitespace only.
    fs::write(
        env.dir().join("transcript.json"),
        "{\"items\":[{\"role\":\"user\",\"content\":\"a\",\"z\":1},{\"role\":\"user\",\"content\":\"b\"}]}",
    )
    .unwrap();
    assert_eq!(env.load("mid-turn"), EditOutcome::NoOpReformat);
    assert_ne!(env.store.transcript_sha, sha_before);
    assert_eq!(env.load("mid-turn"), EditOutcome::Unchanged);

    // Key order and bare array form.
    fs::write(
        env.dir().join("transcript.json"),
        "[{\"z\":1,\"content\":\"a\",\"role\":\"user\"},{\"content\":\"b\",\"role\":\"user\"}]",
    )
    .unwrap();
    assert_eq!(env.load("mid-turn"), EditOutcome::NoOpReformat);

    assert!(!env.meta.transcript_edit_pending);
    assert_eq!(env.meta.transcript_edits, 0);
    assert_eq!(env.meta.cache_anchors, vec![1]);
    assert!(!env.store.pending_tail_path.exists());
}

#[test]
fn invalid_json_warns_once() {
    for bad in [
        "{not json".to_string(),
        "{\"items\": 5}".to_string(),
        "[1, 2]".to_string(),
        "{\"items\": [{\"role\": \"user\"}, \"str\"]}".to_string(),
        "\"scalar\"".to_string(),
    ] {
        let mut env = Env::standard();
        fs::write(env.dir().join("transcript.json"), &bad).unwrap();
        let EditOutcome::Invalid { error } = env.load("mid-turn") else {
            panic!("{bad} should be invalid");
        };
        assert!(!error.is_empty());
        assert_eq!(env.load("mid-turn"), EditOutcome::Unchanged, "{bad}");
        assert_eq!(env.store.items.len(), 3);
        assert!(!env.meta.transcript_edit_pending);
        assert!(!env.store.pending_tail_path.exists());
        // The next save overwrites the broken file.
        env.commit(true).unwrap();
        assert_eq!(read_items(&env.store.path).len(), 3);
    }
}

// ---------------------------------------------------------------------------------------
// Images
// ---------------------------------------------------------------------------------------

#[test]
fn adopted_edit_snapshots_images_and_classifies_views() {
    let mut env = Env::standard();
    fs::write(env.dir().join("shot.png"), png(640, 480)).unwrap();
    let mut edited = vec![user("a"), user("b"), user("c")];
    edited.push(json!({"role": "user", "content": [
        {"type": "text", "text": "here is the screenshot"},
        {"type": "image", "path": "shot.png"},
    ]}));
    env.external_write(&edited);
    let EditOutcome::Adopted {
        images_before,
        images_after,
        viewed,
        new_items,
        ..
    } = adopted(env.load("mid-turn"))
    else {
        unreachable!()
    };
    assert_eq!((images_before, images_after), (0, 1));
    let snapshot = &new_items[3]["content"][1]["snapshot"];
    assert_eq!(snapshot["path"], "shot.png");
    assert_eq!(snapshot["sha256"].as_str().unwrap().len(), 64);
    let viewed = viewed.expect("image view");
    assert_eq!(viewed.len(), 1);
    assert_eq!(viewed[0].path, "shot.png");
    assert_eq!((viewed[0].width, viewed[0].height), (Some(640), Some(480)));
    assert_eq!(viewed[0].mime.as_deref(), Some("image/png"));
    assert_eq!(viewed[0].bytes, Some(png(640, 480).len()));
    assert!(
        fs::read_dir(&env.store.images_dir).unwrap().count() >= 1,
        "snapshot stored"
    );

    // "between turns" skips the classifier.
    let mut env = Env::standard();
    fs::write(env.dir().join("shot.png"), png(2, 3)).unwrap();
    edited[3] = json!({"type": "image", "path": "shot.png"});
    env.external_write(&edited);
    let EditOutcome::Adopted { viewed, .. } = adopted(env.load("between turns")) else {
        unreachable!()
    };
    assert_eq!(viewed, None);
}

#[test]
fn text_rewrites_and_long_labels_are_not_views() {
    let mut env = Env::standard();
    fs::write(env.dir().join("shot.png"), png(2, 3)).unwrap();
    // Text changed: not a view.
    env.external_write(&[
        user("a"),
        user("CHANGED"),
        user("c"),
        json!({"type": "image", "path": "shot.png"}),
    ]);
    let EditOutcome::Adopted { viewed, .. } = adopted(env.load("mid-turn")) else {
        unreachable!()
    };
    assert_eq!(viewed, None);

    // More than 400 characters of added label text: not a view.
    let mut env = Env::standard();
    fs::write(env.dir().join("shot.png"), png(2, 3)).unwrap();
    env.external_write(&[
        user("a"),
        user("b"),
        user("c"),
        user(&"l".repeat(401)),
        json!({"type": "image", "path": "shot.png"}),
    ]);
    let EditOutcome::Adopted { viewed, .. } = adopted(env.load("mid-turn")) else {
        unreachable!()
    };
    assert_eq!(viewed, None);

    // No image added: not a view.
    let mut env = Env::standard();
    env.external_write(&[user("a"), user("b"), user("c"), user("d")]);
    let EditOutcome::Adopted { viewed, .. } = adopted(env.load("mid-turn")) else {
        unreachable!()
    };
    assert_eq!(viewed, None);
}

// ---------------------------------------------------------------------------------------
// Rollback
// ---------------------------------------------------------------------------------------

#[test]
fn stage1_restores_last_good_plus_tail_and_anchors_then_stage2_falls_back() {
    let mut env = Env::standard();
    env.meta.cache_anchors = vec![1, 2, 3];
    env.store.items.push(assistant("t1"));
    env.external_write(&[user("a"), user("B"), user("c")]);
    adopted(env.load("mid-turn"));
    let queued = user("queued");
    env.store.append_pending_tail(&queued).unwrap();
    env.commit(true).unwrap();
    assert_eq!(env.meta.cache_anchors, vec![1]);

    // Stage 1.
    assert!(env.store.rollback_pending(&mut env.meta).unwrap());
    assert_eq!(
        env.store.items,
        vec![
            user("a"),
            user("b"),
            user("c"),
            assistant("t1"),
            user("queued")
        ]
    );
    assert_eq!(env.meta.cache_anchors, vec![1, 2, 3]);
    assert!(env.meta.transcript_edit_pending);
    assert!(env.meta.rollback_tried_with_tail);
    assert!(env.store.pending_tail_path.exists());
    env.commit(false).unwrap();
    assert_eq!(read_items(&env.store.path).len(), 5);
    assert_eq!(env.last_good().len(), 3, "stage 1 never promotes");

    // Stage 2.
    assert!(!env.store.rollback_pending(&mut env.meta).unwrap());
    assert_eq!(env.store.items, vec![user("a"), user("b"), user("c")]);
    assert_eq!(env.meta.cache_anchors, vec![1, 2, 3]);
    assert!(!env.meta.transcript_edit_pending);
    assert!(!env.meta.edit_grew_context);
    assert!(!env.meta.rollback_tried_with_tail);
    assert!(env.meta.prev_cache_anchors.is_empty());
    assert!(!env.store.pending_tail_path.exists());
    env.commit(false).unwrap();
    assert_eq!(read_items(&env.store.path), env.last_good());
}

#[test]
fn between_turn_edit_goes_straight_to_stage2() {
    let mut env = Env::standard();
    env.external_write(&[user("a"), user("X")]);
    adopted(env.load("between turns"));
    env.commit(true).unwrap();
    assert!(!env.store.rollback_pending(&mut env.meta).unwrap());
    assert_eq!(env.store.items, vec![user("a"), user("b"), user("c")]);
    assert!(!env.meta.transcript_edit_pending);
}

#[test]
fn confirm_accepted_clears_state_and_tail() {
    let mut env = Env::standard();
    env.store.items.push(assistant("t1"));
    env.external_write(&[user("a"), user("B"), user("c")]);
    adopted(env.load("mid-turn"));
    env.meta.rollback_tried_with_tail = true;
    env.commit(true).unwrap();

    env.accept().unwrap();
    assert!(!env.meta.transcript_edit_pending);
    assert!(!env.meta.edit_grew_context);
    assert!(!env.meta.rollback_tried_with_tail);
    assert!(env.meta.prev_cache_anchors.is_empty());
    assert!(!env.disk_meta().transcript_edit_pending);
    assert_eq!(env.last_good().len(), 4, "accepted edit is promoted");
    assert!(!env.store.pending_tail_path.exists());
}

// ---------------------------------------------------------------------------------------
// start() recovery rule
// ---------------------------------------------------------------------------------------

fn restart(env: &Env) -> (TranscriptStore, Meta) {
    (TranscriptStore::new(env.dir()), env.disk_meta())
}

#[test]
fn start_treats_unknown_valid_transcript_as_pending_edit() {
    let env = Env::standard();
    // The model edited transcript.json and the process died before any bookkeeping.
    env.store.write_inflight(&[assistant("call")]).unwrap();
    env.external_write(&[user("a"), user("EDIT")]);
    let (mut store, mut meta) = restart(&env);
    assert_eq!(meta.cache_anchors, vec![1, 2, 3]);

    let outcome = recover(&mut store, &mut meta, env.dir());
    assert_eq!(outcome, StartRecovery::PendingEdit);
    assert!(meta.transcript_edit_pending);
    assert_eq!(meta.prev_cache_anchors, vec![1, 2, 3]);
    assert!(meta.cache_anchors.is_empty());
    assert!(!meta.rollback_tried_with_tail);
    // The in-flight call is merged into the tail and replayed into the live transcript.
    assert_eq!(
        store.items,
        vec![user("a"), user("EDIT"), assistant("call")]
    );
    assert_eq!(meta.transcript_sha, store.transcript_sha);
    assert_eq!(store.read_pending_tail().unwrap(), vec![assistant("call")]);
    // Recovery saved the merged items before removing inflight.json.
    assert!(!store.inflight_path.exists());
    assert_eq!(env.disk_meta().transcript_sha, store.transcript_sha);
    assert_eq!(read_items(&store.path).len(), 3);
    assert_eq!(read_items(&store.last_good_path).len(), 3);

    // Stage 1 now brings back last_good + the in-flight call.
    assert!(store.rollback_pending(&mut meta).unwrap());
    assert_eq!(
        store.items,
        vec![user("a"), user("b"), user("c"), assistant("call")]
    );
    assert_eq!(meta.cache_anchors, vec![1, 2, 3]);
}

#[test]
fn start_keeps_first_prev_anchors_when_already_pending() {
    let mut env = Env::standard();
    env.external_write(&[user("a"), user("EDIT")]);
    env.load("between turns");
    env.commit(true).unwrap();
    // Crash after a second edit landed but before bookkeeping.
    env.external_write(&[user("a"), user("EDIT2")]);
    let (mut store, mut meta) = restart(&env);
    assert_eq!(
        recover(&mut store, &mut meta, env.dir()),
        StartRecovery::PendingEdit
    );
    assert_eq!(meta.prev_cache_anchors, vec![1, 2, 3]);
}

#[test]
fn start_detects_crash_after_last_good_promotion() {
    let mut env = Env::standard();
    let mut stale = env.disk_meta();
    env.store.items.push(user("d"));
    env.commit(true).unwrap();
    // meta.json never made it to disk.
    stale.transcript_edit_pending = false;
    fs::write(env.meta_path(), serde_json::to_vec(&stale).unwrap()).unwrap();
    let (mut store, mut meta) = restart(&env);
    assert_eq!(
        recover(&mut store, &mut meta, env.dir()),
        StartRecovery::CommittedLastGood
    );
    assert!(!meta.transcript_edit_pending);
    assert_eq!(meta.transcript_sha, store.transcript_sha);
    assert_eq!(store.items.len(), 4);
}

#[test]
fn start_restores_last_good_for_corrupt_or_missing_transcript() {
    for corrupt in [true, false] {
        let mut env = Env::standard();
        env.external_write(&[user("a"), user("EDIT")]);
        env.load("between turns");
        env.commit(true).unwrap();
        let path = env.dir().join("transcript.json");
        if corrupt {
            fs::write(&path, "{truncated").unwrap();
        } else {
            fs::remove_file(&path).unwrap();
        }
        let (mut store, mut meta) = restart(&env);
        assert_eq!(
            recover(&mut store, &mut meta, env.dir()),
            StartRecovery::RestoredLastGood
        );
        assert!(!meta.transcript_edit_pending);
        assert!(!store.pending_tail_path.exists());
        assert_eq!(store.items, vec![user("a"), user("b"), user("c")]);
        assert_eq!(read_items(&path), store.items);
        assert_eq!(meta.transcript_sha, store.transcript_sha);
    }
}

#[test]
fn start_is_consistent_when_nothing_changed() {
    let env = Env::standard();
    let (mut store, mut meta) = restart(&env);
    assert_eq!(
        recover(&mut store, &mut meta, env.dir()),
        StartRecovery::Consistent
    );
    assert_eq!(store.items.len(), 3);
    assert_eq!(store.saved_len, 3);
}

#[test]
fn start_does_not_flag_reformatted_accepted_transcript() {
    let env = Env::standard();
    env.external_write(&[user("a"), user("b"), user("c")]);
    let (mut store, mut meta) = restart(&env);
    // Same content as the committed file, so meta.json still describes it.
    assert_eq!(
        recover(&mut store, &mut meta, env.dir()),
        StartRecovery::Consistent
    );
    assert!(!meta.transcript_edit_pending);
}

// ---------------------------------------------------------------------------------------
// Crash injection between atomic renames
// ---------------------------------------------------------------------------------------

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Scenario {
    CleanTurn,
    MidTurnEdit,
    BetweenTurnEdit,
    EditWhilePending,
}

fn base_items() -> Vec<Value> {
    vec![user("a"), user("b"), user("c")]
}

/// Runs one turn's persistence for `scenario`; every error is an injected crash.
fn run_scenario(env: &mut Env, scenario: Scenario) -> Result<(), SessionError> {
    match scenario {
        Scenario::CleanTurn => {
            env.store.write_inflight(&[assistant("call")])?;
            env.store.items.push(assistant("call"));
            env.store.items.push(user("result"));
            env.commit(true)
        }
        Scenario::MidTurnEdit => {
            env.store.write_inflight(&[assistant("call")])?;
            env.store.items.push(assistant("call"));
            env.store.items.push(user("result"));
            env.external_write(&[user("a"), user("EDIT"), user("c")]);
            env.try_load("mid-turn")?;
            env.commit(true)
        }
        Scenario::BetweenTurnEdit => {
            env.external_write(&[user("a"), user("EDIT")]);
            env.try_load("between turns")?;
            env.commit(true)
        }
        Scenario::EditWhilePending => {
            env.store.write_inflight(&[assistant("call2")])?;
            env.store.items.push(assistant("call2"));
            env.store.items.push(user("result2"));
            env.external_write(&[user("a"), user("EDIT"), user("EDIT2")]);
            env.try_load("mid-turn")?;
            env.commit(true)
        }
    }
}

fn setup_scenario(scenario: Scenario) -> Env {
    let mut env = Env::new(base_items(), vec![1, 2, 3]);
    if scenario == Scenario::EditWhilePending {
        env.store.items.push(assistant("t1"));
        env.external_write(&[user("a"), user("EDIT"), user("c")]);
        env.load("mid-turn");
        env.commit(true).unwrap();
    }
    env
}

fn install_hook(env: &mut Env, crash_at: Option<usize>) -> Arc<Mutex<Vec<CrashPoint>>> {
    let counter = Arc::new(AtomicUsize::new(0));
    let log = Arc::new(Mutex::new(Vec::new()));
    let log2 = Arc::clone(&log);
    env.store.set_crash_hook(move |point| {
        log2.lock().unwrap().push(point);
        counter.fetch_add(1, Ordering::SeqCst) == crash_at.unwrap_or(usize::MAX)
    });
    log
}

#[test]
fn crashes_between_every_pair_of_renames_never_truncate_or_promote() {
    for scenario in [
        Scenario::CleanTurn,
        Scenario::MidTurnEdit,
        Scenario::BetweenTurnEdit,
        Scenario::EditWhilePending,
    ] {
        // Dry run: count the checkpoints and record which renames the turn performs.
        let mut dry = setup_scenario(scenario);
        let log = install_hook(&mut dry, None);
        run_scenario(&mut dry, scenario).unwrap();
        let points = log.lock().unwrap().clone();
        for needed in [CrashPoint::Meta, CrashPoint::Transcript] {
            assert!(
                points.contains(&needed),
                "{scenario:?} never hits {needed:?}"
            );
        }
        if scenario == Scenario::CleanTurn {
            assert!(points.contains(&CrashPoint::LastGood));
        }
        if scenario == Scenario::MidTurnEdit {
            assert!(points.contains(&CrashPoint::Inflight));
            assert!(points.contains(&CrashPoint::PendingTail));
        }

        for k in 0..points.len() {
            let mut env = setup_scenario(scenario);
            let before_last_good = env.last_good();
            let log = install_hook(&mut env, Some(k));
            let err = run_scenario(&mut env, scenario).expect_err("hook must crash");
            assert!(err.to_string().contains("injected crash"), "{err}");
            let crashed_at = *log.lock().unwrap().last().unwrap();
            let label = format!("{scenario:?} crash #{k} after {crashed_at:?}");
            let editing = scenario != Scenario::CleanTurn;

            // Before recovery: last_good parses and is never an unaccepted edit.
            let last_good = env.last_good();
            if editing {
                assert_eq!(last_good, before_last_good, "{label}");
            } else {
                assert!(
                    last_good == before_last_good
                        || last_good
                            == [base_items(), vec![assistant("call"), user("result")]].concat(),
                    "{label}"
                );
            }
            // An adopted edit must be marked pending in meta.json before transcript.json
            // (or last_good) is written.
            if editing && matches!(crashed_at, CrashPoint::Transcript | CrashPoint::LastGood) {
                assert!(
                    env.disk_meta().transcript_edit_pending,
                    "{label}: transcript.json written before meta.json marked it pending"
                );
            }

            // After recovery, which saves what it recovered.
            let inflight = env.store.read_inflight().unwrap().unwrap_or_default();
            let (mut store, mut meta) = restart(&env);
            recover(&mut store, &mut meta, env.dir());
            assert_eq!(read_items(&store.last_good_path), last_good, "{label}");
            let tr = read_items(&store.path);
            assert_eq!(tr, store.items, "{label}");
            assert!(!store.inflight_path.exists(), "{label}");
            // StartedCallsVisibleAfterRestart, and Stage 1 can reach them while pending.
            for call in &inflight {
                assert!(tr.contains(call), "{label}: lost started call");
                if meta.transcript_edit_pending {
                    assert!(store.read_pending_tail().unwrap().contains(call), "{label}");
                }
            }
            if editing {
                let merged = [before_last_good.clone(), inflight.clone()].concat();
                assert!(
                    tr == before_last_good || tr == merged || meta.transcript_edit_pending,
                    "{label}: unaccepted edit not pending"
                );
                assert!(
                    !(tr.contains(&user("EDIT")) && !meta.transcript_edit_pending),
                    "{label}"
                );
            }
            if meta.transcript_edit_pending && scenario == Scenario::MidTurnEdit {
                // Stage 1 must still reach the turn's side effects when they were recorded.
                if matches!(
                    crashed_at,
                    CrashPoint::PendingTail | CrashPoint::Meta | CrashPoint::Transcript
                ) {
                    let tail = store.read_pending_tail().unwrap();
                    assert!(tail.contains(&user("result")), "{label}: tail {tail:?}");
                    assert!(store.items.contains(&user("result")), "{label}");
                }
            }
            // Recovery is idempotent.
            let (mut store2, mut meta2) = (TranscriptStore::new(env.dir()), meta.clone());
            recover(&mut store2, &mut meta2, env.dir());
            assert_eq!(
                meta2.transcript_edit_pending, meta.transcript_edit_pending,
                "{label}"
            );
            assert_eq!(store2.items, store.items, "{label}");
            assert_eq!(
                store2.read_pending_tail().unwrap(),
                store.read_pending_tail().unwrap(),
                "{label}"
            );
        }
    }
}

#[test]
fn crash_after_pending_tail_with_inflight_dedupes_the_call() {
    let mut env = setup_scenario(Scenario::MidTurnEdit);
    let _log = install_hook(&mut env, Some(1)); // Inflight, then PendingTail.
    run_scenario(&mut env, Scenario::MidTurnEdit).unwrap_err();
    let (mut store, mut meta) = restart(&env);
    assert_eq!(
        recover(&mut store, &mut meta, env.dir()),
        StartRecovery::PendingEdit
    );
    let tail = store.read_pending_tail().unwrap();
    assert_eq!(tail, vec![assistant("call"), user("result")]);
}

// ---------------------------------------------------------------------------------------
// Model-based state machine (TranscriptLifecycle.tla invariants on real files)
// ---------------------------------------------------------------------------------------

#[derive(Clone, Debug)]
enum Mutation {
    Identity,
    Replace(usize, u8),
    DropLast(usize),
    Append(u8),
}

#[derive(Clone, Debug)]
enum Op {
    Turn(u8),
    Edit {
        m: Mutation,
        tail: Vec<u8>,
        bare: bool,
    },
    Reformat,
    Corrupt(u8),
    Queued(u8),
    Rollback,
    Accept,
    Restart {
        inflight: bool,
    },
    CrashEdit {
        m: Mutation,
        tail: Vec<u8>,
        at: usize,
    },
}

fn letter(t: u8) -> &'static str {
    ["a", "b", "c"][usize::from(t) % 3]
}

fn mutate(base: &[Value], m: &Mutation) -> Vec<Value> {
    let mut out = base.to_vec();
    match m {
        Mutation::Identity => {}
        Mutation::Replace(i, t) => {
            if !out.is_empty() {
                let idx = i % out.len();
                out[idx] = user(letter(*t));
            }
        }
        Mutation::DropLast(n) => out.truncate(out.len().saturating_sub(*n)),
        Mutation::Append(t) => out.push(user(letter(*t))),
    }
    out
}

fn first_diff(a: &[Value], b: &[Value]) -> usize {
    a.iter()
        .zip(b)
        .position(|(x, y)| x != y)
        .unwrap_or(a.len().min(b.len()))
}

fn mutation_strategy() -> impl Strategy<Value = Mutation> {
    prop_oneof![
        Just(Mutation::Identity),
        (0..6usize, 0..3u8).prop_map(|(i, t)| Mutation::Replace(i, t)),
        (1..3usize).prop_map(Mutation::DropLast),
        (0..3u8).prop_map(Mutation::Append),
    ]
}

fn op_strategy() -> impl Strategy<Value = Op> {
    prop_oneof![
        3 => (0..3u8).prop_map(Op::Turn),
        5 => (mutation_strategy(), prop::collection::vec(0..3u8, 0..3), any::<bool>())
            .prop_map(|(m, tail, bare)| Op::Edit { m, tail, bare }),
        1 => Just(Op::Reformat),
        1 => (0..3u8).prop_map(Op::Corrupt),
        2 => (0..3u8).prop_map(Op::Queued),
        3 => Just(Op::Rollback),
        2 => Just(Op::Accept),
        2 => any::<bool>().prop_map(|inflight| Op::Restart { inflight }),
        3 => (mutation_strategy(), prop::collection::vec(0..3u8, 0..3), 0..9usize)
            .prop_map(|(m, tail, at)| Op::CrashEdit { m, tail, at }),
    ]
}

#[derive(Clone, Debug)]
struct Model {
    items: Vec<Value>,
    last_good: Vec<Value>,
    accepted: Vec<Vec<Value>>,
    pending: bool,
    tried: bool,
    tail: Vec<Value>,
    anchors: Vec<usize>,
    prev: Vec<usize>,
    corrupt_disk: bool,
    /// `transcript.json` holds the saved items in another layout, so its SHA no longer
    /// matches `meta.transcript_sha`.
    reformatted: bool,
}

impl Model {
    fn new(items: Vec<Value>, anchors: Vec<usize>) -> Self {
        Self {
            last_good: items.clone(),
            accepted: vec![items.clone()],
            items,
            pending: false,
            tried: false,
            tail: Vec::new(),
            anchors,
            prev: Vec::new(),
            corrupt_disk: false,
            reformatted: false,
        }
    }

    fn accept_current(&mut self) {
        self.last_good = self.items.clone();
        if !self.accepted.contains(&self.items) {
            self.accepted.push(self.items.clone());
        }
    }

    fn push_anchor(&mut self) {
        let len = self.items.len();
        if len > 0 && self.anchors.last() != Some(&len) {
            self.anchors.push(len);
        }
    }

    /// The store just saved: `transcript.json` holds `items` in canonical form.
    fn saved(&mut self) {
        self.corrupt_disk = false;
        self.reformatted = false;
    }

    fn clear_pending(&mut self) {
        self.pending = false;
        self.tried = false;
        self.tail.clear();
        self.prev.clear();
    }
}

fn tail_items(tail: &[u8]) -> Vec<Value> {
    tail.iter().map(|t| assistant(letter(*t))).collect()
}

fn write_external(env: &Env, items: &[Value], bare: bool) {
    let doc = if bare {
        Value::Array(items.to_vec())
    } else {
        json!({ "items": items })
    };
    fs::write(
        env.dir().join("transcript.json"),
        serde_json::to_vec(&doc).unwrap(),
    )
    .unwrap();
}

/// Invariants of `TranscriptLifecycle.tla` plus model equality, checked after every step.
fn check(env: &Env, model: &Model, label: &str) {
    let disk_meta = env.disk_meta();
    let raw = fs::read(env.dir().join("transcript.json")).unwrap();

    // LastGoodAlwaysAccepted: last_good always parses and never holds an unaccepted edit.
    let last_good = env.last_good();
    assert!(
        model.accepted.contains(&last_good),
        "{label}: last_good {last_good:?} was never accepted"
    );
    assert_eq!(last_good, model.last_good, "{label}: last_good");

    // Memory, meta.json, and the transcript agree with the model.
    assert_eq!(env.store.items, model.items, "{label}: items");
    assert_eq!(env.store.transcript_sha, sha256_hex(&raw), "{label}: sha");
    assert_eq!(
        disk_meta.transcript_edit_pending, model.pending,
        "{label}: pending"
    );
    assert_eq!(
        env.meta.transcript_edit_pending, model.pending,
        "{label}: mem pending"
    );
    assert_eq!(
        disk_meta.rollback_tried_with_tail, model.tried,
        "{label}: tried"
    );
    assert_eq!(disk_meta.cache_anchors, model.anchors, "{label}: anchors");
    assert_eq!(
        disk_meta.prev_cache_anchors, model.prev,
        "{label}: prev anchors"
    );
    assert_eq!(env.tail_file(), model.tail, "{label}: pending_tail");

    // CleanTerminalState: no pending state without an edit.
    if !model.pending {
        assert!(!env.store.pending_tail_path.exists(), "{label}: stray tail");
        assert!(
            !disk_meta.edit_grew_context && !disk_meta.rollback_tried_with_tail,
            "{label}"
        );
        assert!(disk_meta.prev_cache_anchors.is_empty(), "{label}");
    }
    // An unaccepted transcript is always pending.
    if !model.corrupt_disk {
        let disk_items = read_items(&env.dir().join("transcript.json"));
        assert_eq!(disk_items, env.store.items, "{label}: disk items");
        assert!(
            disk_items == last_good || model.pending,
            "{label}: unaccepted transcript with transcript_edit_pending = false"
        );
    }
    // AnchorsConsistent: a pending, untried edit prunes anchors beyond what it kept.
    if model.pending && !model.tried {
        assert!(
            model.anchors.iter().all(|a| *a <= model.items.len()),
            "{label}: anchor past transcript"
        );
    }
}

fn apply_edit(env: &mut Env, model: &mut Model, m: &Mutation, tail: &[u8], bare: bool) {
    let base = env.store.items.clone();
    let tail = tail_items(tail);
    env.store.items.extend(tail.clone());
    let mutated = mutate(&base, m);
    write_external(env, &mutated, bare);
    let when = if tail.is_empty() {
        "between turns"
    } else {
        "mid-turn"
    };
    let outcome = env.load(when);
    if mutated == base {
        assert!(
            matches!(outcome, EditOutcome::NoOpReformat | EditOutcome::Unchanged),
            "{outcome:?}"
        );
        model.items = [base, tail.clone()].concat();
        if model.pending {
            // Turn output saved while an edit is pending joins the tail.
            model.tail.extend(tail);
        } else {
            model.accept_current();
        }
    } else {
        let EditOutcome::Adopted {
            first_changed_idx,
            tail_kept,
            ..
        } = outcome
        else {
            panic!("expected Adopted, got {outcome:?}");
        };
        let first = first_diff(&base, &mutated);
        assert_eq!(first_changed_idx, first);
        assert_eq!(tail_kept, tail.len());
        if !model.pending {
            model.prev = model.anchors.clone();
        }
        model.anchors.retain(|a| *a <= first);
        if model.pending {
            model.tail.extend(tail.clone());
        } else {
            model.tail = tail.clone();
        }
        model.pending = true;
        model.tried = false;
        model.items = [mutated, tail].concat();
    }
    env.commit(true).unwrap();
    model.saved();
}

/// Restarts the session. Recovery saves its result; when it merged `inflight.json` into a
/// clean session, Phase 4's `start()` then repairs tool pairs and saves with `good = true`
/// (the `StartResume` inflight branch), which this simulates and records as accepted.
fn restart_env(env: &mut Env, model: &mut Model) -> StartRecovery {
    let had_inflight = env.store.inflight_path.exists();
    let mut store = TranscriptStore::new(env.dir());
    let mut meta = env.disk_meta();
    let outcome = recover(&mut store, &mut meta, env.dir());
    env.store = store;
    env.meta = meta;
    if had_inflight && !env.meta.transcript_edit_pending {
        env.commit(true).unwrap();
        if !model.accepted.contains(&env.store.items) {
            model.accepted.push(env.store.items.clone());
        }
    }
    outcome
}

fn resync(env: &Env, model: &mut Model, label: &str) {
    let last_good = env.last_good();
    assert!(
        model.accepted.contains(&last_good),
        "{label}: crash promoted unaccepted last_good {last_good:?}"
    );
    let tr = read_items(&env.dir().join("transcript.json"));
    assert!(env.store.items.starts_with(&tr), "{label}");
    assert!(
        tr == last_good || env.meta.transcript_edit_pending,
        "{label}: unaccepted transcript not pending after recovery"
    );
    model.items = env.store.items.clone();
    model.last_good = last_good;
    model.pending = env.meta.transcript_edit_pending;
    model.tried = env.meta.rollback_tried_with_tail;
    model.tail = env.tail_file();
    model.anchors = env.meta.cache_anchors.clone();
    model.prev = env.meta.prev_cache_anchors.clone();
    model.saved();
    if !model.pending {
        // Recovery may leave a stale tail only when pending.
        assert!(model.tail.is_empty(), "{label}: stale pending_tail");
    }
}

fn step(env: &mut Env, model: &mut Model, op: &Op, label: &str) {
    match op {
        Op::Turn(t) => {
            if model.pending {
                return;
            }
            let item = assistant(letter(*t));
            env.store
                .write_inflight(std::slice::from_ref(&item))
                .unwrap();
            env.store.items.push(item);
            model.items.push(assistant(letter(*t)));
            model.accept_current();
            model.push_anchor();
            env.meta.cache_anchors = model.anchors.clone();
            env.commit(true).unwrap();
            model.saved();
        }
        Op::Edit { m, tail, bare } => apply_edit(env, model, m, tail, *bare),
        Op::Reformat => {
            // Keys reversed: the same items, but neither the raw nor the canonical SHA match.
            let reversed: Vec<Value> = env
                .store
                .items
                .iter()
                .map(|i| match i {
                    Value::Object(o) => Value::Object(
                        o.iter()
                            .rev()
                            .map(|(k, v)| (k.clone(), v.clone()))
                            .collect(),
                    ),
                    other => other.clone(),
                })
                .collect();
            write_external(env, &reversed, false);
            let outcome = env.load("mid-turn");
            assert!(
                matches!(outcome, EditOutcome::NoOpReformat | EditOutcome::Unchanged),
                "{label}: {outcome:?}"
            );
            model.corrupt_disk = false;
            model.reformatted = true;
        }
        Op::Corrupt(t) => {
            fs::write(
                env.dir().join("transcript.json"),
                format!("{{\"items\": [ broken {t}"),
            )
            .unwrap();
            let first = env.load("mid-turn");
            assert!(
                matches!(first, EditOutcome::Invalid { .. } | EditOutcome::Unchanged),
                "{label}: {first:?}"
            );
            assert_eq!(
                env.load("mid-turn"),
                EditOutcome::Unchanged,
                "{label}: warns once"
            );
            model.corrupt_disk = true;
        }
        Op::Queued(t) => {
            if !model.pending {
                return;
            }
            let item = user(&format!("q{}", letter(*t)));
            env.store.append_pending_tail(&item).unwrap();
            model.tail.push(item.clone());
            model.items.push(item);
            env.commit(true).unwrap();
            model.saved();
        }
        Op::Rollback => {
            if !model.pending {
                return;
            }
            let stage1 = !model.tried && !model.tail.is_empty();
            let kept = env.store.rollback_pending(&mut env.meta).unwrap();
            assert_eq!(kept, stage1, "{label}: kept_tail");
            model.anchors = model.prev.clone();
            if stage1 {
                model.items = [model.last_good.clone(), model.tail.clone()].concat();
                model.tried = true;
            } else {
                model.items = model.last_good.clone();
                model.clear_pending();
            }
            env.commit(false).unwrap();
            model.saved();
        }
        Op::Accept => {
            if !model.pending {
                return;
            }
            env.accept().unwrap();
            model.clear_pending();
            model.accept_current();
            model.push_anchor();
            env.meta.cache_anchors = model.anchors.clone();
            env.commit(true).unwrap();
            model.saved();
        }
        Op::Restart { inflight } => {
            let call = assistant("call");
            if *inflight {
                env.store
                    .write_inflight(std::slice::from_ref(&call))
                    .unwrap();
            }
            // Predict the `StartResume` branch from what is on disk.
            let expected = if model.corrupt_disk {
                model.items = model.last_good.clone();
                model.clear_pending();
                StartRecovery::RestoredLastGood
            } else if !model.reformatted {
                StartRecovery::Consistent
            } else if model.items == model.last_good && model.tail.is_empty() {
                model.clear_pending();
                StartRecovery::CommittedLastGood
            } else {
                // A transcript meta.json does not describe is an unaccepted edit; a revert to
                // last_good with an outstanding tail gets the tail back, as Stage 1 would.
                if model.items == model.last_good {
                    let tail = model.tail.clone();
                    model.items.extend(tail);
                }
                if !model.pending {
                    model.prev = model.anchors.clone();
                }
                model.pending = true;
                model.tried = false;
                model.anchors.clear();
                StartRecovery::PendingEdit
            };
            if *inflight {
                // A call `last_good` already holds stays out of the tail.
                if model.pending && !model.tail.contains(&call) && !model.last_good.contains(&call)
                {
                    model.tail.push(call.clone());
                }
                if !model.items.contains(&call) {
                    model.items.push(call);
                }
            }
            let outcome = restart_env(env, model);
            assert_eq!(outcome, expected, "{label}");
            if *inflight && !model.pending {
                model.accept_current();
            }
            model.saved();
        }
        Op::CrashEdit { m, tail, at } => {
            let base = env.store.items.clone();
            let tail_v = tail_items(tail);
            let mutated = mutate(&base, m);
            if mutated == base && !model.pending {
                // A no-op edit on a clean session is a good save: it may reach last_good.
                let candidate = [base, tail_v.clone()].concat();
                if !model.accepted.contains(&candidate) {
                    model.accepted.push(candidate);
                }
            }
            let tail_before = env.tail_file();
            let counter = Arc::new(AtomicUsize::new(0));
            let crash_at = *at;
            env.store
                .set_crash_hook(move |_| counter.fetch_add(1, Ordering::SeqCst) == crash_at);
            let crashed = (|| -> Result<(), SessionError> {
                env.store.write_inflight(&[assistant("call")])?;
                env.store.items.extend(tail_v.clone());
                write_external(env, &mutated, false);
                env.store
                    .load_if_edited(&mut env.meta, env.dir.path(), MAX, "mid-turn")?;
                env.commit(true)
            })()
            .is_err();
            env.store.clear_crash_hook();
            if crashed {
                // Oracle taken from disk before recovery.
                let last_good = env.last_good();
                assert!(
                    model.accepted.contains(&last_good),
                    "{label}: crash promoted unaccepted last_good {last_good:?}"
                );
                let pre_tail = env.tail_file();
                let pre_inflight = env.store.read_inflight().unwrap().unwrap_or_default();
                let raw = fs::read(env.dir().join("transcript.json")).unwrap();
                let disk: Option<Value> = serde_json::from_slice(&raw).ok();
                // A revert to last_good that meta.json does not describe was found by recovery
                // itself (not adopted by the live process), so the tail must come back.
                let reverted = disk.is_some_and(|d| d["items"] == json!(last_good))
                    && sha256_hex(&raw) != env.disk_meta().transcript_sha;
                restart_env(env, model);
                let tail = env.tail_file();
                let live = &env.store.items;
                // Every started call is visible after restart, and in the tail while pending.
                for item in &pre_inflight {
                    assert!(live.contains(item), "{label}: lost started call {item:?}");
                    // A call `last_good` already holds stays out of the tail.
                    if env.meta.transcript_edit_pending && !last_good.contains(item) {
                        assert!(tail.contains(item), "{label}: call not in tail {item:?}");
                    }
                }
                if env.meta.transcript_edit_pending {
                    // Everything durably recorded stays in the tail for Stage 1. What this turn
                    // recorded is back in the live transcript; after a revert to last_good that
                    // recovery found, the whole tail is.
                    let recorded_now = pre_tail
                        .strip_prefix(tail_before.as_slice())
                        .unwrap_or(&pre_tail);
                    for item in &pre_tail {
                        assert!(tail.contains(item), "{label}: lost recorded {item:?}");
                        if reverted {
                            assert!(live.contains(item), "{label}: not replayed {item:?}");
                        }
                    }
                    for item in recorded_now {
                        assert!(live.contains(item), "{label}: not replayed {item:?}");
                    }
                }
            }
            resync(env, model, label);
        }
    }
}

fn run_ops(ops: &[Op]) {
    let mut env = Env::new(base_items(), vec![1, 2, 3]);
    let mut model = Model::new(base_items(), vec![1, 2, 3]);
    check(&env, &model, "initial");
    for (i, op) in ops.iter().enumerate() {
        let label = format!("step {i}: {op:?}");
        step(&mut env, &mut model, op, &label);
        check(&env, &model, &label);
    }
}

proptest! {
    // 32 cases by default; `PROPTEST_CASES` raises it (an explicit `cases` would ignore it).
    #![proptest_config(ProptestConfig {
        cases: std::env::var("PROPTEST_CASES").ok().and_then(|v| v.parse().ok()).unwrap_or(32),
        ..ProptestConfig::default()
    })]

    #[test]
    fn transcript_state_machine_preserves_lifecycle_invariants(
        ops in prop::collection::vec(op_strategy(), 1..20)
    ) {
        run_ops(&ops);
    }
}

#[test]
fn state_machine_smoke_sequences() {
    use Mutation::*;
    use Op::*;
    run_ops(&[
        Edit {
            m: Replace(1, 0),
            tail: vec![1],
            bare: false,
        },
        Edit {
            m: Replace(0, 2),
            tail: vec![2],
            bare: true,
        },
        Queued(1),
        Rollback,
        Rollback,
        Turn(0),
        Edit {
            m: DropLast(2),
            tail: vec![],
            bare: false,
        },
        Restart { inflight: true },
        Accept,
        Corrupt(1),
        Restart { inflight: false },
        CrashEdit {
            m: Replace(0, 1),
            tail: vec![0],
            at: 3,
        },
        Rollback,
        Reformat,
    ]);
}

#[test]
fn grow_then_shrink_while_pending_still_counts_as_grown() {
    let mut env = Env::standard();
    env.store.context_est = Some(10_000);
    env.external_write(&[user("a"), user(&"x".repeat(4000)), user("c")]);
    adopted(env.load("between turns"));
    assert!(env.meta.edit_grew_context);
    env.commit(true).unwrap();

    // The second edit shrinks relative to the first, but still exceeds last_good.
    env.external_write(&[user("a"), user(&"x".repeat(100)), user("c")]);
    let EditOutcome::Adopted { grew_context, .. } = adopted(env.load("between turns")) else {
        unreachable!()
    };
    assert!(grew_context);
    assert!(env.meta.edit_grew_context);
}

#[test]
fn rollback_without_pending_edit_changes_nothing() {
    let mut env = Env::standard();
    env.store.items.push(user("d"));
    env.commit(true).unwrap();
    assert!(!env.store.rollback_pending(&mut env.meta).unwrap());
    assert_eq!(env.store.items.len(), 4);
    assert_eq!(env.meta.cache_anchors, vec![1, 2, 3]);
}

#[test]
fn crashes_while_committing_rollback_or_accept_never_promote_the_edit() {
    for stage2 in [false, true] {
        for accept in [false, true] {
            // Count checkpoints, then crash at each one.
            let mut total = 0;
            for crash_at in 0.. {
                let mut env = Env::standard();
                env.store.items.push(assistant("t1"));
                env.external_write(&[user("a"), user("EDIT"), user("c")]);
                adopted(env.load("mid-turn"));
                env.commit(true).unwrap();
                if stage2 {
                    assert!(env.store.rollback_pending(&mut env.meta).unwrap());
                    env.commit(false).unwrap();
                }
                let before = env.last_good();
                let accepting = env.store.items.clone();
                if !accept {
                    env.store.rollback_pending(&mut env.meta).unwrap();
                }
                let counter = Arc::new(AtomicUsize::new(0));
                let c2 = Arc::clone(&counter);
                env.store
                    .set_crash_hook(move |_| c2.fetch_add(1, Ordering::SeqCst) == crash_at);
                let crashed = if accept {
                    env.accept().is_err()
                } else {
                    env.commit(false).is_err()
                };
                if !crashed {
                    total = crash_at;
                    break;
                }
                let label = format!("stage2={stage2} accept={accept} crash #{crash_at}");
                let last_good = env.last_good();
                assert!(
                    last_good == before || (accept && last_good == accepting),
                    "{label}: last_good {last_good:?}"
                );
                let (mut store, mut meta) = restart(&env);
                recover(&mut store, &mut meta, env.dir());
                let tr = read_items(&store.path);
                assert_eq!(tr, store.items, "{label}");
                // The accepted transcript may be clean before last_good catches up with it.
                assert!(
                    tr == read_items(&store.last_good_path)
                        || meta.transcript_edit_pending
                        || (accept && tr == accepting),
                    "{label}: unaccepted transcript not pending"
                );
                // An interrupted acceptance never leaves the accepted tail both in last_good
                // and pending, where Stage 1 would append it a second time.
                assert!(
                    !(meta.transcript_edit_pending
                        && read_items(&store.last_good_path) == accepting),
                    "{label}: accepted tail still pending"
                );
                if !meta.transcript_edit_pending {
                    assert!(!store.pending_tail_path.exists(), "{label}: stale tail");
                }
            }
            assert!(
                total >= 2,
                "stage2={stage2} accept={accept} hit {total} checkpoints"
            );
        }
    }
}

#[test]
fn queued_message_flushes_unrecorded_output_first() {
    let mut env = Env::standard();
    env.store.items.push(assistant("t1"));
    env.external_write(&[user("a"), user("B"), user("c")]);
    adopted(env.load("mid-turn"));
    env.store.items.push(assistant("t2"));
    env.store.append_pending_tail(&user("q")).unwrap();
    assert_eq!(
        env.tail_file(),
        vec![assistant("t1"), assistant("t2"), user("q")]
    );
    env.external_write(&[user("a"), user("B"), user("D")]);
    adopted(env.load("mid-turn"));
    assert_eq!(
        env.tail_file(),
        vec![assistant("t1"), assistant("t2"), user("q")],
        "no duplicates, nothing lost"
    );
}

#[test]
fn shrinking_below_last_good_clears_growth_flag() {
    let mut env = Env::standard();
    env.external_write(&[user("a"), user(&"x".repeat(4000)), user("c")]);
    adopted(env.load("between turns"));
    assert!(env.meta.edit_grew_context);
    env.commit(true).unwrap();
    env.external_write(&[user("a")]);
    let EditOutcome::Adopted { grew_context, .. } = adopted(env.load("between turns")) else {
        unreachable!()
    };
    assert!(!grew_context);
    assert!(!env.meta.edit_grew_context);
}

#[test]
fn queued_message_recorded_only_in_tail_is_replayed_on_start() {
    let mut env = Env::standard();
    env.store.items.push(assistant("t1"));
    env.external_write(&[user("a"), user("B"), user("c")]);
    adopted(env.load("mid-turn"));
    env.commit(true).unwrap();
    // Crash right after the pending-tail rename, before the transcript was saved.
    env.store.set_crash_hook(|p| p == CrashPoint::PendingTail);
    env.store.append_pending_tail(&user("q")).unwrap_err();
    let (mut store, mut meta) = restart(&env);
    assert_eq!(
        recover(&mut store, &mut meta, env.dir()),
        StartRecovery::Consistent
    );
    assert_eq!(store.items.last(), Some(&user("q")));
    assert_eq!(store.items.iter().filter(|i| **i == user("q")).count(), 1);
}

#[test]
fn crash_during_stage1_commit_does_not_skip_the_tail_retry() {
    let mut env = Env::standard();
    env.store.items.push(assistant("t1"));
    env.external_write(&[user("a"), user("B"), user("c")]);
    adopted(env.load("mid-turn"));
    env.commit(true).unwrap();
    assert!(env.store.rollback_pending(&mut env.meta).unwrap());
    // Crash after meta.json (tried = true) but before the restored transcript is written.
    env.store.set_crash_hook(|p| p == CrashPoint::Meta);
    env.commit(false).unwrap_err();
    assert!(env.disk_meta().rollback_tried_with_tail);

    let (mut store, mut meta) = restart(&env);
    recover(&mut store, &mut meta, env.dir());
    assert!(!meta.rollback_tried_with_tail);
    assert!(
        store.rollback_pending(&mut meta).unwrap(),
        "stage 1 retried"
    );
}

#[test]
fn unsaved_adoption_reformat_keeps_pinned_snapshot() {
    let mut env = Env::standard();
    fs::write(env.dir().join("shot.png"), png(4, 4)).unwrap();
    let edited = vec![user("a"), json!({"type": "image", "path": "shot.png"})];
    env.external_write(&edited);
    let EditOutcome::Adopted { new_items, .. } = adopted(env.load("between turns")) else {
        unreachable!()
    };
    let pinned = new_items[1]["snapshot"].clone();
    // The live file changes and the model reformats before the adoption was saved.
    fs::write(env.dir().join("shot.png"), png(9, 9)).unwrap();
    fs::write(
        env.dir().join("transcript.json"),
        serde_json::to_vec_pretty(&json!({ "items": edited })).unwrap(),
    )
    .unwrap();
    assert_eq!(env.load("between turns"), EditOutcome::NoOpReformat);
    assert_eq!(env.store.items[1]["snapshot"], pinned);
}

#[test]
fn start_snapshots_path_images_added_before_a_crash() {
    let env = Env::standard();
    fs::write(env.dir().join("shot.png"), png(4, 4)).unwrap();
    env.external_write(&[user("a"), json!({"type": "image", "path": "shot.png"})]);
    let (mut store, mut meta) = restart(&env);
    recover(&mut store, &mut meta, env.dir());
    assert_eq!(store.items[1]["snapshot"]["path"], "shot.png");
    assert_eq!(
        store.items[1]["snapshot"]["sha256"].as_str().unwrap().len(),
        64
    );
}

#[test]
fn interrupted_acceptance_with_unchanged_transcript_is_reconciled() {
    let mut env = Env::standard();
    env.store.items.push(assistant("t1"));
    env.external_write(&[user("a"), user("B"), user("c")]);
    adopted(env.load("mid-turn"));
    env.commit(true).unwrap();
    // Accept, then crash right after last_good is promoted. The clean meta.json was
    // written before last_good, so last_good never holds a tail meta.json calls pending.
    env.store.set_crash_hook(|p| p == CrashPoint::LastGood);
    env.accept().unwrap_err();
    assert!(!env.disk_meta().transcript_edit_pending);
    assert_eq!(env.last_good().len(), 4);

    let (mut store, mut meta) = restart(&env);
    recover(&mut store, &mut meta, env.dir());
    assert!(!meta.transcript_edit_pending);
    assert!(!store.pending_tail_path.exists());
    assert!(!store.rollback_pending(&mut meta).unwrap());
    assert_eq!(store.items.len(), 4, "no duplicated tail");
}

#[test]
fn queued_message_equal_to_an_older_one_is_replayed_by_position() {
    let mut env = Env::new(vec![user("q"), user("b")], vec![1]);
    env.store.items.push(assistant("t1"));
    env.external_write(&[user("q"), user("B")]);
    adopted(env.load("mid-turn"));
    env.commit(true).unwrap();
    env.store.items.push(assistant("tool"));
    env.store.set_crash_hook(|p| p == CrashPoint::PendingTail);
    env.store.append_pending_tail(&user("q")).unwrap_err();
    let (mut store, mut meta) = restart(&env);
    recover(&mut store, &mut meta, env.dir());
    // The older "q" at index 0 must not hide the new submission.
    assert_eq!(store.items.last(), Some(&user("q")));
    assert_eq!(store.items.iter().filter(|i| **i == user("q")).count(), 2);
}

#[test]
fn pending_tail_is_replayed_after_external_reversion_to_last_good() {
    let mut env = Env::standard();
    env.store.items.push(assistant("t1"));
    env.external_write(&[user("a"), user("B"), user("c")]);
    adopted(env.load("mid-turn"));
    env.commit(true).unwrap();
    env.external_write(&[user("a"), user("b"), user("c")]);
    let (mut store, mut meta) = restart(&env);
    assert_eq!(
        recover(&mut store, &mut meta, env.dir()),
        StartRecovery::PendingEdit
    );
    assert!(meta.transcript_edit_pending);
    assert_eq!(
        store.items,
        vec![user("a"), user("b"), user("c"), assistant("t1")]
    );
    assert_eq!(read_items(&store.path), store.items);
}

#[test]
fn stage1_marker_is_dropped_when_reformat_precedes_a_crashed_rollback() {
    let mut env = Env::standard();
    env.store.items.push(assistant("t1"));
    env.external_write(&[user("a"), user("B"), user("c")]);
    adopted(env.load("mid-turn"));
    env.commit(true).unwrap();
    // The model reformats the file, then the API rejects the edit.
    fs::write(
        env.dir().join("transcript.json"),
        serde_json::to_vec(&json!({"items": read_items(&env.store.path)})).unwrap(),
    )
    .unwrap();
    assert_eq!(env.load("mid-turn"), EditOutcome::NoOpReformat);
    assert!(env.store.rollback_pending(&mut env.meta).unwrap());
    env.store.set_crash_hook(|p| p == CrashPoint::Meta);
    env.commit(false).unwrap_err();
    let (mut store, mut meta) = restart(&env);
    assert!(meta.rollback_tried_with_tail);
    recover(&mut store, &mut meta, env.dir());
    assert!(!meta.rollback_tried_with_tail);
    assert!(
        store.rollback_pending(&mut meta).unwrap(),
        "stage 1 retried"
    );
}

#[test]
fn accepted_tail_left_behind_is_not_reused_for_a_new_edit() {
    let mut env = Env::standard();
    env.store.items.push(assistant("t1"));
    env.external_write(&[user("a"), user("B"), user("c")]);
    adopted(env.load("mid-turn"));
    env.commit(true).unwrap();
    // Accept and crash right after the clean meta.json (after the pending save's two),
    // before the tail is removed.
    env.store.set_crash_hook(crash_at_nth(CrashPoint::Meta, 3));
    env.accept().unwrap_err();
    assert!(!env.disk_meta().transcript_edit_pending);
    assert!(env.store.pending_tail_path.exists());
    // A new external edit lands before startup.
    env.external_write(&[user("a"), user("B"), user("NEW")]);
    let (mut store, mut meta) = restart(&env);
    assert_eq!(
        recover(&mut store, &mut meta, env.dir()),
        StartRecovery::PendingEdit
    );
    assert!(!meta.rollback_tried_with_tail);
    // last_good was not promoted yet, so the leftover tail still extends it: Stage 1 never
    // appends an entry last_good already holds.
    assert!(!env.last_good().contains(&assistant("t1")));
    assert!(store.rollback_pending(&mut meta).unwrap());
    let t1 = store
        .items
        .iter()
        .filter(|i| **i == assistant("t1"))
        .count();
    assert_eq!(t1, 1, "{:?}", store.items);
}

#[test]
fn failed_adoption_leaves_anchors_untouched() {
    let mut env = Env::standard();
    env.external_write(&[user("a")]);
    env.store.set_crash_hook(|p| p == CrashPoint::PendingTail);
    env.store
        .load_if_edited(&mut env.meta, env.dir.path(), MAX, "between turns")
        .unwrap_err();
    assert_eq!(env.meta.cache_anchors, vec![1, 2, 3]);
    assert!(!env.meta.transcript_edit_pending);
}

#[test]
fn consecutive_edits_compare_tokens_against_the_accepted_baseline() {
    let big = "x".repeat(4000);
    let mut env = Env::new(vec![user("a"), user(&big), user("c")], vec![1]);
    env.store.context_est = Some(1100);
    env.external_write(&[user("A"), user(&big), user("c")]);
    adopted(env.load("between turns"));
    env.commit(true).unwrap();
    // Replacing the long text with an image shrinks the JSON but adds the image charge.
    env.external_write(&[
        user("A"),
        json!({"type": "image", "path": "missing.png"}),
        user("c"),
    ]);
    let EditOutcome::Adopted {
        grew_context,
        tokens_after_est,
        ..
    } = adopted(env.load("between turns"))
    else {
        unreachable!()
    };
    assert!(tokens_after_est.unwrap() > 1100, "{tokens_after_est:?}");
    assert!(grew_context);
}

#[test]
fn snapshot_pins_survive_an_insertion_before_the_image() {
    let mut env = Env::standard();
    fs::write(env.dir().join("shot.png"), png(4, 4)).unwrap();
    let img = json!({"type": "image", "path": "shot.png"});
    env.external_write(&[user("a"), img.clone()]);
    let EditOutcome::Adopted { new_items, .. } = adopted(env.load("between turns")) else {
        unreachable!()
    };
    let pinned = new_items[1]["snapshot"].clone();
    fs::write(env.dir().join("shot.png"), png(9, 9)).unwrap();
    env.external_write(&[user("x"), user("a"), img]);
    adopted(env.load("between turns"));
    assert_eq!(env.store.items[2]["snapshot"], pinned);
}

#[test]
fn removing_a_saved_snapshot_after_recovery_repins_the_image() {
    let env = Env::standard();
    fs::write(env.dir().join("shot.png"), png(4, 4)).unwrap();
    let edited = vec![user("a"), json!({"type": "image", "path": "shot.png"})];
    env.external_write(&edited);
    let (store, mut meta) = restart(&env);
    let mut store = store;
    recover(&mut store, &mut meta, env.dir());
    let pinned = store.items[1]["snapshot"].clone();
    fs::write(env.dir().join("shot.png"), png(9, 9)).unwrap();
    fs::write(
        env.dir().join("transcript.json"),
        serde_json::to_vec_pretty(&json!({ "items": edited })).unwrap(),
    )
    .unwrap();
    // Recovery saved the pin, so a file without it removed the snapshot: a retry.
    let outcome = store
        .load_if_edited(&mut meta, env.dir(), MAX, "between turns")
        .unwrap();
    assert!(
        matches!(outcome, EditOutcome::Adopted { .. }),
        "{outcome:?}"
    );
    assert_ne!(store.items[1]["snapshot"], pinned);
    assert_eq!(store.items[1]["snapshot"]["path"], "shot.png");
}

#[test]
fn only_image_bearing_locations_count_as_images() {
    let mut env = Env::standard();
    let base = env.store.estimate_tokens();
    // An Anthropic tool_use input that happens to carry `type: "image"` is ordinary data.
    env.store
        .items
        .push(json!({"role": "assistant", "content": [
            {"type": "tool_use", "id": "t", "name": "x",
             "input": {"type": "image", "text": "y".repeat(4000)}},
        ]}));
    assert!(env.store.estimate_tokens() >= base + 1000);
}

#[test]
fn unusable_prior_text_estimate_falls_back_to_characters() {
    let mut env = Env::new(
        vec![user("a"), json!({"type": "image", "path": "missing.png"})],
        vec![],
    );
    env.store.context_est = Some(1000); // below the fixed image charge
    env.external_write(&[user("a"), user(&"z".repeat(8000))]);
    let EditOutcome::Adopted {
        tokens_after_est,
        grew_context,
        ..
    } = adopted(env.load("between turns"))
    else {
        unreachable!()
    };
    assert!(tokens_after_est.unwrap() >= 2000);
    assert!(grew_context);
}

// ---------------------------------------------------------------------------------------
// Regressions from review of the recovery design
// ---------------------------------------------------------------------------------------

#[test]
fn clean_turn_crash_before_last_good_keeps_the_call_for_stage1() {
    let mut env = Env::standard();
    env.store.write_inflight(&[assistant("call")]).unwrap();
    env.store.items.push(assistant("call"));
    env.store.items.push(user("result"));
    env.store.set_crash_hook(|p| p == CrashPoint::Transcript);
    env.commit(true).unwrap_err();
    let (mut store, mut meta) = restart(&env);
    // transcript.json is ahead of both meta.json and last_good: an unaccepted transcript.
    assert_eq!(
        recover(&mut store, &mut meta, env.dir()),
        StartRecovery::PendingEdit
    );
    assert_eq!(store.read_pending_tail().unwrap(), vec![assistant("call")]);
    assert!(store.rollback_pending(&mut meta).unwrap(), "stage 1");
    assert_eq!(store.items.last(), Some(&assistant("call")));
}

#[test]
fn queued_message_survives_an_offline_append_after_the_crash() {
    let mut env = Env::standard();
    env.store.items.push(assistant("t1"));
    env.external_write(&[user("a"), user("B"), user("c")]);
    adopted(env.load("mid-turn"));
    env.commit(true).unwrap();
    env.store.set_crash_hook(|p| p == CrashPoint::PendingTail);
    env.store.append_pending_tail(&user("q")).unwrap_err();
    // Something appends to transcript.json while the process is down.
    let mut disk = read_items(&env.store.path);
    disk.push(user("offline"));
    env.external_write(&disk);
    let (mut store, mut meta) = restart(&env);
    recover(&mut store, &mut meta, env.dir());
    assert_eq!(store.items.last(), Some(&user("q")));
    assert!(store.items.contains(&user("offline")));
}

#[test]
fn saved_tail_is_not_replayed_after_an_offline_edit() {
    let mut env = Env::standard();
    env.store.items.push(assistant("t1"));
    env.external_write(&[user("a"), user("B"), user("c")]);
    adopted(env.load("mid-turn"));
    env.store.append_pending_tail(&user("q")).unwrap();
    env.commit(true).unwrap();
    // Offline, earlier history is deleted; the saved tail entries stay where they were.
    env.external_write(&[user("B"), user("c"), assistant("t1"), user("q")]);
    let (mut store, mut meta) = restart(&env);
    assert_eq!(
        recover(&mut store, &mut meta, env.dir()),
        StartRecovery::PendingEdit
    );
    assert_eq!(
        store.items,
        vec![user("B"), user("c"), assistant("t1"), user("q")],
        "no duplicated tail"
    );
    assert_eq!(
        store.read_pending_tail().unwrap(),
        vec![assistant("t1"), user("q")]
    );
}

#[test]
fn byte_identical_acceptance_crash_does_not_duplicate_the_tail() {
    let mut env = Env::new(vec![user("a"), user("q")], vec![1, 2]);
    env.external_write(&[user("a")]);
    adopted(env.load("between turns"));
    env.store.append_pending_tail(&user("q")).unwrap();
    env.commit(true).unwrap();
    // The accepted transcript has the same bytes as the old last_good.
    assert_eq!(read_items(&env.store.path), env.last_good());
    env.store.set_crash_hook(|p| p == CrashPoint::LastGood);
    env.accept().unwrap_err();
    let (mut store, mut meta) = restart(&env);
    recover(&mut store, &mut meta, env.dir());
    assert!(!meta.transcript_edit_pending);
    assert_eq!(store.items, vec![user("a"), user("q")]);
    assert!(!store.rollback_pending(&mut meta).unwrap());
}

#[test]
fn recovered_edit_acceptance_crash_keeps_pruned_anchors() {
    let env = Env::standard();
    // A shrink to one item lands before any bookkeeping; no inflight.json.
    env.external_write(&[user("a")]);
    let (mut store, mut meta) = restart(&env);
    assert_eq!(
        recover(&mut store, &mut meta, env.dir()),
        StartRecovery::PendingEdit
    );
    assert!(
        store.pending_tail_path.exists(),
        "pending session has a tail file"
    );
    store.set_crash_hook(|p| p == CrashPoint::LastGood);
    store
        .confirm_accepted(&mut meta, &env.meta_path())
        .unwrap_err();
    let (mut store, mut meta) = restart(&env);
    recover(&mut store, &mut meta, env.dir());
    assert!(!meta.transcript_edit_pending);
    assert_eq!(store.items, vec![user("a")]);
    assert!(
        meta.cache_anchors.iter().all(|&a| a <= 1),
        "{:?}",
        meta.cache_anchors
    );
    assert!(!store.rollback_pending(&mut meta).unwrap());
}

#[test]
fn reordered_keys_keep_the_pinned_snapshot_of_an_unsaved_adoption() {
    let mut env = Env::standard();
    fs::write(env.dir().join("shot.png"), png(4, 4)).unwrap();
    env.external_write(&[user("a"), json!({"type": "image", "path": "shot.png"})]);
    let EditOutcome::Adopted { new_items, .. } = adopted(env.load("between turns")) else {
        unreachable!()
    };
    let pinned = new_items[1]["snapshot"].clone();
    fs::write(env.dir().join("shot.png"), png(9, 9)).unwrap();
    // Another item changes and the image block's keys are reordered.
    fs::write(
        env.dir().join("transcript.json"),
        r#"{"items":[{"content":"A","role":"user"},{"path":"shot.png","type":"image"}]}"#,
    )
    .unwrap();
    adopted(env.load("between turns"));
    assert_eq!(env.store.items[1]["snapshot"], pinned);
}

#[test]
fn corrupt_or_legacy_tail_is_discarded_not_replayed() {
    for junk in ["not json", r#"[{"role":"user","content":"ghost"}]"#] {
        let mut env = Env::standard();
        env.external_write(&[user("a"), user("b"), user("c"), user("x")]);
        adopted(env.load("mid-turn"));
        env.commit(true).unwrap();
        fs::write(&env.store.pending_tail_path, junk).unwrap();

        let (mut store, mut meta) = restart(&env);
        recover(&mut store, &mut meta, env.dir());
        assert!(!store.items.contains(&user("ghost")));
        // Unreadable bookkeeping proves nothing about acceptance: the edit stays pending,
        // a fresh tail replaces the junk, and rollback still protects the history.
        assert!(meta.transcript_edit_pending);
        let doc: Value =
            serde_json::from_slice(&fs::read(&store.pending_tail_path).unwrap()).unwrap();
        assert!(doc["transcript_sha"].is_string(), "{doc}");
        store.rollback_pending(&mut meta).unwrap();
        assert_eq!(store.items, vec![user("a"), user("b"), user("c")]);
    }
}

/// A pending edit (adopted mid-turn and saved) with a queued message not yet saved.
fn pending_with_queue() -> Env {
    let mut env = Env::standard();
    env.external_write(&[user("a"), user("b"), user("c"), user("x")]);
    adopted(env.load("mid-turn"));
    env.commit(true).unwrap();
    env.store.append_pending_tail(&user("q")).unwrap();
    env
}

#[test]
fn acceptance_then_a_turn_crashing_at_last_good_is_clean() {
    let mut env = pending_with_queue();
    env.accept().unwrap();
    env.store.items.push(assistant("resp"));
    env.store.set_crash_hook(|p| p == CrashPoint::LastGood);
    env.commit(true).unwrap_err();

    let (mut store, mut meta) = restart(&env);
    assert_eq!(
        recover(&mut store, &mut meta, env.dir()),
        StartRecovery::CommittedLastGood
    );
    assert!(!meta.transcript_edit_pending);
    assert_eq!(env.last_good().last(), Some(&assistant("resp")));
    assert!(!store.rollback_pending(&mut meta).unwrap());
}

#[test]
fn acceptance_crash_before_the_queued_input_is_saved_keeps_it() {
    let mut env = pending_with_queue();
    let good_before = env.last_good();
    // Acceptance first saves the unsaved queued message with a pending commit.
    env.store.set_crash_hook(|p| p == CrashPoint::PendingTail);
    env.accept().unwrap_err();

    let (mut store, mut meta) = restart(&env);
    recover(&mut store, &mut meta, env.dir());
    assert!(meta.transcript_edit_pending, "acceptance never landed");
    assert!(store.items.contains(&user("q")));
    assert!(store.read_pending_tail().unwrap().contains(&user("q")));
    assert_eq!(env.last_good(), good_before);
}

#[test]
fn turn_after_acceptance_crashing_at_transcript_keeps_the_accepted_history() {
    let mut env = pending_with_queue();
    env.accept().unwrap();
    let accepted = env.last_good();
    env.store.items.push(assistant("resp"));
    env.store.set_crash_hook(|p| p == CrashPoint::Transcript);
    env.commit(true).unwrap_err();

    // The acceptance is durable: last_good holds the queued input exactly once. The
    // unpromoted turn after it is an unaccepted transcript, as in the model's good path.
    let (mut store, mut meta) = restart(&env);
    recover(&mut store, &mut meta, env.dir());
    assert_eq!(env.last_good(), accepted);
    assert_eq!(accepted.iter().filter(|i| **i == user("q")).count(), 1);
    assert_eq!(store.items.iter().filter(|i| **i == user("q")).count(), 1);
    assert!(!store.rollback_pending(&mut meta).unwrap());
    assert_eq!(store.items, accepted);
}

#[test]
fn interrupted_acceptance_does_not_promote_a_later_offline_edit() {
    let mut env = pending_with_queue();
    env.store.set_crash_hook(|p| p == CrashPoint::PendingTail);
    env.accept().unwrap_err();
    let good_before = env.last_good();
    env.external_write(&[user("a"), user("OFFLINE")]);

    let (mut store, mut meta) = restart(&env);
    recover(&mut store, &mut meta, env.dir());
    assert_eq!(
        env.last_good(),
        good_before,
        "unaccepted edit is never promoted"
    );
    assert!(meta.transcript_edit_pending);
}

#[test]
fn interrupted_acceptance_survives_a_second_crash() {
    let mut env = pending_with_queue();
    // Crash points: pending commit's two meta writes, then the clean meta.json.
    let mut seen = 0;
    env.store.set_crash_hook(move |p| {
        seen += usize::from(p == CrashPoint::Meta);
        seen == 3
    });
    env.accept().unwrap_err();

    // Two restarts, each reloading meta.json from disk.
    for _ in 0..2 {
        let (mut store, mut meta) = restart(&env);
        recover(&mut store, &mut meta, env.dir());
        assert!(!meta.transcript_edit_pending);
        assert!(!store.rollback_pending(&mut meta).unwrap());
        assert_eq!(store.items.iter().filter(|i| **i == user("q")).count(), 1);
    }
}

#[test]
fn inflight_call_is_reconciled_by_call_id_not_duplicated() {
    let env = Env::standard();
    let executed = json!({"type": "function_call", "call_id": "c1", "arguments": "rm -rf build"});
    let edited = json!({"type": "function_call", "call_id": "c1", "arguments": "ls"});
    env.store
        .write_inflight(std::slice::from_ref(&executed))
        .unwrap();
    env.external_write(&[user("a"), edited]);

    let (mut store, mut meta) = restart(&env);
    recover(&mut store, &mut meta, env.dir());
    let with_id = |v: &[Value]| v.iter().filter(|i| i["call_id"] == "c1").count();
    assert_eq!(with_id(&store.items), 1);
    assert_eq!(
        store.items.last(),
        Some(&executed),
        "what ran stays visible"
    );
    assert_eq!(with_id(&store.read_pending_tail().unwrap()), 1);
}

#[test]
fn repeated_queued_message_survives_an_unrelated_offline_append() {
    let mut env = Env::new(vec![user("a")], vec![1]);
    env.external_write(&[user("q"), user("B")]);
    adopted(env.load("mid-turn"));
    env.commit(true).unwrap();
    env.store.append_pending_tail(&user("q")).unwrap();
    env.external_write(&[user("q"), user("B"), user("y")]);

    let (mut store, mut meta) = restart(&env);
    recover(&mut store, &mut meta, env.dir());
    let qs = store.items.iter().filter(|i| **i == user("q")).count();
    assert_eq!(
        qs, 2,
        "the queued copy is replayed next to the older identical one"
    );
    assert!(store.items.contains(&user("y")));
}

#[test]
fn bare_relative_target_can_be_written_atomically() {
    let cwd = std::env::current_dir().unwrap();
    // `Path::new("x").parent()` is `Some("")`; the sync must not open an empty path.
    let name = format!("barehand-rel-{}.tmp", std::process::id());
    barehand::session::write_bytes_atomic(Path::new(&name), b"ok").unwrap();
    assert_eq!(fs::read(cwd.join(&name)).unwrap(), b"ok");
    fs::remove_file(cwd.join(&name)).unwrap();
}

#[test]
fn restart_keeps_the_accepted_token_baseline() {
    let big = "x".repeat(4000);
    let mut env = Env::new(vec![user("a"), user(&big), user("c")], vec![1]);
    env.store.context_est = Some(1100);
    env.external_write(&[user("A"), user(&big), user("c")]);
    adopted(env.load("between turns"));
    env.commit(true).unwrap();

    let (mut store, mut meta) = restart(&env);
    recover(&mut store, &mut meta, env.dir());
    store.context_est = Some(1100);
    env.external_write(&[
        user("A"),
        json!({"type": "image", "path": "missing.png"}),
        user("c"),
    ]);
    let EditOutcome::Adopted { grew_context, .. } = store
        .load_if_edited(&mut meta, env.dir(), MAX, "between turns")
        .unwrap()
    else {
        panic!("expected adoption")
    };
    assert!(grew_context, "token estimate wins over the byte shrink");
}

#[test]
fn matching_last_good_with_the_tail_already_saved_is_not_replayed_twice() {
    let mut env = Env::new(vec![user("a"), user("q")], vec![1]);
    env.external_write(&[user("a")]);
    adopted(env.load("between turns"));
    env.commit(true).unwrap();
    env.store.append_pending_tail(&user("q")).unwrap();
    env.commit(true).unwrap();
    assert_eq!(env.last_good(), vec![user("a"), user("q")]);

    let (mut store, mut meta) = restart(&env);
    recover(&mut store, &mut meta, env.dir());
    assert_eq!(store.items, vec![user("a"), user("q")]);
}

fn view_block(sha: &str, ext: &str) -> Value {
    json!({"type": "image", "path": "p.png", "snapshot": {"path": "p.png", "sha256": sha, "ext": ext}})
}

fn view_error(new_block: Value, images_dir: &Path, max: usize) -> ImageInfo {
    let infos = viewed_images(&[user("a")], &[user("a"), new_block], images_dir, max)
        .expect("classified as a view");
    assert_eq!(infos.len(), 1);
    let info = infos.into_iter().next().unwrap();
    assert!(info.error.is_some(), "{info:?}");
    assert_eq!(
        (info.bytes, info.mime.as_ref(), info.width),
        (None, None, None)
    );
    info
}

#[test]
fn snapshot_read_failures_report_errors_without_size_or_mime() {
    let dir = TempDir::new().unwrap();
    let images = dir.path();
    let sha = "a".repeat(64);

    // snapshot.error is surfaced as-is.
    let block = json!({"type": "image", "path": "p.png", "snapshot": {"error": "too big"}});
    assert_eq!(
        view_error(block, images, MAX).error.as_deref(),
        Some("too big")
    );

    // Malformed references never reach the filesystem.
    for snap in [
        json!({"sha256": "../../etc/passwd", "ext": "png"}),
        json!({"sha256": sha, "ext": "../x"}),
        json!({"sha256": sha}),
    ] {
        let block = json!({"type": "image", "path": "p.png", "snapshot": snap});
        assert_eq!(
            view_error(block, images, MAX).error.as_deref(),
            Some("malformed snapshot")
        );
    }

    // Oversized snapshot files are not read.
    fs::write(images.join(format!("{sha}.png")), png(4, 4)).unwrap();
    let info = view_error(view_block(&sha, "png"), images, 8);
    assert!(info.error.unwrap().starts_with("cannot read snapshot"));

    // Missing file.
    let missing = "b".repeat(64);
    assert!(
        view_error(view_block(&missing, "png"), images, MAX)
            .error
            .is_some()
    );

    // A symlink is rejected even when its target is a valid image.
    #[cfg(unix)]
    {
        let target = dir.path().join("target.png");
        fs::write(&target, png(4, 4)).unwrap();
        let linked = "c".repeat(64);
        std::os::unix::fs::symlink(&target, images.join(format!("{linked}.png"))).unwrap();
        assert!(
            view_error(view_block(&linked, "png"), images, MAX)
                .error
                .is_some()
        );
    }
}

// ---------------------------------------------------------------------------------------
// Regressions ported from the parallel implementation's review rounds 7-9
// ---------------------------------------------------------------------------------------

fn fn_call(id: &str, args: &str) -> Value {
    json!({"type": "function_call", "call_id": id, "arguments": args})
}

/// Crash hook that fails at the `n`th checkpoint equal to `point` (1-based).
fn crash_at_nth(point: CrashPoint, n: usize) -> impl FnMut(CrashPoint) -> bool + Send + 'static {
    let mut seen = 0;
    move |p| {
        seen += usize::from(p == point);
        p == point && seen == n
    }
}

#[test]
fn unreadable_tail_is_an_error_not_discarded_bookkeeping() {
    let mut env = pending_with_queue();
    env.commit(true).unwrap();
    // A directory in place of the tail: reading fails with an I/O error, not bad JSON.
    fs::remove_file(&env.store.pending_tail_path).unwrap();
    fs::create_dir(&env.store.pending_tail_path).unwrap();

    let (mut store, mut meta) = restart(&env);
    store
        .recover_on_start(&mut meta, &env.meta_path(), env.dir(), MAX)
        .unwrap_err();
    assert!(store.pending_tail_path.exists(), "nothing was deleted");
}

#[test]
fn offline_rewrite_after_an_acceptance_crash_is_a_new_edit() {
    let mut env = pending_with_queue();
    env.accept().unwrap();
    env.store.items.push(assistant("resp"));
    env.store.set_crash_hook(|p| p == CrashPoint::LastGood);
    env.commit(true).unwrap_err();
    let promoted = env.last_good();
    env.external_write(&[user("a"), user("OFFLINE")]);

    let (mut store, mut meta) = restart(&env);
    let outcome = recover(&mut store, &mut meta, env.dir());
    assert_eq!(outcome, StartRecovery::PendingEdit);
    assert!(meta.transcript_edit_pending);
    assert_eq!(
        env.last_good(),
        promoted,
        "an unaccepted rewrite is never promoted"
    );
    // Rolling back returns to the promoted transcript, with no already-accepted tail.
    store.rollback_pending(&mut meta).unwrap();
    assert_eq!(store.items, promoted);
    assert_eq!(store.items.iter().filter(|i| **i == user("q")).count(), 1);
}

#[test]
fn stage1_restoration_must_have_been_saved_not_merely_a_prefix() {
    let mut env = Env::new(vec![user("a")], vec![1]);
    env.store.items.push(assistant("t1"));
    env.external_write(&[user("a"), assistant("t1"), user("extra")]);
    adopted(env.load("mid-turn"));
    env.commit(true).unwrap();
    assert!(env.store.rollback_pending(&mut env.meta).unwrap());
    // Crash after meta.json (tried = true) but before the restoration is saved; the rejected
    // transcript `[a, t1, extra, t1]` still starts with `last_good + tail`.
    env.store.set_crash_hook(|p| p == CrashPoint::Meta);
    env.commit(false).unwrap_err();
    assert!(env.disk_meta().rollback_tried_with_tail);

    let (mut store, mut meta) = restart(&env);
    recover(&mut store, &mut meta, env.dir());
    assert!(!meta.rollback_tried_with_tail);
    assert!(
        store.rollback_pending(&mut meta).unwrap(),
        "stage 1 retried"
    );
}

#[test]
fn saved_stage1_restoration_keeps_its_marker_across_restart() {
    let mut env = Env::new(vec![user("a")], vec![1]);
    env.store.items.push(assistant("t1"));
    env.external_write(&[user("a"), assistant("t1"), user("extra")]);
    adopted(env.load("mid-turn"));
    env.commit(true).unwrap();
    assert!(env.store.rollback_pending(&mut env.meta).unwrap());
    env.commit(false).unwrap();

    let (mut store, mut meta) = restart(&env);
    recover(&mut store, &mut meta, env.dir());
    assert!(meta.rollback_tried_with_tail);
    assert!(
        !store.rollback_pending(&mut meta).unwrap(),
        "stage 2 follows stage 1"
    );
}

#[test]
fn key_order_reformat_after_an_acceptance_crash_stays_pending_without_duplicates() {
    let mut env = pending_with_queue();
    // Acceptance saves the queued message (two Meta checkpoints), then writes the clean
    // meta.json (the third); crash there, before last_good is promoted.
    env.store.set_crash_hook(crash_at_nth(CrashPoint::Meta, 3));
    env.accept().unwrap_err();
    assert!(!env.disk_meta().transcript_edit_pending);
    // An editor rewrites every item with its keys reversed.
    let items = read_items(&env.dir().join("transcript.json"));
    assert!(items.contains(&user("q")));
    let reversed: Vec<String> = items
        .iter()
        .map(|i| format!(r#"{{"content":{},"role":{}}}"#, i["content"], i["role"]))
        .collect();
    fs::write(
        env.dir().join("transcript.json"),
        format!(r#"{{"items":[{}]}}"#, reversed.join(",")),
    )
    .unwrap();

    let before = env.last_good();
    let (mut store, mut meta) = restart(&env);
    recover(&mut store, &mut meta, env.dir());
    // meta.json no longer describes the file, and last_good still lags, so recovery cannot
    // tell this from an unaccepted edit: it stays pending (the next accepted call clears
    // it), never promotes, and does not replay the already-saved queued message.
    assert!(meta.transcript_edit_pending);
    assert_eq!(env.last_good(), before);
    assert_eq!(store.items.iter().filter(|i| **i == user("q")).count(), 1);
}

#[test]
fn older_identical_message_never_satisfies_an_unsaved_queued_one() {
    let mut env = Env::new(vec![user("a")], vec![1]);
    env.external_write(&[user("q"), user("B")]);
    adopted(env.load("mid-turn"));
    env.commit(true).unwrap();
    env.store.append_pending_tail(&user("q")).unwrap();
    // The file is rewritten so that the recorded prefix no longer matches.
    env.external_write(&[user("q"), user("C")]);

    let (mut store, mut meta) = restart(&env);
    recover(&mut store, &mut meta, env.dir());
    let qs = store.items.iter().filter(|i| **i == user("q")).count();
    assert_eq!(qs, 2);
    assert!(store.items.contains(&user("C")));
}

#[test]
fn accepting_with_a_non_object_tail_does_not_panic() {
    let mut env = Env::standard();
    env.external_write(&[user("a"), user("b"), user("c"), user("x")]);
    adopted(env.load("mid-turn"));
    env.commit(true).unwrap();
    fs::write(
        &env.store.pending_tail_path,
        r#"[{"role":"user","content":"z"}]"#,
    )
    .unwrap();
    env.accept().unwrap();
    env.commit(true).unwrap();
    assert!(!env.store.pending_tail_path.exists());
}

#[test]
fn edited_message_that_keeps_the_saved_snapshot_keeps_its_pin() {
    let mut env = Env::standard();
    fs::write(env.dir().join("shot.png"), png(4, 4)).unwrap();
    let message = |text: &str| {
        json!({"role": "user", "content": [
            {"type": "text", "text": text},
            {"type": "image", "path": "shot.png"},
        ]})
    };
    env.external_write(&[user("a"), message("one")]);
    let EditOutcome::Adopted { new_items, .. } = adopted(env.load("between turns")) else {
        unreachable!()
    };
    let pinned = new_items[1]["content"][1]["snapshot"].clone();
    env.commit(true).unwrap();
    fs::write(env.dir().join("shot.png"), png(9, 9)).unwrap();
    // The editor changes the text and keeps the image block as saved, snapshot included.
    let mut edited = message("two");
    edited["content"][1]["snapshot"] = pinned.clone();
    env.external_write(&[user("a"), edited]);
    adopted(env.load("between turns"));
    assert_eq!(env.store.items[1]["content"][1]["snapshot"], pinned);
    assert_eq!(env.store.items[1]["content"][0]["text"], "two");
}

#[test]
fn clean_adoption_does_not_read_last_good() {
    let mut env = Env::standard();
    // Unparseable: only a code path that parses `last_good` can fail on it.
    fs::write(&env.store.last_good_path, b"not json").unwrap();
    env.external_write(&[user("a"), user("EDIT")]);
    adopted(env.load("between turns"));
}

#[test]
fn restart_compares_tokens_on_the_calibrated_basis() {
    let big = "x".repeat(4000);
    let mut env = Env::new(vec![user("a"), user(&big), user("c")], vec![1]);
    // The provider reported far more tokens than the characters/4 estimate.
    env.store.context_est = Some(5000);
    env.external_write(&[user("A"), user(&big), user("c")]);
    adopted(env.load("between turns"));
    env.commit(true).unwrap();

    let (mut store, mut meta) = restart(&env);
    recover(&mut store, &mut meta, env.dir());
    store.context_est = Some(5000);
    env.external_write(&[user("A"), user("short"), user("c")]);
    let EditOutcome::Adopted { grew_context, .. } = store
        .load_if_edited(&mut meta, env.dir(), MAX, "between turns")
        .unwrap()
    else {
        panic!("expected adoption")
    };
    assert!(!grew_context, "a shrink stays a shrink after restart");
}

#[test]
fn call_blocks_are_reconciled_across_split_messages() {
    let env = Env::standard();
    let block = |id: &str, cmd: &str| json!({"type": "tool_use", "id": id, "input": {"cmd": cmd}});
    let executed =
        json!({"role": "assistant", "content": [block("c1", "run1"), block("c2", "run2")]});
    env.store
        .write_inflight(std::slice::from_ref(&executed))
        .unwrap();
    // The edit split the message and changed both commands.
    env.external_write(&[
        user("a"),
        json!({"role": "assistant", "content": [block("c1", "edited1")]}),
        json!({"role": "assistant", "content": [block("c2", "edited2")]}),
    ]);

    let (mut store, mut meta) = restart(&env);
    recover(&mut store, &mut meta, env.dir());
    let text = serde_json::to_string(&store.items).unwrap();
    for (id, cmd) in [("c1", "run1"), ("c2", "run2")] {
        assert_eq!(text.matches(&format!(r#""id":"{id}""#)).count(), 1, "{id}");
        assert!(text.contains(cmd), "{cmd}");
    }
    assert!(!text.contains("edited"));
}

#[test]
fn chat_completions_call_ids_are_reconciled() {
    let env = Env::standard();
    let call = |args: &str| {
        json!({"role": "assistant", "tool_calls": [
            {"id": "call_1", "type": "function", "function": {"name": "bash", "arguments": args}}
        ]})
    };
    env.store
        .write_inflight(std::slice::from_ref(&call("rm -rf build")))
        .unwrap();
    env.external_write(&[user("a"), call("ls")]);

    let (mut store, mut meta) = restart(&env);
    recover(&mut store, &mut meta, env.dir());
    let with_calls: Vec<&Value> = store
        .items
        .iter()
        .filter(|i| i.get("tool_calls").is_some())
        .collect();
    assert_eq!(with_calls.len(), 1);
    assert_eq!(
        with_calls[0]["tool_calls"][0]["function"]["arguments"],
        "rm -rf build"
    );
}

#[test]
fn deleted_saved_tail_entry_is_not_replayed() {
    let mut env = pending_with_queue();
    env.commit(true).unwrap();
    assert!(env.last_good().len() < 5);
    // The user deletes the saved `q` and the file returns to the pre-queue version.
    env.external_write(&[user("a"), user("b"), user("c"), user("x")]);

    let (mut store, mut meta) = restart(&env);
    recover(&mut store, &mut meta, env.dir());
    assert!(!store.items.contains(&user("q")));
    assert!(
        store.read_pending_tail().unwrap().contains(&user("q")),
        "kept for Stage 1"
    );
}

#[test]
fn modified_snapshot_bytes_are_not_reported_as_a_view() {
    let dir = TempDir::new().unwrap();
    let claimed = "d".repeat(64);
    fs::write(dir.path().join(format!("{claimed}.png")), png(4, 4)).unwrap();
    let info = view_error(view_block(&claimed, "png"), dir.path(), MAX);
    assert_eq!(info.error.as_deref(), Some("snapshot digest mismatch"));

    let real = sha256_hex(&png(4, 4));
    fs::write(dir.path().join(format!("{real}.png")), png(4, 4)).unwrap();
    let infos = viewed_images(
        &[user("a")],
        &[user("a"), view_block(&real, "png")],
        dir.path(),
        MAX,
    )
    .unwrap();
    assert_eq!(infos[0].error, None);
    assert_eq!(infos[0].width, Some(4));
}

#[test]
fn inflight_is_merged_on_the_consistent_pending_path_and_survives_repeated_crashes() {
    let mut env = Env::standard();
    env.external_write(&[user("a"), fn_call("c1", "edited")]);
    adopted(env.load("mid-turn"));
    env.commit(true).unwrap();
    // The transcript still matches meta.json; the executed call was never recorded.
    let executed = fn_call("c1", "ls");
    env.store
        .write_inflight(std::slice::from_ref(&executed))
        .unwrap();

    for crash_next_commit in [true, false] {
        let (mut store, mut meta) = restart(&env);
        recover(&mut store, &mut meta, env.dir());
        assert_eq!(store.items.last(), Some(&executed));
        assert_eq!(store.read_pending_tail().unwrap(), vec![executed.clone()]);
        if crash_next_commit {
            store.set_crash_hook(|p| p == CrashPoint::Meta);
            let meta_path = env.meta_path();
            store.commit(false, &mut meta, &meta_path).unwrap_err();
        }
    }
}

#[test]
fn committed_calls_stay_out_of_the_rollback_tail() {
    let mut env = Env::standard();
    let call = assistant("call");
    env.store.items.push(call.clone());
    env.store
        .write_inflight(std::slice::from_ref(&call))
        .unwrap();
    env.store.set_crash_hook(|p| p == CrashPoint::LastGood);
    env.commit(true).unwrap_err();
    // An offline edit lands before the leftover inflight.json was cleared.
    env.external_write(&[user("a"), user("z")]);

    let (mut store, mut meta) = restart(&env);
    recover(&mut store, &mut meta, env.dir());
    assert!(!store.read_pending_tail().unwrap().contains(&call));
    store.rollback_pending(&mut meta).unwrap();
    assert_eq!(store.items.iter().filter(|i| **i == call).count(), 1);
}

#[test]
fn recovery_records_the_actual_unsaved_entries_across_a_second_restart() {
    let mut env = Env::standard();
    let call = fn_call("c1", "ls");
    env.external_write(&[user("a"), user("b"), user("c"), call.clone()]);
    adopted(env.load("mid-turn"));
    env.commit(true).unwrap();
    env.store.append_pending_tail(&user("q")).unwrap();
    env.store
        .write_inflight(std::slice::from_ref(&call))
        .unwrap();

    // The first recovery replays `q`, then crashes while recording the call that is already
    // on disk.
    let (mut store, mut meta) = restart(&env);
    store.set_crash_hook(|p| p == CrashPoint::PendingTail);
    store
        .recover_on_start(&mut meta, &env.meta_path(), env.dir(), MAX)
        .unwrap_err();

    let (mut store, mut meta) = restart(&env);
    recover(&mut store, &mut meta, env.dir());
    let count = |v: &Value| store.items.iter().filter(|i| *i == v).count();
    assert_eq!(count(&user("q")), 1, "queued input survives");
    assert_eq!(count(&call), 1, "no duplicate call");
    // The tail is in recording order; a started call it lacks is recorded last.
    assert_eq!(store.read_pending_tail().unwrap(), vec![user("q"), call]);
}

fn tail_with_items(broken: &Value) {
    {
        let mut env = pending_with_queue();
        env.commit(true).unwrap();
        let mut doc: Value =
            serde_json::from_slice(&fs::read(&env.store.pending_tail_path).unwrap()).unwrap();
        doc["items"] = broken.clone();
        fs::write(
            &env.store.pending_tail_path,
            serde_json::to_vec(&doc).unwrap(),
        )
        .unwrap();

        let (mut store, mut meta) = restart(&env);
        recover(&mut store, &mut meta, env.dir());
        assert!(meta.transcript_edit_pending, "{broken}");
        assert_eq!(
            store.read_pending_tail().unwrap(),
            Vec::<Value>::new(),
            "{broken}"
        );
    }
}

#[test]
fn tail_without_a_valid_item_list_is_invalid_bookkeeping() {
    for broken in [json!(null), json!("x")] {
        tail_with_items(&broken);
    }
}

#[test]
fn tail_with_non_object_items_is_invalid_bookkeeping() {
    tail_with_items(&json!([1, 2]));
}

#[test]
fn unreadable_tail_blocks_acceptance_before_anything_is_saved() {
    let mut env = pending_with_queue();
    env.commit(true).unwrap();
    let before = fs::read(env.dir().join("transcript.json")).unwrap();
    fs::remove_file(&env.store.pending_tail_path).unwrap();
    fs::create_dir(&env.store.pending_tail_path).unwrap();
    env.accept().unwrap_err();
    assert_eq!(fs::read(env.dir().join("transcript.json")).unwrap(), before);
}

#[test]
fn acceptance_evidence_survives_a_second_crash_after_an_offline_rewrite() {
    let mut env = Env::standard();
    env.external_write(&[user("a")]);
    adopted(env.load("between turns"));
    env.commit(true).unwrap();
    env.store.set_crash_hook(|p| p == CrashPoint::LastGood);
    env.accept().unwrap_err();
    env.external_write(&[user("a"), user("z")]);

    // Two restarts, each reloading meta.json from disk.
    for _ in 0..2 {
        let (mut store, mut meta) = restart(&env);
        recover(&mut store, &mut meta, env.dir());
        assert!(meta.transcript_edit_pending);
        assert_eq!(
            meta.prev_cache_anchors,
            vec![1],
            "not the obsolete [1, 2, 3]"
        );
    }
}

#[test]
fn replacing_an_image_keeps_each_old_pin_for_one_occurrence() {
    let mut env = Env::standard();
    fs::write(env.dir().join("shot.png"), png(4, 4)).unwrap();
    let message = json!({"role": "user", "content": [{"type": "image", "path": "shot.png"}]});
    env.external_write(&[user("a"), message.clone()]);
    let EditOutcome::Adopted { new_items, .. } = adopted(env.load("between turns")) else {
        unreachable!()
    };
    let pinned = new_items[1]["content"][0]["snapshot"].clone();
    fs::write(env.dir().join("shot.png"), png(9, 9)).unwrap();
    env.external_write(&[
        user("a"),
        message,
        json!({"type": "image", "path": "shot.png"}),
    ]);
    adopted(env.load("between turns"));
    assert_eq!(env.store.items[1]["content"][0]["snapshot"], pinned);
    let fresh = &env.store.items[2]["snapshot"];
    assert_ne!(
        *fresh, pinned,
        "the new image is pinned from the current file"
    );
    assert_eq!(fresh["sha256"], sha256_hex(&png(9, 9)));
}

#[test]
fn stage1_marker_is_dropped_when_an_offline_edit_changes_the_restored_transcript() {
    let mut env = Env::new(vec![user("a")], vec![1]);
    env.store.items.push(assistant("t1"));
    env.external_write(&[user("a"), assistant("t1"), user("extra")]);
    adopted(env.load("mid-turn"));
    env.commit(true).unwrap();
    assert!(env.store.rollback_pending(&mut env.meta).unwrap());
    env.commit(false).unwrap();
    // The restoration `[a, t1]` was saved; an offline edit then appends a rejected item.
    env.external_write(&[user("a"), assistant("t1"), user("REJECTED")]);

    let (mut store, mut meta) = restart(&env);
    recover(&mut store, &mut meta, env.dir());
    assert!(!meta.rollback_tried_with_tail);
    assert!(
        store.rollback_pending(&mut meta).unwrap(),
        "stage 1 runs again"
    );
}

#[test]
fn edit_found_at_startup_with_clean_metadata_compares_tokens_next_time() {
    let big = "x".repeat(4000);
    let env = Env::new(vec![user("a"), user(&big), user("c")], vec![1]);
    env.external_write(&[user("A"), user(&big), user("c")]);
    let (mut store, mut meta) = restart(&env);
    assert_eq!(
        recover(&mut store, &mut meta, env.dir()),
        StartRecovery::PendingEdit
    );
    store.context_est = Some(1100);
    env.external_write(&[
        user("A"),
        json!({"type": "image", "path": "missing.png"}),
        user("c"),
    ]);
    let EditOutcome::Adopted { grew_context, .. } = store
        .load_if_edited(&mut meta, env.dir(), MAX, "between turns")
        .unwrap()
    else {
        panic!("expected adoption")
    };
    assert!(grew_context);
}

#[test]
fn whitespace_rewrite_of_a_pending_edit_keeps_the_growth_flag() {
    let mut env = Env::standard();
    env.external_write(&[user("a")]);
    adopted(env.load("between turns"));
    // Pretend the token estimate said this edit grew the context, though the bytes shrank.
    env.meta.edit_grew_context = true;
    env.commit(true).unwrap();
    assert!(env.disk_meta().edit_grew_context);
    fs::write(
        env.dir().join("transcript.json"),
        serde_json::to_vec_pretty(&json!({ "items": [user("a")] })).unwrap(),
    )
    .unwrap();

    let (mut store, mut meta) = restart(&env);
    recover(&mut store, &mut meta, env.dir());
    assert!(meta.transcript_edit_pending);
    assert!(meta.edit_grew_context, "a structural no-op keeps the flag");
}

/// Provider call IDs of `tool_use` blocks across message `content` arrays, in order.
fn tool_use_order(items: &[Value]) -> Vec<String> {
    items
        .iter()
        .flat_map(|i| i["content"].as_array().cloned().unwrap_or_default())
        .filter_map(|b| b["id"].as_str().map(str::to_owned))
        .collect()
}

fn tool_use_msg(ids: &[&str]) -> Value {
    let blocks: Vec<Value> = ids
        .iter()
        .map(|id| json!({"type": "tool_use", "id": id, "input": {}}))
        .collect();
    json!({"role": "assistant", "content": blocks})
}

fn recovered_calls_keep_order(inflight: Vec<Value>, edited: Vec<Value>) {
    {
        let env = Env::standard();
        env.store.write_inflight(&inflight).unwrap();
        env.external_write(&[vec![user("a")], edited].concat());
        let (mut store, mut meta) = restart(&env);
        recover(&mut store, &mut meta, env.dir());
        assert_eq!(
            tool_use_order(&store.items),
            vec!["c1", "c2"],
            "{inflight:?}"
        );
        assert_eq!(
            tool_use_order(&store.read_pending_tail().unwrap()),
            vec!["c1", "c2"],
            "{inflight:?}"
        );
    }
}

#[test]
fn recovered_calls_keep_their_execution_order() {
    // One message [c1, c2] whose edited copy kept only c2.
    recovered_calls_keep_order(
        vec![tool_use_msg(&["c1", "c2"])],
        vec![tool_use_msg(&["c2"])],
    );
}

#[test]
fn recovered_calls_in_separate_messages_keep_their_execution_order() {
    // Two messages [c1], [c2] executed; the edit kept only [c2].
    recovered_calls_keep_order(
        vec![tool_use_msg(&["c1"]), tool_use_msg(&["c2"])],
        vec![tool_use_msg(&["c2"])],
    );
}

#[test]
fn turn_output_pushed_while_pending_reaches_the_tail_on_commit() {
    let mut env = Env::standard();
    env.external_write(&[user("a"), user("EDIT")]);
    adopted(env.load("between turns"));
    env.commit(true).unwrap();
    // A pending turn: output is appended and committed without a new adoption.
    env.store.items.push(assistant("result"));
    env.commit(true).unwrap();
    assert!(
        env.store
            .read_pending_tail()
            .unwrap()
            .contains(&assistant("result"))
    );
    assert!(env.store.rollback_pending(&mut env.meta).unwrap());
    assert!(
        env.store.items.contains(&assistant("result")),
        "stage 1 keeps it"
    );
}

#[test]
fn clean_commit_after_interrupted_acceptance_clears_the_stale_marker() {
    let mut env = Env::standard();
    env.external_write(&[user("a")]);
    adopted(env.load("between turns"));
    env.commit(true).unwrap();
    env.store.set_crash_hook(|p| p == CrashPoint::LastGood);
    env.accept().unwrap_err();

    let (mut store, mut meta) = restart(&env);
    recover(&mut store, &mut meta, env.dir());
    let meta_path = env.meta_path();
    store.commit(false, &mut meta, &meta_path).unwrap();
    // A later edit must not inherit the marker: crash at its first Meta checkpoint.
    let edited = vec![user("a"), user("later")];
    fs::write(
        env.dir().join("transcript.json"),
        TranscriptStore::serialize_items(&edited).unwrap(),
    )
    .unwrap();
    meta.transcript_sha = store.transcript_sha.clone();
    store
        .load_if_edited(&mut meta, env.dir(), MAX, "between turns")
        .unwrap();
    store.set_crash_hook(|p| p == CrashPoint::Meta);
    store.commit(true, &mut meta, &meta_path).unwrap_err();
    let durable_prev = env.disk_meta().prev_cache_anchors;

    let (mut store, mut meta) = restart(&env);
    recover(&mut store, &mut meta, env.dir());
    assert!(meta.transcript_edit_pending);
    assert_eq!(meta.prev_cache_anchors, durable_prev);
}

#[test]
fn byte_identical_acceptance_then_offline_edit_is_not_replayed() {
    let mut env = Env::new(vec![user("a"), user("q")], vec![1]);
    env.external_write(&[user("a")]);
    adopted(env.load("between turns"));
    env.commit(true).unwrap();
    env.store.append_pending_tail(&user("q")).unwrap();
    env.store.set_crash_hook(|p| p == CrashPoint::LastGood);
    env.accept().unwrap_err();
    env.external_write(&[user("a"), user("q"), user("z")]);

    let (mut store, mut meta) = restart(&env);
    recover(&mut store, &mut meta, env.dir());
    store.rollback_pending(&mut meta).unwrap();
    assert_eq!(store.items, vec![user("a"), user("q")], "no [a, q, q]");
}

#[test]
fn first_commit_crash_after_recovery_keeps_the_durable_anchors() {
    let mut env = Env::standard();
    env.external_write(&[user("a")]);
    adopted(env.load("between turns"));
    env.commit(true).unwrap();
    env.store.set_crash_hook(|p| p == CrashPoint::LastGood);
    env.accept().unwrap_err();
    env.external_write(&[user("a"), user("z")]);

    // Recovery, then the caller's first commit crashes right after the new pending meta.json.
    let (mut store, mut meta) = restart(&env);
    recover(&mut store, &mut meta, env.dir());
    let meta_path = env.meta_path();
    store.set_crash_hook(|p| p == CrashPoint::Meta);
    store.commit(true, &mut meta, &meta_path).unwrap_err();
    assert_eq!(env.disk_meta().prev_cache_anchors, vec![1]);

    let (mut store, mut meta) = restart(&env);
    recover(&mut store, &mut meta, env.dir());
    assert!(meta.transcript_edit_pending);
    assert_eq!(
        meta.prev_cache_anchors,
        vec![1],
        "not rebuilt from pruned anchors"
    );
}

#[test]
fn replayed_partly_saved_call_message_never_duplicates_a_call_id() {
    let mut env = Env::standard();
    let both = tool_use_msg(&["c1", "c2"]);
    let only_c1 = tool_use_msg(&["c1"]);
    env.external_write(&[user("a"), user("b"), user("c"), only_c1]);
    adopted(env.load("mid-turn"));
    env.commit(true).unwrap();
    // The whole message is unsaved although `c1` is already on disk.
    env.store.items.push(both.clone());
    env.store
        .write_inflight(std::slice::from_ref(&both))
        .unwrap();

    for _ in 0..2 {
        let (mut store, mut meta) = restart(&env);
        recover(&mut store, &mut meta, env.dir());
        let text = serde_json::to_string(&store.items).unwrap();
        assert_eq!(text.matches(r#""id":"c1""#).count(), 1);
        assert_eq!(text.matches(r#""id":"c2""#).count(), 1);
    }
}

#[test]
fn externally_duplicated_call_ids_are_reduced_to_one() {
    let env = Env::standard();
    env.store.write_inflight(&[fn_call("c1", "run")]).unwrap();
    env.external_write(&[user("a"), fn_call("c1", "edited"), fn_call("c1", "copy")]);
    let (mut store, mut meta) = restart(&env);
    recover(&mut store, &mut meta, env.dir());
    let calls: Vec<&Value> = store
        .items
        .iter()
        .filter(|i| i["call_id"] == "c1")
        .collect();
    assert_eq!(calls.len(), 1, "{calls:?}");
    assert_eq!(calls[0]["arguments"], "run");
}

#[test]
fn corruption_fallback_crash_is_finished_on_the_next_start() {
    let mut env = Env::standard();
    env.external_write(&[user("a")]);
    adopted(env.load("between turns"));
    env.commit(true).unwrap();
    fs::write(env.dir().join("transcript.json"), "{truncated").unwrap();

    let (mut store, mut meta) = restart(&env);
    store.set_crash_hook(|p| p == CrashPoint::Transcript);
    store
        .recover_on_start(&mut meta, &env.meta_path(), env.dir(), MAX)
        .unwrap_err();
    // `last_good` is back in place but meta.json still says pending.
    assert!(env.disk_meta().transcript_edit_pending);

    let (mut store, mut meta) = restart(&env);
    let outcome = recover(&mut store, &mut meta, env.dir());
    assert_ne!(outcome, StartRecovery::PendingEdit);
    assert!(!meta.transcript_edit_pending);
}

#[test]
fn call_order_is_rebuilt_at_block_granularity() {
    // [c1, c2, c3] executed; the edit kept [c1, c3] in one message, or reversed them.
    for edited in [
        tool_use_msg(&["c1", "c3"]),
        tool_use_msg(&["c3", "c2", "c1"]),
    ] {
        let env = Env::standard();
        env.store
            .write_inflight(&[tool_use_msg(&["c1", "c2", "c3"])])
            .unwrap();
        env.external_write(&[user("a"), edited]);
        let (mut store, mut meta) = restart(&env);
        recover(&mut store, &mut meta, env.dir());
        assert_eq!(tool_use_order(&store.items), vec!["c1", "c2", "c3"]);
    }
}

#[test]
fn block_only_match_cannot_use_up_a_pin_reserved_for_a_whole_item() {
    let mut env = Env::standard();
    fs::write(env.dir().join("shot.png"), png(4, 4)).unwrap();
    let image = json!({"type": "image", "path": "shot.png"});
    let message =
        |t: &str| json!({"role": "user", "content": [{"type": "text", "text": t}, image.clone()]});
    env.external_write(&[user("a"), message("one")]);
    let EditOutcome::Adopted { new_items, .. } = adopted(env.load("between turns")) else {
        unreachable!()
    };
    let pinned = new_items[1]["content"][1]["snapshot"].clone();
    fs::write(env.dir().join("shot.png"), png(9, 9)).unwrap();
    // A changed copy comes first, the unchanged one second.
    env.external_write(&[user("a"), message("changed"), message("one")]);
    adopted(env.load("between turns"));
    assert_eq!(env.store.items[2]["content"][1]["snapshot"], pinned);
    assert_ne!(env.store.items[1]["content"][1]["snapshot"], pinned);
}

#[test]
fn view_label_limit_counts_text_not_wrapper_metadata() {
    let dir = TempDir::new().unwrap();
    let real = sha256_hex(&png(4, 4));
    fs::write(dir.path().join(format!("{real}.png")), png(4, 4)).unwrap();
    let label = "x".repeat(400);
    let new_msg = json!({"role": "user", "content": [
        {"type": "text", "text": label},
        view_block(&real, "png"),
    ]});
    assert!(viewed_images(&[user("a")], &[user("a"), new_msg], dir.path(), MAX).is_some());
    let longer = json!({"role": "user", "content": [
        {"type": "text", "text": "x".repeat(401)},
        view_block(&real, "png"),
    ]});
    assert!(viewed_images(&[user("a")], &[user("a"), longer], dir.path(), MAX).is_none());
}

#[test]
fn queued_input_that_matches_the_old_last_good_survives_every_acceptance_crash() {
    for at in 0..8 {
        let mut env = Env::new(vec![user("a"), user("q")], vec![1]);
        env.external_write(&[user("a")]);
        adopted(env.load("between turns"));
        env.commit(true).unwrap();
        env.store.append_pending_tail(&user("q")).unwrap();
        let mut seen = 0;
        env.store.set_crash_hook(move |_| {
            seen += 1;
            seen == at + 1
        });
        let crashed = env.accept().is_err();
        env.store.clear_crash_hook();

        let (mut store, mut meta) = restart(&env);
        recover(&mut store, &mut meta, env.dir());
        assert_eq!(
            store.items,
            vec![user("a"), user("q")],
            "crash {at} ({crashed})"
        );
        assert_eq!(env.last_good(), vec![user("a"), user("q")], "crash {at}");
    }
}

#[test]
fn inflight_message_missing_from_the_edit_keeps_its_thinking() {
    let env = Env::standard();
    let executed = json!({"role": "assistant", "content": [
        {"type": "thinking", "thinking": "plan", "signature": "sig"},
        {"type": "text", "text": "running"},
        {"type": "tool_use", "id": "c1", "input": {"cmd": "ls"}},
    ]});
    env.store
        .write_inflight(std::slice::from_ref(&executed))
        .unwrap();
    env.external_write(&[user("a"), user("EDIT")]);

    let (mut store, mut meta) = restart(&env);
    recover(&mut store, &mut meta, env.dir());
    assert_eq!(store.items, vec![user("a"), user("EDIT"), executed.clone()]);
    assert_eq!(store.read_pending_tail().unwrap(), vec![executed]);
}

#[test]
fn stage2_interrupted_before_its_save_finishes_stage2_next_time() {
    let mut env = Env::new(vec![user("a")], vec![1]);
    env.store.items.push(assistant("t1"));
    env.external_write(&[user("a"), user("EDIT")]);
    adopted(env.load("mid-turn"));
    env.commit(true).unwrap();
    assert!(env.store.rollback_pending(&mut env.meta).unwrap());
    env.commit(false).unwrap();
    let stage1 = read_items(&env.store.path);
    // Stage 2 removes the tail, then the process dies before the caller's save.
    assert!(!env.store.rollback_pending(&mut env.meta).unwrap());
    assert!(!env.store.pending_tail_path.exists());

    let (mut store, mut meta) = restart(&env);
    assert_eq!(
        recover(&mut store, &mut meta, env.dir()),
        StartRecovery::Consistent
    );
    assert_eq!(store.items, stage1);
    assert!(meta.transcript_edit_pending && meta.rollback_tried_with_tail);
    assert!(
        !store.rollback_pending(&mut meta).unwrap(),
        "the next rejection is Stage 2, not Stage 1 again"
    );
    assert_eq!(store.items, vec![user("a")]);
}

#[test]
fn offline_deletion_after_a_completed_commit_survives_a_recovery_crash() {
    let mut env = pending_with_queue();
    env.commit(true).unwrap();
    // Offline, the queued message is deleted from the saved transcript.
    env.external_write(&[user("a"), user("b"), user("c"), user("x")]);
    let (mut store, mut meta) = restart(&env);
    store.set_crash_hook(|p| p == CrashPoint::Meta);
    store
        .recover_on_start(&mut meta, &env.meta_path(), env.dir(), MAX)
        .unwrap_err();

    let (mut store, mut meta) = restart(&env);
    recover(&mut store, &mut meta, env.dir());
    assert!(!store.items.contains(&user("q")), "the deletion stands");
    assert!(store.read_pending_tail().unwrap().contains(&user("q")));
}

#[test]
fn retried_commit_does_not_record_turn_output_twice() {
    let mut env = Env::standard();
    env.external_write(&[user("a"), user("EDIT")]);
    adopted(env.load("between turns"));
    env.commit(true).unwrap();
    env.store.items.push(assistant("result"));
    env.store.set_crash_hook(|p| p == CrashPoint::PendingTail);
    env.commit(true).unwrap_err();
    env.store.clear_crash_hook();
    env.commit(true).unwrap();
    let tail = env.store.read_pending_tail().unwrap();
    assert_eq!(
        tail.iter().filter(|i| **i == assistant("result")).count(),
        1
    );
}

#[test]
fn stage1_crash_keeps_an_unsaved_queued_message() {
    let mut env = pending_with_queue();
    assert!(env.store.rollback_pending(&mut env.meta).unwrap());
    env.store.set_crash_hook(|p| p == CrashPoint::PendingTail);
    env.commit(false).unwrap_err();
    assert!(!read_items(&env.store.path).contains(&user("q")));

    let (mut store, mut meta) = restart(&env);
    recover(&mut store, &mut meta, env.dir());
    assert_eq!(store.items.iter().filter(|i| **i == user("q")).count(), 1);
    assert!(store.read_pending_tail().unwrap().contains(&user("q")));
}

#[test]
fn accepting_an_unsaved_adoption_saves_it_first() {
    let mut env = Env::standard();
    fs::write(env.dir().join("shot.png"), png(4, 4)).unwrap();
    env.external_write(&[user("a"), json!({"type": "image", "path": "shot.png"})]);
    adopted(env.load("between turns"));
    env.accept().unwrap();
    let accepted = env.store.items.clone();

    let (mut store, mut meta) = restart(&env);
    assert_eq!(
        recover(&mut store, &mut meta, env.dir()),
        StartRecovery::Consistent
    );
    assert!(!meta.transcript_edit_pending);
    assert_eq!(store.items, accepted);
    assert_eq!(env.last_good(), accepted);
}

#[test]
fn reformat_of_a_crashed_pending_commit_does_not_replay_its_items() {
    let mut env = pending_with_queue();
    env.store.set_crash_hook(|p| p == CrashPoint::Transcript);
    env.commit(true).unwrap_err();
    let saved = read_items(&env.store.path);
    assert!(saved.contains(&user("q")));
    fs::write(
        &env.store.path,
        serde_json::to_vec(&json!({ "items": saved })).unwrap(),
    )
    .unwrap();

    let (mut store, mut meta) = restart(&env);
    recover(&mut store, &mut meta, env.dir());
    assert_eq!(store.items, saved);
}

#[test]
fn offline_shrink_of_a_growing_edit_clears_the_growth_flag() {
    let mut env = Env::standard();
    let big = "x".repeat(4000);
    env.external_write(&[user("a"), user("b"), user("c"), user(&big)]);
    adopted(env.load("between turns"));
    env.commit(true).unwrap();
    assert!(env.disk_meta().edit_grew_context);
    env.external_write(&[user("a")]);

    let (mut store, mut meta) = restart(&env);
    assert_eq!(
        recover(&mut store, &mut meta, env.dir()),
        StartRecovery::PendingEdit
    );
    assert!(!meta.edit_grew_context);
}

#[test]
fn collapsed_call_copies_do_not_hide_a_replayed_message() {
    let mut env = Env::standard();
    let call = fn_call("c1", "run");
    env.external_write(&[user("a"), fn_call("c1", "x"), fn_call("c1", "y")]);
    adopted(env.load("mid-turn"));
    env.commit(true).unwrap();
    env.store.append_pending_tail(&user("q")).unwrap();
    env.store
        .write_inflight(std::slice::from_ref(&call))
        .unwrap();
    let (mut store, mut meta) = restart(&env);
    store.set_crash_hook(|p| p == CrashPoint::PendingTail);
    store
        .recover_on_start(&mut meta, &env.meta_path(), env.dir(), MAX)
        .unwrap_err();

    let (mut store, mut meta) = restart(&env);
    recover(&mut store, &mut meta, env.dir());
    assert_eq!(store.items, vec![user("a"), call, user("q")]);
}

#[test]
fn an_older_equal_message_is_not_taken_for_the_inflight_response() {
    let env = Env::new(
        vec![user("hi"), assistant("ok"), user("now run it")],
        vec![],
    );
    let call = fn_call("c1", "run");
    env.store
        .write_inflight(&[assistant("ok"), call.clone()])
        .unwrap();
    let (mut store, mut meta) = restart(&env);
    recover(&mut store, &mut meta, env.dir());
    assert_eq!(
        store.items,
        vec![
            user("hi"),
            assistant("ok"),
            user("now run it"),
            assistant("ok"),
            call
        ]
    );
}

#[test]
fn removing_a_failed_snapshot_retries_the_image() {
    let mut env = Env::standard();
    let block = json!({"type": "image", "path": "later.png"});
    env.external_write(&[user("a"), block.clone()]);
    adopted(env.load("between turns"));
    env.commit(true).unwrap();
    assert!(env.store.items[1]["snapshot"]["error"].is_string());
    fs::write(env.dir().join("later.png"), png(4, 4)).unwrap();
    // The model removes the snapshot field to retry.
    env.external_write(&[user("a"), block]);
    adopted(env.load("between turns"));
    assert!(env.store.items[1]["snapshot"]["sha256"].is_string());
}

#[test]
fn an_older_save_of_the_same_content_does_not_vouch_for_a_new_tail() {
    let mut env = Env::new(vec![user("a"), user("q")], vec![1]);
    env.external_write(&[user("a")]);
    adopted(env.load("between turns"));
    env.store.append_pending_tail(&user("q")).unwrap();
    // The next save targets `[a, q]`, the content meta.json already names.
    env.store.set_crash_hook(|p| p == CrashPoint::PendingTail);
    env.commit(true).unwrap_err();

    let (mut store, mut meta) = restart(&env);
    recover(&mut store, &mut meta, env.dir());
    assert_eq!(store.items, vec![user("a"), user("q")]);
}

#[test]
fn accepting_items_changed_in_place_saves_them_first() {
    let mut env = Env::standard();
    env.store.items.truncate(2);
    env.accept().unwrap();

    let (mut store, mut meta) = restart(&env);
    assert_eq!(
        recover(&mut store, &mut meta, env.dir()),
        StartRecovery::Consistent
    );
    assert_eq!(store.items, vec![user("a"), user("b")]);
    assert_eq!(env.last_good(), store.items);
}
