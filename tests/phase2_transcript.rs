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
    CrashPoint, EditOutcome, ImageInfo, Recovered, StartRecovery, TranscriptStore, viewed_images,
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

    /// The pending edit's in-memory tail.
    fn tail(&self) -> Vec<Value> {
        self.store.pending_tail().to_vec()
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
fn recover_full(store: &mut TranscriptStore, meta: &mut Meta, dir: &Path) -> Recovered {
    store
        .recover_on_start(meta, &dir.join(".state/meta.json"), dir, MAX)
        .unwrap()
}

/// [`recover_full`], keeping only the branch taken.
fn recover(store: &mut TranscriptStore, meta: &mut Meta, dir: &Path) -> StartRecovery {
    recover_full(store, meta, dir).branch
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
fn mid_turn_edit_keeps_the_turn_output_as_tail() {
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
    assert_eq!(env.tail(), vec![assistant("tool result")]);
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
fn between_turn_edit_has_an_empty_tail() {
    let mut env = Env::standard();
    env.external_write(&[user("a")]);
    let EditOutcome::Adopted { tail_kept, .. } = adopted(env.load("between turns")) else {
        unreachable!()
    };
    assert_eq!(tail_kept, 0);
    assert_eq!(env.tail(), Vec::<Value>::new());
    assert!(env.meta.transcript_edit_pending);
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
    assert_eq!(env.tail(), vec![assistant("t1"), assistant("t2")]);
    // The pre-edit snapshot survives consecutive unconfirmed edits.
    assert_eq!(env.meta.prev_cache_anchors, prev);
    assert_eq!(env.meta.transcript_edits, 2);

    // A second edit with no new output leaves the tail alone.
    env.external_write(&[user("a"), user("X"), user("C")]);
    adopted(env.load("between turns"));
    assert_eq!(env.tail(), vec![assistant("t1"), assistant("t2")]);

    // A queued user message survives too.
    let queued = user("queued");
    env.store.append_pending_tail(&queued);
    assert_eq!(
        env.tail(),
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
    assert_eq!(env.tail(), vec![assistant("t1")]);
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
    assert!(env.tail().is_empty());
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
        assert!(env.tail().is_empty());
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
    env.store.append_pending_tail(&queued);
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
    assert_eq!(env.tail(), vec![assistant("t1"), user("queued")]);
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
    assert!(env.tail().is_empty());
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
    assert!(env.tail().is_empty());
}

/// A committed session whose request (holding turn output not yet on disk) is in flight
/// while a detached job edits `transcript.json`. Returns the request and the edit.
fn edited_during_request() -> (Env, Vec<Value>, Vec<Value>) {
    let mut env = Env::standard();
    env.store.items.push(assistant("call"));
    env.store.items.push(user("result"));
    let sent = env.store.items.clone();
    let edit = vec![user("a"), user("EDIT"), user("c")];
    env.external_write(&edit);
    (env, sent, edit)
}

#[test]
fn acceptance_keeps_an_edit_made_while_the_request_was_in_flight() {
    let (mut env, sent, edit) = edited_during_request();
    env.accept().unwrap();
    assert_eq!(
        read_items(&env.store.path),
        edit,
        "the edit is not overwritten"
    );
    assert_eq!(env.last_good(), sent);
    assert!(!env.disk_meta().transcript_edit_pending);

    // The mid-turn check adopts it against the new last_good: the accepted items the file
    // lacks follow the edit, but only the turn output after the request is tail.
    env.meta.cache_anchors.push(sent.len());
    env.store.items.push(assistant("reply"));
    adopted(env.load("mid-turn"));
    assert_eq!(
        env.store.items,
        [
            edit.clone(),
            vec![assistant("call"), user("result"), assistant("reply")]
        ]
        .concat()
    );
    assert_eq!(env.tail(), vec![assistant("reply")]);
    assert!(env.meta.transcript_edit_pending);
    assert_eq!(env.meta.prev_cache_anchors, vec![1, 2, 3, 5]);
    env.commit(true).unwrap();
    assert_eq!(env.last_good(), sent, "the edit is not promoted");

    // Stage 1 restores the accepted request plus the reply, without repeating either.
    assert!(env.store.rollback_pending(&mut env.meta).unwrap());
    assert_eq!(
        env.store.items,
        [sent.clone(), vec![assistant("reply")]].concat()
    );
}

#[test]
fn acceptance_retry_after_its_own_rename_is_not_an_edit() {
    let mut env = Env::standard();
    env.store.items.push(assistant("call"));
    env.store.items.push(user("result"));
    let sent = env.store.items.clone();
    // The first attempt fails right after renaming transcript.json.
    env.store.set_crash_hook(|p| p == CrashPoint::Transcript);
    env.accept().unwrap_err();
    env.store.clear_crash_hook();
    env.accept().unwrap();
    assert_eq!(env.last_good(), sent);
    env.store.items.push(assistant("reply"));
    assert_eq!(env.load("mid-turn"), EditOutcome::Unchanged);
    assert_eq!(env.store.items, [sent, vec![assistant("reply")]].concat());
}

/// While the request ran, another program saved exactly the history that was sent. The hash this
/// store knows is still the one of its own last save.
#[test]
fn an_acceptance_does_not_take_an_equal_file_of_another_writer_for_an_edit() {
    for pending in [false, true] {
        let mut env = Env::standard();
        if pending {
            env.external_write(&[user("a"), user("edited")]);
            adopted(env.load("between turns"));
            env.commit(false).unwrap();
        }
        env.store.items.push(assistant("call"));
        env.store.items.push(user("result"));
        let sent = env.store.items.clone();
        let raw = TranscriptStore::serialize_items(&sent).unwrap();
        fs::write(&env.store.path, &raw).unwrap();
        assert_ne!(env.store.transcript_sha, sha256_hex(&raw));

        env.accept().unwrap();
        assert_eq!(env.last_good(), sent, "pending={pending}");
        assert_eq!(env.store.saved_len, sent.len(), "pending={pending}");
        assert!(env.tail().is_empty(), "pending={pending}");
        assert_eq!(env.disk_meta().transcript_sha, sha256_hex(&raw));
        env.store.items.push(assistant("reply"));
        assert_eq!(env.load("mid-turn"), EditOutcome::Unchanged);
        assert_eq!(env.store.items, [sent, vec![assistant("reply")]].concat());
        assert!(!env.meta.transcript_edit_pending, "pending={pending}");
    }
}

#[test]
fn an_acceptance_that_fails_after_last_good_leaves_nothing_to_restore_twice() {
    for pending in [false, true] {
        let mut env = Env::standard();
        if pending {
            env.external_write(&[user("a"), user("edited")]);
            adopted(env.load("between turns"));
        }
        // What crash recovery adds, or turn output while an edit is pending.
        env.store.append_pending_tail(&assistant("recovered"));
        env.commit(false).unwrap();
        assert_eq!(env.tail(), [assistant("recovered")], "pending={pending}");
        let sent = env.store.items.clone();

        env.store.set_crash_hook(|p| p == CrashPoint::LastGood);
        env.accept().unwrap_err();
        env.store.clear_crash_hook();
        assert_eq!(env.last_good(), sent, "pending={pending}");
        // The process goes on, and the next edit is rejected.
        env.commit(false).unwrap();
        env.external_write(&[user("bad")]);
        adopted(env.load("between turns"));
        env.store.rollback_pending(&mut env.meta).unwrap();
        assert_eq!(env.store.items, sent, "pending={pending}");
    }
}

/// Items that no accepted request included are not in `last_good`, so the rollback of a
/// later edit restores them from the tail. They are saved without a pending edit (a message
/// whose request failed), or written by an acceptance that failed before `last_good`: right
/// after `transcript.json`, or after it and the clean `meta.json` with an edit pending. The
/// saved boundary is past them then.
#[test]
fn items_saved_since_the_last_acceptance_survive_the_rollback_of_a_later_edit() {
    for (pending, fail_at) in [
        (false, None),
        (false, Some(CrashPoint::Transcript)),
        (true, Some(CrashPoint::Transcript)),
        (true, Some(CrashPoint::Meta)),
    ] {
        let case = format!("pending={pending}, fail_at={fail_at:?}");
        let mut env = Env::standard();
        let accepted = env.last_good();
        if pending {
            env.external_write(&[user("a"), user("edited")]);
            adopted(env.load("between turns"));
            env.commit(false).unwrap();
        }
        env.store.items.push(user("PRECIOUS"));
        if let Some(point) = fail_at {
            env.store.set_crash_hook(move |p| p == point);
            env.accept().unwrap_err();
            env.store.clear_crash_hook();
            assert_eq!(env.last_good(), accepted, "{case}");
            // The failed save wrote `transcript.json`, so they count as saved.
            let disk = read_items(&env.dir().join("transcript.json"));
            assert_eq!(disk.last(), Some(&user("PRECIOUS")), "{case}");
            assert_eq!(env.store.saved_len, env.store.items.len(), "{case}");
            env.commit(false).unwrap();
        } else {
            env.commit(false).unwrap();
        }
        assert_eq!(env.tail(), [user("PRECIOUS")], "{case}");
        env.external_write(&[user("bad")]);
        adopted(env.load("between turns"));
        assert!(env.store.rollback_pending(&mut env.meta).unwrap(), "{case}");
        assert_eq!(
            env.store.items,
            [accepted.clone(), vec![user("PRECIOUS")]].concat(),
            "{case}"
        );
        // Once a request with it is accepted, it is in `last_good` and leaves the tail.
        env.commit(false).unwrap();
        env.accept().unwrap();
        assert!(env.tail().is_empty(), "{case}");
    }
}

#[test]
fn a_repair_without_a_pending_edit_also_repairs_the_tail_and_survives_a_rollback() {
    let mut env = Env::standard();
    env.store.append_pending_tail(&assistant("image"));
    env.store.append_pending_tail(&user("note"));
    env.commit(false).unwrap();
    let strip = |items: &mut Vec<Value>| {
        for item in items.iter_mut().filter(|i| **i == assistant("image")) {
            *item = assistant("placeholder");
        }
    };
    assert!(env.store.rewrite_items(&mut env.meta, strip));
    assert!(!env.meta.transcript_edit_pending);
    let repaired = vec![assistant("placeholder"), user("note")];
    assert_eq!(env.tail(), repaired);
    env.commit(false).unwrap();
    assert_eq!(env.tail(), repaired);

    env.external_write(&[user("bad")]);
    adopted(env.load("between turns"));
    assert!(env.store.rollback_pending(&mut env.meta).unwrap());
    assert_eq!(env.store.items, [env.last_good(), repaired].concat());
}

#[test]
fn a_crash_while_accepting_never_presents_an_in_flight_edit_as_accepted() {
    let (mut dry, _, _) = edited_during_request();
    let log = install_hook(&mut dry, None);
    dry.accept().unwrap();
    let points = log.lock().unwrap().len();
    for k in 0..=points {
        let (mut env, sent, edit) = edited_during_request();
        let before = env.last_good();
        install_hook(&mut env, (k < points).then_some(k));
        assert_eq!(env.accept().is_err(), k < points, "crash #{k}");
        let (mut store, mut meta) = restart(&env);
        assert_eq!(
            recover(&mut store, &mut meta, env.dir()),
            StartRecovery::PendingEdit,
            "crash #{k}"
        );
        assert_eq!(store.items, edit, "crash #{k}");
        let last_good = read_items(&store.last_good_path);
        assert!(last_good == before || last_good == sent, "crash #{k}");
        assert!(
            meta.prev_cache_anchors
                .iter()
                .all(|&a| a <= last_good.len()),
            "crash #{k}"
        );
    }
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

    let recovered = recover_full(&mut store, &mut meta, env.dir());
    assert_eq!(recovered.branch, StartRecovery::PendingEdit);
    assert!(meta.transcript_edit_pending);
    assert_eq!(meta.prev_cache_anchors, vec![1, 2, 3]);
    assert!(meta.cache_anchors.is_empty());
    assert!(!meta.rollback_tried_with_tail);
    // The in-flight call is reported, not merged: the live items are the disk transcript.
    assert_eq!(recovered.interrupted, vec![assistant("call")]);
    assert_eq!(store.items, vec![user("a"), user("EDIT")]);
    assert_eq!(meta.transcript_sha, store.transcript_sha);
    assert!(store.pending_tail().is_empty(), "the tail does not survive");
    assert!(
        store.inflight_path.exists(),
        "inflight.json stays until the next commit"
    );
    assert_eq!(env.disk_meta().transcript_sha, store.transcript_sha);
    assert!(env.disk_meta().transcript_edit_pending);
    assert_eq!(read_items(&store.path), store.items);
    assert_eq!(read_items(&store.last_good_path).len(), 3);

    // With no tail, the first rollback is Stage 2: bare last_good.
    assert!(!store.rollback_pending(&mut meta).unwrap());
    assert_eq!(store.items, vec![user("a"), user("b"), user("c")]);
    assert_eq!(meta.cache_anchors, vec![1, 2, 3]);
    assert!(!meta.transcript_edit_pending);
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
        assert!(store.pending_tail().is_empty());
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

#[test]
fn restart_reports_inflight_calls_without_merging_them() {
    let env = Env::standard();
    let call = json!({"type": "function_call", "call_id": "c1", "arguments": "ls"});
    env.store
        .write_inflight(std::slice::from_ref(&call))
        .unwrap();

    // The first recovery crashes before its save finishes, so inflight.json is still there
    // and the next start reports the same calls.
    let (mut store, mut meta) = restart(&env);
    store.set_crash_hook(|p| p == CrashPoint::Meta);
    store
        .recover_on_start(&mut meta, &env.meta_path(), env.dir(), MAX)
        .unwrap_err();
    assert!(env.store.inflight_path.exists());

    let (mut store, mut meta) = restart(&env);
    let recovered = recover_full(&mut store, &mut meta, env.dir());
    assert_eq!(recovered.branch, StartRecovery::Consistent);
    assert_eq!(recovered.interrupted, vec![call.clone()]);
    assert_eq!(store.items, vec![user("a"), user("b"), user("c")]);
    assert_eq!(read_items(&store.path), store.items);
    assert!(
        store.inflight_path.exists(),
        "kept until the caller has saved its note"
    );

    // A crash before the caller's next commit: the calls are reported again.
    let (mut store, mut meta) = restart(&env);
    let again = recover_full(&mut store, &mut meta, env.dir());
    assert_eq!(again.interrupted, vec![call]);

    // The caller's next commit (carrying the note) removes inflight.json, and the next
    // start has nothing to report.
    store.items.push(user("[harness] note"));
    store.commit(false, &mut meta, &env.meta_path()).unwrap();
    assert!(!store.inflight_path.exists());
    let (mut store, mut meta) = restart(&env);
    let after = recover_full(&mut store, &mut meta, env.dir());
    assert!(after.interrupted.is_empty());
    assert_eq!(store.items.last(), Some(&user("[harness] note")));
}

/// A pending mid-turn edit, saved, whose tail is the turn's output plus a queued message.
fn pending_with_turn_output_and_queue() -> Env {
    let mut env = Env::standard();
    env.store.items.push(assistant("t1"));
    env.external_write(&[user("a"), user("B"), user("c")]);
    adopted(env.load("mid-turn"));
    env.store.append_pending_tail(&user("q"));
    env.commit(true).unwrap();
    assert_eq!(env.tail(), vec![assistant("t1"), user("q")]);
    env
}

#[test]
fn stage1_keeps_the_tail_in_process_but_a_restart_rolls_back_to_last_good() {
    // In process: Stage 1 restores last_good plus the tail.
    let mut env = pending_with_turn_output_and_queue();
    assert!(
        env.store.rollback_pending(&mut env.meta).unwrap(),
        "stage 1"
    );
    assert_eq!(
        env.store.items,
        vec![user("a"), user("b"), user("c"), assistant("t1"), user("q")]
    );
    env.commit(false).unwrap();
    assert!(env.disk_meta().rollback_tried_with_tail);

    // After a restart the edit is still pending, but the tail is gone: Stage 2.
    let env = pending_with_turn_output_and_queue();
    let (mut store, mut meta) = restart(&env);
    assert_eq!(
        recover(&mut store, &mut meta, env.dir()),
        StartRecovery::Consistent
    );
    assert!(meta.transcript_edit_pending);
    assert_eq!(
        store.items,
        vec![user("a"), user("B"), user("c"), assistant("t1"), user("q")]
    );
    assert!(store.pending_tail().is_empty());
    assert!(!store.rollback_pending(&mut meta).unwrap(), "stage 2");
    assert_eq!(store.items, vec![user("a"), user("b"), user("c")]);
    assert!(!meta.transcript_edit_pending);
    assert_eq!(meta.cache_anchors, vec![1, 2, 3]);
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
            let had_inflight = env.store.inflight_path.exists();
            let inflight = env.store.read_inflight().unwrap().unwrap_or_default();
            let disk_before = read_items(&env.store.path);
            let (mut store, mut meta) = restart(&env);
            let recovered = recover_full(&mut store, &mut meta, env.dir());
            assert_eq!(read_items(&store.last_good_path), last_good, "{label}");
            let tr = read_items(&store.path);
            assert_eq!(tr, store.items, "{label}");
            // inflight.json is reported, not merged, and left for the caller's next commit
            // (which saves the caller's note about it).
            assert_eq!(recovered.interrupted, inflight, "{label}: interrupted");
            assert_eq!(tr, disk_before, "{label}: recovery changed the transcript");
            assert_eq!(store.inflight_path.exists(), had_inflight, "{label}");
            assert!(
                store.pending_tail().is_empty(),
                "{label}: tail after restart"
            );
            assert!(
                tr == last_good || meta.transcript_edit_pending,
                "{label}: unaccepted transcript not pending"
            );
            if editing {
                assert!(
                    tr == before_last_good || meta.transcript_edit_pending,
                    "{label}: unaccepted edit not pending"
                );
                assert!(
                    !(tr.contains(&user("EDIT")) && !meta.transcript_edit_pending),
                    "{label}"
                );
            }
            // Recovery is idempotent.
            let (mut store2, mut meta2) = (TranscriptStore::new(env.dir()), meta.clone());
            let again = recover_full(&mut store2, &mut meta2, env.dir());
            assert_eq!(
                meta2.transcript_edit_pending, meta.transcript_edit_pending,
                "{label}"
            );
            assert_eq!(store2.items, store.items, "{label}");
            assert_eq!(
                again.interrupted, inflight,
                "{label}: reported until a commit"
            );
            // The caller's next commit (carrying its note) removes inflight.json.
            store2.commit(false, &mut meta2, &env.meta_path()).unwrap();
            assert!(!store2.inflight_path.exists(), "{label}");
        }
    }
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
    /// Crash recovery adds an item while no edit is pending.
    Recovered(u8),
    /// A plain item (a user message whose request failed, a harness note, an interrupted
    /// turn's output) saved with `commit(false)`, pending edit or not.
    Saved(u8),
    Rollback,
    Accept,
    /// A harness repair of the history, with turn output that is not saved yet.
    Rewrite {
        target: u8,
        drop: bool,
        unsaved: Option<u8>,
    },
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

/// What [`Op::Rewrite`] does: drops every item that says `target`, or adds one after it.
fn repair(items: &mut Vec<Value>, target: u8, drop: bool) {
    let text = letter(target);
    let hit = |i: &Value| *i == user(text) || *i == assistant(text);
    *items = items
        .iter()
        .flat_map(|i| match (hit(i), drop) {
            (false, _) => vec![i.clone()],
            (true, true) => vec![],
            (true, false) => vec![i.clone(), user("repair")],
        })
        .collect();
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
        3 => (0..3u8).prop_map(Op::Recovered),
        3 => (0..3u8).prop_map(Op::Saved),
        3 => Just(Op::Rollback),
        2 => Just(Op::Accept),
        3 => (0..3u8, any::<bool>(), prop::option::of(0..3u8))
            .prop_map(|(target, drop, unsaved)| Op::Rewrite { target, drop, unsaved }),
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
    /// No edit is pending, but `items` holds what was saved since the last acceptance (by
    /// crash recovery or a plain save) and `last_good` does not. A restart keeps this and
    /// empties the tail.
    unaccepted: bool,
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
            unaccepted: false,
            anchors,
            prev: Vec::new(),
            corrupt_disk: false,
            reformatted: false,
        }
    }

    fn accept_current(&mut self) {
        self.last_good = self.items.clone();
        self.tail.clear();
        self.unaccepted = false;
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
        self.unaccepted = false;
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
    assert_eq!(env.tail(), model.tail, "{label}: pending_tail");

    // CleanTerminalState: no pending state without an edit.
    if !model.pending {
        assert!(
            env.tail().is_empty() || model.unaccepted,
            "{label}: stray tail"
        );
        assert!(
            !disk_meta.edit_grew_context && !disk_meta.rollback_tried_with_tail,
            "{label}"
        );
        assert!(disk_meta.prev_cache_anchors.is_empty(), "{label}");
    }
    // An unaccepted transcript is always pending, unless crash recovery made it.
    if !model.corrupt_disk {
        let disk_items = read_items(&env.dir().join("transcript.json"));
        assert_eq!(disk_items, env.store.items, "{label}: disk items");
        assert!(
            disk_items == last_good || model.pending || model.unaccepted,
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
        // Without a pending edit, the tail holds what was saved since the last acceptance.
        model.tail.extend(tail.clone());
        model.pending = true;
        model.tried = false;
        model.items = [mutated, tail].concat();
    }
    env.commit(true).unwrap();
    model.saved();
}

/// Restarts the session from disk. Recovery saves its result, reports `inflight.json` in
/// `interrupted` without merging it, and removes the file.
fn restart_env(env: &mut Env, label: &str) -> Recovered {
    let inflight = env.store.read_inflight().unwrap().unwrap_or_default();
    let mut store = TranscriptStore::new(env.dir());
    let mut meta = env.disk_meta();
    let recovered = recover_full(&mut store, &mut meta, env.dir());
    env.store = store;
    env.meta = meta;
    assert_eq!(recovered.interrupted, inflight, "{label}: interrupted");
    assert!(env.tail().is_empty(), "{label}: tail survived a restart");
    // Phase 4 saves its note about the interrupted calls with the next commit, which is
    // what removes inflight.json.
    env.commit(false).unwrap();
    assert!(
        !env.store.inflight_path.exists(),
        "{label}: inflight.json left after the next commit"
    );
    recovered
}

fn resync(env: &Env, model: &mut Model, label: &str) {
    let last_good = env.last_good();
    assert!(
        model.accepted.contains(&last_good),
        "{label}: crash promoted unaccepted last_good {last_good:?}"
    );
    let tr = read_items(&env.dir().join("transcript.json"));
    assert_eq!(env.store.items, tr, "{label}");
    assert!(
        tr == last_good || env.meta.transcript_edit_pending || model.unaccepted,
        "{label}: unaccepted transcript not pending after recovery"
    );
    model.unaccepted = tr != last_good && !env.meta.transcript_edit_pending;
    model.items = env.store.items.clone();
    model.last_good = last_good;
    model.pending = env.meta.transcript_edit_pending;
    model.tried = env.meta.rollback_tried_with_tail;
    model.tail = env.tail();
    model.anchors = env.meta.cache_anchors.clone();
    model.prev = env.meta.prev_cache_anchors.clone();
    model.saved();
    if !model.pending {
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
            // meta.json still describes the file if its raw or canonical digest matches
            // (an empty transcript has no keys to reverse, so it can still match).
            let raw = fs::read(env.dir().join("transcript.json")).unwrap();
            let canon = TranscriptStore::serialize_items(&read_items(&env.store.path)).unwrap();
            let meta_sha = env.disk_meta().transcript_sha;
            model.reformatted = sha256_hex(&raw) != meta_sha && sha256_hex(&canon) != meta_sha;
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
            env.store.append_pending_tail(&item);
            model.tail.push(item.clone());
            model.items.push(item);
            env.commit(true).unwrap();
            model.saved();
        }
        Op::Recovered(t) => {
            if model.pending {
                return;
            }
            let item = assistant(letter(*t));
            env.store.append_pending_tail(&item);
            model.tail.push(item.clone());
            model.items.push(item);
            model.unaccepted = true;
            env.commit(false).unwrap();
            model.saved();
        }
        Op::Saved(t) => {
            // Pushed straight onto the items: the save itself adds it to the tail.
            let item = user(&format!("s{}", letter(*t)));
            env.store.items.push(item.clone());
            model.tail.push(item.clone());
            model.items.push(item);
            if !model.pending {
                model.unaccepted = true;
            }
            env.commit(false).unwrap();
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
            if !model.pending && !model.unaccepted {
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
        Op::Rewrite {
            target,
            drop,
            unsaved,
        } => {
            if !model.pending && !model.unaccepted {
                return;
            }
            // Joins the tail with the repair while an edit is pending, else with the note.
            let mut late = Vec::new();
            if let Some(t) = unsaved {
                let item = assistant(letter(*t));
                env.store.items.push(item.clone());
                model.items.push(item.clone());
                if model.pending {
                    model.tail.push(item);
                } else {
                    late.push(item);
                }
            }
            let before = model.items.clone();
            repair(&mut model.items, *target, *drop);
            let changed = env
                .store
                .rewrite_items(&mut env.meta, |items| repair(items, *target, *drop));
            assert_eq!(changed, model.items != before, "{label}: changed");
            if changed {
                repair(&mut model.tail, *target, *drop);
                repair(&mut late, *target, *drop);
                assert_eq!(env.tail(), model.tail, "{label}: repaired tail");
                let first = first_diff(&before, &model.items);
                model.anchors.retain(|a| *a <= first);
            }
            // Added before the save: it joins the tail once, and nothing else does.
            let note = user("note");
            env.store.append_pending_tail(&note);
            model.tail.extend(late);
            model.tail.push(note.clone());
            model.items.push(note);
            env.commit(false).unwrap();
            model.saved();
        }
        Op::Restart { inflight } => {
            if *inflight {
                env.store.write_inflight(&[assistant("call")]).unwrap();
            }
            // Predict the `StartResume` branch from what is on disk. In-flight calls are
            // reported, never merged, so they do not change the items; the tail is lost.
            model.tail.clear();
            let expected = if model.corrupt_disk {
                model.items = model.last_good.clone();
                model.clear_pending();
                StartRecovery::RestoredLastGood
            } else if !model.reformatted {
                StartRecovery::Consistent
            } else if model.items == model.last_good {
                // meta.json describes another transcript, so its anchors are dropped.
                model.clear_pending();
                model.anchors.clear();
                StartRecovery::CommittedLastGood
            } else {
                // A transcript meta.json does not describe is an unaccepted edit.
                if !model.pending {
                    model.prev = model.anchors.clone();
                }
                model.pending = true;
                model.tried = false;
                model.anchors.clear();
                StartRecovery::PendingEdit
            };
            let recovered = restart_env(env, label);
            assert_eq!(recovered.branch, expected, "{label}");
            model.saved();
        }
        Op::CrashEdit { m, tail, at } => {
            let base = env.store.items.clone();
            let tail_v = tail_items(tail);
            let mutated = mutate(&base, m);
            if mutated == base && !model.pending {
                // A no-op edit on a clean session is a good save: it may reach last_good.
                let candidate = [base.clone(), tail_v.clone()].concat();
                if !model.accepted.contains(&candidate) {
                    model.accepted.push(candidate);
                }
            }
            let counter = Arc::new(AtomicUsize::new(0));
            let crash_at = *at;
            env.store
                .set_crash_hook(move |_| counter.fetch_add(1, Ordering::SeqCst) == crash_at);
            let mut edit_written = false;
            let crashed = (|| -> Result<(), SessionError> {
                env.store.write_inflight(&[assistant("call")])?;
                env.store.items.extend(tail_v.clone());
                write_external(env, &mutated, false);
                edit_written = true;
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
                let raw = fs::read(env.dir().join("transcript.json")).unwrap();
                let disk: Option<Vec<Value>> = serde_json::from_slice::<Value>(&raw)
                    .ok()
                    .and_then(|d| d["items"].as_array().cloned());
                // The pending save marks meta.json pending before it writes the edited
                // transcript. A crash before the edit proves nothing: the file from the last
                // save may already hold the same items.
                let edited = [mutated.clone(), tail_v.clone()].concat();
                if edit_written
                    && (mutated != base || model.pending)
                    && disk.as_ref() == Some(&edited)
                    && edited != last_good
                {
                    assert!(
                        env.disk_meta().transcript_edit_pending,
                        "{label}: transcript.json written before meta.json marked it pending"
                    );
                }
                restart_env(env, label);
                // Recovery keeps exactly what is on disk (or last_good if it is unusable).
                assert_eq!(
                    env.store.items,
                    disk.unwrap_or_else(|| last_good.clone()),
                    "{label}: recovered items"
                );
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
        Rewrite {
            target: 2,
            drop: false,
            unsaved: Some(2),
        },
        Rewrite {
            target: 1,
            drop: true,
            unsaved: None,
        },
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
    // What crash recovery adds without a pending edit, through a repair, an edit and its
    // rollback, a restart, and an acceptance.
    run_ops(&[
        Recovered(0),
        Rewrite {
            target: 0,
            drop: false,
            unsaved: Some(0),
        },
        Edit {
            m: Append(1),
            tail: vec![2],
            bare: false,
        },
        Rollback,
        Rollback,
        Recovered(1),
        Accept,
        Edit {
            m: Append(2),
            tail: vec![],
            bare: false,
        },
        Rollback,
        Recovered(2),
        Restart { inflight: false },
        Recovered(0),
        Edit {
            m: DropLast(1),
            tail: vec![],
            bare: false,
        },
        Rollback,
    ]);
    // The edit drops the recovered item and the tail adds an equal one, so the transcript the
    // edit would save is already on disk. Crash before the edit and at each write of its save.
    for at in 0..4 {
        run_ops(&[
            Recovered(0),
            CrashEdit {
                m: DropLast(1),
                tail: vec![0],
                at,
            },
        ]);
    }
    // Reformatting an emptied transcript leaves its canonical digest unchanged: Consistent.
    run_ops(&[
        Edit {
            m: DropLast(1),
            tail: vec![],
            bare: false,
        },
        Edit {
            m: DropLast(2),
            tail: vec![],
            bare: false,
        },
        Reformat,
        Restart { inflight: false },
    ]);
}

/// Without a save after it (an unreadable edit holds the file), a repair still leaves the
/// boundary between saved and unsaved items where it was.
#[test]
fn a_repair_moves_the_saved_boundary_with_the_items() {
    for drop in [false, true] {
        let mut env = Env::standard();
        env.meta.cache_anchors = vec![1, 2, 3];
        env.store.items.push(assistant("t1"));
        assert!(
            env.store
                .rewrite_items(&mut env.meta, |items| repair(items, 1, drop))
        );
        assert_eq!(
            env.meta.cache_anchors,
            if drop { vec![1] } else { vec![1, 2] }
        );
        assert_eq!(env.store.saved_len, if drop { 2 } else { 4 });
        assert!(env.tail().is_empty(), "no edit is pending");

        env.external_write(&[user("edited")]);
        adopted(env.load("mid-turn"));
        assert_eq!(env.store.items, [user("edited"), assistant("t1")]);
        assert_eq!(env.tail(), [assistant("t1")]);
    }
}

/// The edit leaves call `p` open at the end of the saved part, and the turn output after it
/// answers only the first of its own two calls.
#[test]
fn pairing_calls_across_the_saved_boundary_keeps_the_tail_for_every_provider() {
    use barehand::providers::{AnthropicProvider, ChatProvider, ResponsesProvider};
    type Pair = fn(&[Value]) -> Vec<Value>;
    let call = |id: &str| json!({"type": "function_call", "call_id": id, "name": "bash", "arguments": "{}"});
    let uses = |ids: &[&str]| {
        let blocks: Vec<Value> = ids
            .iter()
            .map(|id| json!({"type": "tool_use", "id": id, "name": "bash", "input": {}}))
            .collect();
        json!({"role": "assistant", "content": blocks})
    };
    let chat = |ids: &[&str]| {
        let calls: Vec<Value> = ids
            .iter()
            .map(|id| json!({"id": id, "type": "function", "function": {"name": "bash", "arguments": "{}"}}))
            .collect();
        json!({"role": "assistant", "content": null, "tool_calls": calls})
    };
    // Provider, pairing, the open call, the turn output, and its length once paired
    // (Anthropic merges the missing result into the message that holds the other one).
    let cases: [(&str, Pair, Value, Vec<Value>, usize); 3] = [
        (
            "responses",
            ResponsesProvider::pair_calls,
            call("p"),
            vec![
                call("t1"),
                call("t2"),
                json!({"type": "function_call_output", "call_id": "t1", "output": "ok"}),
            ],
            4,
        ),
        (
            "anthropic",
            AnthropicProvider::pair_calls,
            uses(&["p"]),
            vec![
                uses(&["t1", "t2"]),
                json!({"role": "user", "content": [
                    {"type": "tool_result", "tool_use_id": "t1", "content": "ok"}]}),
            ],
            2,
        ),
        (
            "chat",
            ChatProvider::pair_calls,
            chat(&["p"]),
            vec![
                chat(&["t1", "t2"]),
                json!({"role": "tool", "tool_call_id": "t1", "content": "ok"}),
            ],
            3,
        ),
    ];
    for (name, pair, open, output, paired_len) in cases {
        let mut env = Env::standard();
        env.store.items.extend(output.clone());
        env.external_write(&[user("edited"), open]);
        adopted(env.load("mid-turn"));
        let before = env.store.items.clone();
        assert!(
            env.store
                .rewrite_items(&mut env.meta, |items| *items = pair(items)),
            "{name}"
        );
        assert_eq!(env.store.items, pair(&before), "{name}");
        assert_eq!(env.store.saved_len, 3, "{name}: the edit and p's result");
        let mut tail = pair(&output);
        assert_eq!(tail.len(), paired_len, "{name}");
        assert_eq!(env.tail(), tail, "{name}");

        // Only the note joins the tail after the repair.
        env.store.append_pending_tail(&user("note"));
        env.commit(false).unwrap();
        tail.push(user("note"));
        assert_eq!(env.tail(), tail, "{name}");
        assert!(env.store.rollback_pending(&mut env.meta).unwrap());
        let restored = [env.last_good(), tail].concat();
        assert_eq!(env.store.items, restored, "{name}");
        assert_eq!(pair(&restored), restored, "{name}: no open call");
    }
}

/// Nothing can be rolled back to an unreadable `last_good`, but the live transcript is fine.
#[test]
fn an_unreadable_last_good_blocks_neither_another_edit_nor_a_restart() {
    unusable_last_good(|good| fs::write(good, "broken").unwrap());
}

#[cfg(unix)]
#[test]
fn a_last_good_without_read_permission_blocks_neither_another_edit_nor_a_restart() {
    use std::os::unix::fs::PermissionsExt;
    unusable_last_good(|good| {
        fs::set_permissions(good, fs::Permissions::from_mode(0o000)).unwrap();
        if fs::read(good).is_ok() {
            // Root reads it anyway.
            fs::write(good, "broken").unwrap();
        }
    });
}

fn unusable_last_good(spoil: impl Fn(&Path)) {
    let mut env = Env::standard();
    env.external_write(&[user("first edit")]);
    adopted(env.load("between turns"));
    env.commit(false).unwrap();
    let good = env.store.last_good_path.clone();
    spoil(&good);

    // No token estimate, so growth would be judged against `last_good`.
    assert_eq!(env.store.context_est, None);
    env.external_write(&[user("second edit")]);
    adopted(env.load("between turns"));
    assert!(env.store.rollback_pending(&mut env.meta).is_err());
    env.commit(false).unwrap();

    let (mut store, mut meta) = restart(&env);
    let branch = recover(&mut store, &mut meta, env.dir());
    assert_eq!(branch, StartRecovery::Consistent);
    assert_eq!(store.items, [user("second edit")]);
    assert!(meta.transcript_edit_pending);

    // Edited while no process ran.
    env.external_write(&[user("third edit")]);
    let (mut store, mut meta) = restart(&env);
    let branch = recover(&mut store, &mut meta, env.dir());
    assert_eq!(branch, StartRecovery::PendingEdit);
    assert_eq!(store.items, [user("third edit")]);
    let usable = |good: &Path| fs::read(good).is_ok_and(|raw| raw != b"broken");
    assert!(!usable(&good), "nothing is promoted");

    // Acceptance replaces it.
    store.confirm_accepted(&mut meta, &env.meta_path()).unwrap();
    assert_eq!(read_items(&good), [user("third edit")]);
    spoil(&good);

    // Without either file there is nothing to start from.
    fs::write(&env.store.path, "broken").unwrap();
    let (mut store, mut meta) = restart(&env);
    let path = env.meta_path();
    assert!(
        store
            .recover_on_start(&mut meta, &path, env.dir(), MAX)
            .is_err()
    );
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
                // An acceptance that already promoted last_good never leaves the session
                // pending: the pending state in meta.json (prev_cache_anchors, growth) describes
                // the previous last_good, so a later rollback would pair it with the new one.
                assert!(
                    !(meta.transcript_edit_pending
                        && read_items(&store.last_good_path) == accepting),
                    "{label}: accepted transcript still pending"
                );
                assert!(
                    store.pending_tail().is_empty(),
                    "{label}: tail after restart"
                );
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
    env.store.append_pending_tail(&user("q"));
    assert_eq!(
        env.tail(),
        vec![assistant("t1"), assistant("t2"), user("q")]
    );
    env.external_write(&[user("a"), user("B"), user("D")]);
    adopted(env.load("mid-turn"));
    assert_eq!(
        env.tail(),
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
fn crash_during_stage1_commit_recovers_pending_and_rolls_back_to_last_good() {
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
    assert_eq!(
        recover(&mut store, &mut meta, env.dir()),
        StartRecovery::PendingEdit
    );
    assert!(!meta.rollback_tried_with_tail);
    // The tail did not survive the restart, so the next rejection is Stage 2.
    assert!(!store.rollback_pending(&mut meta).unwrap(), "stage 2");
    assert_eq!(store.items, vec![user("a"), user("b"), user("c")]);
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

    // Another reformat, and a save without a look at it: that is no edit to keep a copy of.
    env.external_write(&edited);
    env.commit(false).unwrap();
    let saved = read_items(&env.dir().join("transcript.json"));
    assert_eq!(saved[1]["snapshot"], pinned);
    let copies = fs::read_dir(env.dir().join(".state"))
        .unwrap()
        .filter(|entry| {
            let name = entry.as_ref().unwrap().file_name();
            name.to_string_lossy().starts_with("replaced_edit")
        });
    assert_eq!(copies.count(), 0);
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
    // Accept, then crash right after last_good is promoted, before the clean meta.json.
    env.store.set_crash_hook(|p| p == CrashPoint::LastGood);
    env.accept().unwrap_err();
    assert_eq!(env.last_good().len(), 4);

    let (mut store, mut meta) = restart(&env);
    recover(&mut store, &mut meta, env.dir());
    assert!(!meta.transcript_edit_pending, "the acceptance landed");
    assert!(store.pending_tail().is_empty());
    assert!(!store.rollback_pending(&mut meta).unwrap());
    assert_eq!(store.items.len(), 4, "no duplicated tail");
}

#[test]
fn external_reversion_to_last_good_is_clean_on_start() {
    let mut env = Env::standard();
    env.store.items.push(assistant("t1"));
    env.external_write(&[user("a"), user("B"), user("c")]);
    adopted(env.load("mid-turn"));
    env.commit(true).unwrap();
    env.external_write(&[user("a"), user("b"), user("c")]);
    let (mut store, mut meta) = restart(&env);
    assert_eq!(
        recover(&mut store, &mut meta, env.dir()),
        StartRecovery::CommittedLastGood
    );
    assert!(!meta.transcript_edit_pending);
    assert!(meta.prev_cache_anchors.is_empty());
    assert_eq!(store.items, vec![user("a"), user("b"), user("c")]);
    assert_eq!(read_items(&store.path), store.items);
    assert!(store.pending_tail().is_empty());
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
fn clean_turn_crash_before_last_good_is_pending_and_reports_the_call() {
    let mut env = Env::standard();
    env.store.write_inflight(&[assistant("call")]).unwrap();
    env.store.items.push(assistant("call"));
    env.store.items.push(user("result"));
    env.store.set_crash_hook(|p| p == CrashPoint::Transcript);
    env.commit(true).unwrap_err();
    let (mut store, mut meta) = restart(&env);
    // transcript.json is ahead of both meta.json and last_good: an unaccepted transcript.
    let recovered = recover_full(&mut store, &mut meta, env.dir());
    assert_eq!(recovered.branch, StartRecovery::PendingEdit);
    assert_eq!(recovered.interrupted, vec![assistant("call")]);
    assert_eq!(
        store.items,
        vec![
            user("a"),
            user("b"),
            user("c"),
            assistant("call"),
            user("result")
        ]
    );
    assert!(store.pending_tail().is_empty());
    assert!(!store.rollback_pending(&mut meta).unwrap(), "stage 2");
    assert_eq!(store.items, vec![user("a"), user("b"), user("c")]);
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
    // The acceptance promotes last_good = [a], then crashes before the clean meta.json.
    store.set_crash_hook(|p| p == CrashPoint::LastGood);
    store
        .confirm_accepted(&mut meta, &env.meta_path())
        .unwrap_err();
    assert_eq!(env.last_good(), vec![user("a")]);
    let (mut store, mut meta) = restart(&env);
    recover(&mut store, &mut meta, env.dir());
    assert_eq!(store.items, vec![user("a")]);
    // A rejection after the restart must not restore anchors of the old [a, b, c].
    store.rollback_pending(&mut meta).unwrap();
    assert_eq!(store.items, vec![user("a")]);
    assert!(
        meta.cache_anchors.iter().all(|&a| a <= 1),
        "{:?}",
        meta.cache_anchors
    );
    assert!(!meta.transcript_edit_pending);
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

/// A pending edit (adopted mid-turn and saved) with a queued message not yet saved.
fn pending_with_queue() -> Env {
    let mut env = Env::standard();
    env.external_write(&[user("a"), user("b"), user("c"), user("x")]);
    adopted(env.load("mid-turn"));
    env.commit(true).unwrap();
    env.store.append_pending_tail(&user("q"));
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
    // Acceptance writes transcript.json (with the queued message) before last_good.
    env.store.set_crash_hook(|p| p == CrashPoint::Transcript);
    env.accept().unwrap_err();

    let (mut store, mut meta) = restart(&env);
    assert_eq!(
        recover(&mut store, &mut meta, env.dir()),
        StartRecovery::PendingEdit
    );
    assert!(meta.transcript_edit_pending, "acceptance never landed");
    assert_eq!(store.items.iter().filter(|i| **i == user("q")).count(), 1);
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
    env.store.set_crash_hook(|p| p == CrashPoint::Transcript);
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
    assert_eq!(
        recover(&mut store, &mut meta, env.dir()),
        StartRecovery::PendingEdit
    );
    assert!(!meta.rollback_tried_with_tail);
    // Without a tail after the restart, the next rejection is Stage 2.
    assert!(!store.rollback_pending(&mut meta).unwrap());
    assert_eq!(store.items, vec![user("a")]);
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

#[test]
fn turn_output_pushed_while_pending_reaches_the_tail_on_commit() {
    let mut env = Env::standard();
    env.external_write(&[user("a"), user("EDIT")]);
    adopted(env.load("between turns"));
    env.commit(true).unwrap();
    // A pending turn: output is appended and committed without a new adoption.
    assert!(env.tail().is_empty());
    env.store.items.push(assistant("result"));
    env.commit(true).unwrap();
    assert_eq!(env.tail(), vec![assistant("result")]);
    // A second commit with nothing new does not record it again.
    env.commit(true).unwrap();
    assert_eq!(env.tail(), vec![assistant("result")]);
    assert!(env.store.rollback_pending(&mut env.meta).unwrap());
    assert!(
        env.store.items.contains(&assistant("result")),
        "stage 1 keeps it"
    );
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
        env.store.append_pending_tail(&user("q"));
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
fn stage2_interrupted_before_its_save_finishes_stage2_next_time() {
    let mut env = Env::new(vec![user("a")], vec![1]);
    env.store.items.push(assistant("t1"));
    env.external_write(&[user("a"), user("EDIT")]);
    adopted(env.load("mid-turn"));
    env.commit(true).unwrap();
    assert!(env.store.rollback_pending(&mut env.meta).unwrap());
    env.commit(false).unwrap();
    let stage1 = read_items(&env.store.path);
    // Stage 2 drops the tail, then the process dies before the caller's save.
    assert!(!env.store.rollback_pending(&mut env.meta).unwrap());
    assert!(env.tail().is_empty());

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
    assert!(meta.transcript_edit_pending);
}

#[test]
fn retried_commit_does_not_record_turn_output_twice() {
    let mut env = Env::standard();
    env.external_write(&[user("a"), user("EDIT")]);
    adopted(env.load("between turns"));
    env.commit(true).unwrap();
    env.store.items.push(assistant("result"));
    // The pending commit records the tail, then crashes at its first meta.json write.
    env.store.set_crash_hook(|p| p == CrashPoint::Meta);
    env.commit(true).unwrap_err();
    env.store.clear_crash_hook();
    env.commit(true).unwrap();
    let tail = env.tail();
    assert_eq!(
        tail.iter().filter(|i| **i == assistant("result")).count(),
        1
    );
}

#[test]
fn stage1_crash_after_its_transcript_write_keeps_the_queued_message() {
    let mut env = pending_with_queue();
    assert!(env.store.rollback_pending(&mut env.meta).unwrap());
    assert_eq!(
        env.store.items,
        vec![user("a"), user("b"), user("c"), user("q")]
    );
    env.store.set_crash_hook(|p| p == CrashPoint::Transcript);
    env.commit(false).unwrap_err();
    assert!(env.disk_meta().transcript_edit_pending);

    let (mut store, mut meta) = restart(&env);
    assert_eq!(
        recover(&mut store, &mut meta, env.dir()),
        StartRecovery::PendingEdit
    );
    assert_eq!(store.items.iter().filter(|i| **i == user("q")).count(), 1);
    assert!(store.pending_tail().is_empty());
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

#[test]
fn failed_acceptance_retry_still_writes_clean_meta_before_last_good() {
    let mut env = Env::standard();
    env.external_write(&[user("a"), user("B")]);
    adopted(env.load("between turns"));
    env.commit(false).unwrap();
    // The first attempt fails at its first write; memory still says pending, as disk does.
    env.store.set_crash_hook(|p| p == CrashPoint::Transcript);
    env.accept().unwrap_err();
    assert!(env.meta.transcript_edit_pending);
    // The retry crashes right after promoting last_good: meta.json must already be clean,
    // so no pending meta.json carries anchors for the old last_good.
    env.store.set_crash_hook(|p| p == CrashPoint::LastGood);
    env.accept().unwrap_err();
    assert_eq!(env.last_good(), vec![user("a"), user("B")]);
    assert!(!env.disk_meta().transcript_edit_pending);
    assert!(env.disk_meta().prev_cache_anchors.is_empty());
}

#[test]
fn committed_last_good_after_a_crash_drops_anchors_meta_no_longer_vouches_for() {
    let mut env = Env::standard();
    // A clean good save that shortens the transcript crashes after promoting last_good,
    // before meta.json (anchors [1, 2, 3]) is rewritten.
    env.store.items.truncate(1);
    env.store.set_crash_hook(|p| p == CrashPoint::LastGood);
    env.commit(true).unwrap_err();
    let (mut store, mut meta) = restart(&env);
    assert_eq!(
        recover(&mut store, &mut meta, env.dir()),
        StartRecovery::CommittedLastGood
    );
    assert!(meta.cache_anchors.is_empty());
    assert!(env.disk_meta().cache_anchors.is_empty());
}

#[test]
fn image_views_allow_replacement_but_not_reordering() {
    let dir = TempDir::new().unwrap();
    let a = sha256_hex(&png(4, 4));
    let b = sha256_hex(&png(5, 5));
    fs::write(dir.path().join(format!("{a}.png")), png(4, 4)).unwrap();
    fs::write(dir.path().join(format!("{b}.png")), png(5, 5)).unwrap();
    let with = |block: Value| json!({"role": "user", "content": [block]});
    let path_block = |path: &str, sha: &str| json!({"type": "image", "path": path, "snapshot": {"path": path, "sha256": sha, "ext": "png"}});

    // Replacing an image's path (and so its pinned bytes) is a view of the new image.
    let old = [user("a"), with(path_block("one.png", &a))];
    let new = [user("a"), with(path_block("two.png", &b))];
    let infos = viewed_images(&old, &new, dir.path(), MAX).expect("a view");
    assert_eq!(infos.len(), 1);
    assert_eq!(infos[0].path, "two.png");
    assert_eq!(infos[0].width, Some(5));

    // Replacing a native inline image's payload is a view too.
    let native = |data: &str| json!({"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": data}});
    let old = [user("a"), with(native("AAAA"))];
    let new = [user("a"), with(native("BBBB"))];
    assert!(viewed_images(&old, &new, dir.path(), MAX).is_some());

    // Reordering the conversation is not, even with a new image appended.
    let old = [user("a"), user("b")];
    let new = [user("b"), user("a"), with(path_block("one.png", &a))];
    assert!(viewed_images(&old, &new, dir.path(), MAX).is_none());
}

#[test]
fn recovery_never_restores_anchors_past_the_end_of_last_good() {
    // A clean good save that shortens the history crashes after promoting last_good, so
    // meta.json still holds anchors [1, 2, 3] for the longer transcript.
    let crashed = || {
        let mut env = Env::standard();
        env.store.items.truncate(1);
        env.store.set_crash_hook(|p| p == CrashPoint::LastGood);
        env.commit(true).unwrap_err();
        env
    };

    // Then transcript.json is corrupted: the fallback to last_good keeps only anchor 1.
    let env = crashed();
    fs::write(env.dir().join("transcript.json"), "{ broken").unwrap();
    let (mut store, mut meta) = restart(&env);
    assert_eq!(
        recover(&mut store, &mut meta, env.dir()),
        StartRecovery::RestoredLastGood
    );
    assert_eq!(meta.cache_anchors, vec![1]);

    // Or edited offline: the pending edit's rollback anchors fit last_good.
    let env = crashed();
    env.external_write(&[user("A")]);
    let (mut store, mut meta) = restart(&env);
    assert_eq!(
        recover(&mut store, &mut meta, env.dir()),
        StartRecovery::PendingEdit
    );
    assert_eq!(meta.prev_cache_anchors, vec![1]);
    assert!(!store.rollback_pending(&mut meta).unwrap(), "stage 2");
    assert_eq!(meta.cache_anchors, vec![1]);
}

/// A store opened again on `env` after a switch from the Responses API to Anthropic, with
/// `transcript.json` replaced by what `edit` makes of the old and the converted content.
fn restart_after_switch(
    edit: impl Fn(&[u8], &[u8]) -> Vec<u8>,
) -> (Env, Vec<Value>, Vec<u8>, StartRecovery) {
    use barehand::config::ProviderKind::{Anthropic, OpenaiResponses};
    let mut env = Env::new(
        vec![
            json!({"type": "message", "role": "user",
                   "content": [{"type": "input_text", "text": "q"}]}),
            json!({"type": "function_call", "call_id": "c", "name": "bash", "arguments": "{}"}),
            json!({"type": "function_call_output", "call_id": "c", "output": "o"}),
        ],
        vec![],
    );
    let path = env.store.path.clone();
    let old = fs::read(&path).unwrap();
    let meta_path = env.meta_path();
    env.store
        .switch_api(OpenaiResponses, Anthropic, &mut env.meta, &meta_path)
        .unwrap();
    let converted = env.store.items.clone();
    let edited = edit(&old, &fs::read(&path).unwrap());
    fs::write(&path, &edited).unwrap();
    env.store = TranscriptStore::new(env.dir());
    let dir = env.dir().to_path_buf();
    let recovered = env
        .store
        .recover_on_start(&mut env.meta, &meta_path, &dir, MAX)
        .unwrap();
    (env, converted, edited, recovered.branch)
}

fn stale_edits(env: &Env) -> Vec<Vec<u8>> {
    let files = fs::read_dir(env.dir().join(".state")).unwrap();
    files
        .map(|entry| entry.unwrap().path())
        .filter(|path| path.to_string_lossy().contains("stale_edit."))
        .map(|path| fs::read(path).unwrap())
        .collect()
}

#[test]
fn a_restart_sets_an_edit_in_the_old_format_aside() {
    let (env, converted, edited, branch) = restart_after_switch(|old, _| old.to_vec());
    assert_eq!(branch, StartRecovery::RestoredLastGood);
    assert_eq!(env.store.items, converted);
    assert!(!env.meta.transcript_edit_pending);
    assert_eq!(stale_edits(&env), [edited]);
    let live = fs::read(&env.store.path).unwrap();
    assert_eq!(live, TranscriptStore::serialize_items(&converted).unwrap());
}

#[test]
fn a_restart_does_not_question_what_was_saved() {
    // The store itself saved an item that would be refused as an edit.
    let (mut env, _, _, branch) = restart_after_switch(|_, converted| converted.to_vec());
    assert_eq!(branch, StartRecovery::Consistent);
    env.store
        .items
        .push(json!({"role": "tool", "tool_call_id": "x", "content": "o"}));
    let items = env.store.items.clone();
    let meta_path = env.meta_path();
    env.store.commit(false, &mut env.meta, &meta_path).unwrap();
    let dir = env.dir().to_path_buf();
    let mut store = TranscriptStore::new(&dir);
    let recovered = store
        .recover_on_start(&mut env.meta, &meta_path, &dir, MAX)
        .unwrap();
    assert_eq!(recovered.branch, StartRecovery::Consistent);
    assert_eq!(store.items, items);
    assert!(stale_edits(&env).is_empty());
}

#[test]
fn a_restart_adopts_an_edit_in_the_new_format() {
    let (env, converted, _, branch) = restart_after_switch(|_, converted| {
        String::from_utf8(converted.to_vec())
            .unwrap()
            .replace("\"q\"", "\"edited\"")
            .into_bytes()
    });
    assert_eq!(branch, StartRecovery::PendingEdit);
    assert!(env.meta.transcript_edit_pending);
    assert_ne!(env.store.items, converted);
    assert_eq!(env.store.items[0]["content"][0]["text"], "edited");
    assert!(stale_edits(&env).is_empty());
}

#[test]
fn an_edit_in_the_old_format_is_set_aside_and_the_history_is_saved_again() {
    let (mut env, converted, _, _) = restart_after_switch(|_, converted| converted.to_vec());
    // Not saved yet when the edit comes.
    env.store
        .items
        .push(json!({"role": "user", "content": "new"}));
    let items = env.store.items.clone();
    env.store.write_inflight(&[json!({"x": 1})]).unwrap();
    let stale = br#"{"items": [{"type": "message", "role": "user", "content": "old"}]}"#;
    fs::write(&env.store.path, stale).unwrap();
    let EditOutcome::SetAside { error, saved_as } = env.load("mid-turn") else {
        panic!("not set aside");
    };
    assert!(error.contains("openai-responses"), "{error}");
    assert_eq!(fs::read(saved_as).unwrap(), stale);
    assert_eq!(env.store.items, items);
    assert_eq!(items[..converted.len()], converted[..]);
    let live = fs::read(&env.store.path).unwrap();
    assert_eq!(live, TranscriptStore::serialize_items(&items).unwrap());
    // The running batch is still recorded.
    assert!(env.store.read_inflight().unwrap().is_some());
    assert_eq!(env.load("mid-turn"), EditOutcome::Unchanged);
}
