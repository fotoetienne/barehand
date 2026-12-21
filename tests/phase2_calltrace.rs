use std::fs::OpenOptions;
use std::io::Write;
use std::path::Path;

use barehand::calltrace::{
    CallTrace, CallTraceError, TraceReader, default_trace_dir, diff_requests,
    diff_without_cache_control, strip_cache_control,
};
use barehand::session::sha256_hex;
use proptest::prelude::*;
use serde_json::{Map, Value, json};
use tempfile::TempDir;

fn count_lines(path: &Path) -> usize {
    let raw = std::fs::read_to_string(path).expect("read jsonl");
    raw.lines().filter(|l| !l.is_empty()).count()
}

fn make_text_message(role: &str, text: &str, cc: Option<(usize, Value)>) -> Value {
    let mut block = Map::new();
    let entries: Vec<(&str, Value)> = vec![("type", json!("text")), ("text", json!(text))];
    match cc {
        Some((pos, cc_val)) => {
            let pos = pos.min(entries.len());
            for (i, (k, v)) in entries.into_iter().enumerate() {
                if i == pos {
                    block.insert("cache_control".to_string(), cc_val.clone());
                }
                block.insert(k.to_string(), v);
            }
            if pos == 2 {
                block.insert("cache_control".to_string(), cc_val);
            }
        }
        None => {
            for (k, v) in entries {
                block.insert(k.to_string(), v);
            }
        }
    }
    json!({
        "role": role,
        "content": [Value::Object(block)]
    })
}

fn make_anthropic_request(
    messages: Vec<Value>,
    top_cc: Option<(usize, Value)>,
    tool_cc: Option<Value>,
) -> Value {
    let mut tool = json!({
        "name": "bash",
        "description": "Run a bash command",
        "input_schema": {
            "type": "object",
            "properties": {
                "command": {"type": "string"},
                "timeout_s": {"type": "integer"}
            },
            "required": ["command"]
        }
    });
    if let Some(cc) = tool_cc {
        tool.as_object_mut()
            .expect("tool obj")
            .insert("cache_control".to_string(), cc);
    }

    let base_entries: Vec<(&str, Value)> = vec![
        ("model", json!("claude-sonnet-4-6")),
        ("max_tokens", json!(8192)),
        (
            "system",
            json!([{"type": "text", "text": "You are a coding agent."}]),
        ),
        ("tools", json!([tool])),
        ("messages", Value::Array(messages)),
    ];

    let mut root = Map::new();
    match top_cc {
        Some((pos, cc_val)) => {
            let pos = pos.min(base_entries.len());
            let mut inserted = false;
            for (i, (k, v)) in base_entries.into_iter().enumerate() {
                if i == pos {
                    root.insert("cache_control".to_string(), cc_val.clone());
                    inserted = true;
                }
                root.insert(k.to_string(), v);
            }
            if !inserted {
                root.insert("cache_control".to_string(), cc_val);
            }
        }
        None => {
            for (k, v) in base_entries {
                root.insert(k.to_string(), v);
            }
        }
    }
    Value::Object(root)
}

#[test]
fn default_trace_dir_lives_outside_session_dir() {
    let home = Path::new("/tmp/barehand-home");
    let trace_dir = default_trace_dir(home, "20261208-120000-abcdef");
    assert_eq!(
        trace_dir,
        Path::new("/tmp/barehand-home/trace/20261208-120000-abcdef")
    );
    assert!(!trace_dir.starts_with(home.join("sessions")));
}

#[cfg(debug_assertions)]
#[test]
#[should_panic(expected = "single normal path segment")]
fn default_trace_dir_rejects_traversal_slug_in_debug() {
    let _ = default_trace_dir(Path::new("/tmp/barehand-home"), "../escape");
}

#[test]
fn moving_cache_control_markers_reconstruct_byte_exact_and_pass_check() {
    let tmp = TempDir::new().expect("tempdir");
    let trace_dir = default_trace_dir(tmp.path(), "sess-moving-cc");

    let cc_5m = json!({"type": "ephemeral"});
    let cc_1h = json!({"type": "ephemeral", "ttl": "1h"});

    // Build a 4-request sequence where cache_control markers move across messages,
    // change key insertion order (position 0, 1, 2), change TTL, and move at top level
    // and inside tools.
    let req0 = make_anthropic_request(
        vec![
            make_text_message("user", "task", Some((0, cc_5m.clone()))),
            make_text_message("assistant", "step 1", None),
        ],
        Some((5, cc_5m.clone())),
        None,
    );
    let req1 = make_anthropic_request(
        vec![
            make_text_message("user", "task", Some((2, cc_5m.clone()))),
            make_text_message("assistant", "step 1", Some((1, cc_5m.clone()))),
            make_text_message("user", "result 1", None),
        ],
        Some((1, cc_1h.clone())),
        Some(cc_5m.clone()),
    );
    let req2 = make_anthropic_request(
        vec![
            make_text_message("user", "task", None),
            make_text_message("assistant", "step 1", None),
            make_text_message("user", "result 1", Some((0, cc_1h.clone()))),
            make_text_message("assistant", "step 2", None),
        ],
        None,
        None,
    );
    // Request 3 puts cache_control inside a deeply nested tool_result.content block
    // AND on the outer user message simultaneously.
    let mut nested_msg = json!({
        "role": "user",
        "cache_control": {"type": "ephemeral"},
        "content": [
            {
                "type": "tool_result",
                "tool_use_id": "call_1",
                "content": [
                    {
                        "cache_control": {"ttl": "1h", "type": "ephemeral"},
                        "type": "text",
                        "text": "nested output"
                    }
                ]
            }
        ]
    });
    let req3 = make_anthropic_request(
        vec![
            make_text_message("user", "task", Some((1, cc_1h.clone()))),
            make_text_message("assistant", "step 1", None),
            make_text_message("user", "result 1", None),
            make_text_message("assistant", "step 2", Some((2, cc_5m.clone()))),
            nested_msg.clone(),
        ],
        Some((0, cc_5m.clone())),
        None,
    );
    // Request 4 removes the nested cache_control markers from req3's last item.
    nested_msg
        .as_object_mut()
        .expect("obj")
        .shift_remove("cache_control");
    nested_msg["content"][0]["content"][0]
        .as_object_mut()
        .expect("obj")
        .shift_remove("cache_control");
    let req4 = make_anthropic_request(
        vec![
            make_text_message("user", "task", Some((1, cc_1h))),
            make_text_message("assistant", "step 1", None),
            make_text_message("user", "result 1", None),
            make_text_message("assistant", "step 2", None),
            nested_msg,
            make_text_message("assistant", "done", None),
        ],
        Some((5, cc_5m)),
        None,
    );

    let requests = [req0, req1, req2, req3, req4];
    let raw_bodies: Vec<Vec<u8>> = requests
        .iter()
        .map(|v| serde_json::to_vec(v).expect("serialize"))
        .collect();

    let mut trace = CallTrace::open(&trace_dir).expect("open trace");
    for (idx, body) in raw_bodies.iter().enumerate() {
        let recorded_idx = trace.record(body).expect("record");
        assert_eq!(recorded_idx, idx);
    }
    assert_eq!(trace.len(), raw_bodies.len());

    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let dir_mode = std::fs::metadata(&trace_dir)
            .expect("dir metadata")
            .permissions()
            .mode()
            & 0o777;
        assert_eq!(dir_mode, 0o700, "trace dir should have mode 0700");
        for name in ["blobs.jsonl", "requests.jsonl"] {
            let mode = std::fs::metadata(trace_dir.join(name))
                .expect("metadata")
                .permissions()
                .mode()
                & 0o777;
            assert_eq!(mode, 0o600, "{name} should have mode 0600");
        }
    }

    let reader = TraceReader::open(&trace_dir).expect("open reader");
    assert_eq!(reader.len(), raw_bodies.len());
    assert!(!reader.has_truncated_tail());
    reader.check_all().expect("check_all");

    for (n, expected) in raw_bodies.iter().enumerate() {
        reader.check(n).expect("check(n)");
        let reconstructed = reader.body(n).expect("body(n)");
        assert_eq!(
            reconstructed, *expected,
            "byte-exact reconstruction failed for request {n}"
        );
        assert_eq!(reader.record(n).expect("record").sha, sha256_hex(expected));
        assert_eq!(reader.record(n).expect("record").bytes, expected.len());
    }

    // Moving cache_control between req0 -> req1 -> req2 -> req3 -> req4 must never break
    // prefix sharing: keep equals the previous request's item count on every append turn!
    assert_eq!(reader.record(0).expect("r0").keep, 0);
    assert_eq!(reader.record(1).expect("r1").keep, 2);
    assert_eq!(reader.record(2).expect("r2").keep, 3);
    assert_eq!(reader.record(3).expect("r3").keep, 4);
    assert_eq!(reader.record(4).expect("r4").keep, 5);
    assert_eq!(reader.record(4).expect("r4").add.len(), 1);
}

#[test]
fn appending_one_item_to_50_item_request_adds_one_blob_not_51() {
    let tmp = TempDir::new().expect("tempdir");
    let trace_dir = tmp.path().join("trace");
    let mut trace = CallTrace::open(&trace_dir).expect("open");

    let cc = json!({"type": "ephemeral"});
    let mut items_50: Vec<Value> = (0..50)
        .map(|i| {
            let role = if i % 2 == 0 { "user" } else { "assistant" };
            let marker = if i == 0 || i == 20 || i == 48 {
                Some((2, cc.clone()))
            } else {
                None
            };
            make_text_message(role, &format!("message number {i}"), marker)
        })
        .collect();

    let req0 = make_anthropic_request(items_50.clone(), Some((5, cc.clone())), None);
    let body0 = serde_json::to_vec(&req0).expect("body0");
    trace.record(&body0).expect("record 0");

    // 1 frame blob + 50 distinct item blobs = 51 blobs; all 50 items hashed on first call.
    assert_eq!(trace.blob_count(), 51);
    assert_eq!(count_lines(&trace_dir.join("blobs.jsonl")), 51);
    assert_eq!(trace.last_items_hashed(), 50);

    // Now move cache_control from item 48 -> item 49, change top-level cache_control TTL,
    // and append 1 new item (item 50).
    items_50[48]["content"][0]
        .as_object_mut()
        .expect("block")
        .shift_remove("cache_control");
    items_50[49]["content"][0]
        .as_object_mut()
        .expect("block")
        .insert("cache_control".to_string(), cc.clone());
    items_50.push(make_text_message("user", "message number 50", None));

    let req1 = make_anthropic_request(
        items_50.clone(),
        Some((5, json!({"type": "ephemeral", "ttl": "1h"}))),
        None,
    );
    let body1 = serde_json::to_vec(&req1).expect("body1");
    trace.record(&body1).expect("record 1");

    // Must add ONLY 1 new blob and hash ONLY the 1 appended item (not all 51)!
    assert_eq!(trace.blob_count(), 52);
    assert_eq!(count_lines(&trace_dir.join("blobs.jsonl")), 52);
    assert_eq!(trace.last_items_hashed(), 1);

    // Truncating back to 20 items adds 0 new blobs and hashes 0 items.
    let req2 = make_anthropic_request(items_50[..20].to_vec(), Some((5, cc.clone())), None);
    let body2 = serde_json::to_vec(&req2).expect("body2");
    trace.record(&body2).expect("record 2");
    assert_eq!(trace.blob_count(), 52);
    assert_eq!(count_lines(&trace_dir.join("blobs.jsonl")), 52);
    assert_eq!(trace.last_items_hashed(), 0);

    // Rolling back to all 51 items also adds 0 new blobs because they're already stored.
    let req3 = make_anthropic_request(items_50, Some((5, cc)), None);
    let body3 = serde_json::to_vec(&req3).expect("body3");
    trace.record(&body3).expect("record 3");
    assert_eq!(trace.blob_count(), 52);
    assert_eq!(count_lines(&trace_dir.join("blobs.jsonl")), 52);

    let reader = TraceReader::open(&trace_dir).expect("open reader");
    assert_eq!(reader.len(), 4);
    assert_eq!(reader.record(1).expect("r1").keep, 50);
    assert_eq!(reader.record(1).expect("r1").add.len(), 1);
    assert_eq!(reader.record(2).expect("r2").keep, 20);
    assert!(reader.record(2).expect("r2").add.is_empty());
    reader.check_all().expect("check_all");
    assert_eq!(reader.body(0).expect("b0"), body0);
    assert_eq!(reader.body(1).expect("b1"), body1);
    assert_eq!(reader.body(2).expect("b2"), body2);
    assert_eq!(reader.body(3).expect("b3"), body3);
}

#[test]
fn openai_responses_input_key_and_raw_fallback_reconstruct_byte_exact() {
    let tmp = TempDir::new().expect("tempdir");
    let trace_dir = tmp.path().join("trace");
    let mut trace = CallTrace::open(&trace_dir).expect("open");

    let resp0 = json!({
        "model": "gpt-5",
        "instructions": "You are a coding agent.",
        "input": [
            {"type": "message", "role": "user", "content": "hi"},
            {"type": "function_call", "call_id": "c1", "name": "bash", "arguments": "{\"command\":\"ls\"}"}
        ],
        "tools": [{"type": "function", "name": "bash"}],
        "store": false
    });
    let resp1 = json!({
        "model": "gpt-5",
        "instructions": "You are a coding agent.",
        "input": [
            {"type": "message", "role": "user", "content": "hi"},
            {"type": "function_call", "call_id": "c1", "name": "bash", "arguments": "{\"command\":\"ls\"}"},
            {"type": "function_call_output", "call_id": "c1", "output": "README.md\n"}
        ],
        "tools": [{"type": "function", "name": "bash"}],
        "store": false
    });

    let b0 = serde_json::to_vec(&resp0).expect("b0");
    let b1 = serde_json::to_vec(&resp1).expect("b1");
    // Pretty-printed JSON (non-compact) uses raw fallback and still reconstructs byte-exact.
    let b2 = serde_json::to_vec_pretty(&resp1).expect("b2");
    // Followed by a normal compact request again.
    let b3 = serde_json::to_vec(&resp1).expect("b3");

    trace.record_value(&resp0, &b0).expect("r0");
    trace.record_value(&resp1, &b1).expect("r1");
    trace.record(&b2).expect("r2");
    trace.record(&b3).expect("r3");

    let reader = TraceReader::open(&trace_dir).expect("open reader");
    assert_eq!(reader.len(), 4);
    assert_eq!(
        reader.record(0).expect("r0").items_key.as_deref(),
        Some("input")
    );
    assert_eq!(reader.record(1).expect("r1").keep, 2);
    assert_eq!(reader.record(1).expect("r1").add.len(), 1);
    assert!(reader.record(2).expect("r2").raw.is_some());
    assert!(reader.record(3).expect("r3").raw.is_none());

    reader.check_all().expect("check_all");
    assert_eq!(reader.body(0).expect("b0"), b0);
    assert_eq!(reader.body(1).expect("b1"), b1);
    assert_eq!(reader.body(2).expect("b2"), b2);
    assert_eq!(reader.body(3).expect("b3"), b3);
}

#[test]
fn truncated_last_line_in_requests_and_blobs_is_reported_without_losing_earlier_records() {
    let tmp = TempDir::new().expect("tempdir");
    let trace_dir = tmp.path().join("trace");
    let mut trace = CallTrace::open(&trace_dir).expect("open");

    let r0 = make_anthropic_request(vec![make_text_message("user", "one", None)], None, None);
    let r1 = make_anthropic_request(
        vec![
            make_text_message("user", "one", None),
            make_text_message("assistant", "two", None),
        ],
        None,
        None,
    );
    let b0 = serde_json::to_vec(&r0).expect("b0");
    let b1 = serde_json::to_vec(&r1).expect("b1");
    trace.record(&b0).expect("rec0");
    trace.record(&b1).expect("rec1");
    drop(trace);

    // Simulate a crash mid-write on line 3 of requests.jsonl (including invalid UTF-8 at tail).
    {
        let mut f = OpenOptions::new()
            .append(true)
            .open(trace_dir.join("requests.jsonl"))
            .expect("open requests.jsonl");
        f.write_all(b"{\"keep\":2,\"add\":[\"deadbeef\"],\"frame\":\"\xFF\xFE")
            .expect("write partial");
        f.flush().expect("flush");
    }

    let reader = TraceReader::open(&trace_dir).expect("reader tolerates truncated tail");
    assert_eq!(reader.len(), 2);
    assert!(reader.has_truncated_tail());
    assert_eq!(reader.truncated_lines().len(), 1);
    assert_eq!(reader.truncated_lines()[0].file, "requests.jsonl");
    assert_eq!(reader.truncated_lines()[0].line, 3);
    reader.check_all().expect("earlier records intact");
    assert_eq!(reader.body(0).expect("b0"), b0);
    assert_eq!(reader.body(1).expect("b1"), b1);

    // Also simulate a truncated trailing line in blobs.jsonl.
    {
        let mut f = OpenOptions::new()
            .append(true)
            .open(trace_dir.join("blobs.jsonl"))
            .expect("open blobs.jsonl");
        f.write_all(b"{\"sha\":\"partial\",\"value\":{\"role\":\"us\n")
            .expect("write partial blob");
        f.flush().expect("flush");
    }

    let reader2 = TraceReader::open(&trace_dir).expect("reader tolerates both truncated tails");
    assert_eq!(reader2.len(), 2);
    assert_eq!(reader2.truncated_lines().len(), 2);
    assert_eq!(reader2.truncated_lines()[0].file, "blobs.jsonl");
    assert_eq!(reader2.truncated_lines()[1].file, "requests.jsonl");
    reader2.check_all().expect("earlier records still intact");

    // Reopening CallTrace cleans up the partial trailing lines and resumes seamlessly.
    let mut resumed = CallTrace::open(&trace_dir).expect("resume CallTrace");
    assert_eq!(resumed.len(), 2);
    let r2 = make_anthropic_request(
        vec![
            make_text_message("user", "one", None),
            make_text_message("assistant", "two", None),
            make_text_message("user", "three", None),
        ],
        None,
        None,
    );
    let b2 = serde_json::to_vec(&r2).expect("b2");
    let idx = resumed.record(&b2).expect("record after resume");
    assert_eq!(idx, 2);

    let reader3 = TraceReader::open(&trace_dir).expect("clean after resume");
    assert!(!reader3.has_truncated_tail());
    assert_eq!(reader3.len(), 3);
    assert_eq!(reader3.record(2).expect("r2").keep, 2);
    assert_eq!(reader3.record(2).expect("r2").add.len(), 1);
    reader3.check_all().expect("all 3 intact");
    assert_eq!(reader3.body(2).expect("b2"), b2);
}

#[test]
fn mid_file_corruption_and_tampered_sha_are_detected() {
    let tmp = TempDir::new().expect("tempdir");
    let trace_dir = tmp.path().join("trace");
    let mut trace = CallTrace::open(&trace_dir).expect("open");

    let r0 = make_anthropic_request(vec![make_text_message("user", "a", None)], None, None);
    let r1 = make_anthropic_request(
        vec![
            make_text_message("user", "a", None),
            make_text_message("assistant", "b", None),
        ],
        None,
        None,
    );
    trace
        .record(&serde_json::to_vec(&r0).expect("b0"))
        .expect("rec0");
    trace
        .record(&serde_json::to_vec(&r1).expect("b1"))
        .expect("rec1");
    drop(trace);

    // Tamper with a blob's contents on disk: check(0) must report ShaMismatch.
    let blobs_path = trace_dir.join("blobs.jsonl");
    let orig_blobs = std::fs::read_to_string(&blobs_path).expect("read blobs");
    let tampered = orig_blobs.replacen("\"text\":\"a\"", "\"text\":\"X\"", 1);
    assert_ne!(tampered, orig_blobs);
    std::fs::write(&blobs_path, &tampered).expect("write tampered");

    let reader = TraceReader::open(&trace_dir).expect("open");
    assert!(matches!(
        reader.check(0),
        Err(CallTraceError::ShaMismatch { index: 0, .. })
    ));

    // Restore blobs, then inject a corrupt line in the MIDDLE of requests.jsonl.
    std::fs::write(&blobs_path, &orig_blobs).expect("restore blobs");
    let reqs_path = trace_dir.join("requests.jsonl");
    let lines: Vec<String> = std::fs::read_to_string(&reqs_path)
        .expect("read reqs")
        .lines()
        .map(ToOwned::to_owned)
        .collect();
    let corrupted_middle = format!("{}\n{{not valid json\n{}\n", lines[0], lines[1]);
    std::fs::write(&reqs_path, corrupted_middle).expect("write corrupted middle");

    let err = TraceReader::open(&trace_dir).expect_err("mid-file corruption must error");
    assert!(matches!(err, CallTraceError::CorruptLine { line: 2, .. }));
}

#[test]
fn diff_without_cache_control_ignores_nested_markers_and_flags_real_byte_changes() {
    let prev = json!({
        "model": "claude-sonnet-4-6",
        "system": [
            {"type": "text", "text": "sys", "cache_control": {"type": "ephemeral"}}
        ],
        "tools": [
            {
                "name": "bash",
                "cache_control": {"type": "ephemeral"},
                "input_schema": {"type": "object", "properties": {"command": {"type": "string"}}}
            }
        ],
        "cache_control": {"type": "ephemeral"},
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "hello", "cache_control": {"type": "ephemeral"}}
                ]
            },
            {
                "role": "user",
                "content": [
                    {
                        "type": "tool_result",
                        "tool_use_id": "t1",
                        "content": [
                            {
                                "type": "text",
                                "text": "deeply nested",
                                "meta": {
                                    "deep": {
                                        "cache_control": {"type": "ephemeral", "ttl": "1h"},
                                        "ok": true
                                    }
                                }
                            }
                        ]
                    }
                ]
            }
        ]
    });

    // `curr` removes all old cache_control markers, places new ones at different positions
    // and depths, and appends a third message.
    let curr_identical_prefix = json!({
        "model": "claude-sonnet-4-6",
        "system": [
            {"type": "text", "text": "sys"}
        ],
        "tools": [
            {
                "name": "bash",
                "input_schema": {"type": "object", "properties": {"command": {"type": "string"}}}
            }
        ],
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "hello"}
                ]
            },
            {
                "role": "user",
                "cache_control": {"type": "ephemeral", "ttl": "1h"},
                "content": [
                    {
                        "type": "tool_result",
                        "tool_use_id": "t1",
                        "cache_control": {"type": "ephemeral"},
                        "content": [
                            {
                                "cache_control": {"type": "ephemeral"},
                                "type": "text",
                                "text": "deeply nested",
                                "meta": {
                                    "deep": {
                                        "ok": true
                                    }
                                }
                            }
                        ]
                    }
                ]
            },
            {
                "role": "assistant",
                "content": [{"type": "text", "text": "new appended message"}]
            }
        ],
        "cache_control": {"type": "ephemeral", "ttl": "1h"}
    });

    let diff_ok = diff_without_cache_control(&prev, &curr_identical_prefix);
    assert!(diff_ok.wire_prefix_identical);
    assert_eq!(diff_ok.first_diff_field, None);
    assert_eq!(diff_ok.first_diff_index, None);
    assert_eq!(diff_ok.first_diff_byte, None);

    // Mutate one character inside message 1: must report index 1 and exact byte offset.
    let mut curr_changed_item1 = curr_identical_prefix.clone();
    curr_changed_item1["messages"][1]["content"][0]["content"][0]["text"] = json!("deeply nesteD");
    let expected_item1_prev = serde_json::to_vec(&strip_cache_control(&prev["messages"][1]))
        .expect("serialize prev item 1");
    let expected_item1_curr =
        serde_json::to_vec(&strip_cache_control(&curr_changed_item1["messages"][1]))
            .expect("serialize curr item 1");
    let expected_item1_byte = expected_item1_prev
        .iter()
        .zip(expected_item1_curr.iter())
        .position(|(a, b)| a != b)
        .expect("diff byte");
    let diff_item1 = diff_without_cache_control(&prev, &curr_changed_item1);
    assert!(!diff_item1.wire_prefix_identical);
    assert_eq!(diff_item1.first_diff_field, None);
    assert_eq!(diff_item1.first_diff_index, Some(1));
    assert_eq!(diff_item1.first_diff_byte, Some(expected_item1_byte));

    // Key-order drift inside item 0 (structurally equal JSON, different wire bytes!):
    // must be caught as a real byte change at index 0 with exact byte offset.
    let mut curr_reordered_item0 = curr_identical_prefix.clone();
    let mut reordered_block = Map::new();
    reordered_block.insert("text".to_string(), json!("hello"));
    reordered_block.insert("type".to_string(), json!("text"));
    curr_reordered_item0["messages"][0]["content"][0] = Value::Object(reordered_block);
    let expected_item0_prev = serde_json::to_vec(&strip_cache_control(&prev["messages"][0]))
        .expect("serialize prev item 0");
    let expected_item0_curr =
        serde_json::to_vec(&strip_cache_control(&curr_reordered_item0["messages"][0]))
            .expect("serialize curr item 0");
    let expected_item0_byte = expected_item0_prev
        .iter()
        .zip(expected_item0_curr.iter())
        .position(|(a, b)| a != b)
        .expect("diff byte");
    let diff_reorder = diff_without_cache_control(&prev, &curr_reordered_item0);
    assert!(!diff_reorder.wire_prefix_identical);
    assert_eq!(diff_reorder.first_diff_index, Some(0));
    assert_eq!(diff_reorder.first_diff_byte, Some(expected_item0_byte));

    // Truncating curr below prev's length reports the truncation index.
    let mut curr_truncated = curr_identical_prefix.clone();
    curr_truncated["messages"]
        .as_array_mut()
        .expect("arr")
        .truncate(1);
    let diff_trunc = diff_without_cache_control(&prev, &curr_truncated);
    assert!(!diff_trunc.wire_prefix_identical);
    assert_eq!(diff_trunc.first_diff_index, Some(1));
    assert_eq!(diff_trunc.first_diff_byte, Some(0));

    // Mutating `tools` reports `first_diff_field: Some("tools")` with exact byte offset.
    let mut curr_tools = curr_identical_prefix.clone();
    curr_tools["tools"][0]["name"] = json!("sh");
    let expected_tools_prev =
        serde_json::to_vec(&strip_cache_control(&prev["tools"])).expect("prev tools");
    let expected_tools_curr =
        serde_json::to_vec(&strip_cache_control(&curr_tools["tools"])).expect("curr tools");
    let expected_tools_byte = expected_tools_prev
        .iter()
        .zip(expected_tools_curr.iter())
        .position(|(a, b)| a != b)
        .expect("tools diff byte");
    let diff_tools = diff_without_cache_control(&prev, &curr_tools);
    assert!(!diff_tools.wire_prefix_identical);
    assert_eq!(diff_tools.first_diff_field.as_deref(), Some("tools"));
    assert_eq!(diff_tools.first_diff_index, None);
    assert_eq!(diff_tools.first_diff_byte, Some(expected_tools_byte));

    // Verify strip_cache_control removes all occurrences cleanly.
    let stripped = strip_cache_control(&prev);
    let stripped_str = serde_json::to_string(&stripped).expect("to_string");
    assert!(!stripped_str.contains("cache_control"));
}

#[test]
fn diff_without_cache_control_edge_cases() {
    // 1. Literal "cache_control" inside a string value is NOT stripped; changing it IS detected.
    let prev_literal = json!({
        "model": "m",
        "messages": [{"role": "user", "content": "mention cache_control here"}]
    });
    let curr_literal_same = json!({
        "model": "m",
        "messages": [
            {"role": "user", "content": "mention cache_control here", "cache_control": {"type": "ephemeral"}},
            {"role": "assistant", "content": "ok"}
        ]
    });
    assert!(diff_without_cache_control(&prev_literal, &curr_literal_same).wire_prefix_identical);

    let curr_literal_diff = json!({
        "model": "m",
        "messages": [{"role": "user", "content": "mention cache_controL here"}]
    });
    let diff_lit = diff_without_cache_control(&prev_literal, &curr_literal_diff);
    assert!(!diff_lit.wire_prefix_identical);
    assert_eq!(diff_lit.first_diff_index, Some(0));
    assert_eq!(
        strip_cache_control(&prev_literal)["messages"][0]["content"],
        json!("mention cache_control here")
    );

    // 2. Frame key-order drift reports `first_diff_field: Some("frame")`.
    let mut prev_frame_order = Map::new();
    prev_frame_order.insert("model".to_string(), json!("m"));
    prev_frame_order.insert("a".to_string(), json!(1));
    prev_frame_order.insert("b".to_string(), json!(2));
    prev_frame_order.insert("messages".to_string(), json!([]));

    let mut curr_frame_order = Map::new();
    curr_frame_order.insert("model".to_string(), json!("m"));
    curr_frame_order.insert("b".to_string(), json!(2));
    curr_frame_order.insert("a".to_string(), json!(1));
    curr_frame_order.insert("messages".to_string(), json!([]));

    let diff_frame = diff_without_cache_control(
        &Value::Object(prev_frame_order),
        &Value::Object(curr_frame_order),
    );
    assert!(!diff_frame.wire_prefix_identical);
    assert_eq!(diff_frame.first_diff_field.as_deref(), Some("frame"));
    assert_eq!(diff_frame.first_diff_index, None);

    // 3. Switching items key (`messages` vs `input`) reports divergence.
    let prev_msg = json!({"model": "m", "messages": [{"role": "user", "content": "hi"}]});
    let curr_inp = json!({"model": "m", "input": [{"role": "user", "content": "hi"}]});
    let diff_key = diff_without_cache_control(&prev_msg, &curr_inp);
    assert!(!diff_key.wire_prefix_identical);
    assert_eq!(diff_key.first_diff_field.as_deref(), Some("messages"));

    // 4. Moving items_key position within top-level object reports divergence.
    let mut prev_pos = Map::new();
    prev_pos.insert("model".to_string(), json!("m"));
    prev_pos.insert("messages".to_string(), json!([]));
    prev_pos.insert("max_tokens".to_string(), json!(100));

    let mut curr_pos = Map::new();
    curr_pos.insert("model".to_string(), json!("m"));
    curr_pos.insert("max_tokens".to_string(), json!(100));
    curr_pos.insert("messages".to_string(), json!([]));

    let diff_pos = diff_without_cache_control(&Value::Object(prev_pos), &Value::Object(curr_pos));
    assert!(!diff_pos.wire_prefix_identical);
    assert_eq!(diff_pos.first_diff_field.as_deref(), Some("messages"));

    // 5. Non-object JSON values (arrays and primitives).
    let arr_prev = json!([{"a": 1, "cache_control": {"type": "ephemeral"}}, {"b": 2}]);
    let arr_curr_ok = json!([{"a": 1}, {"b": 2}, {"c": 3}]);
    assert!(diff_without_cache_control(&arr_prev, &arr_curr_ok).wire_prefix_identical);
    let arr_curr_diff = json!([{"a": 1}, {"b": 3}]);
    let diff_arr = diff_without_cache_control(&arr_prev, &arr_curr_diff);
    assert!(!diff_arr.wire_prefix_identical);
    assert_eq!(diff_arr.first_diff_index, Some(1));

    assert!(diff_without_cache_control(&json!("same"), &json!("same")).wire_prefix_identical);
    let diff_prim = diff_without_cache_control(&json!("abc"), &json!("abX"));
    assert!(!diff_prim.wire_prefix_identical);
    assert_eq!(diff_prim.first_diff_index, None);
    assert_eq!(diff_prim.first_diff_byte, Some(3)); // `"ab` -> byte 3 is `c` vs `X`
}

#[test]
fn raw_fallback_null_items_duplicate_items_empty_and_provider_switch() {
    let tmp = TempDir::new().expect("tempdir");
    let trace_dir = tmp.path().join("trace");
    let mut trace = CallTrace::open(&trace_dir).expect("open");

    // 0: Empty messages array
    let empty_msgs = json!({"model": "m", "messages": []});
    let b0 = serde_json::to_vec(&empty_msgs).expect("b0");
    trace.record(&b0).expect("r0");

    // 1: Request with Value::Null items and two identical items in the same request
    let with_nulls = json!({
        "model": "m",
        "messages": [null, {"role": "user", "content": "dup"}, {"role": "user", "content": "dup"}]
    });
    let b1 = serde_json::to_vec(&with_nulls).expect("b1");
    let blobs_before = trace.blob_count();
    trace.record(&b1).expect("r1");
    // Only 2 new blobs added (null + one "dup"), NOT 3!
    assert_eq!(trace.blob_count(), blobs_before + 2);
    assert_eq!(
        count_lines(&trace_dir.join("blobs.jsonl")),
        blobs_before + 2
    );

    // 2: Request with no messages/input key at all
    let no_items = json!({"model": "m", "ping": true});
    let b2 = serde_json::to_vec(&no_items).expect("b2");
    trace.record(&b2).expect("r2");

    // 3: Switch to Responses `input` key mid-trace
    let input_req = json!({"model": "gpt-5", "input": [{"role": "user", "content": "dup"}]});
    let b3 = serde_json::to_vec(&input_req).expect("b3");
    trace.record(&b3).expect("r3");

    // 4: Non-UTF-8 binary raw bytes
    let b4: Vec<u8> = vec![0xFF, 0xFE, 0x00, 0x42, b'{', b'}'];
    trace.record(&b4).expect("r4");

    // 5: Top-level JSON array and primitive (raw fallback)
    let b5 = br#"[1,2,"three"]"#.to_vec();
    trace.record(&b5).expect("r5");
    let b6 = br#"42"#.to_vec();
    trace.record(&b6).expect("r6");

    // 7: `record_value` where `value` does not match `body` bytes falls back to exact `body`
    let b7 = br#"{ "model": "m", "messages": [] }"#.to_vec();
    trace.record_value(&empty_msgs, &b7).expect("r7");

    let expected = [b0, b1, b2, b3, b4, b5, b6, b7];
    let reader = TraceReader::open(&trace_dir).expect("open reader");
    assert_eq!(reader.len(), expected.len());
    reader.check_all().expect("check_all");
    for (n, exp) in expected.iter().enumerate() {
        assert_eq!(reader.body(n).expect("body"), *exp, "mismatch at {n}");
    }
    assert!(reader.record(2).expect("r2").items_key.is_none());
    assert_eq!(
        reader.record(3).expect("r3").items_key.as_deref(),
        Some("input")
    );
    assert!(reader.record(4).expect("r4").raw.is_some());
    assert!(reader.record(5).expect("r5").raw.is_some());
    assert!(reader.record(6).expect("r6").raw.is_some());
    assert!(reader.record(7).expect("r7").raw.is_some());
}

#[test]
fn resume_without_trailing_newline_and_error_paths() {
    let tmp = TempDir::new().expect("tempdir");

    // Non-existent trace directory fails cleanly with NotFound.
    let missing_err = TraceReader::open(tmp.path().join("does-not-exist"))
        .expect_err("non-existent dir must error");
    assert!(matches!(
        missing_err,
        CallTraceError::Io(ref err) if err.kind() == std::io::ErrorKind::NotFound
    ));

    // Existing regular file fails cleanly with NotADirectory (not NotFound).
    let regular_file = tmp.path().join("not-a-dir");
    std::fs::write(&regular_file, b"hello").expect("write regular file");
    let not_dir_err = TraceReader::open(&regular_file).expect_err("regular file must error");
    assert!(matches!(
        not_dir_err,
        CallTraceError::Io(ref err) if err.kind() == std::io::ErrorKind::NotADirectory
    ));

    // Resume when final valid line lacks trailing '\n'.
    let trace_dir = tmp.path().join("no_newline");
    let mut trace = CallTrace::open(&trace_dir).expect("open");
    let r0 = make_anthropic_request(vec![make_text_message("user", "first", None)], None, None);
    let b0 = serde_json::to_vec(&r0).expect("b0");
    trace.record(&b0).expect("rec0");
    drop(trace);

    // Strip the trailing '\n' from both blobs.jsonl and requests.jsonl.
    for name in ["blobs.jsonl", "requests.jsonl"] {
        let p = trace_dir.join(name);
        let mut raw = std::fs::read(&p).expect("read");
        assert_eq!(raw.pop(), Some(b'\n'));
        std::fs::write(&p, &raw).expect("write without newline");
    }

    let mut resumed = CallTrace::open(&trace_dir).expect("resume without trailing newline");
    let r1 = make_anthropic_request(
        vec![
            make_text_message("user", "first", None),
            make_text_message("assistant", "second", None),
        ],
        None,
        None,
    );
    let b1 = serde_json::to_vec(&r1).expect("b1");
    resumed.record(&b1).expect("rec1");
    drop(resumed);

    let reader = TraceReader::open(&trace_dir).expect("read after resume");
    assert_eq!(reader.len(), 2);
    assert!(!reader.has_truncated_tail());
    reader.check_all().expect("check_all");
    assert_eq!(reader.body(0).expect("b0"), b0);
    assert_eq!(reader.body(1).expect("b1"), b1);

    // OutOfRange error.
    assert!(matches!(
        reader.body(99),
        Err(CallTraceError::OutOfRange { index: 99, len: 2 })
    ));

    // LengthMismatch error when `bytes` is tampered while `sha` still matches.
    let len_dir = tmp.path().join("len_mismatch");
    std::fs::create_dir_all(&len_dir).expect("mkdir");
    std::fs::copy(trace_dir.join("blobs.jsonl"), len_dir.join("blobs.jsonl")).expect("cp blobs");
    let reqs_raw = std::fs::read_to_string(trace_dir.join("requests.jsonl")).expect("read reqs");
    let mut rec0: Value =
        serde_json::from_str(reqs_raw.lines().next().expect("line0")).expect("parse");
    rec0["bytes"] = json!(rec0["bytes"].as_u64().expect("u64") + 1);
    std::fs::write(
        len_dir.join("requests.jsonl"),
        format!("{}\n", serde_json::to_string(&rec0).expect("ser")),
    )
    .expect("write");
    let len_reader = TraceReader::open(&len_dir).expect("open");
    assert!(matches!(
        len_reader.check(0),
        Err(CallTraceError::LengthMismatch { index: 0, .. })
    ));

    // InvalidDelta error (`keep` exceeds previous item count).
    let delta_dir = tmp.path().join("invalid_delta");
    std::fs::create_dir_all(&delta_dir).expect("mkdir");
    std::fs::copy(trace_dir.join("blobs.jsonl"), delta_dir.join("blobs.jsonl")).expect("cp");
    let mut bad_delta = rec0.clone();
    bad_delta["keep"] = json!(5);
    std::fs::write(
        delta_dir.join("requests.jsonl"),
        format!("{}\n", serde_json::to_string(&bad_delta).expect("ser")),
    )
    .expect("write");
    let delta_reader = TraceReader::open(&delta_dir).expect("open");
    assert!(matches!(
        delta_reader.body(0),
        Err(CallTraceError::InvalidDelta {
            index: 0,
            keep: 5,
            prev_len: 0
        })
    ));

    // MissingBlob error in both TraceReader::body and CallTrace::open.
    let missing_blob_dir = tmp.path().join("missing_blob");
    std::fs::create_dir_all(&missing_blob_dir).expect("mkdir");
    std::fs::write(missing_blob_dir.join("blobs.jsonl"), "").expect("empty blobs");
    std::fs::copy(
        trace_dir.join("requests.jsonl"),
        missing_blob_dir.join("requests.jsonl"),
    )
    .expect("cp reqs");
    let mb_reader = TraceReader::open(&missing_blob_dir).expect("open");
    assert!(matches!(
        mb_reader.body(0),
        Err(CallTraceError::MissingBlob { index: 0, .. })
    ));
    assert!(matches!(
        CallTrace::open(&missing_blob_dir),
        Err(CallTraceError::MissingBlob { index: 0, .. })
    ));

    // InvalidBase64 error in both TraceReader::open and CallTrace::open.
    let b64_dir = tmp.path().join("bad_b64");
    std::fs::create_dir_all(&b64_dir).expect("mkdir");
    std::fs::write(
        b64_dir.join("blobs.jsonl"),
        "{\"sha\":\"abc\",\"raw_b64\":\"!!!not-base64!!!\"}\n",
    )
    .expect("write");
    assert!(matches!(
        TraceReader::open(&b64_dir),
        Err(CallTraceError::InvalidBase64 { .. })
    ));
    assert!(matches!(
        CallTrace::open(&b64_dir),
        Err(CallTraceError::InvalidBase64 { .. })
    ));

    // Payload-less blob record `{"sha":"..."}` must NOT silently deserialize as null.
    let empty_payload_dir = tmp.path().join("empty_payload");
    std::fs::create_dir_all(&empty_payload_dir).expect("mkdir");
    std::fs::write(
        empty_payload_dir.join("blobs.jsonl"),
        "{\"sha\":\"abc\"}\n{\"sha\":\"def\",\"value\":1}\n",
    )
    .expect("write");
    assert!(matches!(
        TraceReader::open(&empty_payload_dir),
        Err(CallTraceError::CorruptLine { line: 1, .. })
    ));

    // Duplicate key in malformed frame triggers InvalidStructure on body().
    let dup_key_dir = tmp.path().join("dup_key");
    std::fs::create_dir_all(&dup_key_dir).expect("mkdir");
    let bad_frame = json!({"model": "m", "messages": "already-there"});
    let bad_frame_sha = sha256_hex(&serde_json::to_vec(&bad_frame).expect("ser"));
    std::fs::write(
        dup_key_dir.join("blobs.jsonl"),
        format!("{}\n", json!({"sha": bad_frame_sha, "value": bad_frame})),
    )
    .expect("write blobs");
    std::fs::write(
        dup_key_dir.join("requests.jsonl"),
        format!(
            "{}\n",
            json!({
                "keep": 0,
                "add": [],
                "frame": bad_frame_sha,
                "items_key": "messages",
                "items_index": 0,
                "cache_points": [],
                "sha": "00",
                "bytes": 0
            })
        ),
    )
    .expect("write reqs");
    let dup_reader = TraceReader::open(&dup_key_dir).expect("open");
    assert!(matches!(
        dup_reader.body(0),
        Err(CallTraceError::InvalidStructure { index: 0, .. })
    ));

    // CallTrace::open does not mutate blobs.jsonl if requests.jsonl has mid-file corruption.
    let no_mutate_dir = tmp.path().join("no_mutate");
    std::fs::create_dir_all(&no_mutate_dir).expect("mkdir");
    let orig_blobs = format!(
        "{}{{\"sha\":\"partial",
        std::fs::read_to_string(trace_dir.join("blobs.jsonl")).expect("read")
    );
    std::fs::write(no_mutate_dir.join("blobs.jsonl"), &orig_blobs).expect("write blobs");
    std::fs::write(
        no_mutate_dir.join("requests.jsonl"),
        format!("{{corrupt\n{}\n", reqs_raw.lines().next().expect("line0")),
    )
    .expect("write corrupt reqs");
    assert!(matches!(
        CallTrace::open(&no_mutate_dir),
        Err(CallTraceError::CorruptLine { line: 1, .. })
    ));
    assert_eq!(
        std::fs::read_to_string(no_mutate_dir.join("blobs.jsonl")).expect("read after"),
        orig_blobs
    );
}

#[test]
fn exclusive_writer_lock_prevents_concurrent_writers_and_allows_readers() {
    let tmp = TempDir::new().expect("tempdir");
    let trace_dir = tmp.path().join("trace");
    let lock_path = trace_dir.join("trace.lock");

    let mut writer_a = CallTrace::open(&trace_dir).expect("first writer acquires lock");
    assert!(lock_path.exists());

    // A second live writer targeting the same trace directory must fail fast with TraceBusy.
    let second_err = CallTrace::open(&trace_dir).expect_err("second writer must fail");
    assert!(matches!(second_err, CallTraceError::TraceBusy));

    let req0 = make_anthropic_request(vec![make_text_message("user", "a", None)], None, None);
    let body0 = serde_json::to_vec(&req0).expect("body0");
    assert_eq!(writer_a.record(&body0).expect("record 0"), 0);

    // Read-only TraceReader can still inspect the directory while writer_a holds trace.lock.
    let reader = TraceReader::open(&trace_dir).expect("reader opens while writer active");
    assert_eq!(reader.len(), 1);
    reader.check_all().expect("check_all");
    assert_eq!(reader.body(0).expect("b0"), body0);

    // Dropping writer_a releases the lock without unlinking trace.lock.
    drop(writer_a);
    assert!(
        lock_path.exists(),
        "trace.lock must not be unlinked on drop"
    );

    // A subsequent writer can now acquire the lock and continue cleanly.
    let mut writer_b = CallTrace::open(&trace_dir).expect("reacquire after drop");
    assert_eq!(writer_b.len(), 1);
    let req1 = make_anthropic_request(
        vec![
            make_text_message("user", "a", None),
            make_text_message("assistant", "b", None),
        ],
        None,
        None,
    );
    let body1 = serde_json::to_vec(&req1).expect("body1");
    assert_eq!(writer_b.record(&body1).expect("record 1"), 1);

    // Next append after warmup reuses cached prefix hashes.
    let req2 = make_anthropic_request(
        vec![
            make_text_message("user", "a", None),
            make_text_message("assistant", "b", None),
            make_text_message("user", "c", None),
        ],
        None,
        None,
    );
    let body2 = serde_json::to_vec(&req2).expect("body2");
    assert_eq!(writer_b.record(&body2).expect("record 2"), 2);
    assert_eq!(writer_b.last_items_hashed(), 1);
    drop(writer_b);

    let reader2 = TraceReader::open(&trace_dir).expect("open reader after writer_b");
    assert_eq!(reader2.len(), 3);
    reader2.check_all().expect("all 3 pass check");
    assert_eq!(reader2.body(0).expect("b0"), body0);
    assert_eq!(reader2.body(1).expect("b1"), body1);
    assert_eq!(reader2.body(2).expect("b2"), body2);
}

#[test]
fn cached_prefix_comparison_detects_key_order_and_number_representation_drift() {
    let tmp = TempDir::new().expect("tempdir");
    let trace_dir = tmp.path().join("trace");
    let mut trace = CallTrace::open(&trace_dir).expect("open");

    let mut obj_ab = Map::new();
    obj_ab.insert("a".to_string(), json!(1));
    obj_ab.insert("b".to_string(), json!(0.0));

    let mut obj_ba = Map::new();
    obj_ba.insert("b".to_string(), json!(0.0));
    obj_ba.insert("a".to_string(), json!(1));

    let mut obj_float_one = Map::new();
    obj_float_one.insert("a".to_string(), json!(1.0));
    obj_float_one.insert("b".to_string(), json!(0.0));

    let mut obj_neg_zero = Map::new();
    obj_neg_zero.insert("a".to_string(), json!(1.0));
    obj_neg_zero.insert("b".to_string(), json!(-0.0));

    let r0 = json!({"model": "m", "messages": [Value::Object(obj_ab.clone()), {"k": "v"}]});
    let r1 = json!({"model": "m", "messages": [Value::Object(obj_ba), {"k": "v"}]});
    let r2 = json!({"model": "m", "messages": [Value::Object(obj_float_one), {"k": "v"}]});
    let r3 = json!({"model": "m", "messages": [Value::Object(obj_neg_zero), {"k": "v"}]});

    let bodies: Vec<Vec<u8>> = [&r0, &r1, &r2, &r3]
        .iter()
        .map(|v| serde_json::to_vec(v).expect("ser"))
        .collect();
    for b in &bodies {
        trace.record(b).expect("record");
    }
    drop(trace);

    let reader = TraceReader::open(&trace_dir).expect("open reader");
    assert_eq!(reader.len(), 4);
    reader.check_all().expect("all 4 reconstruct byte-exact");
    // Every variant must have broken prefix sharing at index 0 (keep == 0).
    for (n, expected) in bodies.iter().enumerate() {
        assert_eq!(reader.record(n).expect("rec").keep, 0);
        assert_eq!(reader.body(n).expect("body"), *expected);
    }
}

#[test]
fn body_value_line1_truncation_resume_and_cross_mode_blob_bridge() {
    let tmp = TempDir::new().expect("tempdir");

    // 1. Line 1 (the ONLY line, valid_end_offset == 0) truncated in both blobs.jsonl and
    // requests.jsonl is tolerated by TraceReader and repaired cleanly on CallTrace::open.
    let trunc_line1_dir = tmp.path().join("trunc_line1");
    std::fs::create_dir_all(&trunc_line1_dir).expect("mkdir");
    std::fs::write(trunc_line1_dir.join("blobs.jsonl"), "{\"sha\":\"cut").expect("write blobs");
    std::fs::write(
        trunc_line1_dir.join("requests.jsonl"),
        "{\"keep\":0,\"add\":[",
    )
    .expect("write reqs");

    let reader_before = TraceReader::open(&trunc_line1_dir).expect("open reader on line-1 trunc");
    assert!(reader_before.is_empty());
    assert!(reader_before.has_truncated_tail());
    assert_eq!(reader_before.truncated_lines().len(), 2);
    assert_eq!(reader_before.truncated_lines()[0].line, 1);
    assert_eq!(reader_before.truncated_lines()[1].line, 1);

    let mut resumed = CallTrace::open(&trunc_line1_dir).expect("resume after line-1 trunc");
    assert!(resumed.is_empty());
    let first_req = make_anthropic_request(
        vec![make_text_message("user", "fresh start", None)],
        Some((0, json!({"type": "ephemeral"}))),
        None,
    );
    let first_body = serde_json::to_vec(&first_req).expect("first_body");
    assert_eq!(resumed.record(&first_body).expect("record 0"), 0);
    drop(resumed);

    let reader_after = TraceReader::open(&trunc_line1_dir).expect("open reader after resume");
    assert!(!reader_after.has_truncated_tail());
    assert_eq!(reader_after.len(), 1);
    reader_after.check_all().expect("check_all");
    // Exercise TraceReader::body_value(n) directly and verify key order matches.
    let parsed_val = reader_after.body_value(0).expect("body_value(0)");
    assert_eq!(parsed_val, first_req);
    assert_eq!(
        serde_json::to_vec(&parsed_val).expect("reserialize"),
        first_body
    );

    // 2. Cross-mode StoredBlob bridge:
    //    - Record raw JSON array `[1,2,3]` first (stored as StoredBlob::Raw), then record a
    //      structured request containing `[1,2,3]` as an item (read back via Raw::as_value).
    //    - Record a structured request containing `[4,5,6]` as an item first (stored as
    //      StoredBlob::Json), then record raw JSON array `[4,5,6]` (read back via Json::as_bytes).
    let bridge_dir = tmp.path().join("blob_bridge");
    let mut trace = CallTrace::open(&bridge_dir).expect("open bridge trace");

    let raw_123 = br#"[1,2,3]"#.to_vec();
    let struct_with_123_and_456 = json!({"model": "m", "messages": [[1, 2, 3], [4, 5, 6]]});
    let struct_bytes = serde_json::to_vec(&struct_with_123_and_456).expect("struct_bytes");
    let raw_456 = br#"[4,5,6]"#.to_vec();

    trace.record(&raw_123).expect("record raw 123");
    assert_eq!(trace.blob_count(), 1);
    trace.record(&struct_bytes).expect("record struct");
    // Frame + `[4,5,6]` = +2 blobs (`[1,2,3]` reused from the raw blob!).
    assert_eq!(trace.blob_count(), 3);
    trace.record(&raw_456).expect("record raw 456");
    // `[4,5,6]` reused from the JSON item blob -> +0 new blobs!
    assert_eq!(trace.blob_count(), 3);
    drop(trace);

    let bridge_reader = TraceReader::open(&bridge_dir).expect("open bridge reader");
    assert_eq!(bridge_reader.blob_count(), 3);
    bridge_reader.check_all().expect("bridge check_all");
    assert_eq!(bridge_reader.body(0).expect("b0"), raw_123);
    assert_eq!(bridge_reader.body(1).expect("b1"), struct_bytes);
    assert_eq!(bridge_reader.body(2).expect("b2"), raw_456);
    assert_eq!(
        bridge_reader.body_value(1).expect("body_value(1)"),
        struct_with_123_and_456
    );
}

fn nested_arrays(depth: usize, leaf: Value) -> Value {
    let mut v = leaf;
    for _ in 0..depth {
        v = Value::Array(vec![v]);
    }
    v
}

#[test]
fn deeply_nested_frame_cache_control_and_record_value_fall_back_to_raw_storage() {
    let tmp = TempDir::new().expect("tempdir");
    let trace_dir = tmp.path().join("trace");
    let mut trace = CallTrace::open(&trace_dir).expect("open");

    // 0: Frame at nesting depth 128 (parses as Value, but wrapping inside BlobRecord
    // `{"sha":...,"value":<frame>}` reaches depth 129 and exceeds serde_json's 128 limit).
    let deep_frame_req = json!({
        "model": "m",
        "deep": nested_arrays(126, json!(1)),
        "messages": [{"role": "user", "content": "hi"}]
    });
    let b0 = serde_json::to_vec(&deep_frame_req).expect("b0");
    assert!(
        serde_json::from_slice::<Value>(&b0).is_ok(),
        "body itself parses at depth 128"
    );
    trace.record(&b0).expect("record deep frame");

    // 1: Deeply nested `cache_control` value (parses in body at depth 127, but wrapping in
    // RequestRecord `{"cache_points":[{"value":...}]}` exceeds serde_json's 128 limit).
    let deep_cc_req = json!({
        "model": "m",
        "cache_control": nested_arrays(125, json!("ephemeral")),
        "messages": [{"role": "user", "content": "hi"}]
    });
    let b1 = serde_json::to_vec(&deep_cc_req).expect("b1");
    assert!(
        serde_json::from_slice::<Value>(&b1).is_ok(),
        "body with deep cache_control parses"
    );
    trace.record(&b1).expect("record deep cc");

    // 2: `record_value` given an in-memory Value exceeding depth 128 (depth 150).
    let deep_val_req = json!({
        "model": "m",
        "messages": [{"role": "user", "deep": nested_arrays(146, json!(true))}]
    });
    let b2 = serde_json::to_vec(&deep_val_req).expect("b2");
    trace
        .record_value(&deep_val_req, &b2)
        .expect("record_value depth 150");

    // 3: Normal compact request afterward still records and reconstructs via structured delta.
    let normal_req = make_anthropic_request(
        vec![make_text_message("user", "normal after deep", None)],
        None,
        None,
    );
    let b3 = serde_json::to_vec(&normal_req).expect("b3");
    trace.record(&b3).expect("record normal");
    drop(trace);

    let reader = TraceReader::open(&trace_dir).expect("open reader without truncation/corruption");
    assert!(!reader.has_truncated_tail());
    assert_eq!(reader.len(), 4);
    reader.check_all().expect("all 4 verify byte-exact");

    assert!(reader.record(0).expect("r0").raw.is_some());
    assert!(reader.record(1).expect("r1").raw.is_some());
    assert!(reader.record(2).expect("r2").raw.is_some());
    assert!(reader.record(3).expect("r3").raw.is_none());

    assert_eq!(reader.body(0).expect("b0"), b0);
    assert_eq!(reader.body(1).expect("b1"), b1);
    assert_eq!(reader.body(2).expect("b2"), b2);
    assert_eq!(reader.body(3).expect("b3"), b3);
}

#[test]
fn deep_value_recorded_raw_is_not_reused_as_structured_frame_or_item() {
    let tmp = TempDir::new().expect("tempdir");
    let trace_dir = tmp.path().join("trace");
    let mut trace = CallTrace::open(&trace_dir).expect("open");

    // 0 and 1: the same object beyond serde_json's recursion limit, recorded twice via
    // `record_value`. The first call stores it raw; the second must not reuse that raw
    // blob as a structured frame.
    let deep_obj = json!({"model": "m", "deep": nested_arrays(140, json!(1))});
    let deep_obj_bytes = serde_json::to_vec(&deep_obj).expect("deep obj");
    trace
        .record_value(&deep_obj, &deep_obj_bytes)
        .expect("record deep obj");
    trace
        .record_value(&deep_obj, &deep_obj_bytes)
        .expect("record deep obj again");

    // 2: a deep array recorded on its own (stored raw), then 3: the same array reused
    // as a message item.
    let deep_arr = nested_arrays(140, json!("x"));
    let deep_arr_bytes = serde_json::to_vec(&deep_arr).expect("deep arr");
    trace.record(&deep_arr_bytes).expect("record deep arr");
    let with_item = json!({"model": "m", "messages": [deep_arr]});
    let with_item_bytes = serde_json::to_vec(&with_item).expect("with item");
    trace
        .record_value(&with_item, &with_item_bytes)
        .expect("record deep item");
    drop(trace);

    let reader = TraceReader::open(&trace_dir).expect("reader");
    assert_eq!(reader.len(), 4);
    reader.check_all().expect("all requests reconstruct");
    for n in 0..4 {
        assert!(
            reader.record(n).expect("record").raw.is_some(),
            "request {n}"
        );
    }
    assert_eq!(reader.body(1).expect("b1"), deep_obj_bytes);
    assert_eq!(reader.body(3).expect("b3"), with_item_bytes);

    // Reopening the writer must rebuild the raw-blob set from disk.
    let mut trace = CallTrace::open(&trace_dir).expect("reopen");
    trace
        .record_value(&deep_obj, &deep_obj_bytes)
        .expect("record deep obj after reopen");
    drop(trace);
    let reader = TraceReader::open(&trace_dir).expect("reader after reopen");
    assert_eq!(reader.len(), 5);
    reader
        .check_all()
        .expect("request after reopen reconstructs");
}

#[test]
fn diverging_item_after_reopen_is_hashed_once() {
    let tmp = TempDir::new().expect("tempdir");
    let trace_dir = tmp.path().join("trace");
    let mut trace = CallTrace::open(&trace_dir).expect("open");
    let a = make_text_message("user", "a", None);
    let b = make_text_message("assistant", "b", None);
    let c = make_text_message("assistant", "c", None);
    let req = make_anthropic_request(vec![a.clone(), b], None, None);
    trace
        .record(&serde_json::to_vec(&req).expect("req"))
        .expect("record");
    drop(trace);

    // After reopen the writer only has cached SHAs, so the prefix scan hashes `a`
    // (match) and `c` (divergence). `c` must not be hashed again when added.
    let mut trace = CallTrace::open(&trace_dir).expect("reopen");
    let req = make_anthropic_request(vec![a, c], None, None);
    trace
        .record(&serde_json::to_vec(&req).expect("req"))
        .expect("record after reopen");
    assert_eq!(trace.last_items_hashed(), 2);
    drop(trace);

    TraceReader::open(&trace_dir)
        .expect("reader")
        .check_all()
        .expect("reconstructs");
}

// --- Property-based tests ---

#[derive(Debug, Clone)]
enum Op {
    Append {
        role_user: bool,
        text: String,
        extra_key_first: bool,
        with_nested_cc: Option<(usize, bool)>,
    },
    Edit {
        idx_seed: usize,
        text: String,
        with_cc: Option<(usize, bool)>,
    },
    Truncate {
        keep_seed: usize,
    },
    MoveCacheControl {
        target_seed: usize,
        key_pos: usize,
        ttl_1h: bool,
        top_pos: Option<usize>,
    },
    ToggleFrameParam {
        max_tokens: u64,
    },
    ReopenTrace,
}

fn arb_op() -> impl Strategy<Value = Op> {
    prop_oneof![
        4 => (
            any::<bool>(),
            "[a-zA-Z0-9 _\\-]{0,24}",
            any::<bool>(),
            prop::option::of((0usize..4, any::<bool>())),
        )
            .prop_map(|(role_user, text, extra_key_first, with_nested_cc)| Op::Append {
                role_user,
                text,
                extra_key_first,
                with_nested_cc,
            }),
        2 => (
            0usize..32,
            "[a-zA-Z0-9 _\\-]{0,24}",
            prop::option::of((0usize..4, any::<bool>())),
        )
            .prop_map(|(idx_seed, text, with_cc)| Op::Edit {
                idx_seed,
                text,
                with_cc,
            }),
        2 => (0usize..32).prop_map(|keep_seed| Op::Truncate { keep_seed }),
        3 => (
            0usize..32,
            0usize..4,
            any::<bool>(),
            prop::option::of(0usize..6),
        )
            .prop_map(|(target_seed, key_pos, ttl_1h, top_pos)| Op::MoveCacheControl {
                target_seed,
                key_pos,
                ttl_1h,
                top_pos,
            }),
        1 => (1024u64..16384).prop_map(|max_tokens| Op::ToggleFrameParam { max_tokens }),
        1 => Just(Op::ReopenTrace),
    ]
}

fn cc_value(ttl_1h: bool) -> Value {
    if ttl_1h {
        json!({"type": "ephemeral", "ttl": "1h"})
    } else {
        json!({"type": "ephemeral"})
    }
}

fn build_item(
    role_user: bool,
    text: &str,
    extra_key_first: bool,
    with_nested_cc: Option<(usize, bool)>,
) -> Value {
    let mut inner = Map::new();
    let base: Vec<(&str, Value)> = if extra_key_first {
        vec![("text", json!(text)), ("type", json!("text"))]
    } else {
        vec![("type", json!("text")), ("text", json!(text))]
    };
    match with_nested_cc {
        Some((pos, ttl_1h)) => {
            let pos = pos.min(base.len());
            let cc = cc_value(ttl_1h);
            let mut inserted = false;
            for (i, (k, v)) in base.into_iter().enumerate() {
                if i == pos {
                    inner.insert("cache_control".to_string(), cc.clone());
                    inserted = true;
                }
                inner.insert(k.to_string(), v);
            }
            if !inserted {
                inner.insert("cache_control".to_string(), cc);
            }
        }
        None => {
            for (k, v) in base {
                inner.insert(k.to_string(), v);
            }
        }
    }

    let role = if role_user { "user" } else { "assistant" };
    json!({
        "role": role,
        "content": [Value::Object(inner)]
    })
}

fn set_item_cc(item: &mut Value, key_pos: usize, cc: Option<Value>) {
    if let Some(block) = item
        .get_mut("content")
        .and_then(Value::as_array_mut)
        .and_then(|arr| arr.first_mut())
        .and_then(Value::as_object_mut)
    {
        block.shift_remove("cache_control");
        if let Some(cc_val) = cc {
            let old = std::mem::take(block);
            let idx = key_pos.min(old.len());
            let mut rebuilt = Map::with_capacity(old.len() + 1);
            let mut inserted = false;
            for (i, (k, v)) in old.into_iter().enumerate() {
                if i == idx {
                    rebuilt.insert("cache_control".to_string(), cc_val.clone());
                    inserted = true;
                }
                rebuilt.insert(k, v);
            }
            if !inserted {
                rebuilt.insert("cache_control".to_string(), cc_val);
            }
            *block = rebuilt;
        }
    }
}

fn build_wire_request(
    use_input_key: bool,
    items_pos: usize,
    max_tokens: u64,
    items: &[Value],
    top_cc: Option<(usize, Value)>,
) -> Value {
    let items_key = if use_input_key { "input" } else { "messages" };
    let mut entries: Vec<(&str, Value)> = vec![
        ("model", json!("claude-sonnet-4-6")),
        ("max_tokens", json!(max_tokens)),
        ("tools", json!([{"name": "bash", "type": "function"}])),
    ];
    let insert_items_at = items_pos.min(entries.len());
    entries.insert(insert_items_at, (items_key, Value::Array(items.to_vec())));

    let mut root = Map::new();
    match top_cc {
        Some((pos, cc_val)) => {
            let pos = pos.min(entries.len());
            let mut inserted = false;
            for (i, (k, v)) in entries.into_iter().enumerate() {
                if i == pos {
                    root.insert("cache_control".to_string(), cc_val.clone());
                    inserted = true;
                }
                root.insert(k.to_string(), v);
            }
            if !inserted {
                root.insert("cache_control".to_string(), cc_val);
            }
        }
        None => {
            for (k, v) in entries {
                root.insert(k.to_string(), v);
            }
        }
    }
    Value::Object(root)
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(64))]

    #[test]
    fn proptest_random_append_edit_truncate_sequences_reconstruct_byte_exact(
        use_input_key in any::<bool>(),
        items_pos in 0usize..4,
        ops in prop::collection::vec(arb_op(), 1..30),
    ) {
        let tmp = TempDir::new().expect("tempdir");
        let trace_dir = tmp.path().join("trace");
        let mut trace = CallTrace::open(&trace_dir).expect("open");

        let mut items: Vec<Value> = Vec::new();
        let mut max_tokens: u64 = 4096;
        let mut top_cc: Option<(usize, Value)> = None;
        let mut expected_bodies: Vec<Vec<u8>> = Vec::new();

        for op in ops {
            match op {
                Op::Append { role_user, text, extra_key_first, with_nested_cc } => {
                    items.push(build_item(role_user, &text, extra_key_first, with_nested_cc));
                }
                Op::Edit { idx_seed, text, with_cc } => {
                    if !items.is_empty() {
                        let idx = idx_seed % items.len();
                        items[idx] = build_item(idx.is_multiple_of(2), &text, false, with_cc);
                    }
                }
                Op::Truncate { keep_seed } => {
                    if !items.is_empty() {
                        let new_len = keep_seed % (items.len() + 1);
                        items.truncate(new_len);
                    }
                }
                Op::MoveCacheControl { target_seed, key_pos, ttl_1h, top_pos } => {
                    for item in &mut items {
                        set_item_cc(item, 0, None);
                    }
                    if !items.is_empty() {
                        let idx = target_seed % items.len();
                        set_item_cc(&mut items[idx], key_pos, Some(cc_value(ttl_1h)));
                    }
                    top_cc = top_pos.map(|p| (p, cc_value(ttl_1h)));
                }
                Op::ToggleFrameParam { max_tokens: mt } => {
                    max_tokens = mt;
                }
                Op::ReopenTrace => {
                    drop(trace);
                    trace = CallTrace::open(&trace_dir).expect("reopen trace");
                    prop_assert_eq!(trace.len(), expected_bodies.len());
                    continue;
                }
            }

            let req = build_wire_request(use_input_key, items_pos, max_tokens, &items, top_cc.clone());
            let body = serde_json::to_vec(&req).expect("serialize");
            let n = trace.record(&body).expect("record");
            prop_assert_eq!(n, expected_bodies.len());
            expected_bodies.push(body);
        }

        let reader = TraceReader::open(&trace_dir).expect("open reader");
        prop_assert_eq!(reader.len(), expected_bodies.len());
        prop_assert!(!reader.has_truncated_tail());

        for (n, expected) in expected_bodies.iter().enumerate() {
            prop_assert!(reader.check(n).is_ok());
            let body = reader.body(n).expect("body");
            prop_assert_eq!(&body, expected);
            prop_assert_eq!(&reader.record(n).expect("rec").sha, &sha256_hex(expected));
        }
    }

    #[test]
    fn proptest_diff_ignores_cache_control_and_catches_real_mutations(
        use_input_key in any::<bool>(),
        texts in prop::collection::vec("[a-z0-9]{1,16}", 1..12),
        extra_texts in prop::collection::vec("[a-z0-9]{1,16}", 0..4),
        prev_cc_idx in 0usize..12,
        curr_cc_idx in 0usize..12,
        mutate_idx_seed in 0usize..12,
    ) {
        let mut prev_items: Vec<Value> = texts
            .iter()
            .enumerate()
            .map(|(i, t)| build_item(i.is_multiple_of(2), t, false, None))
            .collect();
        let mut curr_items = prev_items.clone();
        for (j, t) in extra_texts.iter().enumerate() {
            curr_items.push(build_item((texts.len() + j).is_multiple_of(2), t, false, None));
        }

        // Place cache_control at different indices & key positions in prev vs curr.
        let p_idx = prev_cc_idx % prev_items.len();
        let c_idx = curr_cc_idx % curr_items.len();
        set_item_cc(&mut prev_items[p_idx], 0, Some(cc_value(false)));
        set_item_cc(&mut curr_items[c_idx], 2, Some(cc_value(true)));

        let prev_req = build_wire_request(
            use_input_key,
            2,
            4096,
            &prev_items,
            Some((0, cc_value(false))),
        );
        let curr_req = build_wire_request(
            use_input_key,
            2,
            4096,
            &curr_items,
            Some((4, cc_value(true))),
        );

        let diff = diff_without_cache_control(&prev_req, &curr_req);
        prop_assert!(diff.wire_prefix_identical);
        prop_assert_eq!(diff.first_diff_index, None);
        prop_assert_eq!(diff.first_diff_field, None);
        prop_assert_eq!(diff.first_diff_byte, None);

        // Now apply a real byte change at `mutate_idx` in `curr_items` and verify
        // diff_without_cache_control reports exact `first_diff_index == Some(mutate_idx)`.
        let mutate_idx = mutate_idx_seed % texts.len();
        let mutated_text = format!("{}!", texts[mutate_idx]);
        let mut mutated_curr_items = curr_items;
        mutated_curr_items[mutate_idx] = build_item(
            mutate_idx.is_multiple_of(2),
            &mutated_text,
            false,
            Some((1, true)),
        );
        let mutated_curr_req = build_wire_request(
            use_input_key,
            2,
            4096,
            &mutated_curr_items,
            None,
        );

        let diff_mut = diff_without_cache_control(&prev_req, &mutated_curr_req);
        prop_assert!(!diff_mut.wire_prefix_identical);
        prop_assert_eq!(diff_mut.first_diff_field, None);
        prop_assert_eq!(diff_mut.first_diff_index, Some(mutate_idx));
        prop_assert!(diff_mut.first_diff_byte.is_some());
    }
}

#[test]
fn diff_requests_compares_only_the_cached_part_of_two_requests() {
    let dir = tempfile::TempDir::new().unwrap();
    let mut trace = CallTrace::open(dir.path()).unwrap();
    let body = |max: u64, tools: Value, items: Value| {
        json!({"model": "m", "instructions": "i", "input": items, "tools": tools,
               "max_output_tokens": max})
    };
    let bodies = [
        body(1, json!([]), json!(["a", "b"])),
        // Appended to, with another marker position.
        body(
            1,
            json!([]),
            json!(["a", "b", {"x": 1, "cache_control": {}}]),
        ),
        // Another field that is not cached.
        body(2, json!([]), json!(["a", "b", {"x": 1}, "c"])),
        // Both that and an item.
        body(3, json!([]), json!(["a", "B", {"x": 1}, "c"])),
        body(3, json!(["t"]), json!(["a", "B", {"x": 1}, "c"])),
    ];
    for b in &bodies {
        trace.record(&serde_json::to_vec(b).unwrap()).unwrap();
    }
    // Not compact, so stored as raw bytes.
    let raw = serde_json::to_vec_pretty(&bodies[4]).unwrap();
    trace.record(&raw).unwrap();

    let diff = |prev, curr| diff_requests(dir.path(), prev, curr).unwrap();
    assert!(diff(0, 1).wire_prefix_identical);
    assert!(diff(0, 2).wire_prefix_identical);
    assert!(diff(4, 5).wire_prefix_identical);
    let item = diff(2, 3);
    assert!(!item.wire_prefix_identical);
    assert_eq!(
        (item.first_diff_index, item.first_diff_byte),
        (Some(1), Some(1))
    );
    let tools = diff(3, 4);
    assert_eq!(tools.first_diff_field.as_deref(), Some("tools"));
    assert_eq!(tools.first_diff_index, None);
    assert!(matches!(
        diff_requests(dir.path(), 0, 6),
        Err(CallTraceError::OutOfRange { index: 6, len: 6 })
    ));
}

#[test]
fn diff_last_reads_no_file_for_an_unchanged_prefix() {
    let dir = tempfile::TempDir::new().unwrap();
    let body = |items: &[&str]| {
        serde_json::to_vec(&json!({"model": "m", "input": items, "max_output_tokens": 1})).unwrap()
    };
    let mut trace = CallTrace::open(dir.path()).unwrap();
    trace.record(&body(&["a", "b"])).unwrap();
    trace.set_baseline();
    // An attempt in between that shares less, then one that is appended to again.
    trace.record(&body(&["a"])).unwrap();
    trace.record(&body(&["a", "b", "c"])).unwrap();
    assert!(trace.diff_last(0).unwrap().wire_prefix_identical);
    trace.record(&body(&["a", "x", "c"])).unwrap();
    assert_eq!(trace.diff_last(0).unwrap().first_diff_index, Some(1));
    trace.set_baseline();
    trace.record(&body(&["a", "x", "c", "d"])).unwrap();

    std::fs::remove_file(dir.path().join("requests.jsonl")).unwrap();
    assert!(trace.diff_last(3).unwrap().wire_prefix_identical);
    assert!(trace.diff_last(2).is_err(), "not the baseline");
}

#[test]
fn diff_requests_sees_the_parameters_that_drop_anthropics_cached_messages() {
    let base = json!({"model": "m", "max_tokens": 9, "messages": ["a"]});
    for (field, before, after) in [
        (
            "thinking",
            json!({"type": "enabled", "budget_tokens": 1}),
            json!({"type": "enabled", "budget_tokens": 2}),
        ),
        (
            "output_config",
            json!({"effort": "low"}),
            json!({"effort": "high"}),
        ),
        (
            "tool_choice",
            json!({"type": "auto"}),
            json!({"type": "any"}),
        ),
    ] {
        let dir = tempfile::TempDir::new().unwrap();
        let mut trace = CallTrace::open(dir.path()).unwrap();
        for value in [Some(before), Some(after), None] {
            let mut body = base.clone();
            if let Some(value) = value {
                body[field] = value;
            }
            trace.record(&serde_json::to_vec(&body).unwrap()).unwrap();
        }
        for (prev, curr) in [(0, 1), (1, 2)] {
            let diff = diff_requests(dir.path(), prev, curr).unwrap();
            assert!(!diff.wire_prefix_identical, "{field}");
            assert_eq!(diff.first_diff_field.as_deref(), Some(field));
        }
    }
}
