//! Phase 5: cross-provider conversion and provider-switch persistence.

use barehand::config::{Meta, ProviderKind};
use barehand::providers::convert::convert;
use barehand::transcript::TranscriptStore;
use serde_json::{Value, json};
use tempfile::TempDir;

use ProviderKind::{Anthropic, OpenaiChat, OpenaiResponses};

mod conversion {
    use super::*;

    fn responses_transcript() -> Vec<Value> {
        vec![
            json!({"type": "message", "role": "user", "content": [{"type": "input_text", "text": "list files"}]}),
            json!({"type": "message", "role": "assistant", "content": [{"type": "output_text", "text": "ok"}]}),
            json!({"type": "function_call", "call_id": "call_1", "name": "bash", "arguments": "{\"command\":\"ls\"}"}),
            json!({"type": "function_call_output", "call_id": "call_1", "output": "a.txt"}),
            json!({"type": "message", "role": "assistant", "content": [{"type": "output_text", "text": "done"}]}),
        ]
    }

    fn anthropic_transcript() -> Vec<Value> {
        vec![
            json!({"role": "user", "content": [{"type": "text", "text": "list files"}]}),
            json!({"role": "assistant", "content": [
                {"type": "text", "text": "ok"},
                {"type": "tool_use", "id": "call_1", "name": "bash", "input": {"command": "ls"}},
            ]}),
            json!({"role": "user", "content": [{"type": "tool_result", "tool_use_id": "call_1", "content": "a.txt"}]}),
            json!({"role": "assistant", "content": [{"type": "text", "text": "done"}]}),
        ]
    }

    fn chat_transcript() -> Vec<Value> {
        vec![
            json!({"role": "user", "content": "list files"}),
            json!({"role": "assistant", "content": "ok", "tool_calls": [
                {"id": "call_1", "type": "function", "function": {"name": "bash", "arguments": "{\"command\":\"ls\"}"}},
            ]}),
            json!({"role": "tool", "tool_call_id": "call_1", "content": "a.txt"}),
            json!({"role": "assistant", "content": "done"}),
        ]
    }

    #[test]
    fn round_trips_text_tool_calls_and_results() {
        let all = [
            (OpenaiResponses, responses_transcript()),
            (Anthropic, anthropic_transcript()),
            (OpenaiChat, chat_transcript()),
        ];
        for (a, items) in &all {
            for (b, _) in &all {
                let there = convert(items, *a, *b);
                let back = convert(&there, *b, *a);
                assert_eq!(&back, items, "{a:?} -> {b:?} -> {a:?}");
            }
        }
        // And the three spokes agree with each other.
        assert_eq!(
            convert(&responses_transcript(), OpenaiResponses, Anthropic),
            anthropic_transcript()
        );
        assert_eq!(
            convert(&responses_transcript(), OpenaiResponses, OpenaiChat),
            chat_transcript()
        );
        assert_eq!(
            convert(&anthropic_transcript(), Anthropic, OpenaiChat),
            chat_transcript()
        );
    }

    #[test]
    fn conversion_is_stable_through_every_hop() {
        // Responses -> Anthropic -> Responses -> Chat -> Responses ends where it began.
        let start = responses_transcript();
        let a = convert(&start, OpenaiResponses, Anthropic);
        let r = convert(&a, Anthropic, OpenaiResponses);
        assert_eq!(r, start);
        let c = convert(&r, OpenaiResponses, OpenaiChat);
        assert_eq!(convert(&c, OpenaiChat, OpenaiResponses), start);
        // Converting twice from the same source is idempotent.
        assert_eq!(a, convert(&r, OpenaiResponses, Anthropic));
    }

    #[test]
    fn missing_ids_stay_distinct_and_empty_chat_messages_are_skipped() {
        let items = vec![
            json!({"type": "function_call", "name": "bash", "arguments": "{}"}),
            json!({"type": "function_call_output", "output": "x"}),
        ];
        let out = convert(&items, OpenaiResponses, Anthropic);
        let use_id = out[0]["content"][0]["id"].as_str().unwrap();
        let res_id = out[1]["content"][0]["tool_use_id"].as_str().unwrap();
        assert_ne!(use_id, res_id);
        let items = vec![json!({"type": "message", "role": "user", "content": [
            {"type": "input_image", "file_id": "f"},
        ]})];
        // `file_id`-only images are kept as-is, so this stays non-empty; an empty message is dropped.
        let empty = vec![json!({"type": "message", "role": "user", "content": []})];
        assert!(convert(&empty, OpenaiResponses, OpenaiChat).is_empty());
        assert_eq!(convert(&items, OpenaiResponses, OpenaiChat).len(), 1);
    }

    #[test]
    fn same_api_is_a_copy() {
        let items = anthropic_transcript();
        assert_eq!(convert(&items, Anthropic, Anthropic), items);
    }

    #[test]
    fn bijection_keeps_dotted_and_colon_ids_distinct() {
        let items = vec![
            json!({"type": "function_call", "call_id": "call.1", "name": "bash", "arguments": "{}"}),
            json!({"type": "function_call", "call_id": "call:1", "name": "bash", "arguments": "{}"}),
            json!({"type": "function_call_output", "call_id": "call.1", "output": "x"}),
            json!({"type": "function_call_output", "call_id": "call:1", "output": "y"}),
        ];
        let out = convert(&items, OpenaiResponses, Anthropic);
        let uses: Vec<&str> = out[0]["content"]
            .as_array()
            .unwrap()
            .iter()
            .map(|b| b["id"].as_str().unwrap())
            .collect();
        assert_eq!(uses.len(), 2);
        assert_ne!(uses[0], uses[1]);
        for id in &uses {
            assert!(
                id.chars()
                    .all(|c| c.is_ascii_alphanumeric() || c == '_' || c == '-')
            );
        }
        let results: Vec<(&str, &str)> = out[1]["content"]
            .as_array()
            .unwrap()
            .iter()
            .map(|b| {
                (
                    b["tool_use_id"].as_str().unwrap(),
                    b["content"].as_str().unwrap(),
                )
            })
            .collect();
        assert_eq!(results, vec![(uses[0], "x"), (uses[1], "y")]);
        // Deterministic.
        assert_eq!(out, convert(&items, OpenaiResponses, Anthropic));
        // A natural `call_1` is never taken over by a sanitized id.
        let with_natural = [items.clone(), vec![json!({"type": "function_call", "call_id": "call_1", "name": "bash", "arguments": "{}"})]].concat();
        let out = convert(&with_natural, OpenaiResponses, Anthropic);
        let ids: Vec<&str> = out
            .iter()
            .flat_map(|m| m["content"].as_array().unwrap())
            .filter(|b| b["type"] == "tool_use")
            .map(|b| b["id"].as_str().unwrap())
            .collect();
        let mut dedup = ids.clone();
        dedup.sort();
        dedup.dedup();
        assert_eq!(dedup.len(), 3);
        assert!(ids.contains(&"call_1"));
    }

    fn anthropic_with_tool_result_image() -> Vec<Value> {
        vec![
            json!({"role": "assistant", "content": [{"type": "tool_use", "id": "t1", "name": "bash", "input": {}}]}),
            json!({"role": "user", "content": [{"type": "tool_result", "tool_use_id": "t1", "content": [
                {"type": "text", "text": "shot"},
                {"type": "image", "path": "a.png", "snapshot": {"path": "a.png", "sha256": "ab", "ext": "png"}},
            ]}]}),
        ]
    }

    #[test]
    fn hoists_tool_result_images_into_a_following_user_message() {
        for dst in [OpenaiResponses, OpenaiChat] {
            let out = convert(&anthropic_with_tool_result_image(), Anthropic, dst);
            let text = serde_json::to_string(&out).unwrap();
            let result = out
                .iter()
                .position(|i| i["type"] == "function_call_output" || i["role"] == "tool")
                .unwrap();
            let output = if dst == OpenaiChat {
                &out[result]["content"]
            } else {
                &out[result]["output"]
            };
            assert_eq!(output, "shot", "{dst:?}: tool output is a plain string");
            let follow = &out[result + 1];
            assert_eq!(follow["role"], "user", "{dst:?}");
            let parts = follow["content"].as_array().unwrap();
            let img = parts.iter().find(|p| p["type"] == "image").unwrap();
            assert_eq!(img["path"], "a.png");
            assert_eq!(img["snapshot"]["sha256"], "ab");
            assert_eq!(
                text.matches("a.png").count(),
                2,
                "{dst:?}: image appears once (path + snapshot.path)"
            );
        }
    }

    #[test]
    fn developer_becomes_user_and_path_images_survive() {
        let img = json!({"type": "image", "path": "x/y.png", "snapshot": {"path": "x/y.png", "sha256": "00", "ext": "png"}});
        let items = vec![
            json!({"type": "message", "role": "developer", "content": [{"type": "input_text", "text": "[harness] note"}]}),
            json!({"type": "message", "role": "user", "content": [{"type": "input_text", "text": "look"}, img.clone()]}),
        ];
        let anth = convert(&items, OpenaiResponses, Anthropic);
        assert_eq!(anth.len(), 1, "adjacent user turns merge");
        assert_eq!(anth[0]["role"], "user");
        assert_eq!(anth[0]["content"][0]["text"], "[harness] note");
        assert_eq!(anth[0]["content"][2], img);

        let chat = convert(&items, OpenaiResponses, OpenaiChat);
        assert_eq!(
            chat[0],
            json!({"role": "user", "content": "[harness] note"})
        );
        assert_eq!(chat[1]["content"][1], img);

        let hub = convert(&chat, OpenaiChat, OpenaiResponses);
        assert_eq!(hub[0]["role"], "user");
        assert_eq!(hub[1]["content"][1], img);
    }

    #[test]
    fn native_images_and_reasoning_cross_correctly() {
        let items = vec![
            json!({"type": "reasoning", "id": "rs_1", "encrypted_content": "zzz", "summary": []}),
            json!({"type": "message", "role": "user", "content": [
                {"type": "input_image", "image_url": "data:image/png;base64,QUJD"},
            ]}),
        ];
        let anth = convert(&items, OpenaiResponses, Anthropic);
        assert_eq!(anth.len(), 1);
        assert_eq!(
            anth[0]["content"][0],
            json!({"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": "QUJD"}})
        );
        let chat = convert(&anth, Anthropic, OpenaiChat);
        assert_eq!(
            chat[0]["content"][0],
            json!({"type": "image_url", "image_url": {"url": "data:image/png;base64,QUJD"}})
        );
        let thinking = vec![json!({"role": "assistant", "content": [
            {"type": "thinking", "thinking": "hm", "signature": "sig"},
            {"type": "text", "text": "hi", "cache_control": {"type": "ephemeral"}},
        ]})];
        let out = convert(&thinking, Anthropic, OpenaiResponses);
        assert_eq!(out.len(), 1);
        assert_eq!(
            out[0]["content"],
            json!([{"type": "output_text", "text": "hi"}])
        );
    }
}

mod switching {
    use super::*;

    #[test]
    fn switching_apis_overwrites_last_good_and_removes_pending_tail() {
        let dir = TempDir::new().unwrap();
        let state = dir.path().join(".state");
        std::fs::create_dir_all(&state).unwrap();
        let meta_path = state.join("meta.json");
        let mut meta = Meta::new("s".into(), "k".into(), 0.0, None);
        let mut store = TranscriptStore::new(dir.path());
        store.items = vec![
            json!({"type": "message", "role": "user", "content": [{"type": "input_text", "text": "hi"}]}),
            json!({"type": "function_call", "call_id": "c.1", "name": "bash", "arguments": "{}"}),
            json!({"type": "function_call_output", "call_id": "c.1", "output": "ok"}),
        ];
        meta.cache_anchors = vec![1, 2];
        store.commit(true, &mut meta, &meta_path).unwrap();
        let old_good = std::fs::read(&store.last_good_path).unwrap();
        // A stale tail file and a pending edit, as after a rejected edit.
        std::fs::write(state.join("pending_tail.json"), "[]").unwrap();
        meta.transcript_edit_pending = true;
        meta.edit_grew_context = true;
        meta.rollback_tried_with_tail = true;
        meta.prev_cache_anchors = vec![1];

        store
            .switch_api(OpenaiResponses, Anthropic, &mut meta, &meta_path)
            .unwrap();

        let good: Value =
            serde_json::from_slice(&std::fs::read(&store.last_good_path).unwrap()).unwrap();
        assert_ne!(std::fs::read(&store.last_good_path).unwrap(), old_good);
        assert_eq!(good["items"][0]["role"], "user");
        assert_eq!(good["items"][0]["content"][0]["type"], "text");
        assert_eq!(good["items"][1]["role"], "assistant");
        assert_eq!(good["items"][1]["content"][0]["id"], "c_1");
        assert_eq!(
            std::fs::read(&store.path).unwrap(),
            std::fs::read(&store.last_good_path).unwrap()
        );
        assert!(!state.join("pending_tail.json").exists());
        assert!(store.pending_tail().is_empty());
        assert!(meta.cache_anchors.is_empty() && meta.prev_cache_anchors.is_empty());
        assert!(
            !meta.transcript_edit_pending
                && !meta.edit_grew_context
                && !meta.rollback_tried_with_tail
        );
        let on_disk: Meta = serde_json::from_slice(&std::fs::read(&meta_path).unwrap()).unwrap();
        assert!(!on_disk.transcript_edit_pending && on_disk.cache_anchors.is_empty());
    }

    #[test]
    fn a_failed_switch_restores_items_meta_and_tail() {
        let dir = TempDir::new().unwrap();
        let state = dir.path().join(".state");
        std::fs::create_dir_all(&state).unwrap();
        let meta_path = state.join("meta.json");
        let mut meta = Meta::new("s".into(), "k".into(), 0.0, None);
        let mut store = TranscriptStore::new(dir.path());
        store.items = vec![
            json!({"type": "message", "role": "user", "content": [{"type": "input_text", "text": "hi"}]}),
        ];
        meta.cache_anchors = vec![1];
        store.commit(true, &mut meta, &meta_path).unwrap();
        let before = store.items.clone();
        // A directory where the transcript file goes makes the save fail.
        std::fs::remove_file(&store.path).unwrap();
        std::fs::create_dir(&store.path).unwrap();
        let err = store.switch_api(OpenaiResponses, Anthropic, &mut meta, &meta_path);
        assert!(err.is_err());
        assert_eq!(store.items, before);
        assert_eq!(meta.cache_anchors, vec![1]);
    }
}
