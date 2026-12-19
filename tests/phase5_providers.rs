//! Phase 5: provider wire formats, cross-provider conversion, and provider-switch persistence.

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

#[path = "support/mock_server.rs"]
mod mock_server;

mod anthropic {
    use std::sync::{Arc, Mutex};

    use barehand::calltrace::{CallTrace, TraceReader, strip_cache_control};
    use barehand::config::{Config, Meta, ProviderKind};
    use barehand::providers::anthropic::{
        AnthropicProvider, CUT_OFF_REASON, ThinkingMode, build_body, open_calls, parse_non_stream,
        thinking_mode,
    };
    use barehand::providers::client::build_client;
    use barehand::providers::retry::Retried;
    use barehand::providers::{
        AnyProvider, ModelErrorKind, NormalizedResponse, ResponseStatus, SendContext, StreamEvent,
    };
    use barehand_core::cache_points::prune_cache_anchors;
    use barehand_core::types::{CacheTtl, TranscriptIdx};
    use serde_json::{Value, json};
    use tempfile::TempDir;
    use tokio_util::sync::CancellationToken;

    use super::mock_server::{MockServer, Reply};

    const CACHE_KEY: &str = "0123456789abcdef0123456789abcdef";

    fn meta_with(anchors: &[usize]) -> Meta {
        let mut m = Meta::new("sid".into(), CACHE_KEY.into(), 0.0, None);
        m.cache_anchors = anchors.to_vec();
        m
    }

    fn cfg(model: &str) -> Config {
        Config {
            provider: ProviderKind::Anthropic,
            model: Some(model.into()),
            api_base: Some("http://127.0.0.1:1".into()),
            request_max_retries: 0,
            stream_max_retries: 0,
            ..Config::default()
        }
    }

    fn cfg_for(server: &MockServer, model: &str) -> Config {
        Config {
            api_base: Some(server.root()),
            ..cfg(model)
        }
    }

    /// The request body for `items`, without any network.
    fn body_for(cfg: &Config, items: &[Value], tools: &[Value], anchors: &[usize]) -> Value {
        let dir = TempDir::new().unwrap();
        let meta = meta_with(anchors);
        let images = dir.path().join("images");
        let ctx = SendContext {
            cfg,
            meta: &meta,
            system_prompt: "be brief",
            tools,
            items,
            workdir: dir.path(),
            images_dir: &images,
            trace: None,
            observer: None,
            on_abandoned: None,
            cancel: CancellationToken::new(),
        };
        build_body(&ctx)
    }

    struct Harness {
        dir: TempDir,
        events: Arc<Mutex<Vec<StreamEvent>>>,
    }

    impl Harness {
        fn new() -> Self {
            Self {
                dir: TempDir::new().unwrap(),
                events: Arc::default(),
            }
        }

        fn events(&self) -> Vec<StreamEvent> {
            self.events.lock().unwrap().clone()
        }

        async fn send(
            &self,
            cfg: &Config,
            items: &[Value],
            trace: Option<&mut CallTrace>,
        ) -> Retried<NormalizedResponse> {
            let provider = AnyProvider::Anthropic(AnthropicProvider::new(
                build_client(cfg.effective_api_base()).unwrap(),
                Some("sk-ant-test".into()),
            ));
            let events = self.events.clone();
            let observer = move |e: StreamEvent| events.lock().unwrap().push(e);
            let meta = meta_with(&[]);
            let images = self.dir.path().join("images");
            let mut ctx = SendContext {
                cfg,
                meta: &meta,
                system_prompt: "be brief",
                tools: &[],
                items,
                workdir: self.dir.path(),
                images_dir: &images,
                trace,
                observer: Some(&observer),
                on_abandoned: None,
                cancel: CancellationToken::new(),
            };
            provider.send(&mut ctx).await
        }

        async fn ok(&self, cfg: &Config) -> NormalizedResponse {
            self.send(cfg, &[user("hi")], None)
                .await
                .result
                .expect("send succeeds")
        }
    }

    fn user(text: &str) -> Value {
        json!({"role": "user", "content": [{"type": "text", "text": text}]})
    }

    fn assistant(text: &str) -> Value {
        json!({"role": "assistant", "content": [{"type": "text", "text": text}]})
    }

    /// `n` alternating user and assistant messages starting with `user`; the first holds
    /// `first_chars` characters.
    fn convo(n: usize, first_chars: usize) -> Vec<Value> {
        (0..n)
            .map(|i| {
                let text = if i == 0 {
                    "x".repeat(first_chars)
                } else {
                    format!("m{i}")
                };
                if i % 2 == 0 {
                    user(&text)
                } else {
                    assistant(&text)
                }
            })
            .collect()
    }

    fn has_marker(v: &Value) -> bool {
        match v {
            Value::Object(m) => m.contains_key("cache_control") || m.values().any(has_marker),
            Value::Array(a) => a.iter().any(has_marker),
            _ => false,
        }
    }

    /// Wire indices of messages carrying a `cache_control` marker.
    fn marked(body: &Value) -> Vec<usize> {
        body["messages"]
            .as_array()
            .unwrap()
            .iter()
            .enumerate()
            .filter(|(_, m)| has_marker(m))
            .map(|(i, _)| i)
            .collect()
    }

    fn png() -> Vec<u8> {
        let mut b = b"\x89PNG\r\n\x1a\n".to_vec();
        b.extend_from_slice(&[0, 0, 0, 13]);
        b.extend_from_slice(b"IHDR");
        b.extend_from_slice(&1u32.to_be_bytes());
        b.extend_from_slice(&1u32.to_be_bytes());
        b.extend_from_slice(&[8, 2, 0, 0, 0, 0, 0, 0, 0]);
        b
    }

    // -- request headers and body ---------------------------------------------

    #[tokio::test]
    async fn request_carries_anthropic_headers_and_a_mandatory_max_tokens() {
        let server = MockServer::start(vec![Reply::sse("anthropic_text.sse")]).await;
        let h = Harness::new();
        h.ok(&cfg_for(&server, "claude-sonnet-4-6")).await;
        let req = &server.requests()[0];
        assert_eq!(req.header("x-api-key"), Some("sk-ant-test"));
        assert_eq!(req.header("anthropic-version"), Some("2023-06-01"));
        assert_eq!(req.header("content-type"), Some("application/json"));
        assert_eq!(
            req.header("user-agent"),
            Some(format!("barehand/{}", env!("CARGO_PKG_VERSION")).as_str())
        );
        assert!(req.header("authorization").is_none());
        assert!(req.header("anthropic-beta").is_none());
        let body = req.json();
        assert_eq!(body["max_tokens"], 64_000);
        assert_eq!(body["stream"], true);
        assert_eq!(body["system"], "be brief");
    }

    #[test]
    fn max_tokens_comes_from_config_or_the_model_default() {
        let items = [user("hi")];
        let mut c = cfg("claude-sonnet-4-6");
        assert_eq!(body_for(&c, &items, &[], &[])["max_tokens"], 64_000);
        c.stream = false;
        assert_eq!(body_for(&c, &items, &[], &[])["max_tokens"], 16_000);
        c.max_output_tokens = Some(1234);
        assert_eq!(body_for(&c, &items, &[], &[])["max_tokens"], 1234);
        assert_eq!(
            body_for(&cfg("claude-opus-4-1"), &items, &[], &[])["max_tokens"],
            32_000
        );
        assert_eq!(
            body_for(&cfg("claude-3-5-sonnet-20241022"), &items, &[], &[])["max_tokens"],
            8192
        );
        for model in [
            "claude-3-haiku-20240307",
            "claude-3-sonnet-20240229",
            "claude-3-opus-20240229",
        ] {
            let mut c = cfg(model);
            assert_eq!(
                body_for(&c, &items, &[], &[])["max_tokens"],
                4096,
                "{model}"
            );
            c.stream = false;
            assert_eq!(
                body_for(&c, &items, &[], &[])["max_tokens"],
                4096,
                "{model}"
            );
        }
    }

    #[test]
    fn thinking_is_adaptive_on_46_and_5x_and_budgeted_on_37_and_45() {
        let items = [user("hi")];
        for model in [
            "claude-sonnet-4-6",
            "claude-opus-4-6",
            "claude-opus-4-7",
            "claude-sonnet-5-5",
            "claude-fable-5-2",
        ] {
            let b = body_for(&cfg(model), &items, &[], &[]);
            assert_eq!(b["thinking"], json!({"type": "adaptive"}), "{model}");
            assert_eq!(b["output_config"]["effort"], "high", "{model}");
        }
        for model in [
            "claude-3-7-sonnet-20250219",
            "claude-sonnet-4-5-20250929",
            "claude-haiku-4-5",
        ] {
            let mut c = cfg(model);
            c.max_output_tokens = Some(10_000);
            let b = body_for(&c, &items, &[], &[]);
            assert_eq!(b["thinking"]["type"], "enabled", "{model}");
            let budget = b["thinking"]["budget_tokens"].as_u64().unwrap();
            assert!((1024..10_000).contains(&budget), "{model}: {budget}");
            assert!(b.get("output_config").is_none(), "{model}");
        }
        assert_eq!(
            thinking_mode("claude-3-5-sonnet-20241022"),
            ThinkingMode::None
        );
    }

    #[test]
    fn budget_is_dropped_when_max_tokens_cannot_hold_it() {
        let mut c = cfg("claude-sonnet-4-5");
        c.max_output_tokens = Some(1000);
        assert!(
            body_for(&c, &[user("hi")], &[], &[])
                .get("thinking")
                .is_none()
        );
    }

    #[test]
    fn xhigh_is_sent_only_where_accepted_and_off_disables_thinking() {
        let items = [user("hi")];
        let mut c = cfg("claude-opus-4-7");
        c.reasoning_effort = "xhigh".into();
        assert_eq!(
            body_for(&c, &items, &[], &[])["output_config"]["effort"],
            "xhigh"
        );
        c.model = Some("claude-sonnet-4-6".into());
        assert_eq!(
            body_for(&c, &items, &[], &[])["output_config"]["effort"],
            "high"
        );
        c.reasoning_effort = "minimal".into();
        assert_eq!(
            body_for(&c, &items, &[], &[])["output_config"]["effort"],
            "low"
        );
        c.reasoning_effort = "off".into();
        let b = body_for(&c, &items, &[], &[]);
        assert!(b.get("thinking").is_none() && b.get("output_config").is_none());
    }

    #[test]
    fn responses_shaped_tools_become_input_schema_tools_in_authored_order() {
        let tool = json!({
            "type": "function", "name": "bash", "description": "run",
            "parameters": {"type": "object", "properties": {"b": {}, "a": {}}},
        });
        let b = body_for(&cfg("claude-sonnet-4-6"), &[user("hi")], &[tool], &[]);
        assert_eq!(
            serde_json::to_string(&b["tools"][0]).unwrap(),
            r#"{"name":"bash","description":"run","input_schema":{"type":"object","properties":{"b":{},"a":{}}}}"#
        );
    }

    // -- wire sanitization --------------------------------------------------------

    #[test]
    fn string_content_is_normalized_and_blank_content_is_dropped() {
        let items = [
            json!({"role": "user", "content": "hello"}),
            json!({"role": "assistant", "content": ""}),
            json!({"role": "assistant", "content": [
                {"type": "thinking", "thinking": "t"},
                {"type": "redacted_thinking", "data": ""},
                {"type": "text", "text": ""},
            ]}),
            json!({"role": "assistant", "content": [
                {"type": "thinking", "thinking": "t", "signature": "sig"},
                {"type": "text", "text": "answer"},
            ]}),
            json!({"role": "user", "content": []}),
            json!({"role": "system", "content": "note"}),
        ];
        let b = body_for(&cfg("claude-sonnet-4-6"), &items, &[], &[]);
        let msgs = b["messages"].as_array().unwrap();
        assert_eq!(msgs.len(), 3);
        assert_eq!(
            msgs[0],
            json!({"role": "user", "content": [{"text": "hello", "type": "text"}]})
        );
        assert_eq!(msgs[1]["content"][0]["type"], "thinking");
        assert_eq!(msgs[1]["content"].as_array().unwrap().len(), 2);
        // A `system` message never rides mid-conversation.
        assert_eq!(msgs[2]["role"], "user");
        assert!(b["messages"].to_string().find("\"system\"").is_none());
    }

    #[test]
    fn wire_messages_are_canonical_but_transcript_bytes_are_not_touched() {
        let a = json!({"role": "user", "content": [{"type": "text", "text": "x", "zz": 1, "aa": {"y": 1, "b": 2}}]});
        let b = json!({"content": [{"aa": {"b": 2, "y": 1}, "zz": 1, "text": "x", "type": "text"}], "role": "user"});
        let c = cfg("claude-sonnet-4-6");
        let wa = body_for(&c, std::slice::from_ref(&a), &[], &[]);
        let wb = body_for(&c, &[b], &[], &[]);
        assert_eq!(wa.to_string(), wb.to_string());
        assert_eq!(
            serde_json::to_string(&wa["messages"][0]).unwrap(),
            r#"{"content":[{"aa":{"b":2,"y":1},"text":"x","type":"text","zz":1}],"role":"user"}"#
        );
    }

    #[test]
    fn path_images_materialize_in_messages_bare_items_and_tool_results() {
        let dir = TempDir::new().unwrap();
        std::fs::write(dir.path().join("a.png"), png()).unwrap();
        let meta = meta_with(&[]);
        let c = cfg("claude-sonnet-4-6");
        let items = [
            json!({"role": "user", "content": [{"type": "image", "path": "a.png"}]}),
            json!({"type": "image", "path": "a.png"}),
            json!({"role": "user", "content": [
                {"type": "tool_result", "tool_use_id": "t", "content": [{"type": "image", "path": "a.png"}]},
            ]}),
            json!({"role": "user", "content": [{"type": "image", "path": "missing.png"}]}),
        ];
        let images = dir.path().join("images");
        let ctx = SendContext {
            cfg: &c,
            meta: &meta,
            system_prompt: "s",
            tools: &[],
            items: &items,
            workdir: dir.path(),
            images_dir: &images,
            trace: None,
            observer: None,
            on_abandoned: None,
            cancel: CancellationToken::new(),
        };
        let b = build_body(&ctx);
        let m = &b["messages"];
        for img in [
            &m[0]["content"][0],
            &m[1]["content"][0],
            &m[2]["content"][0]["content"][0],
        ] {
            assert_eq!(img["type"], "image");
            assert_eq!(img["source"]["type"], "base64");
            assert_eq!(img["source"]["media_type"], "image/png");
            assert!(img.get("path").is_none());
        }
        assert_eq!(m[1]["role"], "user");
        assert!(
            m[3]["content"][0]["text"]
                .as_str()
                .unwrap()
                .starts_with("[harness] image not sent")
        );
    }

    // -- cache breakpoints -----------------------------------------------------

    #[test]
    fn pre_existing_cache_control_is_stripped_so_markers_never_exceed_four() {
        let mut items = convo(6, 10);
        // Stale markers: five of them, mixed TTLs, one nested in a tool_result.
        for (i, ttl) in [(0, "1h"), (1, "5m"), (2, "1h"), (3, "5m")] {
            items[i]["content"][0]["cache_control"] = json!({"type": "ephemeral", "ttl": ttl});
        }
        items[4] = json!({"role": "user", "content": [{"type": "tool_result", "tool_use_id": "t",
            "content": [{"type": "text", "text": "r", "cache_control": {"type": "ephemeral", "ttl": "1h"}}],
            "cache_control": {"type": "ephemeral"}}]});
        let b = body_for(&cfg("claude-sonnet-4-6"), &items, &[], &[]);
        let text = b["messages"].to_string();
        // Nothing survives: short conversation, sticky ineligible, stride not reached.
        assert_eq!(text.matches("cache_control").count(), 0, "{text}");
        assert_eq!(b["cache_control"], json!({"type": "ephemeral"}));
    }

    #[test]
    fn tool_use_input_keeps_a_cache_control_key_it_owns() {
        let items = [
            user("go"),
            json!({"role": "assistant", "content": [{"type": "tool_use", "id": "t", "name": "n",
                "input": {"cache_control": "mine"}}]}),
        ];
        let b = body_for(&cfg("claude-sonnet-4-6"), &items, &[], &[]);
        assert_eq!(
            b["messages"][1]["content"][0]["input"]["cache_control"],
            "mine"
        );
    }

    #[test]
    fn short_transcripts_skip_explicit_breakpoints_without_underflow() {
        let c = cfg("claude-sonnet-5-5");
        for items in [vec![], convo(1, 20_000)] {
            let b = body_for(&c, &items, &[], &[0]);
            assert!(marked(&b).is_empty());
            assert!(b.get("cache_control").is_some());
        }
        // Two messages: only index 0 may carry a marker.
        assert_eq!(marked(&body_for(&c, &convo(2, 20_000), &[], &[])), vec![0]);
    }

    #[test]
    fn the_downward_walk_stops_cleanly_when_nothing_earlier_is_cacheable() {
        let signed = json!({"role": "assistant", "content": [
            {"type": "thinking", "thinking": "t", "signature": "s"}]});
        // Index 0 is a signed-thinking message (not cacheable); nothing lies below it.
        let items = [signed.clone(), user("x".repeat(20_000).as_str())];
        let b = body_for(&cfg("claude-sonnet-5-5"), &items, &[], &[]);
        assert!(marked(&b).is_empty());
        // A milestone landing on a non-cacheable message walks down to the one before.
        let mut items = convo(45, 10);
        items[40] = signed;
        assert_eq!(
            marked(&body_for(&cfg("claude-sonnet-4-6"), &items, &[], &[])),
            vec![39]
        );
    }

    #[test]
    fn sticky_prefix_honours_the_per_model_minimum() {
        // msg0 of 6000 / 12000 / 20000 characters is about 1500 / 3000 / 5000 tokens.
        for (model, min) in [
            ("claude-sonnet-5-5", 512),
            ("claude-sonnet-4-6", 1024),
            ("claude-opus-4-7", 2048),
            ("claude-opus-4-6", 4096),
        ] {
            for (chars, tokens) in [(6000, 1500), (12_000, 3000), (20_000, 5000)] {
                let b = body_for(&cfg(model), &convo(45, chars), &[], &[]);
                let want: Vec<usize> = if tokens >= min { vec![0, 40] } else { vec![40] };
                assert_eq!(marked(&b), want, "{model} ({min}) with {tokens} tokens");
            }
        }
        // Below even 512 tokens.
        assert_eq!(
            marked(&body_for(
                &cfg("claude-sonnet-5-5"),
                &convo(45, 1000),
                &[],
                &[]
            )),
            vec![40]
        );
    }

    #[test]
    fn stride_milestone_is_pinned_across_each_window() {
        let c = cfg("claude-sonnet-4-6");
        for (n, want) in [
            (21usize, vec![]),
            (22, vec![20]),
            (31, vec![20]),
            (41, vec![20]),
            (42, vec![40]),
            (55, vec![40]),
            (61, vec![40]),
            (62, vec![60]),
        ] {
            assert_eq!(
                marked(&body_for(&c, &convo(n, 10), &[], &[])),
                want,
                "n = {n}"
            );
        }
        let mut c = c;
        c.cache_stride = 10;
        assert_eq!(marked(&body_for(&c, &convo(45, 10), &[], &[])), vec![40]);
    }

    #[test]
    fn four_slots_hold_sticky_milestone_and_previous_anchor() {
        let c = cfg("claude-sonnet-4-6");
        let items = convo(45, 8000);
        let b = body_for(&c, &items, &[], &[30]);
        assert_eq!(marked(&b), vec![0, 29, 40]);
        assert_eq!(b["cache_control"], json!({"type": "ephemeral"}));
        // The largest anchor wins.
        assert_eq!(
            marked(&body_for(&c, &items, &[], &[10, 30])),
            vec![0, 29, 40]
        );
        // Markers: three messages plus the top-level one is the 4-slot limit.
        assert_eq!(marked(&b).len() + 1, 4);
    }

    #[test]
    fn anchors_map_through_dropped_transcript_items() {
        let c = cfg("claude-sonnet-4-6");
        let mut items = convo(45, 10);
        // Items 5 (empty) and 7 (unsigned thinking only) never reach the wire.
        items[5] = json!({"role": "assistant", "content": ""});
        items[7] = json!({"role": "assistant", "content": [{"type": "thinking", "thinking": "t"}]});
        let b = body_for(&c, &items, &[], &[30]);
        assert_eq!(b["messages"].as_array().unwrap().len(), 43);
        // Transcript item 29 is wire message 27.
        assert!(marked(&b).contains(&27), "{:?}", marked(&b));
        // An anchor on a dropped item walks down to the nearest survivor (item 4).
        let b = body_for(&c, &items, &[], &[6]);
        assert_eq!(marked(&b), vec![4, 40]);
    }

    #[test]
    fn pruned_anchors_rollback_and_resume_all_reproduce_the_same_wire() {
        let c = cfg("claude-sonnet-4-6");
        let items = convo(45, 10);
        let before = body_for(&c, &items, &[], &[30, 40]);
        assert_eq!(marked(&before), vec![39, 40]);

        // A transcript edit at item 10 prunes the later anchors.
        let mut anchors = vec![30, 40];
        prune_cache_anchors(&mut anchors, TranscriptIdx(10));
        assert!(anchors.is_empty());
        let edited = body_for(&c, &items, &[], &anchors);
        assert_eq!(marked(&edited), vec![40]);

        // Rolling back restores `prev_cache_anchors`: the original wire again.
        let restored = body_for(&c, &items, &[], &[30, 40]);
        assert_eq!(restored.to_string(), before.to_string());

        // Resume reads the anchors back from `meta.json`.
        let meta = meta_with(&[30, 40]);
        let back: Meta = serde_json::from_value(serde_json::to_value(&meta).unwrap()).unwrap();
        assert_eq!(back.cache_anchors, vec![30, 40]);
        assert_eq!(
            body_for(&c, &items, &[], &back.cache_anchors).to_string(),
            before.to_string()
        );
    }

    #[test]
    fn one_hour_ttl_marks_every_slot_and_keeps_one_hour_before_five_minute() {
        let mut c = cfg("claude-sonnet-4-6");
        c.cache_ttl = CacheTtl::OneHour;
        let b = body_for(&c, &convo(45, 8000), &[], &[30]);
        assert_eq!(marked(&b), vec![0, 29, 40]);
        assert_eq!(
            b["cache_control"],
            json!({"type": "ephemeral", "ttl": "1h"})
        );
        for i in marked(&b) {
            let blocks = b["messages"][i]["content"].as_array().unwrap();
            let marker = &blocks.last().unwrap()["cache_control"];
            assert_eq!(marker["ttl"], "1h");
            assert_eq!(marker["type"], "ephemeral");
        }
        // The top-level marker covers the last message, after every explicit one.
        assert!(marked(&b).iter().all(|i| *i < 44));
    }

    #[test]
    fn markers_already_on_system_or_tools_shrink_the_message_budget() {
        let c = cfg("claude-sonnet-4-6");
        let tool = |n: &str| json!({"name": n, "input_schema": {}, "cache_control": {"type": "ephemeral"}});
        let items = convo(45, 8000);
        // Two on tools: the top-level marker and one message slot remain.
        let b = body_for(&c, &items, &[tool("a"), tool("b")], &[30]);
        assert_eq!(marked(&b), vec![0]);
        assert!(b.get("cache_control").is_some());
        // Four on tools: no top-level marker and no message markers.
        let tools: Vec<Value> = ["a", "b", "c", "d"].iter().map(|n| tool(n)).collect();
        let b = body_for(&c, &items, &tools, &[30]);
        assert!(marked(&b).is_empty());
        assert!(b.get("cache_control").is_none());
    }

    #[test]
    fn user_bytes_are_identical_across_follow_ups() {
        let c = cfg("claude-sonnet-4-6");
        let items = convo(45, 8000);
        let first = body_for(&c, &items[..43], &[], &[]);
        let mut longer = items.clone();
        longer.push(assistant("more"));
        longer.push(user("and more"));
        let second = body_for(&c, &longer, &[], &[43]);
        let a = first["messages"].as_array().unwrap();
        let b = second["messages"].as_array().unwrap();
        for (i, msg) in a.iter().enumerate() {
            assert_eq!(
                serde_json::to_vec(&strip_cache_control(msg)).unwrap(),
                serde_json::to_vec(&strip_cache_control(&b[i])).unwrap(),
                "message {i}"
            );
        }
    }

    #[tokio::test]
    async fn the_trace_records_the_exact_body_with_markers() {
        let server = MockServer::start(vec![Reply::sse("anthropic_text.sse")]).await;
        let h = Harness::new();
        let dir = TempDir::new().unwrap();
        let mut trace = CallTrace::open(dir.path()).unwrap();
        let items = convo(23, 10);
        h.send(
            &cfg_for(&server, "claude-sonnet-4-6"),
            &items,
            Some(&mut trace),
        )
        .await
        .result
        .unwrap();
        let sent = server.requests()[0].body.clone();
        let reader = TraceReader::open(dir.path()).unwrap();
        let recorded = reader.body(0).unwrap();
        assert_eq!(recorded, sent);
        assert!(String::from_utf8(sent).unwrap().contains("cache_control"));
    }

    // -- replay ------------------------------------------------------------------

    #[tokio::test]
    async fn text_fixture_replays_with_deltas_and_usage() {
        let server = MockServer::start(vec![Reply::sse("anthropic_text.sse")]).await;
        let h = Harness::new();
        let resp = h.ok(&cfg_for(&server, "claude-sonnet-4-6")).await;
        assert_eq!(resp.status, ResponseStatus::Completed);
        assert_eq!(resp.stop_reason.as_deref(), Some("end_turn"));
        assert_eq!(resp.model.as_deref(), Some("claude-sonnet-4-6-20260101"));
        assert_eq!(resp.usage.input_tokens, 25);
        assert_eq!(resp.usage.output_tokens, 12);
        assert!(resp.usage.reported);
        assert_eq!(
            resp.output,
            json!([{"type": "text", "text": "Hello, world."}])
        );
        assert_eq!(
            h.events(),
            vec![
                StreamEvent::TextDelta("Hello".into()),
                StreamEvent::TextDelta(", world.".into()),
                StreamEvent::Completed,
            ]
        );
        let digest = AnyProvider::Anthropic(AnthropicProvider::new(
            build_client("http://127.0.0.1:1").unwrap(),
            None,
        ))
        .digest(&resp, true);
        assert_eq!(digest.reply_text, "Hello, world.");
        assert_eq!(digest.items[0]["role"], "assistant");
        assert!(digest.tool_calls.is_empty());
    }

    #[tokio::test]
    async fn thinking_fixture_keeps_the_signature_and_bills_each_ttl() {
        let server = MockServer::start(vec![Reply::sse("anthropic_thinking.sse")]).await;
        let h = Harness::new();
        let resp = h.ok(&cfg_for(&server, "claude-sonnet-4-6")).await;
        assert_eq!(
            resp.output[0],
            json!({"type": "thinking", "thinking": "Let me think about it.", "signature": "EqQBCgIYAhIM"})
        );
        let u = &resp.usage;
        // 10 uncached + 100 read + (200 + 100) written.
        assert_eq!(u.input_tokens, 410);
        assert_eq!(u.cached_tokens, 100);
        assert_eq!(u.cache_write_tokens, 300);
        assert_eq!(u.cache_write_5m_tokens, 200);
        assert_eq!(u.cache_write_1h_tokens, 100);
        assert_eq!(u.output_tokens, 40);
        let events = h.events();
        assert!(events.contains(&StreamEvent::ReasoningDelta("Let me think".into())));
        assert!(events.contains(&StreamEvent::ReasoningPartDone));
        // The signed block goes back out on the next request.
        let next = body_for(
            &cfg("claude-sonnet-4-6"),
            &[
                user("hi"),
                json!({"role": "assistant", "content": resp.output}),
            ],
            &[],
            &[],
        );
        assert_eq!(
            next["messages"][1]["content"][0]["signature"],
            "EqQBCgIYAhIM"
        );
    }

    #[tokio::test]
    async fn without_a_ttl_breakdown_cache_writes_bill_at_the_configured_ttl() {
        let body = json!({
            "id": "m", "type": "message", "role": "assistant", "model": "claude-sonnet-4-6",
            "content": [{"type": "text", "text": "ok"}], "stop_reason": "end_turn",
            "usage": {"input_tokens": 5, "output_tokens": 2, "cache_creation_input_tokens": 70,
                      "cache_read_input_tokens": 30},
        });
        for (ttl, want) in [(CacheTtl::FiveMin, (70, 0)), (CacheTtl::OneHour, (0, 70))] {
            let server = MockServer::start(vec![Reply::json(&body)]).await;
            let mut c = cfg_for(&server, "claude-sonnet-4-6");
            c.stream = false;
            c.cache_ttl = ttl;
            let resp = Harness::new().ok(&c).await;
            assert_eq!(
                (
                    resp.usage.cache_write_5m_tokens,
                    resp.usage.cache_write_1h_tokens
                ),
                want
            );
            assert_eq!(resp.usage.input_tokens, 105);
            let sent = server.requests()[0].json();
            assert_eq!(sent["stream"], false);
            assert_eq!(sent["max_tokens"], 16_000);
        }
    }

    #[tokio::test]
    async fn tool_use_fixture_builds_inputs_from_json_deltas() {
        let server = MockServer::start(vec![Reply::sse("anthropic_tool_use.sse")]).await;
        let resp = Harness::new()
            .ok(&cfg_for(&server, "claude-sonnet-4-6"))
            .await;
        assert_eq!(resp.stop_reason.as_deref(), Some("tool_use"));
        assert_eq!(resp.status, ResponseStatus::Completed);
        let d = AnthropicProvider::digest(&resp, false);
        assert_eq!(d.reply_text, "Running it.");
        let calls: Vec<_> = d
            .tool_calls
            .iter()
            .map(|c| {
                (
                    c.call_id.as_str(),
                    c.arguments_json.as_str(),
                    c.invalid_reason.is_none(),
                )
            })
            .collect();
        assert_eq!(
            calls,
            vec![
                ("toolu_01", r#"{"command":"ls -la"}"#, true),
                ("toolu_02", r#"{"command":"pwd"}"#, true),
            ]
        );
        assert_eq!(d.items.len(), 1);
        assert_eq!(d.items[0]["content"].as_array().unwrap().len(), 3);
    }

    #[tokio::test]
    async fn max_tokens_blocks_only_the_unfinished_or_truncated_tool_use() {
        let server = MockServer::start(vec![Reply::sse("anthropic_max_tokens.sse")]).await;
        let resp = Harness::new()
            .ok(&cfg_for(&server, "claude-sonnet-4-6"))
            .await;
        assert_eq!(resp.status, ResponseStatus::Incomplete);
        assert_eq!(resp.stop_reason.as_deref(), Some("max_tokens"));
        assert!(resp.refusal.is_none());
        let d = AnthropicProvider::digest(&resp, true);
        let verdict: Vec<_> = d
            .tool_calls
            .iter()
            .map(|c| (c.call_id.as_str(), c.invalid_reason.as_deref()))
            .collect();
        assert_eq!(
            verdict,
            vec![
                ("toolu_10", None),
                ("toolu_11", Some(CUT_OFF_REASON)),
                ("toolu_12", Some(CUT_OFF_REASON)),
            ]
        );
        assert_eq!(d.tool_calls[0].arguments_json, r#"{"command":"echo done"}"#);
    }

    #[tokio::test]
    async fn refusal_is_a_completed_response_with_a_refusal() {
        let server = MockServer::start(vec![Reply::sse("anthropic_refusal.sse")]).await;
        let resp = Harness::new()
            .ok(&cfg_for(&server, "claude-sonnet-4-6"))
            .await;
        assert_eq!(resp.status, ResponseStatus::Completed);
        assert!(resp.refusal.is_some());
        assert_eq!(resp.stop_reason.as_deref(), Some("refusal"));
        assert!(resp.incomplete_details.is_none());
    }

    #[tokio::test]
    async fn stream_error_event_is_a_stream_failure_with_its_type_as_code() {
        let server = MockServer::start(vec![Reply::sse("anthropic_error.sse")]).await;
        let err = Harness::new()
            .send(&cfg_for(&server, "claude-sonnet-4-6"), &[user("hi")], None)
            .await
            .result
            .unwrap_err();
        match err.kind {
            ModelErrorKind::StreamFailure { code, .. } => {
                assert_eq!(code.as_deref(), Some("overloaded_error"));
            }
            other => panic!("{other:?}"),
        }
    }

    #[tokio::test]
    async fn a_stream_that_ends_early_or_lacks_a_stop_reason_is_interrupted() {
        // Cut before message_stop.
        let server =
            MockServer::start(vec![Reply::sse("anthropic_text.sse").eof_after_frames(5)]).await;
        let err = Harness::new()
            .send(&cfg_for(&server, "claude-sonnet-4-6"), &[user("hi")], None)
            .await
            .result
            .unwrap_err();
        assert!(
            matches!(err.kind, ModelErrorKind::StreamInterrupted { .. }),
            "{err}"
        );
        // message_stop without a message_delta stop_reason.
        let sse = b"event: message_start\ndata: {\"type\":\"message_start\",\"message\":{\"model\":\"m\",\"usage\":{\"input_tokens\":1,\"output_tokens\":1}}}\n\nevent: message_stop\ndata: {\"type\":\"message_stop\"}\n\n";
        let server = MockServer::start(vec![Reply::sse_bytes(sse)]).await;
        let err = Harness::new()
            .send(&cfg_for(&server, "claude-sonnet-4-6"), &[user("hi")], None)
            .await
            .result
            .unwrap_err();
        assert!(
            matches!(err.kind, ModelErrorKind::StreamInterrupted { .. }),
            "{err}"
        );
    }

    #[test]
    fn non_stream_replies_must_be_complete_messages() {
        let ttl = CacheTtl::FiveMin;
        let good = json!({"type": "message", "content": [{"type": "text", "text": "hi"}],
            "stop_reason": "end_turn", "usage": {"input_tokens": 1, "output_tokens": 1}});
        assert!(parse_non_stream(good.to_string().as_bytes(), ttl).is_ok());

        let kind = |v: Value| {
            parse_non_stream(v.to_string().as_bytes(), ttl)
                .unwrap_err()
                .kind
        };
        let mut m = good.clone();
        m["stop_reason"] = Value::Null;
        assert!(matches!(kind(m), ModelErrorKind::StreamInterrupted { .. }));
        let mut m = good.clone();
        m["stop_reason"] = json!("");
        assert!(matches!(kind(m), ModelErrorKind::StreamInterrupted { .. }));
        let mut m = good.clone();
        m["content"] = json!("text");
        assert!(matches!(kind(m), ModelErrorKind::StreamInterrupted { .. }));
        let mut m = good.clone();
        m["type"] = json!("completion");
        assert!(matches!(kind(m), ModelErrorKind::StreamInterrupted { .. }));
        assert!(matches!(
            kind(json!([1, 2])),
            ModelErrorKind::StreamInterrupted { .. }
        ));
        assert!(matches!(
            kind(json!({"type": "error", "error": {"type": "overloaded_error", "message": "x"}})),
            ModelErrorKind::StreamFailure { .. }
        ));
        let mut m = good;
        m["error"] = json!({"type": "api_error", "message": "x"});
        assert!(matches!(kind(m), ModelErrorKind::StreamFailure { .. }));
        assert!(matches!(
            parse_non_stream(b"not json", ttl).unwrap_err().kind,
            ModelErrorKind::JsonDecode { .. }
        ));
    }

    #[test]
    fn non_stream_max_tokens_blocks_a_trailing_tool_use_only() {
        let msg = json!({"type": "message", "stop_reason": "max_tokens",
        "usage": {"input_tokens": 1, "output_tokens": 1},
        "content": [
            {"type": "tool_use", "id": "a", "name": "bash", "input": {"command": "ls"}},
            {"type": "tool_use", "id": "b", "name": "bash", "input": {"command": "cat /e"}},
        ]});
        let resp = parse_non_stream(msg.to_string().as_bytes(), CacheTtl::FiveMin).unwrap();
        assert_eq!(resp.status, ResponseStatus::Incomplete);
        let d = AnthropicProvider::digest(&resp, true);
        assert!(d.tool_calls[0].invalid_reason.is_none());
        assert!(d.tool_calls[1].invalid_reason.is_some());
    }

    // -- pairing --------------------------------------------------------------------

    fn tool_use(ids: &[&str]) -> Value {
        json!({"role": "assistant", "content": ids.iter().map(|id| json!(
            {"type": "tool_use", "id": id, "name": "bash", "input": {}})).collect::<Vec<_>>()})
    }

    fn result(id: &str) -> Value {
        json!({"type": "tool_result", "tool_use_id": id, "content": "ok"})
    }

    #[test]
    fn pair_calls_merges_into_a_partial_user_message() {
        let items = vec![
            user("go"),
            tool_use(&["a", "b", "c"]),
            json!({"role": "user", "content": [result("b"), {"type": "text", "text": "note"}]}),
        ];
        assert_eq!(open_calls(&items), vec!["a", "c"]);
        let paired = AnthropicProvider::pair_calls(&items);
        assert_eq!(paired.len(), 3);
        let content = paired[2]["content"].as_array().unwrap();
        let ids: Vec<_> = content
            .iter()
            .map(|b| b.get("tool_use_id").and_then(Value::as_str).unwrap_or("-"))
            .collect();
        // Results first, the note last.
        assert_eq!(ids, vec!["b", "a", "c", "-"]);
        assert_eq!(content[1]["is_error"], true);
        assert!(open_calls(&paired).is_empty());
        assert_eq!(AnthropicProvider::pair_calls(&paired), paired);
    }

    #[test]
    fn pair_calls_inserts_a_user_message_when_none_answers() {
        let items = vec![
            user("go"),
            tool_use(&["a"]),
            user("a note"),
            tool_use(&["z"]),
        ];
        let paired = AnthropicProvider::pair_calls(&items);
        assert_eq!(paired.len(), 6);
        assert_eq!(paired[2]["role"], "user");
        assert_eq!(paired[2]["content"][0]["tool_use_id"], "a");
        assert_eq!(paired[3], user("a note"));
        assert_eq!(paired[5]["content"][0]["tool_use_id"], "z");
        assert!(open_calls(&paired).is_empty());
        assert_eq!(AnthropicProvider::pair_calls(&paired), paired);
    }

    #[test]
    fn inserted_results_join_the_user_message_after_the_call() {
        let provider = AnyProvider::Anthropic(AnthropicProvider::new(
            build_client("http://127.0.0.1:1").unwrap(),
            None,
        ));
        let mut items = vec![user("go"), tool_use(&["a", "b"])];
        for id in ["a", "b"] {
            let r = provider.tool_result(id, "out");
            provider.insert_tool_result(&mut items, id, r);
        }
        assert_eq!(items.len(), 3);
        assert_eq!(items[2]["content"].as_array().unwrap().len(), 2);
        assert!(provider.open_calls(&items).is_empty());
    }

    #[test]
    fn strip_helpers_remove_images_and_reasoning() {
        let provider = AnyProvider::Anthropic(AnthropicProvider::new(
            build_client("http://127.0.0.1:1").unwrap(),
            None,
        ));
        let mut items = vec![
            json!({"role": "user", "content": [{"type": "image", "path": "a.png"},
                {"type": "tool_result", "tool_use_id": "t", "content": [{"type": "image", "path": "b.png"}]}]}),
            json!({"type": "image", "path": "c.png"}),
        ];
        assert_eq!(provider.strip_images(&mut items), 3);
        assert_eq!(provider.strip_images(&mut items), 0);
        let mut items = vec![
            json!({"role": "assistant", "content": [{"type": "thinking", "thinking": "t", "signature": "s"}]}),
            json!({"role": "assistant", "content": [{"type": "redacted_thinking", "data": "d"}, {"type": "text", "text": "x"}]}),
        ];
        assert_eq!(provider.strip_reasoning(&mut items), 2);
        assert_eq!(items.len(), 1);
    }

    #[tokio::test]
    async fn extra_headers_are_sent_and_replace_generated_ones() {
        let server = MockServer::start(vec![Reply::sse("anthropic_text.sse")]).await;
        let h = Harness::new();
        let mut c = cfg_for(&server, "claude-sonnet-4-6");
        c.extra_headers.insert("X-Project-Id".into(), "p-1".into());
        c.extra_headers.insert("X-Api-Key".into(), "custom".into());
        h.ok(&c).await;
        let req = &server.requests()[0];
        assert_eq!(req.header("x-project-id"), Some("p-1"));
        let keys: Vec<_> = req.headers.get_all("x-api-key").iter().collect();
        assert_eq!(keys, ["custom"]);
    }

    #[tokio::test]
    async fn an_invalid_extra_header_fails_without_a_request() {
        let server = MockServer::start(vec![Reply::sse("anthropic_text.sse")]).await;
        let h = Harness::new();
        let mut c = cfg_for(&server, "claude-sonnet-4-6");
        c.extra_headers.insert("x-a".into(), "s3cret\n".into());
        let err = h.send(&c, &[user("hi")], None).await.result.unwrap_err();
        assert!(matches!(err.kind, ModelErrorKind::InvalidConfig { .. }));
        assert!(!err.to_string().contains("s3cret"), "{err}");
        assert_eq!(server.request_count(), 0);
    }

    #[test]
    fn parallel_tool_calls_false_sets_disable_parallel_tool_use_and_request_extra_wins() {
        let items = [user("hi")];
        let tools = [json!({
            "name": "bash",
            "description": "run",
            "input_schema": {"type": "object", "properties": {}}
        })];
        let mut c = cfg("claude-sonnet-4-6");
        c.parallel_tool_calls = false;

        let without_tools = body_for(&c, &items, &[], &[]);
        assert!(without_tools.get("tool_choice").is_none());

        let with_tools = body_for(&c, &items, &tools, &[]);
        assert_eq!(
            with_tools["tool_choice"],
            json!({"type": "auto", "disable_parallel_tool_use": true})
        );

        c.request_extra
            .insert("tool_choice".into(), json!({"type": "any"}));
        let overridden = body_for(&c, &items, &tools, &[]);
        assert_eq!(overridden["tool_choice"], json!({"type": "any"}));
    }

    #[test]
    fn tool_schema_property_named_cache_control_does_not_exhaust_budget() {
        let tools: Vec<Value> = (0..4)
            .map(|i| {
                json!({
                    "name": format!("tool_{i}"),
                    "description": "d",
                    "input_schema": {
                        "type": "object",
                        "properties": {
                            "cache_control": {"type": "string"}
                        }
                    }
                })
            })
            .collect();
        let items = [
            user(&"a".repeat(8000)),
            json!({"role": "assistant", "content": [{"type": "text", "text": "ok"}]}),
            user("next"),
        ];
        let b = body_for(&cfg("claude-sonnet-4-6"), &items, &tools, &[]);
        assert!(
            b.get("cache_control").is_some(),
            "top-level cache_control should still be emitted"
        );
        let msg_markers: usize = b["messages"]
            .as_array()
            .unwrap()
            .iter()
            .filter(|m| {
                m["content"]
                    .as_array()
                    .unwrap()
                    .iter()
                    .any(|blk| blk.get("cache_control").is_some())
            })
            .count();
        assert!(
            msg_markers >= 1,
            "message breakpoints should still be emitted"
        );
    }

    #[test]
    fn five_minute_tool_marker_suppresses_one_hour_message_and_top_level_markers() {
        let items = [
            user(&"a".repeat(8000)),
            json!({"role": "assistant", "content": [{"type": "text", "text": "ok"}]}),
            user("next"),
        ];
        let five_min_tool = [json!({
            "name": "bash",
            "description": "run",
            "input_schema": {"type": "object", "properties": {}},
            "cache_control": {"type": "ephemeral"}
        })];
        let mut c = cfg("claude-sonnet-4-6");
        c.cache_ttl = CacheTtl::OneHour;
        let b = body_for(&c, &items, &five_min_tool, &[]);
        assert!(
            b.get("cache_control").is_none(),
            "must not emit 1h top-level marker after a 5m tool marker"
        );
        for msg in b["messages"].as_array().unwrap() {
            for blk in msg["content"].as_array().unwrap() {
                assert!(
                    blk.get("cache_control").is_none(),
                    "must not emit 1h message marker after a 5m tool marker"
                );
            }
        }

        // A 1h tool marker followed by 5m message/top-level markers is valid.
        let one_hour_tool = [json!({
            "name": "bash",
            "description": "run",
            "input_schema": {"type": "object", "properties": {}},
            "cache_control": {"type": "ephemeral", "ttl": "1h"}
        })];
        c.cache_ttl = CacheTtl::FiveMin;
        let ok = body_for(&c, &items, &one_hour_tool, &[]);
        assert_eq!(ok["cache_control"], json!({"type": "ephemeral"}));
    }

    #[test]
    fn consecutive_user_messages_satisfy_open_calls_and_pair_calls() {
        let items = vec![
            user("go"),
            tool_use(&["a", "b"]),
            json!({"role": "user", "content": [{"type": "tool_result", "tool_use_id": "a", "content": "one"}]}),
            json!({"role": "user", "content": [{"type": "tool_result", "tool_use_id": "b", "content": "two"}]}),
        ];
        assert!(open_calls(&items).is_empty());
        assert_eq!(AnthropicProvider::pair_calls(&items), items);
    }

    #[test]
    fn request_extra_system_markers_count_toward_budget_and_ttl_order() {
        let mut items = vec![user(&"a".repeat(8000))];
        for i in 1..46 {
            if i % 2 == 1 {
                items.push(json!({"role": "assistant", "content": [{"type": "text", "text": format!("r{i}")}]}));
            } else {
                items.push(user(&format!("u{i}")));
            }
        }
        let mut c = cfg("claude-sonnet-4-6");
        c.request_extra.insert(
            "system".into(),
            json!([{"type": "text", "text": "sys", "cache_control": {"type": "ephemeral"}}]),
        );
        let b = body_for(&c, &items, &[], &[30]);
        let sys_markers = b["system"]
            .as_array()
            .unwrap()
            .iter()
            .filter(|blk| blk.get("cache_control").is_some())
            .count();
        let msg_markers = b["messages"]
            .as_array()
            .unwrap()
            .iter()
            .filter(|m| {
                m["content"]
                    .as_array()
                    .unwrap()
                    .iter()
                    .any(|blk| blk.get("cache_control").is_some())
            })
            .count();
        let top_markers = usize::from(b.get("cache_control").is_some());
        assert!(
            sys_markers + msg_markers + top_markers <= 4,
            "total markers must never exceed 4: sys={sys_markers} msg={msg_markers} top={top_markers}"
        );

        // A 5m system marker in request_extra must suppress 1h message/top-level markers.
        c.cache_ttl = CacheTtl::OneHour;
        let b1h = body_for(&c, &items, &[], &[30]);
        assert!(b1h.get("cache_control").is_none());
        for msg in b1h["messages"].as_array().unwrap() {
            for blk in msg["content"].as_array().unwrap() {
                assert!(blk.get("cache_control").is_none());
            }
        }
    }

    #[tokio::test]
    async fn stream_unstopped_or_non_object_tool_use_is_invalidated_even_on_tool_use_stop() {
        let non_object_sse = concat!(
            "event: message_start\n",
            "data: {\"type\":\"message_start\",\"message\":{\"id\":\"m1\",\"type\":\"message\",\"role\":\"assistant\",\"model\":\"claude-sonnet-4-6\",\"content\":[],\"stop_reason\":null,\"usage\":{\"input_tokens\":5,\"output_tokens\":0}}}\n\n",
            "event: content_block_start\n",
            "data: {\"type\":\"content_block_start\",\"index\":0,\"content_block\":{\"type\":\"tool_use\",\"id\":\"tu_null\",\"name\":\"bash\",\"input\":null}}\n\n",
            "event: content_block_stop\n",
            "data: {\"type\":\"content_block_stop\",\"index\":0}\n\n",
            "event: message_delta\n",
            "data: {\"type\":\"message_delta\",\"delta\":{\"stop_reason\":\"tool_use\"},\"usage\":{\"output_tokens\":5}}\n\n",
            "event: message_stop\n",
            "data: {\"type\":\"message_stop\"}\n\n",
        );
        let unstopped_sse = concat!(
            "event: message_start\n",
            "data: {\"type\":\"message_start\",\"message\":{\"id\":\"m2\",\"type\":\"message\",\"role\":\"assistant\",\"model\":\"claude-sonnet-4-6\",\"content\":[],\"stop_reason\":null,\"usage\":{\"input_tokens\":5,\"output_tokens\":0}}}\n\n",
            "event: content_block_start\n",
            "data: {\"type\":\"content_block_start\",\"index\":0,\"content_block\":{\"type\":\"tool_use\",\"id\":\"tu_open\",\"name\":\"bash\",\"input\":{}}}\n\n",
            "event: content_block_delta\n",
            "data: {\"type\":\"content_block_delta\",\"index\":0,\"delta\":{\"type\":\"input_json_delta\",\"partial_json\":\"{\\\"command\\\":\\\"ls\"}}\n\n",
            "event: message_delta\n",
            "data: {\"type\":\"message_delta\",\"delta\":{\"stop_reason\":\"tool_use\"},\"usage\":{\"output_tokens\":5}}\n\n",
            "event: message_stop\n",
            "data: {\"type\":\"message_stop\"}\n\n",
        );
        let server = MockServer::start(vec![
            Reply::sse_bytes(non_object_sse.as_bytes()),
            Reply::sse_bytes(unstopped_sse.as_bytes()),
        ])
        .await;
        let provider =
            AnthropicProvider::new(build_client(&server.root()).unwrap(), Some("k".into()));
        let c = cfg_for(&server, "claude-sonnet-4-6");
        let items = [user("run")];
        let dir = TempDir::new().unwrap();
        let images = dir.path().join("images");
        let meta = meta_with(&[]);

        for expected_id in ["tu_null", "tu_open"] {
            let mut ctx = SendContext {
                cfg: &c,
                meta: &meta,
                system_prompt: "sys",
                tools: &[],
                items: &items,
                workdir: dir.path(),
                images_dir: &images,
                trace: None,
                observer: None,
                on_abandoned: None,
                cancel: CancellationToken::new(),
            };
            let retried = provider.send(&mut ctx).await;
            let resp = retried.result.expect("stream parsed");
            let d = AnthropicProvider::digest(&resp, true);
            assert_eq!(d.tool_calls.len(), 1);
            assert_eq!(d.tool_calls[0].call_id, expected_id);
            assert_eq!(
                d.tool_calls[0].invalid_reason.as_deref(),
                Some(CUT_OFF_REASON),
                "{expected_id} must be invalidated"
            );
        }
    }
}
