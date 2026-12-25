//! Phase 8: live cache entries, derived from recorded call traces, and the read-only commands
//! `barehand cache points` and `barehand trace body`.

use std::path::{Path, PathBuf};
use std::process::{Command, Output};

use barehand::cache_entries::{
    AcceptedCall, EditMiss, LiveEntry, MissCause, accepted_calls, explain_edit_miss, live_entries,
};
use barehand::calltrace::{CallTrace, TraceReader};
use barehand::config::ProviderKind;
use barehand::journal::now_ts;
use barehand::session::sha256_hex;
use barehand::{Agent, Config};
use serde_json::{Value, json};
use tempfile::TempDir;

const FIVE_MIN: &str = "5m";
const ONE_HOUR: &str = "1h";

fn text(text: &str) -> Value {
    json!({"content": [{"text": text, "type": "text"}], "role": "user"})
}

fn texts(range: std::ops::Range<usize>) -> Vec<Value> {
    range.map(|n| text(&format!("message {n:04}"))).collect()
}

/// An Anthropic request with breakpoints at the end of `marks`, and with `top` behind the last
/// message.
fn request(messages: &[Value], marks: &[(usize, &str)], top: Option<&str>) -> Value {
    let mut messages = messages.to_vec();
    for (index, ttl) in marks {
        let blocks = messages[*index]["content"].as_array_mut().unwrap();
        blocks.last_mut().unwrap()["cache_control"] = json!({"type": "ephemeral", "ttl": ttl});
    }
    let mut body = json!({
        "model": "claude-sonnet-4-6", "max_tokens": 100, "system": "be brief",
        "messages": messages,
    });
    if let Some(ttl) = top {
        body["cache_control"] = json!({"type": "ephemeral", "ttl": ttl});
    }
    body
}

fn record(requests: &[Value]) -> (TempDir, TraceReader) {
    let dir = TempDir::new().unwrap();
    let mut trace = CallTrace::open(dir.path()).unwrap();
    for body in requests {
        trace.record(&serde_json::to_vec(body).unwrap()).unwrap();
    }
    let reader = TraceReader::open(dir.path()).unwrap();
    (dir, reader)
}

/// A request that was cached whole and read nothing.
fn call(request: usize, sent_at: f64, tokens: u64) -> AcceptedCall {
    AcceptedCall {
        request,
        sent_at,
        input_tokens: tokens,
        cached_tokens: tokens,
        read_tokens: 0,
        min_cache_tokens: 0,
    }
}

/// The same, but its first `read` tokens were read.
fn reading(request: usize, sent_at: f64, tokens: u64, read: u64) -> AcceptedCall {
    AcceptedCall {
        read_tokens: read,
        ..call(request, sent_at, tokens)
    }
}

/// `(message, prefix_tokens, secs_left, in_history)` of each entry.
fn summary(entries: &[LiveEntry]) -> Vec<(Option<usize>, u64, f64, bool)> {
    entries
        .iter()
        .map(|e| (e.message, e.prefix_tokens, e.secs_left, e.in_history))
        .collect()
}

#[test]
fn an_entry_lives_for_its_ttl_after_the_last_request_with_a_breakpoint_there() {
    let all = texts(0..5);
    let (_dir, trace) = record(&[
        request(&all[..1], &[], Some(FIVE_MIN)),
        request(&all[..3], &[(0, FIVE_MIN)], Some(FIVE_MIN)),
        // Has no breakpoint at message 0, and reads nothing.
        request(&all[..5], &[(2, FIVE_MIN)], Some(FIVE_MIN)),
    ]);
    let calls = [
        call(0, 1000.0, 100),
        call(1, 1100.0, 300),
        call(2, 1200.0, 500),
    ];
    let at = |now: f64| summary(&live_entries(&trace, &calls, now).unwrap());
    assert_eq!(
        at(1300.0),
        [
            (Some(0), 100, 100.0, true),
            (Some(2), 300, 200.0, true),
            (Some(4), 500, 200.0, true),
        ]
    );
    // Exactly at the end of its TTL it is gone.
    assert_eq!(at(1400.0).len(), 2);
    assert_eq!(at(1499.0)[0], (Some(2), 300, 1.0, true));
    assert!(at(1500.0).is_empty());
    // A clock that was set back does not make them live longer.
    assert_eq!(at(0.0)[0].2, 300.0);
}

/// `(message, secs_left)` of each entry.
fn left(trace: &TraceReader, calls: &[AcceptedCall], now: f64) -> Vec<(Option<usize>, f64)> {
    let live = live_entries(trace, calls, now).unwrap();
    live.iter().map(|e| (e.message, e.secs_left)).collect()
}

/// Requests that end with the messages 0, 2, 4 and 6. Each has a breakpoint at the end of the one
/// before it, but none further back.
fn growing() -> (TempDir, TraceReader) {
    let all = texts(0..7);
    record(&[
        request(&all[..1], &[], Some(FIVE_MIN)),
        request(&all[..3], &[(0, FIVE_MIN)], Some(FIVE_MIN)),
        request(&all[..5], &[(2, FIVE_MIN)], Some(FIVE_MIN)),
        request(&all[..7], &[(4, FIVE_MIN)], Some(FIVE_MIN)),
    ])
}

#[test]
fn reading_a_longer_prefix_refreshes_the_live_entries_inside_it() {
    let (_dir, trace) = growing();
    let mut calls = vec![
        call(0, 1000.0, 100),
        reading(1, 1100.0, 300, 100),
        reading(2, 1200.0, 500, 300),
        reading(3, 1450.0, 700, 500),
    ];
    // Message 0 was last read directly at 1100, but lives on through requests 2 and 3.
    let all = [0, 2, 4, 6].map(|message| (Some(message), 200.0));
    assert_eq!(left(&trace, &calls, 1550.0), all);
    let live = live_entries(&trace, &calls, 1550.0).unwrap();
    // Its last breakpoint and its size stay those of the direct read.
    assert_eq!((live[0].request, live[0].prefix_tokens), (1, 100));
    assert!(live_entries(&trace, &calls, 1750.0).unwrap().is_empty());
    // A clock that was set back does not make them live longer.
    assert_eq!(left(&trace, &calls, 0.0)[0], (Some(0), 300.0));

    // Request 3 read only up to message 2. It wrote the entry at its breakpoint at message 4 anew.
    calls[3].read_tokens = 300;
    assert_eq!(left(&trace, &calls, 1550.0), all);
    // It is not certain that it read all of message 2.
    calls[3].read_tokens = 299;
    let without_2 = [0, 4, 6].map(|message| (Some(message), 200.0));
    assert_eq!(left(&trace, &calls, 1550.0), without_2);
    calls[3].read_tokens = 0;
    let written = [4, 6].map(|message| (Some(message), 200.0));
    assert_eq!(left(&trace, &calls, 1550.0), written);
}

#[test]
fn reading_a_longer_prefix_does_not_bring_back_an_expired_entry() {
    let (_dir, trace) = growing();
    let calls = |last: f64| {
        [
            call(0, 1000.0, 100),
            // Read nothing, so that message 0 expires before the longer entries.
            call(2, 1200.0, 500),
            reading(3, last, 700, 500),
        ]
    };
    let messages = |last: f64| {
        let left = left(&trace, &calls(last), last + 1.0);
        left.iter().map(|(m, _)| m.unwrap()).collect::<Vec<_>>()
    };
    assert_eq!(messages(1299.0), [0, 2, 4, 6]);
    // Exactly at the end of its TTL it is gone.
    assert_eq!(messages(1300.0), [2, 4, 6]);
}

#[test]
fn after_a_cut_or_an_edit_only_the_entries_in_what_was_read_are_refreshed() {
    let old = texts(0..7);
    let mut edited = texts(0..5);
    edited[3] = text("a summary");
    // Both go on from message 2, which they read without a breakpoint before it.
    for new in [old[..4].to_vec(), edited] {
        let (_dir, trace) = record(&[
            request(&old[..1], &[], Some(FIVE_MIN)),
            request(&old[..3], &[(0, FIVE_MIN)], Some(FIVE_MIN)),
            request(&old[..5], &[(2, FIVE_MIN)], Some(FIVE_MIN)),
            request(&new, &[(2, FIVE_MIN)], Some(FIVE_MIN)),
        ]);
        let calls = [
            call(0, 1000.0, 100),
            reading(1, 1010.0, 300, 100),
            reading(2, 1020.0, 500, 300),
            reading(3, 1220.0, 450, 300),
        ];
        let mut expected = vec![
            (Some(0), 290.0),
            (Some(2), 290.0),
            (Some(new.len() - 1), 290.0),
            // Behind the cut, or on the other branch.
            (Some(4), 90.0),
        ];
        let mut got = left(&trace, &calls, 1230.0);
        for list in [&mut expected, &mut got] {
            list.sort_by(|a, b| a.partial_cmp(b).unwrap());
        }
        assert_eq!(got, expected);
        // By then the old branch has expired.
        let old_branch = live_entries(&trace, &calls, 1330.0).unwrap();
        assert!(old_branch.iter().all(|e| e.in_history), "{old_branch:?}");
    }
}

#[test]
fn a_read_with_another_frame_refreshes_no_message_entries() {
    let all = texts(0..5);
    let secs_left = |key: &str, value: Value| {
        let mut bodies = [
            request(&all[..1], &[], Some(FIVE_MIN)),
            request(&all[..3], &[], Some(FIVE_MIN)),
            request(&all[..5], &[(2, FIVE_MIN)], Some(FIVE_MIN)),
        ];
        for body in &mut bodies[1..] {
            body[key] = value.clone();
        }
        let (_dir, trace) = record(&bodies);
        let calls = [
            call(0, 1000.0, 100),
            call(1, 1010.0, 300),
            reading(2, 1200.0, 500, 300),
        ];
        left(&trace, &calls, 1210.0)[0]
    };
    assert_eq!(secs_left("max_tokens", json!(5)), (Some(0), 290.0));
    for (key, value) in [
        ("model", json!("claude-opus-4-6")),
        ("thinking", json!({"type": "adaptive"})),
        ("output_config", json!({"effort": "low"})),
    ] {
        assert_eq!(secs_left(key, value), (Some(0), 90.0), "{key}");
    }
}

/// The tools and the system prompt stay cached when `thinking` changes.
#[test]
fn a_read_with_other_thinking_refreshes_the_system_prompt() {
    let all = texts(0..5);
    let mut bodies = [
        request(&all[..1], &[], Some(FIVE_MIN)),
        request(&all[..3], &[], Some(FIVE_MIN)),
        request(&all[..5], &[(2, FIVE_MIN)], Some(FIVE_MIN)),
    ];
    bodies[0]["system"] = json!([{"type": "text", "text": "be brief",
                                  "cache_control": {"type": "ephemeral"}}]);
    for body in &mut bodies[1..] {
        body["system"] = json!([{"type": "text", "text": "be brief"}]);
        body["thinking"] = json!({"type": "adaptive"});
    }
    let (_dir, trace) = record(&bodies);
    let calls = [
        call(0, 1000.0, 100),
        call(1, 1010.0, 300),
        reading(2, 1200.0, 500, 300),
    ];
    let got = left(&trace, &calls, 1210.0);
    assert_eq!(got[..2], [(None, 290.0), (Some(0), 90.0)]);
}

#[test]
fn a_refresh_through_a_longer_read_keeps_the_ttl() {
    let all = texts(0..5);
    let first_left = |first: &str, later: &str| {
        let (_dir, trace) = record(&[
            request(&all[..1], &[], Some(first)),
            request(&all[..3], &[], Some(later)),
            request(&all[..5], &[(2, later)], Some(later)),
        ]);
        let calls = [
            call(0, 1000.0, 100),
            call(1, 1010.0, 300),
            reading(2, 1200.0, 500, 300),
        ];
        left(&trace, &calls, 1210.0)[0]
    };
    assert_eq!(first_left(FIVE_MIN, ONE_HOUR), (Some(0), 290.0));
    assert_eq!(first_left(ONE_HOUR, ONE_HOUR), (Some(0), 3590.0));
    // Whether a 5m breakpoint starts a 1h timer again is not documented.
    assert_eq!(first_left(ONE_HOUR, FIVE_MIN), (Some(0), 3390.0));
}

/// The size of a prefix is only known from the requests that start with it.
#[test]
fn a_later_shorter_request_shows_that_an_entry_was_inside_what_was_read() {
    let all = texts(0..7);
    let (_dir, trace) = record(&[
        request(&all, &[(2, FIVE_MIN)], Some(FIVE_MIN)),
        request(&all[..4], &[], Some(FIVE_MIN)),
        request(&all[..6], &[(3, FIVE_MIN)], Some(FIVE_MIN)),
    ]);
    let mut calls = vec![
        call(0, 1000.0, 700),
        call(1, 1010.0, 400),
        reading(2, 1200.0, 600, 400),
    ];
    assert_eq!(left(&trace, &calls, 1210.0)[0], (Some(2), 290.0));
    // Without request 1, message 2 could end behind what was read.
    calls.remove(1);
    assert_eq!(left(&trace, &calls, 1210.0)[0], (Some(2), 90.0));
}

#[test]
fn a_miss_of_an_entry_that_longer_reads_kept_alive_is_a_surprise() {
    let all = texts(0..7);
    let (_dir, trace) = record(&[
        request(&all[..1], &[], Some(FIVE_MIN)),
        request(&all[..3], &[(0, FIVE_MIN)], Some(FIVE_MIN)),
        request(&all[..5], &[(2, FIVE_MIN)], Some(FIVE_MIN)),
        request(&[all[0].clone(), text("edited")], &[], Some(FIVE_MIN)),
    ]);
    let cause = |read: u64| {
        let calls = [
            call(0, 1000.0, 100),
            reading(1, 1010.0, 300, 100),
            reading(2, 1200.0, 500, read),
        ];
        let miss = explain_edit_miss(&trace, &calls, 3, 1400.0, 0).unwrap();
        miss.unwrap().cause
    };
    assert_eq!(cause(300), MissCause::Unexpected);
    assert_eq!(cause(0), MissCause::Expired);
}

#[test]
fn rejected_requests_make_and_refresh_no_entries() {
    let all = texts(0..4);
    let (_dir, trace) = record(&[
        request(&all[..1], &[], Some(FIVE_MIN)),
        request(&all[..3], &[(0, FIVE_MIN)], Some(FIVE_MIN)),
        request(&all[..2], &[(0, FIVE_MIN)], Some(FIVE_MIN)),
    ]);
    let journal = [
        json!({"ts": 1000.0, "kind": "model_call", "request": 0, "request_model": "m",
               "input_tokens": 100, "cached_tokens": 0, "cache_write_tokens": 100, "latency_s": 10.0}),
        json!({"ts": 1100.0, "kind": "model_error", "error": "overloaded"}),
        // Not traced.
        json!({"ts": 1150.0, "kind": "model_call", "request": null}),
        json!({"ts": 1202.0, "kind": "model_call", "request": 2, "request_model": "m",
               "input_tokens": 200, "cached_tokens": 100, "cache_write_tokens": 90, "latency_s": 2.0}),
    ];
    let mut journal: String = journal.iter().map(|e| format!("{e}\n")).collect();
    journal.push_str("{\"ts\": 1300.0, \"kind\": \"model_c");
    let calls = accepted_calls(journal.as_bytes(), |model| u64::from(model == "m"));
    assert_eq!(
        calls,
        [
            AcceptedCall {
                request: 0,
                sent_at: 990.0,
                input_tokens: 100,
                cached_tokens: 100,
                read_tokens: 0,
                min_cache_tokens: 1,
            },
            AcceptedCall {
                request: 2,
                sent_at: 1200.0,
                input_tokens: 200,
                cached_tokens: 190,
                read_tokens: 100,
                min_cache_tokens: 1,
            },
        ]
    );
    let live = live_entries(&trace, &calls, 1210.0).unwrap();
    assert_eq!(
        summary(&live),
        [(Some(0), 100, 290.0, true), (Some(1), 200, 290.0, true)]
    );
    let live = live_entries(&trace, &calls[..1], 1210.0).unwrap();
    assert_eq!(summary(&live), [(Some(0), 100, 80.0, true)]);
}

/// The body of a request to Vertex AI does not say which model it is for.
#[test]
fn another_model_does_not_read_the_entries_of_a_model() {
    let all = texts(0..4);
    let mut bodies = [
        request(&all[..1], &[], Some(FIVE_MIN)),
        request(&all[..2], &[], Some(FIVE_MIN)),
        request(&all[..3], &[], Some(FIVE_MIN)),
    ];
    for body in &mut bodies {
        body.as_object_mut().unwrap().shift_remove("model");
    }
    let (_dir, trace) = record(&bodies);
    let journal: String = ["a", "b", "a"]
        .iter()
        .enumerate()
        .map(|(n, model)| {
            let tokens = 100 * (n + 1);
            let event = json!({
                "ts": 1000.0, "kind": "model_call", "request": n, "request_model": model,
                "input_tokens": tokens, "cache_write_tokens": tokens,
            });
            format!("{event}\n")
        })
        .collect();
    let messages = |journal: &str| {
        let calls = accepted_calls(journal.as_bytes(), |_| 0);
        let live = live_entries(&trace, &calls, 1010.0).unwrap();
        live.iter().map(|e| e.message).collect::<Vec<_>>()
    };
    assert_eq!(messages(&journal), [Some(0), Some(2)]);
    let first_two = journal.lines().take(2).collect::<Vec<_>>().join("\n");
    assert_eq!(messages(&first_two), [Some(1)]);
    // The first request of the other model had nothing to read.
    let calls = accepted_calls(first_two.as_bytes(), |_| 0);
    let miss = explain_edit_miss(&trace, &calls, 1, 1000.0, 0).unwrap();
    assert_eq!(miss.unwrap().cause, MissCause::NoEntry);
}

/// Such as another project on Vertex AI, or another `api_base`.
#[test]
fn another_backend_does_not_read_the_entries_of_a_backend() {
    let all = texts(0..4);
    let (_dir, trace) = record(&[1, 2, 3].map(|n| request(&all[..n], &[], Some(FIVE_MIN))));
    let messages = |backends: [Option<&str>; 3]| {
        let events = backends.iter().enumerate().map(|(n, backend)| {
            let tokens = 100 * (n + 1);
            let mut event = json!({
                "ts": 1000.0, "kind": "model_call", "request": n, "request_model": "m",
                "input_tokens": tokens, "cache_write_tokens": tokens,
            });
            if let Some(backend) = backend {
                event["backend"] = json!(backend);
            }
            format!("{event}\n")
        });
        let calls = accepted_calls(events.collect::<String>().as_bytes(), |_| 0);
        let live = live_entries(&trace, &calls, 1010.0).unwrap();
        live.iter().map(|e| e.message).collect::<Vec<_>>()
    };
    let [a, b] = [Some("a"), Some("b")];
    assert_eq!(messages([a, a, a]), [Some(0), Some(1), Some(2)]);
    assert_eq!(messages([a, a, b]), [Some(2)]);
    assert_eq!(messages([a, b, a]), [Some(0), Some(2)]);
    // A call from before the journal had it.
    assert_eq!(messages([None, a, a]), [Some(0), Some(1), Some(2)]);
}

#[test]
fn a_new_trace_replaces_the_calls_of_a_lost_one() {
    let line = |request: usize, ts: f64| {
        format!(
            "{}\n",
            json!({"ts": ts, "kind": "model_call", "request": request})
        )
    };
    let journal = [line(0, 1.0), line(1, 2.0), line(0, 3.0), line(1, 4.0)].concat();
    let calls = accepted_calls(journal.as_bytes(), |_| 0);
    let calls: Vec<_> = calls.iter().map(|c| (c.request, c.sent_at)).collect();
    assert_eq!(calls, [(0, 3.0), (1, 4.0)]);

    // Request 0 of the new trace was rejected, and is not the old request 0.
    let journal = [line(0, 1.0), line(1, 2.0), line(2, 3.0), line(1, 4.0)].concat();
    let calls = accepted_calls(journal.as_bytes(), |_| 0);
    let calls: Vec<_> = calls.iter().map(|c| (c.request, c.sent_at)).collect();
    assert_eq!(calls, [(1, 4.0)]);
}

/// The trace takes every `cache_control` out of the content it compares.
#[test]
fn a_changed_cache_control_argument_or_schema_is_a_change() {
    let body = |argument: &str, schema: &str| {
        let mut messages = texts(0..3);
        messages[1] = json!({"role": "assistant", "content": [
            {"type": "tool_use", "id": "a", "name": "t", "input": {"cache_control": argument}}]});
        let mut body = request(&messages, &[(0, FIVE_MIN)], Some(FIVE_MIN));
        body["tools"] = json!([{"name": "t", "input_schema": {"cache_control": schema}}]);
        body
    };
    let in_history = |requests: &[Value]| {
        let (_dir, trace) = record(requests);
        let calls: Vec<_> = (0..requests.len())
            .map(|n| call(n, 1000.0 + n as f64, 300))
            .collect();
        live_entries(&trace, &calls, 1010.0)
            .unwrap()
            .iter()
            .map(|e| (e.message, e.request, e.in_history))
            .collect::<Vec<_>>()
    };
    let same = [(Some(0), 1, true), (Some(2), 1, true)];
    assert_eq!(in_history(&[body("x", "s"), body("x", "s")]), same);
    // Message 1 is reused by the trace, but is another one.
    assert_eq!(
        in_history(&[body("x", "s"), body("y", "s")]),
        [(Some(0), 1, true), (Some(2), 0, false), (Some(2), 1, true)]
    );
    // And back again.
    assert_eq!(
        in_history(&[body("x", "s"), body("y", "s"), body("x", "s")]),
        [(Some(0), 2, true), (Some(2), 1, false), (Some(2), 2, true)]
    );
    assert_eq!(in_history(&[body("x", "s"), body("x", "r")]).len(), 4);
}

/// Claude on OpenRouter: the breakpoint is at the last text, which can be before an image.
#[test]
fn an_entry_ends_at_its_block_not_at_its_message() {
    let body = |image: &str| {
        json!({"model": "anthropic/claude", "messages": [{"role": "user", "content": [
            {"type": "text", "text": "x".repeat(6_000), "cache_control": {"type": "ephemeral"}},
            {"type": "image_url", "image_url": {"url": image}}]}]})
    };
    let (_dir, trace) = record(&[body("data:a"), body("data:b")]);
    let calls = [call(0, 1000.0, 3000), call(1, 1010.0, 3000)];
    let live = live_entries(&trace, &calls, 1020.0).unwrap();
    // One entry for both, without the image.
    assert_eq!(live.len(), 1, "{live:?}");
    assert_eq!((live[0].message, live[0].in_history), (Some(0), true));
    assert!((1400..1600).contains(&live[0].prefix_tokens), "{live:?}");
    let miss = explain_edit_miss(&trace, &calls, 1, 1010.0, 0).unwrap();
    assert_eq!(miss.unwrap().cause, MissCause::Unexpected);
}

#[test]
fn breakpoints_in_the_tools_and_the_system_prompt_are_separate_entries() {
    let body = |system: &str| {
        let mut body = request(&texts(0..1), &[], None);
        body["tools"] = json!([
            {"name": "a", "description": "d".repeat(1_000)},
            {"name": "b", "description": "d".repeat(1_000),
             "cache_control": {"type": "ephemeral", "ttl": ONE_HOUR}}]);
        body["system"] = json!([
            {"type": "text", "text": system.repeat(1_000)},
            {"type": "text", "text": "end", "cache_control": {"type": "ephemeral"}}]);
        body
    };
    let (_dir, trace) = record(&[body("x"), body("y")]);
    let calls = [call(0, 1000.0, 3000), call(1, 1100.0, 3000)];
    let live = live_entries(&trace, &calls[..1], 1010.0).unwrap();
    let left: Vec<_> = live.iter().map(|e| (e.message, e.secs_left)).collect();
    assert_eq!(left, [(None, 3590.0), (None, 290.0)]);
    let (tools, system) = (live[0].prefix_tokens, live[1].prefix_tokens);
    assert!((1800..2200).contains(&tools), "{tools}");
    assert!((2800..3000).contains(&system), "{system}");
    // Another system prompt still reads the tools.
    let live = live_entries(&trace, &calls, 1110.0).unwrap();
    let got: Vec<_> = live.iter().map(|e| (e.request, e.in_history)).collect();
    assert_eq!(got, [(1, true), (0, false), (1, true)]);

    // Each tool is a position of the lookback.
    let with_tools = |count: usize, marked: usize| {
        let mut body = request(&texts(0..1), &[], Some(FIVE_MIN));
        let mut tools: Vec<Value> = (0..count).map(|n| json!({"name": n.to_string()})).collect();
        if let Some(tool) = tools.get_mut(marked) {
            tool["cache_control"] = json!({"type": "ephemeral"});
        }
        body["tools"] = json!(tools);
        body
    };
    // The system prompt and the message come after the tools.
    for (count, cause) in [(18, MissCause::Unexpected), (19, MissCause::OutOfLookback)] {
        let mut second = with_tools(count, usize::MAX);
        second["messages"] = json!([text("edited")]);
        let (_dir, trace) = record(&[with_tools(count, 0), second]);
        let miss = explain_edit_miss(&trace, &[call(0, 1000.0, 3000)], 1, 1001.0, 0).unwrap();
        assert_eq!(miss.unwrap().cause, cause, "{count}");
    }
}

#[test]
fn each_breakpoint_has_its_own_ttl() {
    let all = texts(0..4);
    let (_dir, trace) = record(&[
        request(&all[..3], &[(0, ONE_HOUR)], Some(FIVE_MIN)),
        // No breakpoint at message 2.
        request(&all[..4], &[(0, FIVE_MIN)], Some(ONE_HOUR)),
    ]);
    let calls = [call(0, 1000.0, 300), call(1, 1100.0, 400)];
    let live = live_entries(&trace, &calls[..1], 1200.0).unwrap();
    let left: Vec<_> = live.iter().map(|e| (e.message, e.secs_left)).collect();
    assert_eq!(left, [(Some(0), 3400.0), (Some(2), 100.0)]);
    // Reading the 1h entry with a 5m breakpoint does not shorten its life.
    let live = live_entries(&trace, &calls, 1350.0).unwrap();
    let left: Vec<_> = live.iter().map(|e| (e.message, e.secs_left)).collect();
    assert_eq!(left, [(Some(0), 3250.0), (Some(3), 3350.0)]);
}

#[test]
fn reading_an_entry_keeps_the_ttl_it_was_made_with() {
    let all = texts(0..3);
    let (_dir, trace) = record(&[
        request(&all[..1], &[], Some(FIVE_MIN)),
        request(&all[..2], &[(0, ONE_HOUR)], Some(ONE_HOUR)),
        request(&all[..3], &[(0, ONE_HOUR)], Some(ONE_HOUR)),
    ]);
    let first = |calls: &[AcceptedCall], now: f64| {
        let live = live_entries(&trace, calls, now).unwrap();
        live.iter()
            .find(|e| e.message == Some(0))
            .map(|e| e.secs_left)
    };
    let mut calls = vec![call(0, 1000.0, 100), call(1, 1200.0, 200)];
    assert_eq!(first(&calls, 1210.0), Some(290.0));
    assert_eq!(first(&calls, 1500.0), None);
    // Expired by then, so it is made anew.
    calls.push(call(2, 1600.0, 300));
    assert_eq!(first(&calls, 1610.0), Some(3590.0));
}

#[test]
fn the_first_or_last_image_changes_all_message_entries() {
    let image = json!({"type": "image", "source": {"type": "base64", "data": "aGk="}});
    let direct = json!({"role": "user", "content": [image]});
    let result = json!({"role": "user", "content": [
        {"type": "tool_result", "tool_use_id": "a", "content": [image]}]});
    for with_image in [direct, result] {
        let mut with = texts(0..2);
        with[1] = with_image;
        let without = texts(0..3);
        for (before, after) in [(&with, &without), (&without, &with)] {
            let (_dir, trace) = record(&[
                request(before, &[(0, FIVE_MIN)], Some(FIVE_MIN)),
                request(after, &[(0, FIVE_MIN)], Some(FIVE_MIN)),
            ]);
            let calls = [call(0, 1000.0, 300), call(1, 1001.0, 300)];
            let live = live_entries(&trace, &calls[..1], 1001.0).unwrap();
            assert_eq!(live.len(), 2);
            let miss = explain_edit_miss(&trace, &calls, 1, 1001.0, 0).unwrap();
            assert_eq!(miss.unwrap().cause, MissCause::NoEntry);
        }
    }
}

#[test]
fn after_an_edit_only_the_entries_before_it_are_in_the_history() {
    let old = texts(0..5);
    let mut new = texts(0..3);
    new[2] = text("a summary");
    let (_dir, trace) = record(&[
        request(&old[..2], &[], Some(FIVE_MIN)),
        request(&old, &[(1, FIVE_MIN)], Some(FIVE_MIN)),
        request(&new, &[(1, FIVE_MIN)], Some(FIVE_MIN)),
    ]);
    let calls = [
        call(0, 1000.0, 200),
        call(1, 1010.0, 500),
        call(2, 1020.0, 250),
    ];
    let live = live_entries(&trace, &calls, 1100.0).unwrap();
    assert_eq!(
        summary(&live),
        [
            (Some(1), 200, 220.0, true),
            (Some(2), 250, 220.0, true),
            (Some(4), 500, 210.0, false),
        ]
    );
}

#[test]
fn a_changed_model_system_prompt_or_effort_has_its_own_entries() {
    let all = texts(0..2);
    let first = request(&all[..1], &[], Some(FIVE_MIN));
    for (key, value, same) in [
        ("model", json!("claude-opus-4-6"), false),
        ("system", json!("be verbose"), false),
        ("output_config", json!({"effort": "low"}), false),
        ("max_tokens", json!(5), true),
        ("stream", json!(true), true),
    ] {
        let mut second = request(&all, &[], Some(FIVE_MIN));
        second[key] = value;
        let (_dir, trace) = record(&[first.clone(), second]);
        let calls = [call(0, 1000.0, 100), call(1, 1000.0, 200)];
        let live = live_entries(&trace, &calls, 1001.0).unwrap();
        assert_eq!(live.len(), 2, "{key}");
        assert_eq!(live[0].in_history, same, "{key}");
        assert!(live[1].in_history, "{key}");
    }
}

/// Claude on OpenRouter has a breakpoint at the system prompt, which is a message there.
#[test]
fn the_system_prompt_stays_cached_when_only_the_messages_are_dropped() {
    let mark = json!({"type": "ephemeral"});
    let system = json!({"role": "system", "content": [
        {"type": "text", "text": "be brief ".repeat(100), "cache_control": mark}]});
    let user = |last: Value| json!({"role": "user", "content": [last]});
    let image = json!({"type": "image_url", "image_url": {"url": "data:"}, "cache_control": mark});
    let words = json!({"type": "text", "text": "hi", "cache_control": mark});
    let body = |last: &Value| json!({"model": "anthropic/claude", "messages": [system, user(last.clone())]});
    let mut thinking = body(&words);
    thinking["thinking"] = json!({"type": "adaptive"});
    let mut choice = body(&words);
    choice["tool_choice"] = json!({"type": "none"});
    let mut other_model = body(&words);
    other_model["model"] = json!("anthropic/other");
    for (before, cause) in [
        (body(&image), MissCause::Unexpected),
        (thinking, MissCause::Unexpected),
        (choice, MissCause::Unexpected),
        (other_model, MissCause::NoEntry),
    ] {
        let (_dir, trace) = record(&[before, body(&words)]);
        let calls = [call(0, 1000.0, 300), call(1, 1001.0, 300)];
        let miss = explain_edit_miss(&trace, &calls, 1, 1001.0, 0).unwrap();
        assert_eq!(miss.unwrap().cause, cause);
        let live = live_entries(&trace, &calls, 1002.0).unwrap();
        let system = live.iter().filter(|e| e.message == Some(0));
        let expected = if cause == MissCause::NoEntry { 2 } else { 1 };
        assert_eq!(system.count(), expected);
        // The rest of the first request is not in the history of the second.
        assert_eq!(live.iter().filter(|e| e.in_history).count(), 2);
    }
}

/// The same for a breakpoint in `system` itself.
#[test]
fn a_breakpoint_in_the_system_field_outlives_an_image() {
    let marked = |messages: &[Value]| {
        let mut body = request(messages, &[], Some(FIVE_MIN));
        body["system"] = json!([{"type": "text", "text": "be brief ".repeat(100),
                                 "cache_control": {"type": "ephemeral"}}]);
        body
    };
    let image = json!({"role": "user", "content": [{"type": "image", "source": {}}]});
    let (_dir, trace) = record(&[marked(&[image]), marked(&texts(0..1))]);
    let calls = [call(0, 1000.0, 300), call(1, 1001.0, 300)];
    let miss = explain_edit_miss(&trace, &calls, 1, 1001.0, 0).unwrap();
    assert_eq!(miss.unwrap().cause, MissCause::Unexpected);
}

#[test]
fn prefixes_that_were_not_cached_are_left_out() {
    let all = texts(0..4);
    let (_dir, trace) = record(&[request(&all, &[(0, FIVE_MIN)], Some(FIVE_MIN))]);
    let whole = call(0, 1000.0, 400);
    let live = |call: AcceptedCall| live_entries(&trace, &[call], 1001.0).unwrap();
    let entries = live(whole);
    assert_eq!(entries.len(), 2);
    // Estimated from its share of the request.
    let first = entries[0].prefix_tokens;
    assert!((80..=200).contains(&first), "{first}");
    // Too short for the model to cache.
    let short = AcceptedCall {
        min_cache_tokens: 300,
        ..whole
    };
    assert_eq!(summary(&live(short)), [(Some(3), 400, 299.0, true)]);
    // The API cached nothing.
    let uncached = AcceptedCall {
        cached_tokens: 0,
        ..whole
    };
    assert!(live(uncached).is_empty());
}

#[test]
fn only_real_breakpoints_count() {
    let mut body = request(&texts(0..1), &[], None);
    // Data of a tool call and of a schema.
    body["messages"][0]["content"][0]["input"] = json!({"cache_control": {"type": "ephemeral"}});
    body["tools"] =
        json!([{"name": "t", "input_schema": {"cache_control": {"type": "ephemeral"}}}]);
    let calls = [call(0, 1000.0, 100)];
    let (_dir, trace) = record(std::slice::from_ref(&body));
    assert_eq!(trace.record(0).unwrap().cache_points.len(), 2);
    assert!(live_entries(&trace, &calls, 1001.0).unwrap().is_empty());
    body["tools"][0]["cache_control"] = json!({"type": "ephemeral"});
    let (_dir, trace) = record(&[body]);
    let live = live_entries(&trace, &calls, 1001.0).unwrap();
    assert_eq!(live.len(), 1);
    assert_eq!(live[0].message, None);
}

/// Claude on OpenRouter: only a message with a breakpoint has its text in a list.
#[test]
fn a_chat_message_is_the_same_with_and_without_a_breakpoint() {
    let plain = |n: usize| json!({"content": format!("message {n}"), "role": "user"});
    let marked = |n: usize| {
        json!({"content": [{"cache_control": {"type": "ephemeral"},
                            "text": format!("message {n}"), "type": "text"}], "role": "user"})
    };
    let body = |messages: Value| json!({"model": "anthropic/claude", "messages": messages});
    let (_dir, trace) = record(&[
        body(json!([marked(0), marked(1)])),
        body(json!([marked(0), plain(1), marked(2)])),
    ]);
    let calls = [call(0, 1000.0, 200), call(1, 1010.0, 300)];
    let live = live_entries(&trace, &calls, 1020.0).unwrap();
    let got: Vec<_> = live.iter().map(|e| (e.message, e.in_history)).collect();
    assert_eq!(got, [(Some(0), true), (Some(1), true), (Some(2), true)]);
}

#[test]
fn a_miss_after_an_edit_is_explained() {
    // Request 0 leaves entries at messages 0 and 29. The edit keeps 0 to 24.
    let old = texts(0..30);
    let after_edit = |marks: &[(usize, &str)]| {
        let mut messages = texts(0..25);
        messages.push(text("new"));
        request(&messages, marks, Some(FIVE_MIN))
    };
    let explain = |marks: &[(usize, &str)], after: f64, cached: u64| {
        let (_dir, trace) = record(&[
            request(&old, &[(0, FIVE_MIN), (3, FIVE_MIN)], Some(FIVE_MIN)),
            after_edit(marks),
        ]);
        let calls = [call(0, 1000.0, 3000), call(1, 1000.0 + after, 2600)];
        explain_edit_miss(&trace, &calls, 1, 1000.0 + after, cached).unwrap()
    };
    let cause = |miss: Option<EditMiss>| miss.map(|m| m.cause);
    // Message 3 is 22 positions before the end.
    assert_eq!(cause(explain(&[], 10.0, 0)), Some(MissCause::OutOfLookback));
    // A breakpoint in between finds it: 19 positions, but not 20.
    let near = explain(&[(22, FIVE_MIN)], 10.0, 0).unwrap();
    assert_eq!(near.cause, MissCause::Unexpected);
    assert_eq!(near.live_tokens, near.nearest_tokens);
    assert_eq!(
        cause(explain(&[(23, FIVE_MIN)], 10.0, 0)),
        Some(MissCause::OutOfLookback)
    );
    assert_eq!(
        cause(explain(&[(22, FIVE_MIN)], 300.0, 0)),
        Some(MissCause::Expired)
    );
    // It read the entry.
    let tokens = near.live_tokens.unwrap();
    assert_eq!(explain(&[(22, FIVE_MIN)], 10.0, tokens), None);
}

#[test]
fn consecutive_tool_blocks_are_one_position_of_the_lookback() {
    let calls_block = |kind: &str| {
        let blocks: Vec<Value> = (0..30)
            .map(|n| json!({"type": kind, "id": n.to_string()}))
            .collect();
        json!({"role": "user", "content": blocks})
    };
    let first = texts(0..1);
    for (kind, cause) in [
        ("tool_use", MissCause::Unexpected),
        ("document", MissCause::OutOfLookback),
    ] {
        let (_dir, trace) = record(&[
            request(&first, &[], Some(FIVE_MIN)),
            request(&[first[0].clone(), calls_block(kind)], &[], Some(FIVE_MIN)),
        ]);
        let miss = explain_edit_miss(&trace, &[call(0, 1000.0, 100)], 1, 1001.0, 0);
        assert_eq!(miss.unwrap().unwrap().cause, cause, "{kind}");
    }
}

#[test]
fn a_provider_without_breakpoints_has_no_entries_and_no_explanation() {
    let body = |n| json!({"model": "gpt-5.4", "input": texts(0..n)});
    let (_dir, trace) = record(&[body(1), body(2)]);
    let calls = [call(0, 1000.0, 100), call(1, 1001.0, 200)];
    assert!(live_entries(&trace, &calls, 1002.0).unwrap().is_empty());
    assert_eq!(
        explain_edit_miss(&trace, &calls, 1, 1001.0, 0).unwrap(),
        None
    );
}

// ----- the commands -----

struct Env {
    root: TempDir,
    dir: PathBuf,
}

impl Env {
    /// A session that is open in this process, with `items`.
    fn new(provider: ProviderKind, items: &[Value]) -> (Self, Agent) {
        let root = TempDir::new().unwrap();
        let mut cfg = Config::defaults(false);
        cfg.provider = provider;
        cfg.auth = "none".into();
        cfg.workdir = root.path().to_path_buf();
        let agent = Agent::create(root.path().join("home/sessions"), cfg)
            .barehand_home(root.path().join("home"))
            .build()
            .unwrap();
        let dir = agent.session().dir.clone();
        let doc = json!({"items": items}).to_string();
        std::fs::write(dir.join("transcript.json"), &doc).unwrap();
        std::fs::write(dir.join(".state/transcript.last_good.json"), doc).unwrap();
        (Self { root, dir }, agent)
    }

    fn trace_dir(&self) -> PathBuf {
        let trace = self.root.path().join("home/trace");
        trace.join(self.dir.file_name().unwrap())
    }

    /// Adds `lines` to `requests.jsonl` and `blobs.jsonl` behind the back of the open session,
    /// which holds the lock.
    fn send(&self, body: &Value, tokens: u64) -> Vec<u8> {
        let bytes = serde_json::to_vec(body).unwrap();
        let other = TempDir::new().unwrap();
        CallTrace::open(other.path())
            .unwrap()
            .record(&bytes)
            .unwrap();
        let mut request = 0;
        for file in ["blobs.jsonl", "requests.jsonl"] {
            let path = self.trace_dir().join(file);
            let mut all = std::fs::read_to_string(&path).unwrap();
            request = all.lines().count();
            all.push_str(&std::fs::read_to_string(other.path().join(file)).unwrap());
            std::fs::write(&path, all).unwrap();
        }
        let path = self.dir.join("log/journal.jsonl");
        let mut journal = std::fs::read_to_string(&path).unwrap_or_default();
        let event = json!({
            "ts": now_ts(), "turn": 1, "kind": "model_call", "request": request,
            "request_model": "claude-sonnet-4-6", "input_tokens": tokens, "cached_tokens": 0,
            "cache_write_tokens": tokens, "latency_s": 0.0,
        });
        journal.push_str(&format!("{event}\n"));
        std::fs::write(&path, journal).unwrap();
        bytes
    }

    fn command(&self, args: &[&str]) -> Command {
        let mut cmd = Command::new(env!("CARGO_BIN_EXE_barehand"));
        cmd.args(args)
            .env("BAREHAND_HOME", self.root.path().join("home"))
            .env("HOME", self.root.path().join("user"))
            .env_remove("BAREHAND_SESSION");
        cmd
    }

    fn run(&self, args: &[&str]) -> Output {
        self.command(args).output().unwrap()
    }

    /// `barehand cache points`, which has nothing to list and says why with `text`. When nobody
    /// reads stderr, it succeeds as well.
    fn assert_no_points(&self, text: &str) {
        let args = ["cache", "points", self.id()];
        let out = self.run(&args);
        let stderr = String::from_utf8_lossy(&out.stderr);
        assert!(out.status.success(), "{stderr}");
        assert!(out.stdout.is_empty());
        assert!(stderr.contains(text), "{stderr}");

        let (_, writer) = std::io::pipe().unwrap();
        let out = self.command(&args).stderr(writer).output().unwrap();
        assert_eq!(out.status.code(), Some(0), "{text}");
        assert!(out.stdout.is_empty());
    }

    fn id(&self) -> &str {
        self.dir.file_name().unwrap().to_str().unwrap()
    }

    /// Every file below the root with its hash and the time it was changed.
    fn files(&self) -> Vec<(PathBuf, String, std::time::SystemTime)> {
        fn walk(dir: &Path, out: &mut Vec<(PathBuf, String, std::time::SystemTime)>) {
            for entry in std::fs::read_dir(dir).unwrap() {
                let path = entry.unwrap().path();
                let modified = std::fs::metadata(&path).unwrap().modified().unwrap();
                if path.is_dir() {
                    out.push((path.clone(), String::new(), modified));
                    walk(&path, out);
                } else {
                    let hash = sha256_hex(&std::fs::read(&path).unwrap());
                    out.push((path, hash, modified));
                }
            }
        }
        let mut out = Vec::new();
        walk(self.root.path(), &mut out);
        out.sort();
        out
    }
}

fn stdout(out: &Output) -> String {
    String::from_utf8(out.stdout.clone()).unwrap()
}

/// Checks that `out` is an error whose message has `text`, with nothing on stdout.
fn assert_fails(out: &Output, text: &str) {
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert_eq!(out.status.code(), Some(1), "{stderr}");
    assert!(out.stdout.is_empty());
    assert!(stderr.contains(text), "{stderr}");
}

/// The rows below the heading, as words.
fn rows(out: &Output) -> Vec<Vec<String>> {
    assert!(
        out.status.success(),
        "{}",
        String::from_utf8_lossy(&out.stderr)
    );
    let text = stdout(out);
    let mut lines = text
        .lines()
        .map(|l| l.split_whitespace().map(str::to_string).collect::<Vec<_>>());
    assert_eq!(
        lines.next().unwrap(),
        ["item", "prefix_tokens", "secs_left"]
    );
    lines.collect()
}

#[test]
fn both_commands_read_a_session_that_is_open_and_change_nothing() {
    // Anthropic is not sent item 1, so message 2 is item 3.
    let mut items = texts(0..4);
    items[1] = json!({"role": "assistant", "content": [{"type": "text", "text": " "}]});
    let (env, _open) = Env::new(ProviderKind::Anthropic, &items);
    let sent = [items[0].clone(), items[2].clone(), items[3].clone()];
    let first = env.send(&request(&sent[..1], &[], Some(ONE_HOUR)), 2000);
    let second = env.send(&request(&sent, &[(0, ONE_HOUR)], Some(FIVE_MIN)), 4000);
    let before = env.files();

    for session in [env.id(), env.dir.to_str().unwrap()] {
        for (n, body) in [("0", &first), ("1", &second)] {
            let out = env.run(&["trace", "body", session, n]);
            assert!(out.status.success());
            assert_eq!(&out.stdout, body);
        }
        let rows = rows(&env.run(&["cache", "points", session]));
        assert_eq!(rows.len(), 2, "{rows:?}");
        assert_eq!(rows[0][..2], ["0", "2000"]);
        assert_eq!(rows[1][..2], ["3", "4000"]);
        let left: Vec<u64> = rows.iter().map(|r| r[2].parse().unwrap()).collect();
        assert!((3500..=3600).contains(&left[0]), "{left:?}");
        assert!((200..=300).contains(&left[1]), "{left:?}");
    }
    // As the model runs it.
    let out = env
        .command(&["cache", "points"])
        .env("BAREHAND_SESSION", &env.dir)
        .output()
        .unwrap();
    assert_eq!(rows(&out).len(), 2);
    assert_eq!(env.files(), before);
    assert_fails(
        &env.run(&["cache", "points"]),
        "BAREHAND_SESSION is not set",
    );
}

/// The system prompt is a message there, but not an item.
#[test]
fn cache_points_counts_items_not_chat_messages() {
    let items = [
        json!({"role": "user", "content": "hello"}),
        json!({"role": "assistant", "content": "hi"}),
    ];
    let (env, _open) = Env::new(ProviderKind::OpenaiChat, &items);
    let marked = |role: &str, text: &str| {
        json!({"role": role, "content": [
            {"type": "text", "text": text, "cache_control": {"type": "ephemeral"}}]})
    };
    let body = json!({"model": "anthropic/claude-sonnet-4-6", "messages": [
        marked("system", &"long ".repeat(1000)), items[0], marked("assistant", "hi")]});
    env.send(&body, 3000);
    let rows = rows(&env.run(&["cache", "points", env.id()]));
    let items: Vec<_> = rows.iter().map(|r| r[0].as_str()).collect();
    assert_eq!(items, ["-", "1"]);
}

#[test]
fn without_entries_cache_points_says_why() {
    let (env, _open) = Env::new(ProviderKind::OpenaiResponses, &texts(0..1));
    env.assert_no_points("has not accepted a request");
    env.send(&json!({"model": "gpt-5.4", "input": texts(0..1)}), 2000);
    env.assert_no_points("no cache breakpoints");
}

#[test]
fn after_a_provider_switch_cache_points_lists_nothing() {
    let (env, open) = Env::new(ProviderKind::Anthropic, &texts(0..1));
    drop(open);
    env.send(&request(&texts(0..1), &[], Some(FIVE_MIN)), 2000);
    let path = env.dir.join(".state/meta.json");
    let mut meta: Value = serde_json::from_slice(&std::fs::read(&path).unwrap()).unwrap();
    let mut sent_to = |provider: &str| {
        meta["last_request"] = json!({"provider": provider, "model": "m", "prompt_sha": ""});
        std::fs::write(&path, meta.to_string()).unwrap();
    };
    sent_to("anthropic");
    assert_eq!(rows(&env.run(&["cache", "points", env.id()])).len(), 1);
    sent_to("openai-chat");
    env.assert_no_points("provider was switched");
}

#[test]
fn cache_points_lists_no_expired_entries() {
    let (env, _open) = Env::new(ProviderKind::Anthropic, &texts(0..1));
    env.send(&request(&texts(0..1), &[], Some(FIVE_MIN)), 2000);
    let path = env.dir.join("log/journal.jsonl");
    let journal = std::fs::read_to_string(&path).unwrap();
    let mut journal: Vec<Value> = journal
        .lines()
        .map(|line| serde_json::from_str(line).unwrap())
        .collect();
    journal.last_mut().unwrap()["ts"] = json!(now_ts() - 600.0);
    let journal: String = journal.iter().map(|e| format!("{e}\n")).collect();
    std::fs::write(&path, journal).unwrap();
    env.assert_no_points("no live cache entries\n");
}

#[test]
fn a_missing_or_damaged_trace_is_an_error() {
    let (env, open) = Env::new(ProviderKind::Anthropic, &texts(0..2));
    let body = request(&texts(0..2), &[(0, FIVE_MIN)], Some(FIVE_MIN));
    env.send(&body, 4000);
    env.send(&body, 4000);
    drop(open);
    let id = env.id().to_string();
    let points = || env.run(&["cache", "points", &id]);
    let show = |n: &str| env.run(&["trace", "body", &id, n]);
    assert_fails(
        &show("2"),
        "request index 2 out of range (trace has 2 requests)",
    );
    assert_fails(
        &env.run(&["trace", "body", "nope", "0"]),
        "no session starts with",
    );

    let requests = env.trace_dir().join("requests.jsonl");
    let blobs = env.trace_dir().join("blobs.jsonl");
    let (good_requests, good_blobs) = (
        std::fs::read_to_string(&requests).unwrap(),
        std::fs::read_to_string(&blobs).unwrap(),
    );
    // The last request is cut off.
    std::fs::write(&requests, &good_requests[..good_requests.len() - 20]).unwrap();
    assert_fails(&points(), "out of range");
    assert_fails(&show("1"), "out of range");
    assert!(show("0").status.success());
    // A line in the middle is.
    std::fs::write(&requests, format!("{{\"keep\n{good_requests}")).unwrap();
    assert_fails(&points(), "corrupt record in requests.jsonl at line 1");
    assert_fails(&show("0"), "corrupt record in requests.jsonl at line 1");
    std::fs::write(&requests, &good_requests).unwrap();
    // The content is not what was sent.
    std::fs::write(&blobs, good_blobs.replace("message 0001", "message 9999")).unwrap();
    assert_fails(&show("0"), "SHA-256 mismatch");
    assert_fails(&points(), "SHA-256 mismatch");
    std::fs::write(&blobs, "").unwrap();
    assert_fails(&points(), "missing blob");
    assert_fails(&show("0"), "missing blob");

    std::fs::remove_dir_all(env.trace_dir()).unwrap();
    assert_fails(&points(), "no call trace at");
    assert_fails(&show("0"), "no call trace at");
}
