//! Phase 3: SSE framing and TLS client builder.

use std::convert::Infallible;
use std::time::{Duration, Instant};

use barehand::providers::client::{RootSource, is_loopback_api_base, select_roots};
use barehand::providers::sse::{SseError, SseFrame, collect_frames};
use futures_util::stream;
use proptest::prelude::*;
use tokio_util::sync::CancellationToken;

const LONG: Duration = Duration::from_secs(5);

fn frames_from_chunks(chunks: Vec<Vec<u8>>) -> Vec<SseFrame> {
    let rt = tokio::runtime::Builder::new_current_thread()
        .enable_time()
        .build()
        .unwrap();
    rt.block_on(async {
        let s = stream::iter(chunks.into_iter().map(Ok::<_, Infallible>));
        collect_frames(s, LONG, CancellationToken::new())
            .await
            .unwrap()
    })
}

fn frames(input: &[u8]) -> Vec<SseFrame> {
    frames_from_chunks(vec![input.to_vec()])
}

fn f(event: Option<&str>, data: &str) -> SseFrame {
    SseFrame {
        event: event.map(str::to_string),
        data: data.to_string(),
    }
}

#[test]
fn keepalive_ping_does_not_leak_onto_next_frame() {
    let out = frames(b"event: ping\n\ndata: x\n\n");
    assert_eq!(out, vec![f(None, "x")]);
}

#[test]
fn named_event_and_multiline_data() {
    let out = frames(b"event: a\ndata: 1\ndata: 2\n\n: comment\ndata:3\n\n");
    assert_eq!(out, vec![f(Some("a"), "1\n2"), f(None, "3")]);
}

#[test]
fn leading_bom_is_stripped_even_when_split() {
    assert_eq!(frames(b"\xEF\xBB\xBFdata: x\n\n"), vec![f(None, "x")]);
    let out = frames_from_chunks(vec![
        b"\xEF".to_vec(),
        b"\xBB".to_vec(),
        b"\xBFdata: x\n\n".to_vec(),
    ]);
    assert_eq!(out, vec![f(None, "x")]);
}

#[test]
fn multibyte_utf8_split_across_chunks() {
    let bytes = "data: héllo 😀\n\n".as_bytes();
    let chunks = bytes.iter().map(|b| vec![*b]).collect();
    assert_eq!(frames_from_chunks(chunks), vec![f(None, "héllo 😀")]);
}

#[test]
fn empty_event_name_is_the_default_event() {
    assert_eq!(frames(b"event:\ndata: x\n\n"), vec![f(None, "x")]);
}

#[tokio::test]
async fn overlong_line_is_an_error() {
    use barehand::providers::sse::MAX_LINE_BYTES;
    let chunk = vec![b'a'; MAX_LINE_BYTES / 2 + 1];
    let s = stream::iter(vec![Ok::<_, Infallible>(chunk.clone()), Ok(chunk)]);
    let err = collect_frames(s, LONG, CancellationToken::new())
        .await
        .unwrap_err();
    assert!(matches!(err, SseError::LineTooLong(_)), "{err:?}");
}

#[tokio::test]
async fn an_overlong_event_of_short_lines_is_an_error() {
    use barehand::providers::sse::MAX_LINE_BYTES;
    let line = format!("data: {}\n", "a".repeat(MAX_LINE_BYTES / 4));
    let read = |lines: usize| {
        let stream = stream::iter(vec![Ok::<_, Infallible>(line.clone().into_bytes()); lines]);
        collect_frames(stream, LONG, CancellationToken::new())
    };
    assert_eq!(read(3).await.unwrap().len(), 1);
    let err = read(5).await.unwrap_err();
    assert!(matches!(err, SseError::LineTooLong(_)), "{err:?}");
    // Also if the stream ends before the end of the last line, whose length alone is allowed.
    let at_eof = |lines: usize| {
        let text = line.repeat(lines).trim_end().to_string().into_bytes();
        let stream = stream::iter([Ok::<_, Infallible>(text)]);
        collect_frames(stream, LONG, CancellationToken::new())
    };
    assert_eq!(at_eof(3).await.unwrap().len(), 1);
    let err = at_eof(4).await.unwrap_err();
    assert!(matches!(err, SseError::LineTooLong(_)), "{err:?}");
}

#[test]
fn data_at_eof_without_blank_line_is_flushed() {
    assert_eq!(frames(b"event: e\ndata: tail"), vec![f(Some("e"), "tail")]);
    assert_eq!(frames(b"data: tail\n"), vec![f(None, "tail")]);
}

#[tokio::test]
async fn idle_timeout_and_cancel_are_distinct_and_prompt() {
    let pending = || stream::pending::<Result<Vec<u8>, Infallible>>();

    let start = Instant::now();
    let err = collect_frames(
        pending(),
        Duration::from_millis(50),
        CancellationToken::new(),
    )
    .await
    .unwrap_err();
    assert!(matches!(err, SseError::IdleTimeout(_)), "{err:?}");
    assert!(start.elapsed() < Duration::from_secs(2));

    let cancel = CancellationToken::new();
    let c2 = cancel.clone();
    tokio::spawn(async move {
        tokio::time::sleep(Duration::from_millis(30)).await;
        c2.cancel();
    });
    let start = Instant::now();
    let err = collect_frames(pending(), LONG, cancel).await.unwrap_err();
    assert!(matches!(err, SseError::Cancelled), "{err:?}");
    assert!(start.elapsed() < Duration::from_secs(2));
}

#[test]
fn empty_roots_fall_back_to_webpki() {
    let (store, src) = select_roots(Vec::new());
    assert_eq!(src, RootSource::WebpkiFallback);
    assert!(!store.is_empty());
}

#[test]
fn unparsable_native_certs_fall_back_to_webpki() {
    use rustls::pki_types::CertificateDer;
    let junk = vec![CertificateDer::from(vec![1u8, 2, 3])];
    assert_eq!(select_roots(junk).1, RootSource::WebpkiFallback);
}

#[test]
fn parsable_native_certs_are_used() {
    let cert = webpki_roots_der();
    let (store, src) = select_roots(vec![cert]);
    assert_eq!(src, RootSource::Native);
    assert_eq!(store.len(), 1);
}

/// A fixed self-signed test root (CN=barehand-test-root).
fn webpki_roots_der() -> rustls::pki_types::CertificateDer<'static> {
    const PEM: &str = include_str!("fixtures/test_root.pem");
    let b64: String = PEM.lines().filter(|l| !l.starts_with("-----")).collect();
    use base64::Engine;
    let der = base64::engine::general_purpose::STANDARD
        .decode(b64)
        .unwrap();
    rustls::pki_types::CertificateDer::from(der)
}

#[test]
fn no_proxy_only_for_loopback_hosts() {
    for yes in [
        "http://127.0.0.1:8080/v1",
        "http://[::1]:9000",
        "http://localhost/v1",
        "http://LOCALHOST:1",
    ] {
        assert!(is_loopback_api_base(yes), "{yes}");
    }
    for no in [
        "https://api.openai.com/v1",
        "http://127.0.0.2",
        "http://localhost.example.com",
        "http://10.0.0.1",
        "not a url",
    ] {
        assert!(!is_loopback_api_base(no), "{no}");
    }
}

// ---- proptest: arbitrary chunking is equivalent to single-chunk delivery ----

fn text_strategy() -> impl Strategy<Value = String> {
    prop::collection::vec(
        prop_oneof![
            Just("a".to_string()),
            Just(" ".to_string()),
            Just("é".to_string()),
            Just("😀".to_string()),
            Just("日".to_string()),
            Just(":".to_string()),
            Just("{}".to_string()),
        ],
        0..6,
    )
    .prop_map(|v| v.concat())
}

fn stream_strategy() -> impl Strategy<Value = Vec<u8>> {
    let line = prop_oneof![
        text_strategy().prop_map(|t| format!("data: {t}")),
        text_strategy().prop_map(|t| format!("data:{t}")),
        text_strategy().prop_map(|t| format!("event: {t}")),
        text_strategy().prop_map(|t| format!(": {t}")),
        text_strategy().prop_map(|t| format!("id: {t}")),
        Just(String::new()),
        Just("event: ping".to_string()),
    ];
    (
        any::<bool>(),
        any::<bool>(),
        any::<bool>(),
        prop::collection::vec(line, 0..20),
    )
        .prop_map(|(crlf, bom, trailing_nl, lines)| {
            let nl = if crlf { "\r\n" } else { "\n" };
            let mut out = Vec::new();
            if bom {
                out.extend_from_slice(b"\xEF\xBB\xBF");
            }
            let n = lines.len();
            for (i, l) in lines.iter().enumerate() {
                out.extend_from_slice(l.as_bytes());
                if i + 1 < n || trailing_nl {
                    out.extend_from_slice(nl.as_bytes());
                }
            }
            out
        })
}

proptest! {
    #[test]
    fn chunking_never_changes_frames(
        bytes in stream_strategy(),
        cuts in prop::collection::vec(any::<prop::sample::Index>(), 0..12),
    ) {
        let whole = frames(&bytes);
        let mut points: Vec<usize> = cuts.iter().map(|c| c.index(bytes.len() + 1)).collect();
        points.sort_unstable();
        let mut chunks = Vec::new();
        let mut prev = 0;
        for p in points {
            chunks.push(bytes[prev..p].to_vec());
            prev = p;
        }
        chunks.push(bytes[prev..].to_vec());
        prop_assert_eq!(frames_from_chunks(chunks), whole);
    }
}

// ---- Unified retry loop ----

mod retry_loop {
    use std::sync::Mutex;
    use std::sync::atomic::{AtomicU32, Ordering};
    use std::time::{Duration, Instant, SystemTime};

    use barehand::config::Config;
    use barehand::providers::retry::{
        inspect_error_chain, parse_retry_after, retry_after_ms_from_body, run_with_retry,
        run_with_retry_jittered,
    };
    use barehand::providers::{ModelError, ModelErrorKind, StreamEvent, error_detail};
    use tokio_util::sync::CancellationToken;

    fn cfg(request: u32, stream: u32) -> Config {
        Config {
            request_max_retries: request,
            stream_max_retries: stream,
            ..Config::default()
        }
    }

    fn http(status: u16, retry_after: Option<Duration>) -> ModelError {
        ModelError::new(ModelErrorKind::HttpStatus {
            status,
            body: String::new(),
            retry_after,
        })
    }

    fn interrupted() -> ModelError {
        ModelError::new(ModelErrorKind::StreamInterrupted {
            message: "eof".into(),
        })
    }

    #[tokio::test]
    async fn request_and_stream_caps_are_independent() {
        let calls = AtomicU32::new(0);
        let cancel = CancellationToken::new();
        // Pre-stream 5xx forever: only the request cap (2) applies.
        let out = run_with_retry(&cfg(2, 5), None, &cancel, async |_| {
            calls.fetch_add(1, Ordering::SeqCst);
            Err::<(), _>(http(503, None))
        })
        .await;
        assert!(out.result.is_err());
        assert_eq!(calls.load(Ordering::SeqCst), 3);

        // Each attempt fails mid-stream: only the stream cap (2) applies.
        calls.store(0, Ordering::SeqCst);
        let out = run_with_retry(&cfg(4, 2), None, &cancel, async |s| {
            calls.fetch_add(1, Ordering::SeqCst);
            s.mark();
            Err::<(), _>(interrupted())
        })
        .await;
        assert!(out.result.is_err());
        assert_eq!(calls.load(Ordering::SeqCst), 3);
    }

    #[tokio::test]
    async fn reset_fires_exactly_when_started_stream_retries() {
        let events = Mutex::new(Vec::new());
        let obs = |e: StreamEvent| events.lock().unwrap().push(e);
        let cancel = CancellationToken::new();
        let n = AtomicU32::new(0);
        let out = run_with_retry(&cfg(2, 2), Some(&obs), &cancel, async |s| {
            match n.fetch_add(1, Ordering::SeqCst) {
                0 => Err(http(503, None)), // pre-stream: no reset
                1 => {
                    s.mark();
                    Err(interrupted()) // started: reset
                }
                _ => Ok(7),
            }
        })
        .await;
        assert_eq!(out.result.unwrap(), 7);
        // Every retry is announced; only the started one resets, and before its announcement.
        let events = events.lock().unwrap();
        assert!(
            matches!(
                events.as_slice(),
                [
                    StreamEvent::Retrying { error, .. },
                    StreamEvent::Reset,
                    StreamEvent::Retrying { .. }
                ] if error.contains("503")
            ),
            "{events:?}"
        );
        assert!(out.retry_sleep >= Duration::from_millis(300));
    }

    #[tokio::test]
    async fn retry_after_over_600s_fails_fast() {
        let start = Instant::now();
        let cancel = CancellationToken::new();
        let out = run_with_retry(&cfg(4, 5), None, &cancel, async |_| {
            Err::<(), _>(http(429, Some(Duration::from_secs(601))))
        })
        .await;
        assert!(out.result.is_err());
        assert!(start.elapsed() < Duration::from_secs(1));
        assert_eq!(out.retry_sleep, Duration::ZERO);
    }

    #[tokio::test]
    async fn retry_after_is_honored() {
        let cancel = CancellationToken::new();
        let n = AtomicU32::new(0);
        let out = run_with_retry(&cfg(4, 5), None, &cancel, async |_| {
            if n.fetch_add(1, Ordering::SeqCst) == 0 {
                Err(http(429, Some(Duration::from_millis(1500))))
            } else {
                Ok(())
            }
        })
        .await;
        assert!(out.result.is_ok());
        assert!(out.retry_sleep >= Duration::from_millis(1500));
    }

    #[tokio::test]
    async fn budget_bounds_unbounded_connection_retries() {
        let config = Config {
            unbounded_connection_retries: true,
            retry_budget_s: Some(2.0),
            ..Config::default()
        };
        let cancel = CancellationToken::new();
        let start = Instant::now();
        let out = run_with_retry(&config, None, &cancel, async |_| {
            Err::<(), _>(ModelError::new(ModelErrorKind::Connection {
                message: "down".into(),
                is_local_refused: false,
                is_tls_cert: false,
                is_network_down: true,
            }))
        })
        .await;
        // First sleep is 5s, which already exceeds the 2s budget.
        assert!(matches!(
            out.result.unwrap_err().kind,
            ModelErrorKind::Connection { .. }
        ));
        assert_eq!(out.retry_sleep, Duration::ZERO);
        assert!(start.elapsed() < Duration::from_secs(2));
    }

    #[tokio::test(start_paused = true)]
    async fn waits_for_the_network_are_counted_apart_from_other_retries() {
        let down = || {
            ModelError::new(ModelErrorKind::Connection {
                message: "down".into(),
                is_local_refused: false,
                is_tls_cert: false,
                is_network_down: true,
            })
        };
        for (unbounded, expected) in [
            (true, [Some(1), None, Some(2)]),
            // A limited retry like any other.
            (false, [None, None, None]),
        ] {
            let config = Config {
                unbounded_connection_retries: unbounded,
                ..cfg(4, 5)
            };
            let waits = Mutex::new(Vec::new());
            let obs = |e: StreamEvent| {
                if let StreamEvent::Retrying { network_wait, .. } = e {
                    waits.lock().unwrap().push(network_wait);
                }
            };
            let n = AtomicU32::new(0);
            let cancel = CancellationToken::new();
            let out = run_with_retry(&config, Some(&obs), &cancel, async |_| {
                match n.fetch_add(1, Ordering::SeqCst) {
                    0 | 2 => Err(down()),
                    1 => Err(http(503, None)),
                    _ => Ok(()),
                }
            })
            .await;
            assert!(out.result.is_ok());
            assert_eq!(*waits.lock().unwrap(), expected);
        }
    }

    #[tokio::test]
    async fn tls_cert_and_fatal_fail_immediately() {
        let cancel = CancellationToken::new();
        let calls = AtomicU32::new(0);
        let out = run_with_retry(&cfg(4, 5), None, &cancel, async |_| {
            calls.fetch_add(1, Ordering::SeqCst);
            Err::<(), _>(ModelError::new(ModelErrorKind::Connection {
                message: "bad cert".into(),
                is_local_refused: false,
                is_tls_cert: true,
                is_network_down: false,
            }))
        })
        .await;
        assert!(out.result.is_err());
        assert_eq!(calls.load(Ordering::SeqCst), 1);
    }

    #[tokio::test]
    async fn fatal_status_and_json_and_local_refused() {
        let cancel = CancellationToken::new();
        let calls = AtomicU32::new(0);
        let out = run_with_retry(&cfg(4, 5), None, &cancel, async |_| {
            calls.fetch_add(1, Ordering::SeqCst);
            Err::<(), _>(http(400, None))
        })
        .await;
        assert!(out.result.is_err());
        assert_eq!(calls.load(Ordering::SeqCst), 1);

        // Malformed JSON retries exactly once.
        calls.store(0, Ordering::SeqCst);
        let out = run_with_retry(&cfg(4, 5), None, &cancel, async |_| {
            calls.fetch_add(1, Ordering::SeqCst);
            Err::<(), _>(ModelError::new(ModelErrorKind::JsonDecode {
                message: "bad".into(),
            }))
        })
        .await;
        assert!(out.result.is_err());
        assert_eq!(calls.load(Ordering::SeqCst), 2);

        // Loopback refusal stops at 3 attempts even with larger caps.
        calls.store(0, Ordering::SeqCst);
        let out = run_with_retry(&cfg(4, 5), None, &cancel, async |_| {
            calls.fetch_add(1, Ordering::SeqCst);
            Err::<(), _>(ModelError::new(ModelErrorKind::Connection {
                message: "refused".into(),
                is_local_refused: true,
                is_tls_cert: false,
                is_network_down: false,
            }))
        })
        .await;
        assert!(out.result.is_err());
        assert_eq!(calls.load(Ordering::SeqCst), 3);
    }

    #[tokio::test]
    async fn cancel_during_backoff_returns_quickly() {
        let cancel = CancellationToken::new();
        let c2 = cancel.clone();
        tokio::spawn(async move {
            tokio::time::sleep(Duration::from_millis(100)).await;
            c2.cancel();
        });
        let start = Instant::now();
        let out = run_with_retry(&cfg(4, 5), None, &cancel, async |_| {
            Err::<(), _>(http(429, Some(Duration::from_secs(300))))
        })
        .await;
        let err = out.result.unwrap_err();
        assert!(err.is_cancelled());
        assert!(start.elapsed() < Duration::from_millis(300));
        assert!(out.retry_sleep < Duration::from_millis(300));
    }

    #[test]
    fn retry_after_formats() {
        let now = SystemTime::UNIX_EPOCH + Duration::from_secs(1_700_000_000);
        assert_eq!(
            parse_retry_after("2.5", now),
            Some(Duration::from_millis(2500))
        );
        assert_eq!(parse_retry_after("0", now), None);
        assert_eq!(parse_retry_after("-3", now), None);
        assert_eq!(parse_retry_after("nan", now), None);
        assert_eq!(parse_retry_after(" 5 ", now), Some(Duration::from_secs(5)));
        assert!(parse_retry_after("inf", now).unwrap() > Duration::from_secs(600));
        assert!(parse_retry_after("1e400", now).unwrap() > Duration::from_secs(600));
        // 1_700_000_000 = Tue, 14 Nov 2023 22:13:20 GMT
        assert_eq!(
            parse_retry_after("Tue, 14 Nov 2023 22:14:20 GMT", now),
            Some(Duration::from_secs(60))
        );
        assert_eq!(
            parse_retry_after("Tue, 14 Nov 2023 22:12:20 GMT", now),
            None
        );
        assert_eq!(parse_retry_after("garbage", now), None);
        assert_eq!(
            retry_after_ms_from_body(r#"{"error":{"retry_after_ms":1200}}"#),
            Some(Duration::from_millis(1200))
        );
        assert_eq!(retry_after_ms_from_body(r#"{"retry_after_ms":0}"#), None);
        assert_eq!(retry_after_ms_from_body("not json"), None);
    }

    #[tokio::test]
    async fn attempt_may_borrow_mutable_state() {
        let mut trace: Vec<u32> = Vec::new();
        let cancel = CancellationToken::new();
        let out = run_with_retry(&cfg(2, 2), None, &cancel, async |_| {
            trace.push(trace.len() as u32);
            if trace.len() < 2 {
                Err(http(503, None))
            } else {
                Ok(())
            }
        })
        .await;
        assert!(out.result.is_ok());
        assert_eq!(trace, vec![0, 1]);
    }

    #[tokio::test(start_paused = true)]
    async fn budget_counts_sleep_not_attempt_time() {
        // Virtual clock and pinned jitter: sleeps are exactly 200, 400, then
        // 800ms against a 700ms budget, while each attempt takes 400ms.
        // Counting attempt time would stop after 2 attempts; counting only
        // sleep allows a third, then stops at the 800ms sleep.
        let config = Config {
            retry_budget_s: Some(0.7),
            ..cfg(4, 5)
        };
        let calls = AtomicU32::new(0);
        let cancel = CancellationToken::new();
        let out = run_with_retry_jittered(
            &config,
            None,
            &cancel,
            async |_| {
                calls.fetch_add(1, Ordering::SeqCst);
                tokio::time::sleep(Duration::from_millis(400)).await;
                Err::<(), _>(http(503, None))
            },
            || 1000,
        )
        .await;
        assert!(out.result.is_err());
        assert_eq!(calls.load(Ordering::SeqCst), 3);
        assert_eq!(out.retry_sleep, Duration::from_millis(600));
        // Two waits and the two attempts before the third.
        assert_eq!(out.last_attempt_after, Duration::from_millis(1400));
    }

    #[test]
    fn classify_stream_failures_and_retry_after_rounding() {
        use barehand::providers::retry::classify;
        use barehand_core::retry::RetryErrorClass;
        let sf = |code: Option<&str>, ra| ModelErrorKind::StreamFailure {
            code: code.map(str::to_string),
            body: String::new(),
            retry_after: ra,
        };
        for code in [
            "billing_hard_limit_reached",
            "content_policy_violation",
            "validation_error",
            "insufficient_quota",
        ] {
            assert_eq!(
                classify(&sf(Some(code), Some(Duration::from_secs(1)))),
                RetryErrorClass::Fatal,
                "{code}"
            );
        }
        assert_eq!(
            classify(&sf(Some("server_error"), Some(Duration::from_secs(2)))),
            RetryErrorClass::StreamRetryable {
                retry_after_ms: Some(2000)
            }
        );
        assert_eq!(
            classify(&sf(None, None)),
            RetryErrorClass::StreamRetryable {
                retry_after_ms: None
            }
        );
        // 600.0005s rounds up past the cap instead of truncating to 600_000.
        assert_eq!(
            classify(&sf(None, Some(Duration::from_micros(600_000_500)))),
            RetryErrorClass::StreamRetryable {
                retry_after_ms: Some(600_001)
            }
        );
    }

    #[test]
    fn classify_never_retries_quota_exhaustion_but_retries_rate_limits() {
        use barehand::providers::retry::classify;
        use barehand_core::retry::RetryErrorClass;
        let http = |status, body: &str| ModelErrorKind::HttpStatus {
            status,
            body: body.to_string(),
            retry_after: Some(Duration::from_secs(1)),
        };
        for body in [
            r#"{"error":{"message":"You exceeded your current quota, please check your plan and billing details.","type":"insufficient_quota","code":"insufficient_quota"}}"#,
            r#"{"error":{"type":"billing_hard_limit_reached"}}"#,
            r#"{"error":{"message":"Your credit balance is too low"}}"#,
        ] {
            assert_eq!(classify(&http(429, body)), RetryErrorClass::Fatal, "{body}");
            let no_hint = ModelErrorKind::HttpStatus {
                status: 429,
                body: body.to_string(),
                retry_after: None,
            };
            assert_eq!(classify(&no_hint), RetryErrorClass::Fatal, "{body}");
        }
        assert_eq!(classify(&http(402, "")), RetryErrorClass::Fatal);
        assert_eq!(
            classify(&http(
                429,
                r#"{"error":{"message":"Rate limit reached for requests","type":"requests","code":"rate_limit_exceeded"}}"#
            )),
            RetryErrorClass::StreamRetryable {
                retry_after_ms: Some(1000)
            }
        );
        // Gemini words its per-minute limits as quota errors; they clear, so they still retry.
        let gemini = r#"{"error":{"code":429,"message":"You exceeded your current quota, please check your plan and billing details. For more information on this error, head to: https://ai.google.dev/gemini-api/docs/rate-limits.","status":"RESOURCE_EXHAUSTED","details":[{"@type":"type.googleapis.com/google.rpc.QuotaFailure","violations":[{"quotaId":"GenerateRequestsPerMinutePerProjectPerModel-FreeTier"}]},{"@type":"type.googleapis.com/google.rpc.RetryInfo","retryDelay":"7s"}]}}"#;
        assert_eq!(
            classify(&http(429, gemini)),
            RetryErrorClass::StreamRetryable {
                retry_after_ms: Some(1000)
            }
        );
        let stream = |code: &str, body: &str| ModelErrorKind::StreamFailure {
            code: Some(code.into()),
            body: body.into(),
            retry_after: None,
        };
        // A quota marker in a stream failure's error, under a code that would otherwise retry.
        let quota = stream(
            "server_error",
            r#"{"error":{"message":"You exceeded your current quota"}}"#,
        );
        assert_eq!(classify(&quota), RetryErrorClass::Fatal);
        // A marker only in the echoed response (instructions, partial output) is not the error.
        let echoed = serde_json::json!({"type": "response.failed", "response": {
            "instructions": "Explain insufficient_quota errors.",
            "output": [{"type": "message", "content": [{"type": "output_text",
                "text": "You exceeded your current quota means..."}]}],
            "error": {"code": "server_error", "message": "The server had an error."}}});
        assert_eq!(
            classify(&stream("server_error", &echoed.to_string())),
            RetryErrorClass::StreamRetryable {
                retry_after_ms: None
            }
        );
    }

    #[test]
    fn stream_quota_errors_are_read_from_the_whole_error() {
        use barehand::providers::retry::classify;
        use barehand_core::retry::RetryErrorClass;
        let stream = |code: Option<&str>, body: serde_json::Value| ModelErrorKind::StreamFailure {
            code: code.map(str::to_string),
            body: body.to_string(),
            retry_after: None,
        };
        let raw = serde_json::json!({"message": "Provider returned error", "code": 429,
            "metadata": {"provider_name": "OpenAI",
                "raw": r#"{"error":{"code":"insufficient_quota"}}"#}});
        for (code, body) in [
            (
                None,
                serde_json::json!({"error": "You exceeded your current quota"}),
            ),
            (Some("429"), serde_json::json!({"error": raw})),
            (
                Some("429"),
                serde_json::json!({"choices": [{"index": 0, "error": raw}]}),
            ),
            (
                Some("429"),
                serde_json::json!({"type": "response.failed", "response": {"error": raw}}),
            ),
            // A flat error has no error object.
            (
                None,
                serde_json::json!({"object": "error", "message": "Insufficient credits"}),
            ),
        ] {
            let err = stream(code, body.clone());
            assert!(err.is_quota_exhausted(), "{body}");
            assert_eq!(classify(&err), RetryErrorClass::Fatal, "{body}");
        }
        // Gemini's per-minute evidence may be only in `details`. Each hint is enough.
        for detail in [
            serde_json::json!({"violations": [
                {"quotaId": "GenerateRequestsPerMinutePerProjectPerModel-FreeTier"}]}),
            serde_json::json!({"retryDelay": "7s"}),
        ] {
            let err = stream(
                Some("429"),
                serde_json::json!({"error": {"code": 429, "status": "RESOURCE_EXHAUSTED",
                    "message": "You exceeded your current quota", "details": [detail]}}),
            );
            // It still ends as a usage limit once the retries run out.
            assert!(err.is_quota_exhausted(), "{detail}");
            assert_eq!(
                classify(&err),
                RetryErrorClass::StreamRetryable {
                    retry_after_ms: None
                },
                "{detail}"
            );
        }
    }

    #[test]
    fn rate_limit_words_do_not_override_an_explicit_quota_code() {
        use barehand::providers::retry::classify;
        use barehand_core::retry::RetryErrorClass;
        for code in ["insufficient_quota", "billing_hard_limit_reached"] {
            let err = ModelErrorKind::HttpStatus {
                status: 429,
                body: serde_json::json!({"error": {"code": code, "message":
                    "You exceeded your current quota. See https://example.com/docs/rate-limits"}})
                .to_string(),
                retry_after: None,
            };
            assert_eq!(classify(&err), RetryErrorClass::Fatal, "{code}");
        }
    }

    /// A base URL that refuses connections: the local port of a connected client. No other test
    /// can take the port while both returned sockets are open. (macOS ignores connections, rather
    /// than refuse them, if a socket is only bound to the port.)
    fn refusing_server() -> ((std::net::TcpListener, std::net::TcpStream), String) {
        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let client = std::net::TcpStream::connect(listener.local_addr().unwrap()).unwrap();
        let base = format!("http://{}/", client.local_addr().unwrap());
        ((listener, client), base)
    }

    #[test]
    fn connection_error_message_redacts_url() {
        // A refused request with a credential in the query string.
        let rt = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .unwrap();
        let (_reserved, base) = refusing_server();
        let err = rt
            .block_on(
                barehand::providers::client::build_client(&base)
                    .unwrap()
                    .get(format!("{base}?sig=SECRET"))
                    .send(),
            )
            .unwrap_err();
        let m = barehand::providers::retry::connection_error(&err, true);
        assert!(!m.to_string().contains("SECRET"), "{m}");
    }

    #[test]
    fn dns_failure_text_is_recognized() {
        use barehand::providers::retry::is_dns_failure_text;
        assert!(is_dns_failure_text(
            "ConnectError(\"dns error\", Custom { .. })"
        ));
        assert!(is_dns_failure_text("failed to lookup address information"));
        assert!(!is_dns_failure_text("connection refused"));
    }

    #[test]
    fn error_detail_unwraps_nested_gateway_strings() {
        let inner = r#"{"error":{"message":"rate limited"}}"#;
        let outer = serde_json::json!({"error": {"message": inner}}).to_string();
        assert_eq!(error_detail(&outer), "rate limited");
        // Responses `response.failed` events nest the message under `response.error`.
        assert_eq!(
            error_detail(
                r#"{"type":"response.failed","response":{"error":{"code":"server_error","message":"boom"}}}"#
            ),
            "boom"
        );
        assert_eq!(error_detail("plain text"), "plain text");
        assert_eq!(error_detail(r#"{"message":"x"}"#), "x");
        // Vertex AI sends the error of a streaming request in an array.
        assert_eq!(error_detail(&format!("[{outer}\n]")), "rate limited");
        // Nothing is left out.
        for other in [r#"[{"message":"x"},{"message":"y"}]"#, r#"["x"]"#, "[]"] {
            assert_eq!(error_detail(other), other);
        }
    }

    #[test]
    fn error_chain_finds_rustls_inside_io_error() {
        let tls = rustls::Error::InvalidCertificate(rustls::CertificateError::Expired);
        let wrapped = std::io::Error::other(tls);
        assert!(inspect_error_chain(&wrapped, false).is_tls_cert);
        let refused = std::io::Error::from(std::io::ErrorKind::ConnectionRefused);
        assert!(inspect_error_chain(&refused, true).is_local_refused);
        assert!(!inspect_error_chain(&refused, false).is_local_refused);
    }

    #[tokio::test]
    async fn refused_loopback_connection_is_flagged() {
        let (_reserved, base) = refusing_server();
        let err = barehand::providers::client::build_client(&base)
            .unwrap()
            .get(&base)
            .send()
            .await
            .unwrap_err();
        let m = barehand::providers::retry::connection_error(&err, true);
        assert!(matches!(
            m.kind,
            ModelErrorKind::Connection {
                is_local_refused: true,
                ..
            }
        ));
    }
}

#[path = "support/mock_server.rs"]
mod mock_server;

mod responses {
    use std::sync::{Arc, Mutex};
    use std::time::{Duration, Instant};

    use barehand::calltrace::{CallTrace, TraceReader};
    use barehand::config::{Config, Meta};
    use barehand::providers::client::build_client;
    use barehand::providers::responses::{
        CUT_OFF_REASON, ResponsesProvider, build_body, open_calls, parse_non_stream,
    };
    use barehand::providers::retry::Retried;
    use barehand::providers::{
        AnyProvider, ModelErrorKind, NormalizedResponse, ResponseStatus, SendContext, StreamEvent,
        canonicalize_json,
    };
    use proptest::prelude::*;
    use serde_json::{Value, json};
    use tempfile::TempDir;
    use tokio_util::sync::CancellationToken;

    use super::mock_server::{MockServer, Reply};

    const CACHE_KEY: &str = "0123456789abcdef0123456789abcdef";

    fn meta() -> Meta {
        Meta::new("sid".into(), CACHE_KEY.into(), 0.0, None)
    }

    fn cfg_for(server: &MockServer) -> Config {
        Config {
            model: Some("gpt-5.4".into()),
            api_base: Some(server.api_base()),
            reasoning_effort: "max".into(),
            request_max_retries: 2,
            stream_max_retries: 2,
            ..Config::default()
        }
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
            tools: &[Value],
            cancel: CancellationToken,
            trace: Option<&mut CallTrace>,
        ) -> Retried<NormalizedResponse> {
            let provider = AnyProvider::Responses(ResponsesProvider::new(
                build_client(&cfg.effective_api_base()).unwrap(),
                Some("sk-test".into()),
            ));
            let events = self.events.clone();
            let observer = move |e: StreamEvent| events.lock().unwrap().push(e);
            let meta = meta();
            let images = self.dir.path().join("images");
            let mut ctx = SendContext {
                cfg,
                meta: &meta,
                system_prompt: "be brief",
                tools,
                items,
                workdir: self.dir.path(),
                images_dir: &images,
                trace,
                observer: Some(&observer),
                on_abandoned: None,
                cancel,
            };
            provider.send(&mut ctx).await
        }

        async fn ok(&self, cfg: &Config, items: &[Value]) -> NormalizedResponse {
            self.send(cfg, items, &[], CancellationToken::new(), None)
                .await
                .result
                .expect("send succeeds")
        }
    }

    fn user(text: &str) -> Value {
        json!({"type": "message", "role": "user", "content": [{"type": "input_text", "text": text}]})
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

    #[tokio::test]
    async fn a_retry_after_a_request_too_large_reports_its_images() {
        let failed = json!({"type": "response.failed", "response": {"status": "failed",
            "error": {"code": "request_too_large", "message": "Too big"}}});
        let sse = format!("event: response.failed\ndata: {failed}\n\n");
        let reply = Reply::sse_bytes(sse.as_bytes());
        let server = MockServer::start(vec![reply.clone(), reply]).await;
        let mut cfg = cfg_for(&server);
        cfg.stream_max_retries = 1;
        let items = [json!({"type": "message", "role": "user", "content": [
            {"type": "input_image", "image_url": "data:image/png;base64,QUJD"}]})];
        let harness = Harness::new();
        let sent = harness
            .send(&cfg, &items, &[], CancellationToken::new(), None)
            .await;
        let last = sent.result.unwrap_err().to_string();
        assert!(last.contains("the request had 1 image of 1 KB"), "{last}");
        assert!(
            harness
                .events()
                .iter()
                .any(|e| matches!(e, StreamEvent::Retrying { error, .. } if *error == last))
        );
    }

    // -- replay ------------------------------------------------------------

    #[tokio::test]
    async fn text_fixture_replays_with_deltas_and_usage() {
        let server = MockServer::start(vec![Reply::sse("responses_text.sse")]).await;
        let h = Harness::new();
        let resp = h.ok(&cfg_for(&server), &[user("hi")]).await;
        assert_eq!(resp.status, ResponseStatus::Completed);
        assert_eq!(resp.model.as_deref(), Some("gpt-5.4-2026-03-05"));
        assert_eq!(resp.usage.input_tokens, 120);
        assert_eq!(resp.usage.cached_tokens, 64);
        assert_eq!(resp.usage.output_tokens, 30);
        assert_eq!(resp.usage.reasoning_tokens, 12);
        assert_eq!(
            h.events(),
            vec![
                StreamEvent::TextDelta("Hello, ".into()),
                StreamEvent::TextDelta("world!".into()),
                StreamEvent::Completed,
            ]
        );
        let digest = AnyProvider::Responses(ResponsesProvider::new(reqwest::Client::new(), None))
            .digest(&resp, true);
        assert_eq!(digest.reply_text, "Hello, world!");
        assert!(digest.tool_calls.is_empty());
    }

    #[tokio::test]
    async fn reasoning_fixture_keeps_encrypted_content_and_wire_strips_ids() {
        let server = MockServer::start(vec![
            Reply::sse("responses_reasoning.sse"),
            Reply::sse("responses_text.sse"),
        ])
        .await;
        let h = Harness::new();
        let cfg = cfg_for(&server);
        let resp = h.ok(&cfg, &[user("hi")]).await;
        let output = resp.output.as_array().unwrap().clone();
        assert_eq!(output[0]["type"], "reasoning");
        assert_eq!(
            output[0]["encrypted_content"],
            "gAAAAAB_synthetic_encrypted_blob=="
        );
        assert_eq!(
            h.events()[..4],
            [
                StreamEvent::ReasoningDelta("Thinking about ".into()),
                StreamEvent::ReasoningDelta("greeting.".into()),
                StreamEvent::ReasoningPartDone,
                StreamEvent::TextDelta("Hi there.".into()),
            ]
        );

        // Replay the transcript: ids are stripped on the wire only.
        let mut items = vec![user("hi")];
        items.extend(output);
        items.push(json!({"id": "fc_9", "type": "function_call", "call_id": "c", "name": "bash", "arguments": "{}"}));
        items.push(json!({"type": "function_call_output", "call_id": "c", "output": "ok"}));
        // A reasoning item with no encrypted payload cannot be replayed.
        items.push(json!({"id": "rs_x", "type": "reasoning", "summary": []}));
        items.push(
            json!({"id": "rs_y", "type": "reasoning", "summary": [], "encrypted_content": ""}),
        );
        let before = items.clone();
        h.ok(&cfg, &items).await;
        assert_eq!(items, before, "transcript items are never mutated");

        let reqs = server.requests();
        let body = reqs[1].json();
        let input = body["input"].as_array().unwrap();
        assert_eq!(
            input.len(),
            5,
            "two empty reasoning items dropped: {input:?}"
        );
        for item in input {
            if ["message", "reasoning", "function_call"]
                .contains(&item["type"].as_str().unwrap_or(""))
            {
                assert!(item.get("id").is_none(), "id left on {item}");
            }
        }
        assert_eq!(
            input[1]["encrypted_content"],
            "gAAAAAB_synthetic_encrypted_blob=="
        );

        assert_eq!(body["prompt_cache_key"], CACHE_KEY);
        assert_eq!(
            reqs[1].header("session_id"),
            Some("01234567-89ab-cdef-0123-456789abcdef")
        );
        assert_eq!(reqs[1].header("authorization"), Some("Bearer sk-test"));
        assert_eq!(body["reasoning"]["effort"], "xhigh");
        assert_eq!(body["store"], false);
        assert_eq!(body["include"], json!(["reasoning.encrypted_content"]));
        assert_eq!(body["stream"], true);
        assert_eq!(body["instructions"], "be brief");
    }

    #[tokio::test]
    async fn extra_headers_are_sent_and_replace_generated_ones() {
        let server = MockServer::start(vec![Reply::sse("responses_text.sse")]).await;
        let h = Harness::new();
        let mut cfg = cfg_for(&server);
        cfg.extra_headers
            .insert("X-Project-Id".into(), "p-1".into());
        cfg.extra_headers
            .insert("authorization".into(), "Custom abc".into());
        h.ok(&cfg, &[user("hi")]).await;
        let req = &server.requests()[0];
        assert_eq!(req.header("x-project-id"), Some("p-1"));
        let auth: Vec<_> = req.headers.get_all("authorization").iter().collect();
        assert_eq!(auth, ["Custom abc"]);
    }

    #[tokio::test]
    async fn an_invalid_extra_header_fails_without_a_request() {
        let server = MockServer::start(vec![Reply::sse("responses_text.sse")]).await;
        let h = Harness::new();
        let mut cfg = cfg_for(&server);
        cfg.extra_headers.insert("x-a".into(), "s3cret\n".into());
        let err = h
            .send(&cfg, &[user("hi")], &[], CancellationToken::new(), None)
            .await
            .result
            .unwrap_err();
        assert!(matches!(err.kind, ModelErrorKind::InvalidConfig { .. }));
        assert!(!err.to_string().contains("s3cret"), "{err}");
        assert_eq!(server.request_count(), 0);
    }

    #[tokio::test]
    async fn cache_key_is_omitted_when_disabled_and_request_extra_wins() {
        let server = MockServer::start(vec![Reply::sse("responses_text.sse")]).await;
        let h = Harness::new();
        let mut cfg = cfg_for(&server);
        cfg.prompt_cache_key = false;
        cfg.request_extra.insert("store".into(), json!(true));
        cfg.request_extra
            .insert("metadata".into(), json!({"k": "v"}));
        h.ok(&cfg, &[user("hi")]).await;
        let req = &server.requests()[0];
        assert!(req.header("session_id").is_none());
        let body = req.json();
        assert!(body.get("prompt_cache_key").is_none());
        assert_eq!(body["store"], true, "request_extra is merged last");
        assert_eq!(body["metadata"], json!({"k": "v"}));
    }

    #[tokio::test]
    async fn path_images_become_input_image_on_the_wire_only() {
        let server = MockServer::start(vec![Reply::sse("responses_text.sse")]).await;
        let h = Harness::new();
        std::fs::write(h.dir.path().join("shot.png"), png()).unwrap();
        let items = vec![
            json!({"type": "message", "role": "user", "content": [
                {"type": "input_text", "text": "look"},
                {"type": "image", "path": "shot.png"}
            ]}),
            json!({"type": "image", "path": "shot.png"}),
            json!({"type": "function_call_output", "call_id": "c", "output": [
                {"type": "image", "path": "shot.png"}
            ]}),
        ];
        let before = items.clone();
        h.ok(&cfg_for(&server), &items).await;
        assert_eq!(items, before, "transcript items are unchanged");

        let body = server.requests()[0].json();
        let input = body["input"].as_array().unwrap();
        assert_eq!(input[0]["content"][1]["type"], "input_image");
        assert!(
            input[0]["content"][1]["image_url"]
                .as_str()
                .unwrap()
                .starts_with("data:image/png;base64,")
        );
        // A bare top-level image is wrapped into a user message.
        assert_eq!(input[1]["role"], "user");
        assert_eq!(input[1]["content"][0]["type"], "input_image");
        assert_eq!(input[2]["output"][0]["type"], "input_image");
        let wire = serde_json::to_string(&body).unwrap();
        assert!(!wire.contains("\"path\""), "path leaked to the wire");
        assert!(!wire.contains("snapshot"));
    }

    // -- incomplete --------------------------------------------------------

    #[tokio::test]
    async fn incomplete_tags_only_unfinished_or_truncated_calls() {
        let server = MockServer::start(vec![Reply::sse("responses_incomplete.sse")]).await;
        let h = Harness::new();
        let resp = h.ok(&cfg_for(&server), &[user("go")]).await;
        assert_eq!(resp.status, ResponseStatus::Incomplete);
        assert_eq!(resp.stop_reason.as_deref(), Some("max_output_tokens"));
        let digest = ResponsesProvider::digest(&resp, true);
        let calls: Vec<_> = digest
            .tool_calls
            .iter()
            .map(|c| (c.call_id.as_str(), c.invalid_reason.as_deref()))
            .collect();
        assert_eq!(
            calls,
            vec![
                ("call_1", None),
                ("call_3", Some(CUT_OFF_REASON)),
                ("call_4", Some(CUT_OFF_REASON)),
            ]
        );
    }

    #[tokio::test]
    async fn incomplete_event_carrying_the_output_array_uses_it() {
        let call = json!({"type": "function_call", "status": "incomplete", "call_id": "c9",
            "name": "bash", "arguments": "{\"command\":\"ca"});
        let done = json!({"type": "function_call", "status": "completed", "call_id": "c8",
            "name": "bash", "arguments": "{}"});
        let data = json!({"type": "response.incomplete", "response": {
            "status": "incomplete", "incomplete_details": {"reason": "max_output_tokens"},
            "output": [done, call]}});
        let sse = format!("event: response.incomplete\ndata: {data}\n\n");
        let server = MockServer::start(vec![Reply::sse_bytes(sse.as_bytes())]).await;
        let resp = Harness::new().ok(&cfg_for(&server), &[user("go")]).await;
        let calls = ResponsesProvider::digest(&resp, true).tool_calls;
        assert_eq!(calls[0].invalid_reason, None);
        assert_eq!(calls[1].invalid_reason.as_deref(), Some(CUT_OFF_REASON));
    }

    #[test]
    fn completed_responses_never_tag_calls_and_digest_drops_reasoning_on_request() {
        let resp = NormalizedResponse {
            output: json!([
                {"type": "reasoning", "encrypted_content": "e", "summary": []},
                {"type": "function_call", "status": "completed", "call_id": "a", "name": "n", "arguments": "{"}
            ]),
            usage: Default::default(),
            model: None,
            status: ResponseStatus::Completed,
            incomplete_details: None,
            refusal: None,
            stop_reason: None,
        };
        let d = ResponsesProvider::digest(&resp, false);
        assert_eq!(d.items.len(), 1);
        assert_eq!(d.tool_calls[0].invalid_reason, None);
    }

    // -- canonical wire ----------------------------------------------------

    fn golden_ctx<'a>(
        cfg: &'a Config,
        meta: &'a Meta,
        tools: &'a [Value],
        items: &'a [Value],
        dir: &'a std::path::Path,
    ) -> SendContext<'a> {
        SendContext {
            cfg,
            meta,
            system_prompt: "sys",
            tools,
            items,
            workdir: dir,
            images_dir: dir,
            trace: None,
            observer: None,
            on_abandoned: None,
            cancel: CancellationToken::new(),
        }
    }

    #[test]
    fn parallel_tool_calls_follows_the_tools_actually_sent() {
        let (meta, dir) = (meta(), std::path::Path::new("."));
        let tool = json!({"type": "function", "name": "t", "parameters": {}});
        let sent = |tools: &[Value], extra: Option<Value>| {
            let mut cfg = Config {
                parallel_tool_calls: false,
                ..Config::default()
            };
            if let Some(extra) = extra {
                cfg.request_extra.insert("tools".into(), extra);
            }
            let body = build_body(&golden_ctx(&cfg, &meta, tools, &[], dir));
            body.get("parallel_tool_calls").cloned()
        };
        let tools = [tool.clone()];
        assert_eq!(sent(&tools, None), Some(json!(false)));
        assert_eq!(sent(&[], Some(json!([tool]))), Some(json!(false)));
        assert_eq!(sent(&[], None), None);
        assert_eq!(sent(&tools, Some(json!([]))), None);
    }

    #[test]
    fn golden_wire_sorts_input_but_not_tools() {
        let cfg = Config {
            model: Some("gpt-5.4".into()),
            reasoning_effort: "max".into(),
            ..Config::default()
        };
        let meta = meta();
        let tools = vec![json!({
            "type": "function", "name": "bash", "description": "run",
            "parameters": {
                "type": "object",
                "properties": {
                    "zeta": {"type": "string", "description": "z"},
                    "alpha": {"type": "integer"}
                },
                "required": ["zeta"]
            },
            "strict": false
        })];
        let items = vec![
            json!({"role": "user", "type": "message", "content": [{"text": "hi", "type": "input_text"}], "x_vendor": {"b": 1, "a": 2}}),
        ];
        let dir = TempDir::new().unwrap();
        let ctx = golden_ctx(&cfg, &meta, &tools, &items, dir.path());
        let wire = serde_json::to_string(&build_body(&ctx)).unwrap();
        let expected = concat!(
            r#"{"model":"gpt-5.4","instructions":"sys","#,
            r#""input":[{"content":[{"text":"hi","type":"input_text"}],"role":"user","type":"message","x_vendor":{"a":2,"b":1}}],"#,
            r#""tools":[{"type":"function","name":"bash","description":"run","parameters":{"type":"object","properties":{"zeta":{"type":"string","description":"z"},"alpha":{"type":"integer"}},"required":["zeta"]},"strict":false}],"#,
            r#""parallel_tool_calls":true,"reasoning":{"effort":"xhigh"},"store":false,"include":["reasoning.encrypted_content"],"stream":true,"#,
            r#""prompt_cache_key":"0123456789abcdef0123456789abcdef"}"#
        );
        assert_eq!(wire, expected);
    }

    // -- non-stream validation ---------------------------------------------

    #[test]
    fn non_stream_validation() {
        let kind = |v: Value| parse_non_stream(v.to_string().as_bytes()).unwrap_err().kind;
        assert!(matches!(
            kind(json!([1])),
            ModelErrorKind::StreamInterrupted { .. }
        ));
        assert!(matches!(
            kind(json!({"error": {"code": "server_error"}, "status": "failed"})),
            ModelErrorKind::StreamFailure { code: Some(c), .. } if c == "server_error"
        ));
        assert!(matches!(
            kind(json!({"status": "in_progress", "output": []})),
            ModelErrorKind::StreamInterrupted { .. }
        ));
        assert!(matches!(
            kind(json!({"status": "completed", "output": {}})),
            ModelErrorKind::StreamInterrupted { .. }
        ));
        assert!(matches!(
            parse_non_stream(b"not json").unwrap_err().kind,
            ModelErrorKind::JsonDecode { .. }
        ));
        assert!(matches!(
            kind(json!({"status": "failed", "error": null, "output": []})),
            ModelErrorKind::StreamFailure { .. }
        ));
        // A null `error` field is how successful replies look.
        let ok = parse_non_stream(
            json!({"status": "incomplete", "error": null, "output": [],
                   "incomplete_details": {"reason": "max_output_tokens"}})
            .to_string()
            .as_bytes(),
        )
        .unwrap();
        assert_eq!(ok.status, ResponseStatus::Incomplete);
    }

    // -- retries against the mock server -------------------------------------

    fn non_stream(cfg: &mut Config) {
        cfg.stream = false;
    }

    fn completed_json() -> Value {
        json!({"status": "completed", "model": "m", "output": [
            {"type": "message", "role": "assistant", "content": [{"type": "output_text", "text": "ok"}]}
        ], "usage": {"input_tokens": 1, "output_tokens": 1}})
    }

    #[tokio::test]
    async fn non_streamed_unfinished_and_error_200_replies_retry() {
        let server = MockServer::start(vec![
            Reply::json(&json!({"status": "in_progress", "output": []})),
            Reply::json(&json!({"error": {"code": "server_error", "message": "boom"}})),
            Reply::json(&completed_json()),
        ])
        .await;
        let mut cfg = cfg_for(&server);
        non_stream(&mut cfg);
        let h = Harness::new();
        let resp = h.ok(&cfg, &[user("hi")]).await;
        assert_eq!(resp.status, ResponseStatus::Completed);
        assert_eq!(server.request_count(), 3);
        assert_eq!(server.requests()[0].json()["stream"], false);
        assert!(
            !h.events().contains(&StreamEvent::Reset),
            "nothing streamed"
        );
    }

    #[tokio::test]
    async fn stream_eof_before_completed_retries_and_emits_reset() {
        let server = MockServer::start(vec![
            Reply::sse("responses_text.sse").eof_after_frames(5),
            Reply::sse("responses_text.sse"),
        ])
        .await;
        let h = Harness::new();
        let resp = h.ok(&cfg_for(&server), &[user("hi")]).await;
        assert_eq!(resp.status, ResponseStatus::Completed);
        assert_eq!(server.request_count(), 2);
        let events = h.events();
        let reset = events
            .iter()
            .position(|e| *e == StreamEvent::Reset)
            .unwrap();
        assert_eq!(events[reset - 1], StreamEvent::TextDelta("world!".into()));
        assert!(matches!(events[reset + 1], StreamEvent::Retrying { .. }));
        assert_eq!(events[reset + 2], StreamEvent::TextDelta("Hello, ".into()));
        assert_eq!(events.last(), Some(&StreamEvent::Completed));
    }

    #[tokio::test]
    async fn dropped_connection_mid_stream_retries() {
        let server = MockServer::start(vec![
            Reply::sse("responses_text.sse").abort_after_frames(5),
            Reply::sse("responses_text.sse"),
        ])
        .await;
        let h = Harness::new();
        h.ok(&cfg_for(&server), &[user("hi")]).await;
        assert_eq!(server.request_count(), 2);
        assert!(h.events().contains(&StreamEvent::Reset));
    }

    #[tokio::test]
    async fn response_failed_retries_as_a_stream_failure() {
        let server = MockServer::start(vec![
            Reply::sse("responses_failed.sse"),
            Reply::sse("responses_text.sse"),
        ])
        .await;
        let h = Harness::new();
        h.ok(&cfg_for(&server), &[user("hi")]).await;
        assert_eq!(server.request_count(), 2);
    }

    #[tokio::test]
    async fn fatal_stream_failure_does_not_retry() {
        let events = "event: error\ndata: {\"type\":\"error\",\"code\":\"invalid_prompt\",\"message\":\"bad\"}\n\n";
        let server = MockServer::start(vec![Reply::sse_bytes(events.as_bytes())]).await;
        let h = Harness::new();
        let err = h
            .send(
                &cfg_for(&server),
                &[user("hi")],
                &[],
                CancellationToken::new(),
                None,
            )
            .await
            .result
            .unwrap_err();
        assert!(matches!(err.kind, ModelErrorKind::StreamFailure { .. }));
        assert_eq!(server.request_count(), 1);
    }

    #[tokio::test]
    async fn request_and_stream_caps_are_independent_end_to_end() {
        // Pre-stream 503s: only the request cap (1) applies.
        let server = MockServer::start(vec![Reply::status(503, "down")]).await;
        let mut cfg = cfg_for(&server);
        cfg.request_max_retries = 1;
        cfg.stream_max_retries = 3;
        let h = Harness::new();
        let out = h
            .send(&cfg, &[user("hi")], &[], CancellationToken::new(), None)
            .await;
        assert!(matches!(
            out.result.unwrap_err().kind,
            ModelErrorKind::HttpStatus { status: 503, .. }
        ));
        assert_eq!(server.request_count(), 2);

        // Mid-stream EOFs: only the stream cap (1) applies, never 2 x 4.
        let server =
            MockServer::start(vec![Reply::sse("responses_text.sse").eof_after_frames(3)]).await;
        let mut cfg = cfg_for(&server);
        cfg.request_max_retries = 4;
        cfg.stream_max_retries = 1;
        let out = h
            .send(&cfg, &[user("hi")], &[], CancellationToken::new(), None)
            .await;
        assert!(matches!(
            out.result.unwrap_err().kind,
            ModelErrorKind::StreamInterrupted { .. }
        ));
        assert_eq!(server.request_count(), 2);
    }

    #[tokio::test]
    async fn retry_after_over_600s_fails_fast() {
        let server =
            MockServer::start(vec![Reply::status(429, "slow down").retry_after("601")]).await;
        let h = Harness::new();
        let start = Instant::now();
        let out = h
            .send(
                &cfg_for(&server),
                &[user("hi")],
                &[],
                CancellationToken::new(),
                None,
            )
            .await;
        assert!(matches!(
            out.result.unwrap_err().kind,
            ModelErrorKind::HttpStatus { status: 429, retry_after: Some(d), .. } if d == Duration::from_secs(601)
        ));
        assert_eq!(server.request_count(), 1);
        assert!(start.elapsed() < Duration::from_secs(2));
        assert_eq!(out.retry_sleep, Duration::ZERO);
    }

    #[tokio::test]
    async fn retry_budget_bounds_total_retry_sleep() {
        let server = MockServer::start(vec![Reply::status(503, "down")]).await;
        let mut cfg = cfg_for(&server);
        cfg.request_max_retries = 100;
        cfg.retry_budget_s = Some(0.7);
        let h = Harness::new();
        let start = Instant::now();
        let out = h
            .send(&cfg, &[user("hi")], &[], CancellationToken::new(), None)
            .await;
        assert!(out.result.is_err());
        assert!(
            out.retry_sleep <= Duration::from_millis(900),
            "slept {:?}",
            out.retry_sleep
        );
        assert!(server.request_count() < 100);
        assert!(start.elapsed() < Duration::from_secs(4));
    }

    /// Cancel once the server has seen the request (plus `settle`), and return
    /// how long the call took to come back after the cancel.
    async fn cancel_latency(server: &MockServer, settle: Duration) -> (Duration, bool) {
        let cancel = CancellationToken::new();
        let h = Harness::new();
        let cfg = cfg_for(server);
        let items = [user("hi")];
        let call = h.send(&cfg, &items, &[], cancel.clone(), None);
        let driver = async {
            // Client setup (loading native roots) is not part of the latency.
            while server.request_count() == 0 {
                tokio::time::sleep(Duration::from_millis(5)).await;
            }
            tokio::time::sleep(settle).await;
            let at = Instant::now();
            cancel.cancel();
            at
        };
        let (out, cancelled_at) = tokio::time::timeout(Duration::from_secs(10), async {
            tokio::join!(call, driver)
        })
        .await
        .expect("call never returned");
        (
            cancelled_at.elapsed(),
            out.result.unwrap_err().is_cancelled(),
        )
    }

    #[tokio::test]
    async fn cancelling_a_stalled_stream_returns_in_under_200ms() {
        // Headers and the first frames arrive, then the server stalls.
        let server =
            MockServer::start(vec![Reply::sse("responses_text.sse").hang_after_frames(3)]).await;
        let (latency, cancelled) = cancel_latency(&server, Duration::from_millis(300)).await;
        assert!(cancelled);
        assert!(latency < Duration::from_millis(200), "took {latency:?}");
    }

    #[tokio::test]
    async fn cancelling_before_response_headers_returns_in_under_200ms() {
        let server = MockServer::start(vec![
            Reply::sse("responses_text.sse").delay(Duration::from_secs(30)),
        ])
        .await;
        let (latency, cancelled) = cancel_latency(&server, Duration::from_millis(100)).await;
        assert!(cancelled);
        assert!(latency < Duration::from_millis(200), "took {latency:?}");
    }

    #[tokio::test]
    async fn http_error_body_and_retry_after_header_are_surfaced() {
        let server = MockServer::start(vec![Reply::status(
            400,
            r#"{"error":{"message":"bad input"}}"#,
        )])
        .await;
        let h = Harness::new();
        let err = h
            .send(
                &cfg_for(&server),
                &[user("hi")],
                &[],
                CancellationToken::new(),
                None,
            )
            .await
            .result
            .unwrap_err();
        assert!(err.to_string().contains("bad input"), "{err}");
        assert_eq!(server.request_count(), 1);
    }

    #[tokio::test]
    async fn effort_off_maps_to_none_on_the_wire() {
        let server = MockServer::start(vec![Reply::sse("responses_text.sse")]).await;
        let mut cfg = cfg_for(&server);
        cfg.reasoning_effort = "off".into();
        Harness::new().ok(&cfg, &[user("hi")]).await;
        assert_eq!(server.requests()[0].json()["reasoning"]["effort"], "none");
    }

    #[tokio::test]
    async fn failed_error_body_read_keeps_status_and_retry_after() {
        // 429 with Retry-After: 601, then the body read resets.
        let server = MockServer::start(vec![
            Reply::status(429, "slow down")
                .retry_after("601")
                .abort_after_frames(0),
        ])
        .await;
        let out = Harness::new()
            .send(
                &cfg_for(&server),
                &[user("hi")],
                &[],
                CancellationToken::new(),
                None,
            )
            .await;
        assert!(matches!(
            out.result.unwrap_err().kind,
            ModelErrorKind::HttpStatus { status: 429, retry_after: Some(d), .. } if d == Duration::from_secs(601)
        ));
        assert_eq!(server.request_count(), 1);

        // A stalled 400 body stays a non-retryable 400.
        let server = MockServer::start(vec![Reply::status(400, "bad").hang_after_frames(0)]).await;
        let mut cfg = cfg_for(&server);
        cfg.stream_idle_timeout_ms = 200;
        let err = Harness::new()
            .send(&cfg, &[user("hi")], &[], CancellationToken::new(), None)
            .await
            .result
            .unwrap_err();
        assert!(matches!(
            err.kind,
            ModelErrorKind::HttpStatus { status: 400, .. }
        ));
        assert_eq!(server.request_count(), 1);
    }

    #[tokio::test]
    async fn header_timeout_uses_the_request_retry_cap() {
        let server = MockServer::start(vec![
            Reply::sse("responses_text.sse").delay(Duration::from_millis(600)),
        ])
        .await;
        let mut cfg = cfg_for(&server);
        cfg.stream_idle_timeout_ms = 100;
        cfg.request_max_retries = 1;
        cfg.stream_max_retries = 5;
        let err = Harness::new()
            .send(&cfg, &[user("hi")], &[], CancellationToken::new(), None)
            .await
            .result
            .unwrap_err();
        assert!(matches!(err.kind, ModelErrorKind::Connection { .. }));
        assert_eq!(server.request_count(), 2);
    }

    #[tokio::test]
    async fn request_extra_stream_override_drives_accept_and_decoder() {
        // cfg.stream = true, but request_extra turns it off.
        let server = MockServer::start(vec![Reply::json(&completed_json())]).await;
        let mut cfg = cfg_for(&server);
        cfg.request_extra.insert("stream".into(), json!(false));
        let resp = Harness::new().ok(&cfg, &[user("hi")]).await;
        assert_eq!(resp.status, ResponseStatus::Completed);
        let req = &server.requests()[0];
        assert_eq!(req.json()["stream"], false);
        assert_eq!(req.header("accept"), Some("application/json"));

        // cfg.stream = false, but request_extra turns it on.
        let server = MockServer::start(vec![Reply::sse("responses_text.sse")]).await;
        let mut cfg = cfg_for(&server);
        non_stream(&mut cfg);
        cfg.request_extra.insert("stream".into(), json!(true));
        let resp = Harness::new().ok(&cfg, &[user("hi")]).await;
        assert_eq!(resp.status, ResponseStatus::Completed);
        let req = &server.requests()[0];
        assert_eq!(req.json()["stream"], true);
        assert_eq!(req.header("accept"), Some("text/event-stream"));
    }

    #[tokio::test]
    async fn response_content_type_selects_the_decoder() {
        // Streaming requested, JSON returned.
        let server = MockServer::start(vec![Reply::json(&completed_json())]).await;
        let resp = Harness::new().ok(&cfg_for(&server), &[user("hi")]).await;
        assert_eq!(resp.status, ResponseStatus::Completed);

        // Non-streaming requested, SSE returned.
        let server = MockServer::start(vec![Reply::sse("responses_text.sse")]).await;
        let mut cfg = cfg_for(&server);
        non_stream(&mut cfg);
        let resp = Harness::new().ok(&cfg, &[user("hi")]).await;
        assert_eq!(resp.status, ResponseStatus::Completed);
    }

    #[tokio::test]
    async fn cancelled_before_send_skips_request_prep() {
        let server = MockServer::start(vec![Reply::sse("responses_text.sse")]).await;
        let h = Harness::new();
        std::fs::write(h.dir.path().join("shot.png"), png()).unwrap();
        let items = vec![json!({"type": "image", "path": "shot.png"})];
        let cancel = CancellationToken::new();
        cancel.cancel();
        let out = h.send(&cfg_for(&server), &items, &[], cancel, None).await;
        assert!(matches!(
            out.result.unwrap_err().kind,
            ModelErrorKind::Cancelled
        ));
        assert_eq!(server.request_count(), 0);
        assert!(
            !h.dir.path().join("images").exists(),
            "image prep must not run"
        );
    }

    #[tokio::test]
    async fn final_wire_body_is_recorded_in_the_trace() {
        let server = MockServer::start(vec![Reply::sse("responses_text.sse")]).await;
        let h = Harness::new();
        let trace_dir = h.dir.path().join("trace");
        let mut trace = CallTrace::open(&trace_dir).unwrap();
        h.send(
            &cfg_for(&server),
            &[user("hi")],
            &[],
            CancellationToken::new(),
            Some(&mut trace),
        )
        .await
        .result
        .unwrap();
        let reader = TraceReader::open(&trace_dir).unwrap();
        assert_eq!(reader.len(), 1);
        assert_eq!(reader.body(0).unwrap(), server.requests()[0].body);
    }

    // -- proptests -----------------------------------------------------------

    fn key_strategy() -> impl Strategy<Value = String> {
        prop::sample::select(vec![
            "a", "b", "c", "type", "role", "x_vendor", "id", "content", "Zed", "_u",
        ])
        .prop_map(str::to_string)
    }

    fn json_strategy() -> impl Strategy<Value = Value> {
        let leaf = prop_oneof![
            Just(Value::Null),
            any::<bool>().prop_map(Value::Bool),
            any::<i32>().prop_map(|n| json!(n)),
            "[a-z ]{0,6}".prop_map(Value::String),
        ];
        leaf.prop_recursive(4, 32, 4, |inner| {
            prop_oneof![
                prop::collection::vec(inner.clone(), 0..4).prop_map(Value::Array),
                prop::collection::vec((key_strategy(), inner), 0..5)
                    .prop_map(|kv| Value::Object(kv.into_iter().collect())),
            ]
        })
    }

    /// Rebuild every object with its keys rotated and reversed.
    fn permute(v: &Value, seed: usize) -> Value {
        match v {
            Value::Object(m) => {
                let mut entries: Vec<_> = m.iter().collect();
                if !entries.is_empty() {
                    let n = entries.len();
                    entries.rotate_left(seed % n);
                }
                if seed % 2 == 1 {
                    entries.reverse();
                }
                Value::Object(
                    entries
                        .into_iter()
                        .map(|(k, v)| (k.clone(), permute(v, seed + 1)))
                        .collect(),
                )
            }
            Value::Array(a) => Value::Array(a.iter().map(|v| permute(v, seed + 1)).collect()),
            other => other.clone(),
        }
    }

    fn call_item_strategy() -> impl Strategy<Value = Value> {
        let id = 0u8..4;
        prop_oneof![
            id.clone().prop_map(|i| json!({"type": "function_call", "call_id": format!("c{i}"), "name": "n", "arguments": "{}"})),
            id.prop_map(|i| json!({"type": "function_call_output", "call_id": format!("c{i}"), "output": "o"})),
            Just(json!({"type": "message", "role": "user", "content": []})),
            Just(json!({"type": "reasoning", "summary": [], "encrypted_content": "e"})),
        ]
    }

    proptest! {
        #[test]
        fn canonicalize_is_idempotent_permutation_invariant_and_lossless(
            v in json_strategy(), seed in 0usize..8,
        ) {
            let once = canonicalize_json(&v);
            prop_assert_eq!(serde_json::to_string(&canonicalize_json(&once)).unwrap(),
                            serde_json::to_string(&once).unwrap());
            let permuted = canonicalize_json(&permute(&v, seed));
            prop_assert_eq!(serde_json::to_string(&permuted).unwrap(),
                            serde_json::to_string(&once).unwrap());
            // Nothing dropped or changed (object equality ignores key order).
            prop_assert_eq!(&once, &v);
        }

        #[test]
        fn canonicalize_keeps_unknown_vendor_fields(
            mut v in json_strategy(), name in "[a-z]{3,8}_vendor", n in any::<i32>(),
        ) {
            if let Value::Object(m) = &mut v {
                m.insert(name.clone(), json!({"z": n, "a": [n]}));
                let out = canonicalize_json(&v);
                prop_assert_eq!(&out[name.as_str()], &json!({"z": n, "a": [n]}));
                let keys: Vec<_> = out.as_object().unwrap().keys().cloned().collect();
                let mut sorted = keys.clone();
                sorted.sort();
                prop_assert_eq!(keys, sorted);
            }
        }

        #[test]
        fn pair_calls_closes_every_call_in_order_and_is_idempotent(
            items in prop::collection::vec(call_item_strategy(), 0..14),
        ) {
            let paired = ResponsesProvider::pair_calls(&items);
            prop_assert!(open_calls(&paired).is_empty());
            // The original items survive as an in-order subsequence.
            let mut rest = paired.iter();
            for item in &items {
                prop_assert!(rest.any(|p| p == item), "lost or reordered {item}");
            }
            prop_assert_eq!(ResponsesProvider::pair_calls(&paired), paired);
        }
    }

    #[test]
    fn pair_calls_places_outputs_after_the_run() {
        let items = vec![
            user("a"),
            call("1"),
            call("2"),
            out("1"),
            user("b"),
            call("3"),
        ];
        let paired = ResponsesProvider::pair_calls(&items);
        let ids: Vec<_> = paired
            .iter()
            .map(|i| {
                format!(
                    "{}:{}",
                    i["type"].as_str().unwrap(),
                    i["call_id"].as_str().unwrap_or("")
                )
            })
            .collect();
        assert_eq!(
            ids,
            [
                "message:",
                "function_call:1",
                "function_call:2",
                "function_call_output:1",
                "function_call_output:2",
                "message:",
                "function_call:3",
                "function_call_output:3"
            ]
        );
    }

    fn call(id: &str) -> Value {
        json!({"type": "function_call", "call_id": id, "name": "n", "arguments": "{}"})
    }

    fn out(id: &str) -> Value {
        json!({"type": "function_call_output", "call_id": id, "output": "o"})
    }

    fn reasoning() -> Value {
        json!({"type": "reasoning", "summary": [], "encrypted_content": "e"})
    }

    fn kinds(items: &[Value]) -> Vec<String> {
        items
            .iter()
            .map(|i| {
                format!(
                    "{}:{}",
                    i["type"].as_str().unwrap(),
                    i["call_id"].as_str().unwrap_or("")
                )
            })
            .collect()
    }

    #[test]
    fn interleaved_calls_match_outputs_across_runs() {
        let items = vec![call("A"), reasoning(), call("B"), out("A"), out("B")];
        assert!(open_calls(&items).is_empty());
        assert_eq!(ResponsesProvider::pair_calls(&items), items);
    }

    #[test]
    fn orphaned_earlier_output_does_not_mask_later_call() {
        let items = vec![out("A"), call("A")];
        assert_eq!(open_calls(&items), ["A"]);
        let paired = ResponsesProvider::pair_calls(&items);
        assert_eq!(
            kinds(&paired),
            [
                "function_call_output:A",
                "function_call:A",
                "function_call_output:A"
            ]
        );
        assert!(open_calls(&paired).is_empty());
    }

    #[test]
    fn missing_output_in_interleaved_transcript_lands_after_its_run() {
        let items = vec![call("A"), reasoning(), call("B"), out("B")];
        let paired = ResponsesProvider::pair_calls(&items);
        assert_eq!(
            kinds(&paired),
            [
                "function_call:A",
                "function_call_output:A",
                "reasoning:",
                "function_call:B",
                "function_call_output:B"
            ]
        );
    }

    #[test]
    fn repeated_call_ids_get_one_placeholder_per_run() {
        let same_run = vec![call("A"), call("A")];
        assert_eq!(kinds(&ResponsesProvider::pair_calls(&same_run)).len(), 3);
        let across_runs = vec![call("A"), user("x"), call("A")];
        let paired = ResponsesProvider::pair_calls(&across_runs);
        assert_eq!(
            kinds(&paired),
            [
                "function_call:A",
                "function_call_output:A",
                "message:",
                "function_call:A",
                "function_call_output:A"
            ]
        );
        assert_eq!(ResponsesProvider::pair_calls(&paired), paired);
    }

    proptest! {
        #[test]
        fn open_calls_are_exactly_calls_without_a_later_output(
            items in prop::collection::vec(call_item_strategy(), 0..14),
        ) {
            // One entry per unanswered call, except a repeat of an id that is
            // already unanswered earlier in the same contiguous run.
            let is_call_item = |v: &Value| {
                v["type"] == "function_call" || v["type"] == "function_call_output"
            };
            let unanswered = |i: usize| {
                items[i]["type"] == "function_call"
                    && !items[i + 1..].iter().any(|o| {
                        o["type"] == "function_call_output" && o["call_id"] == items[i]["call_id"]
                    })
            };
            let mut expected: Vec<String> = Vec::new();
            for i in 0..items.len() {
                if !unanswered(i) {
                    continue;
                }
                let run_start = items[..i]
                    .iter()
                    .rposition(|v| !is_call_item(v))
                    .map_or(0, |p| p + 1);
                let repeat = (run_start..i)
                    .any(|j| unanswered(j) && items[j]["call_id"] == items[i]["call_id"]);
                if !repeat {
                    expected.push(items[i]["call_id"].as_str().unwrap().to_string());
                }
            }
            prop_assert_eq!(open_calls(&items), expected);
        }
    }
}
