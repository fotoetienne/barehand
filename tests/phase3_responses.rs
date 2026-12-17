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
        assert_eq!(*events.lock().unwrap(), vec![StreamEvent::Reset]);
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
    fn connection_error_message_redacts_url() {
        // A closed port with a credential in the query string.
        let rt = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .unwrap();
        let l = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let port = l.local_addr().unwrap().port();
        drop(l);
        let base = format!("http://127.0.0.1:{port}/");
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
        let l = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let port = l.local_addr().unwrap().port();
        drop(l);
        let base = format!("http://127.0.0.1:{port}/");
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
