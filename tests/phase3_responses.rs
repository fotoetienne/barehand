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
