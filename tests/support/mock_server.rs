//! A small `axum` server that replays fixture files as a Responses endpoint.
//!
//! Replies are scripted per request in order; the last one repeats. It records
//! every request and can inject status codes, `Retry-After`, mid-stream drops,
//! and delays.

#![allow(dead_code)]

use std::collections::VecDeque;
use std::net::SocketAddr;
use std::path::PathBuf;
use std::sync::{Arc, Mutex};
use std::time::Duration;

use axum::Router;
use axum::body::{Body, Bytes};
use axum::extract::State;
use axum::http::{HeaderMap, HeaderName, HeaderValue, StatusCode};
use axum::response::Response;
use axum::routing::post;
use futures_util::stream::{self, StreamExt};
use tokio::sync::Notify;

pub fn fixture(name: &str) -> Vec<u8> {
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures")
        .join(name);
    std::fs::read(&path).unwrap_or_else(|e| panic!("read {}: {e}", path.display()))
}

/// How a reply's body ends.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum End {
    /// Finish cleanly.
    Clean,
    /// Reset the connection mid-body.
    Abort,
    /// Never finish (for cancellation tests).
    Hang,
}

#[derive(Clone, Debug)]
pub struct Reply {
    status: u16,
    headers: Vec<(String, String)>,
    content_type: &'static str,
    body: Vec<u8>,
    /// Keep only this many leading SSE frames (blank-line separated).
    frames: Option<usize>,
    end: End,
    /// Sleep before sending anything.
    delay: Duration,
    /// Wait for this before sending anything.
    gate: Option<Arc<Notify>>,
}

impl Reply {
    fn base(status: u16, content_type: &'static str, body: Vec<u8>) -> Self {
        Self {
            status,
            headers: Vec::new(),
            content_type,
            body,
            frames: None,
            end: End::Clean,
            delay: Duration::ZERO,
            gate: None,
        }
    }

    /// Replay an SSE fixture file with HTTP 200.
    pub fn sse(fixture_name: &str) -> Self {
        Self::base(200, "text/event-stream", fixture(fixture_name))
    }

    /// Replay raw SSE bytes with HTTP 200.
    pub fn sse_bytes(bytes: &[u8]) -> Self {
        Self::base(200, "text/event-stream", bytes.to_vec())
    }

    /// An HTTP 200 JSON reply.
    pub fn json(value: &serde_json::Value) -> Self {
        Self::base(200, "application/json", serde_json::to_vec(value).unwrap())
    }

    /// An error status with a plain-text body.
    pub fn status(code: u16, body: &str) -> Self {
        Self::base(code, "text/plain", body.as_bytes().to_vec())
    }

    pub fn header(mut self, name: &str, value: &str) -> Self {
        self.headers.push((name.into(), value.into()));
        self
    }

    pub fn retry_after(self, value: &str) -> Self {
        self.header("retry-after", value)
    }

    /// Send only the first `n` frames, then end the body cleanly (EOF).
    pub fn eof_after_frames(mut self, n: usize) -> Self {
        self.frames = Some(n);
        self
    }

    /// Send the first `n` frames, then reset the connection.
    pub fn abort_after_frames(mut self, n: usize) -> Self {
        self.frames = Some(n);
        self.end = End::Abort;
        self
    }

    /// Send the first `n` frames, then stall forever.
    pub fn hang_after_frames(mut self, n: usize) -> Self {
        self.frames = Some(n);
        self.end = End::Hang;
        self
    }

    pub fn delay(mut self, d: Duration) -> Self {
        self.delay = d;
        self
    }

    /// Send nothing until the test calls `gate.notify_one()`.
    pub fn hold(mut self, gate: &Arc<Notify>) -> Self {
        self.gate = Some(gate.clone());
        self
    }
}

/// One request the server saw.
#[derive(Clone, Debug)]
pub struct Recorded {
    pub headers: HeaderMap,
    pub body: Vec<u8>,
}

impl Recorded {
    pub fn json(&self) -> serde_json::Value {
        serde_json::from_slice(&self.body).expect("request body is JSON")
    }

    pub fn header(&self, name: &str) -> Option<&str> {
        self.headers.get(name).and_then(|v| v.to_str().ok())
    }
}

#[derive(Default)]
struct Shared {
    script: Mutex<VecDeque<Reply>>,
    last: Mutex<Option<Reply>>,
    requests: Mutex<Vec<Recorded>>,
}

pub struct MockServer {
    addr: SocketAddr,
    shared: Arc<Shared>,
    task: tokio::task::JoinHandle<()>,
}

impl MockServer {
    /// Start on an ephemeral loopback port; replies are consumed in order.
    pub async fn start(replies: Vec<Reply>) -> Self {
        let shared = Arc::new(Shared {
            script: Mutex::new(replies.into()),
            ..Shared::default()
        });
        let app = Router::new()
            .route("/v1/responses", post(handle))
            .route("/v1/messages", post(handle))
            .route("/v1/chat/completions", post(handle))
            .with_state(shared.clone());
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let task = tokio::spawn(async move {
            axum::serve(listener, app).await.unwrap();
        });
        Self { addr, shared, task }
    }

    /// `api_base` to put in the config (the provider appends `/responses`).
    pub fn api_base(&self) -> String {
        format!("http://{}/v1", self.addr)
    }

    /// Bare server root, for an Anthropic `api_base` (the provider appends `/v1/messages`).
    pub fn root(&self) -> String {
        format!("http://{}", self.addr)
    }

    pub fn requests(&self) -> Vec<Recorded> {
        self.shared.requests.lock().unwrap().clone()
    }

    pub fn request_count(&self) -> usize {
        self.shared.requests.lock().unwrap().len()
    }
}

impl Drop for MockServer {
    fn drop(&mut self) {
        self.task.abort();
    }
}

async fn handle(State(shared): State<Arc<Shared>>, headers: HeaderMap, body: Bytes) -> Response {
    let reply = {
        // Recorded under the script lock: once a test sees request n, reply n is taken, so a
        // later request cannot get it.
        let mut script = shared.script.lock().unwrap();
        let mut last = shared.last.lock().unwrap();
        shared.requests.lock().unwrap().push(Recorded {
            headers,
            body: body.to_vec(),
        });
        if let Some(next) = script.pop_front() {
            *last = Some(next);
        }
        last.clone().expect("mock server has no scripted replies")
    };
    if !reply.delay.is_zero() {
        tokio::time::sleep(reply.delay).await;
    }
    if let Some(gate) = &reply.gate {
        gate.notified().await;
    }
    let mut body = reply.body.clone();
    if let Some(n) = reply.frames {
        body = first_frames(&body, n);
    }
    let mut chunks: Vec<Result<Bytes, std::io::Error>> = Vec::new();
    // Small chunks, so a drop lands between network reads.
    for piece in body.chunks(256) {
        chunks.push(Ok(Bytes::copy_from_slice(piece)));
    }
    let head = stream::iter(chunks);
    let body = match reply.end {
        End::Clean => Body::from_stream(head),
        End::Abort => Body::from_stream(head.chain(stream::once(async {
            tokio::time::sleep(Duration::from_millis(20)).await;
            Err(std::io::Error::other("injected drop"))
        }))),
        End::Hang => Body::from_stream(head.chain(stream::pending())),
    };
    let mut resp = Response::new(body);
    *resp.status_mut() = StatusCode::from_u16(reply.status).unwrap();
    resp.headers_mut()
        .insert("content-type", HeaderValue::from_static(reply.content_type));
    for (k, v) in &reply.headers {
        resp.headers_mut().insert(
            HeaderName::from_bytes(k.as_bytes()).unwrap(),
            HeaderValue::from_str(v).unwrap(),
        );
    }
    resp
}

/// The first `n` blank-line-terminated frames of an SSE body.
fn first_frames(body: &[u8], n: usize) -> Vec<u8> {
    let text = String::from_utf8_lossy(body);
    let mut out = String::new();
    for frame in text.split_inclusive("\n\n").take(n) {
        out.push_str(frame);
    }
    out.into_bytes()
}
