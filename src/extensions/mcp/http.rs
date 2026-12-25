//! A server at a URL, over the streamable HTTP transport: each message is a POST, whose answer is
//! JSON or a stream of events.

use std::time::Duration;

use base64::Engine as _;
use reqwest::header::{ACCEPT, CONTENT_TYPE, HeaderMap, HeaderName, HeaderValue};
use reqwest::{Client, Response, StatusCode, Url};
use serde_json::{Value, json};
use tokio_util::sync::CancellationToken;

use super::MAX_MESSAGE_BYTES;
use super::client::{Failure, Incoming, MODERN, reply};
use crate::config::redact_url;
use crate::providers::client::build_client;
use crate::providers::sse::{SseError, SseReader};

const PROTOCOL_VERSION: HeaderName = HeaderName::from_static("mcp-protocol-version");
const SESSION_ID: HeaderName = HeaderName::from_static("mcp-session-id");
const METHOD: HeaderName = HeaderName::from_static("mcp-method");
const NAME: HeaderName = HeaderName::from_static("mcp-name");

const LAST_EVENT_ID: HeaderName = HeaderName::from_static("last-event-id");

/// How long to wait before a stream is resumed, if the server does not say.
const RESUME_AFTER: Duration = Duration::from_secs(1);

/// The shortest such time, whatever the server says.
const MIN_RESUME_AFTER: Duration = Duration::from_millis(100);

/// How long the server may take to hear that the session is over.
const END_LIMIT: Duration = Duration::from_secs(2);

pub(super) struct Http {
    client: Client,
    url: Url,
    /// Those of the user.
    headers: HeaderMap,
    /// What a server for an earlier version calls the session.
    session: Option<HeaderValue>,
    timeout: Duration,
}

impl Http {
    pub(super) fn new(url: Url, headers: HeaderMap, timeout: Duration) -> Result<Self, String> {
        let client = build_client(url.as_str())
            .map_err(|e| format!("cannot set up HTTP: {}", e.without_url()))?;
        Ok(Self {
            client,
            url,
            headers,
            session: None,
            timeout,
        })
    }

    /// The headers of a message to a server that speaks `version`, if that is known.
    fn headers(&self, version: Option<&'static str>) -> HeaderMap {
        let mut headers = self.headers.clone();
        if let Some(version) = version {
            headers.insert(PROTOCOL_VERSION, HeaderValue::from_static(version));
        }
        if let Some(session) = &self.session {
            headers.insert(SESSION_ID, session.clone());
        }
        headers
    }

    async fn post(&self, mut headers: HeaderMap, message: &Value) -> Result<Response, Failure> {
        const BOTH: HeaderValue = HeaderValue::from_static("application/json, text/event-stream");
        headers.insert(ACCEPT, BOTH);
        headers.insert(CONTENT_TYPE, HeaderValue::from_static("application/json"));
        let request = self.client.post(self.url.clone()).headers(headers);
        let sent = request.body(message.to_string()).send().await;
        sent.map_err(|e| match e.is_connect() {
            true => Failure::Unreachable(format!("cannot be reached: {}", cause(e))),
            false => lost(e),
        })
    }

    /// Sends the request `message`, called `id`, with the additional headers `more`, and waits for
    /// the result.
    pub(super) async fn request(
        &mut self,
        version: Option<&'static str>,
        id: u64,
        message: &Value,
        more: &HeaderMap,
    ) -> Result<Value, Failure> {
        let mut headers = self.headers(version);
        if version == Some(MODERN) {
            for (header, value) in [
                (METHOD, &message["method"]),
                (NAME, &message["params"]["name"]),
            ] {
                if let Some(value) = value.as_str() {
                    headers.insert(header, header_value(value));
                }
            }
        }
        headers.extend(more.clone());
        let response = self.post(headers, message).await?;
        if !response.status().is_success() {
            return Err(error(response).await);
        }
        // Only in the answer to `initialize`.
        if version.is_none()
            && let Some(session) = response.headers().get(SESSION_ID)
        {
            let mut session = session.clone();
            session.set_sensitive(true);
            self.session = Some(session);
        }
        match content_type(&response).as_str() {
            "application/json" => {
                let mut messages = Incoming::parse(&read(response).await?)?;
                messages.retain(|message| answers(message, id));
                match messages.pop() {
                    Some(Incoming::Answer { outcome, .. }) => outcome,
                    _ => Err(no_answer()),
                }
            }
            EVENTS => self.follow(version, id, response).await,
            "" => Err(no_answer()),
            other => Err(Failure::Unusable(format!(
                "answered with {other:?} instead of JSON"
            ))),
        }
    }

    /// Reads the stream of events in `response` up to the answer to the request `id`. If the stream
    /// ends before that, goes on with the rest of it in a new one, if the server can do that.
    async fn follow(
        &self,
        version: Option<&'static str>,
        id: u64,
        mut response: Response,
    ) -> Result<Value, Failure> {
        let mut last_event = None;
        // The caller has a limit for all of it.
        loop {
            let stream = response.bytes_stream();
            let mut events = SseReader::new(stream, self.timeout, CancellationToken::new())
                .max_line(MAX_MESSAGE_BYTES);
            let end = loop {
                let event = match events.next_frame().await {
                    Ok(Some(event)) => event,
                    Ok(None) => break no_answer(),
                    Err(SseError::Stream(e)) => break lost(e),
                    Err(SseError::LineTooLong(_)) => return Err(too_long()),
                    Err(SseError::IdleTimeout(_) | SseError::Cancelled) => {
                        return Err(Failure::Timeout);
                    }
                };
                // Without data it only gives the event an id.
                if event.data.trim().is_empty() || event.event.is_some_and(|e| e != "message") {
                    continue;
                }
                for message in Incoming::parse(event.data.as_bytes())? {
                    if answers(&message, id)
                        && let Incoming::Answer { outcome, .. } = message
                    {
                        return outcome;
                    }
                    if let Incoming::Request { id, method } = message {
                        // If this fails, the server does not get on with the request either.
                        let _ = self.post(self.headers(version), &reply(&id, &method)).await;
                    }
                }
            };
            last_event = events.last_event_id().map(str::to_string).or(last_event);
            let Some(last_event) = &last_event else {
                return Err(end);
            };
            let wait = events.retry().unwrap_or(RESUME_AFTER);
            tokio::time::sleep(wait.max(MIN_RESUME_AFTER)).await;
            response = self.resume(version, last_event).await.ok_or(end)?;
        }
    }

    /// The events of a stream after `last_event`. `None` if the server does not have them, which
    /// is always so without a handshake.
    async fn resume(&self, version: Option<&'static str>, last_event: &str) -> Option<Response> {
        if version == Some(MODERN) {
            return None;
        }
        let mut headers = self.headers(version);
        headers.insert(ACCEPT, HeaderValue::from_static(EVENTS));
        let last_event = HeaderValue::from_bytes(last_event.as_bytes()).ok()?;
        headers.insert(LAST_EVENT_ID, last_event);
        let request = self.client.get(self.url.clone()).headers(headers);
        let response = request.send().await.ok()?;
        (response.status().is_success() && content_type(&response) == EVENTS).then_some(response)
    }

    /// Sends a message that has no answer.
    pub(super) async fn notify(&self, version: &'static str, message: &Value) {
        let _ = self.post(self.headers(Some(version)), message).await;
    }

    /// Tells a server with a session that it is over, also if the handshake was not completed, and
    /// that the request `unanswered` is not needed any more. For any other server, closing the
    /// connection says so.
    pub(super) async fn end(&self, version: Option<&'static str>, unanswered: Option<u64>) {
        let farewell = async {
            if let Some(id) = unanswered
                && let Some(version) = version.filter(|v| *v != MODERN)
            {
                let cancelled = json!({"jsonrpc": "2.0", "method": "notifications/cancelled",
                    "params": {"requestId": id}});
                self.notify(version, &cancelled).await;
            }
            if self.session.is_some() {
                let request = self.client.delete(self.url.clone());
                let _ = request.headers(self.headers(version)).send().await;
            }
        };
        let _ = tokio::time::timeout(END_LIMIT, farewell).await;
    }
}

const EVENTS: &str = "text/event-stream";

/// The type of the body, without parameters.
fn content_type(response: &Response) -> String {
    let kind = response.headers().get(CONTENT_TYPE);
    let kind = kind.and_then(|v| v.to_str().ok()).unwrap_or_default();
    let kind = kind.split(';').next().unwrap_or_default().trim();
    kind.to_ascii_lowercase()
}

/// Whether `message` is the answer to the request `id`, or an error that names no request.
fn answers(message: &Incoming, id: u64) -> bool {
    match message {
        Incoming::Answer { id: of, outcome } => {
            of.as_u64() == Some(id) || (of.is_null() && outcome.is_err())
        }
        _ => false,
    }
}

fn no_answer() -> Failure {
    Failure::Lost("closed the connection without an answer".into())
}

fn lost(e: reqwest::Error) -> Failure {
    Failure::Lost(format!("lost the connection: {}", cause(e)))
}

fn too_long() -> Failure {
    Failure::Lost("sent a message of over 64 MB".into())
}

/// What is behind `e`, without the URL, which can hold a credential.
fn cause(e: reqwest::Error) -> String {
    let e = e.without_url();
    let mut cause: &dyn std::error::Error = &e;
    while let Some(source) = cause.source() {
        cause = source;
    }
    cause.to_string()
}

/// The whole body of `response`.
async fn read(mut response: Response) -> Result<Vec<u8>, Failure> {
    let mut body = Vec::new();
    loop {
        match response.chunk().await {
            Ok(Some(chunk)) => body.extend_from_slice(&chunk),
            Ok(None) => return Ok(body),
            Err(e) => return Err(lost(e)),
        }
        if body.len() > MAX_MESSAGE_BYTES {
            return Err(too_long());
        }
    }
}

/// The error in a `response` without success.
async fn error(response: Response) -> Failure {
    let status = response.status();
    if status.is_redirection() {
        let to = response.headers().get(reqwest::header::LOCATION);
        let to = to.and_then(|v| v.to_str().ok());
        let to = to.map(|to| redirection(response.url(), to));
        return Failure::Http {
            status,
            body: format!(
                "it redirects to {}, which barehand does not follow",
                to.as_deref().unwrap_or("nothing")
            ),
        };
    }
    // Not only a part, which could end within a credential.
    let body = read(response).await.unwrap_or_default();
    let mut messages = Incoming::parse(&body).unwrap_or_default();
    match messages.pop() {
        Some(Incoming::Answer {
            outcome: Err(e), ..
        }) if status != StatusCode::UNAUTHORIZED && status != StatusCode::FORBIDDEN => e,
        _ => Failure::Http {
            status,
            body: String::from_utf8_lossy(&body).into_owned(),
        },
    }
}

/// Where the redirection `to` from `url` leads, without what could be a credential. On the same
/// host the path is shown, which often differs only by a slash.
fn redirection(url: &Url, to: &str) -> String {
    match url.join(to) {
        Ok(mut to) if to.host_str() == url.host_str() => {
            let path = to.path().to_string();
            // This fails only for a URL without a host.
            to = Url::parse(&redact_url(to.as_str())).unwrap_or(to);
            to.set_path(&path);
            to.to_string()
        }
        Ok(to) => redact_url(to.as_str()),
        Err(_) => redact_url(to),
    }
}

// ----- parameters as headers -----

/// In the schema of a parameter: the header that repeats its value is `Mcp-Param-` and this name.
const ANNOTATION: &str = "x-mcp-header";

/// `value` as a header. One that a header cannot hold as it is, or that looks encoded, is encoded.
fn header_value(value: &str) -> HeaderValue {
    let plain = value.bytes().all(|b| matches!(b, b' '..=b'~' | b'\t'))
        && value.trim() == value
        && !(value.starts_with("=?base64?") && value.ends_with("?="));
    let encoded = || {
        let encoded = base64::engine::general_purpose::STANDARD.encode(value);
        HeaderValue::from_str(&format!("=?base64?{encoded}?=")).expect("base64 is visible ASCII")
    };
    match HeaderValue::from_str(value) {
        Ok(header) if plain => header,
        _ => encoded(),
    }
}

/// `Err` if `schema`, that of the input of a tool, wants headers in a way that is not allowed.
pub(super) fn check_parameter_headers(schema: &Value) -> Result<(), String> {
    parameter_headers(schema, &Value::Null).map(drop)
}

/// The headers that repeat those of the `arguments` for which `schema` wants that.
pub(super) fn parameter_headers(schema: &Value, arguments: &Value) -> Result<HeaderMap, String> {
    let mut found = Vec::new();
    find_annotations(schema, Some(Vec::new()), &mut found)?;
    let mut headers = HeaderMap::new();
    for (path, header) in found {
        let argument = path.iter().fold(arguments, |value, key| &value[*key]);
        let value = match argument {
            Value::String(s) => s.clone(),
            Value::Bool(_) | Value::Number(_) => argument.to_string(),
            _ => continue,
        };
        headers.insert(header, header_value(&value));
    }
    Ok(headers)
}

/// Adds the annotated parameters in `schema` to `found`: the path to the value, and the header.
/// `path` is the one to what `schema` describes, or `None` if that is not always at one place, as
/// in a list. Annotations there are not allowed.
fn find_annotations<'a>(
    schema: &'a Value,
    path: Option<Vec<&'a str>>,
    found: &mut Vec<(Vec<&'a str>, HeaderName)>,
) -> Result<(), String> {
    let map = match schema {
        Value::Object(map) => map,
        Value::Array(items) => {
            return items
                .iter()
                .try_for_each(|item| find_annotations(item, None, found));
        }
        _ => return Ok(()),
    };
    if let Some(name) = map.get(ANNOTATION) {
        let path = path.clone().filter(|path| !path.is_empty());
        let path = path.ok_or(format!("{ANNOTATION} is not at a plain parameter"))?;
        let header = name
            .as_str()
            .filter(|name| !name.is_empty())
            .and_then(|name| HeaderName::from_bytes(format!("mcp-param-{name}").as_bytes()).ok())
            .ok_or(format!("{ANNOTATION} is not the name of a header"))?;
        let types = match &schema["type"] {
            Value::Array(types) => types.iter().filter(|t| *t != "null").collect(),
            one => vec![one],
        };
        let simple = |t: &&Value| matches!(t.as_str(), Some("integer" | "string" | "boolean"));
        if types.is_empty() || !types.iter().all(simple) {
            return Err(format!(
                "{ANNOTATION} is at a parameter that is not a string, integer, or boolean"
            ));
        }
        if found.iter().any(|(_, other)| *other == header) {
            return Err(format!("two parameters have the same {ANNOTATION}"));
        }
        found.push((path, header));
    }
    for (key, value) in map {
        match (key.as_str(), value) {
            ("properties", Value::Object(properties)) => {
                for (name, property) in properties {
                    let path = path.clone().map(|mut path| {
                        path.push(name);
                        path
                    });
                    find_annotations(property, path, found)?;
                }
            }
            // Values, not schemas.
            ("const" | "enum" | "default" | "examples", _) => {}
            _ => find_annotations(value, None, found)?,
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn values_that_a_header_cannot_hold_are_encoded() {
        // The examples of the specification.
        for (value, header) in [
            ("us-west1", "us-west1"),
            ("Hello, 世界", "=?base64?SGVsbG8sIOS4lueVjA==?="),
            (" padded ", "=?base64?IHBhZGRlZCA=?="),
            ("line1\nline2", "=?base64?bGluZTEKbGluZTI=?="),
            ("=?base64?literal?=", "=?base64?PT9iYXNlNjQ/bGl0ZXJhbD89?="),
            ("", ""),
        ] {
            assert_eq!(header_value(value), header, "{value:?}");
        }
    }

    #[test]
    fn a_redirection_on_the_same_host_shows_the_path() {
        let url = Url::parse("https://u:s3cret@h/mcp?key=s3cret").unwrap();
        for (to, shown) in [
            ("/mcp/?key=s3cret#s3cret", "https://h/mcp/"),
            ("other", "https://h/other"),
            ("http://h:81/mcp", "http://h:81/mcp"),
            ("https://login/s3cret?next=/mcp", "https://login/"),
            ("https://", "<redacted>"),
        ] {
            assert_eq!(redirection(&url, to), shown);
        }
    }

    #[test]
    fn annotated_parameters_become_headers() {
        let schema = json!({"type": "object", "properties": {
            "region": {"type": "string", "x-mcp-header": "Region"},
            "count": {"type": ["integer", "null"], "x-mcp-header": "Count"},
            "dry": {"type": "boolean", "x-mcp-header": "Dry"},
            "none": {"type": "string", "x-mcp-header": "None"},
            "query": {"type": "string", "default": {"x-mcp-header": "no annotation"}},
            "in": {"type": "object", "properties": {
                "x-mcp-header": {"type": "string", "x-mcp-header": "Deep"}
            }},
        }});
        let arguments = json!({"region": "us", "count": -7, "dry": true, "none": null,
            "query": "q", "in": {"x-mcp-header": "d"}});
        let headers = parameter_headers(&schema, &arguments).unwrap();
        let expected = [
            ("region", "us"),
            ("count", "-7"),
            ("dry", "true"),
            ("deep", "d"),
        ];
        assert_eq!(headers.len(), expected.len(), "{headers:?}");
        for (name, value) in expected {
            assert_eq!(headers[format!("mcp-param-{name}")], value);
        }
        assert!(parameter_headers(&schema, &json!({})).unwrap().is_empty());
        assert!(
            parameter_headers(&Value::Null, &arguments)
                .unwrap()
                .is_empty()
        );
    }

    #[test]
    fn annotations_at_other_places_are_refused() {
        let at = |property: Value| json!({"properties": {"a": property}});
        let string = |name: &str| json!({"type": "string", "x-mcp-header": name});
        for schema in [
            at(string("")),
            at(string("a b")),
            at(string("a\r\nb")),
            at(json!({"type": "string", "x-mcp-header": 1})),
            at(json!({"type": "number", "x-mcp-header": "A"})),
            at(json!({"type": [], "x-mcp-header": "A"})),
            at(json!({"x-mcp-header": "A"})),
            at(json!({"type": "array", "items": string("A")})),
            at(json!({"anyOf": [string("A")]})),
            json!({"$defs": {"d": string("A")}}),
            json!({"type": "string", "x-mcp-header": "A"}),
            json!({"properties": {"a": string("A"), "b": string("a")}}),
        ] {
            assert!(check_parameter_headers(&schema).is_err(), "{schema}");
        }
    }
}
