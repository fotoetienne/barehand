//! The protocol: finds out which version of it the server speaks, and sends it one request.
//!
//! Since version 2026-07-28 there is no handshake, and every request says what the client is.
//! Servers for earlier versions need `initialize` first. A server that answers `server/discover` is
//! a new one, as the specification recommends to find out.

use std::collections::BTreeSet;
use std::time::Duration;

use reqwest::StatusCode;
use reqwest::header::HeaderMap;
use serde_json::{Value, json};

use super::http::{Http, check_parameter_headers, parameter_headers};
use super::settings::{Server, Transport};
use super::stdio::Stdio;
use super::text;
use crate::session::{collapse_newlines, cut};

/// The version without a handshake.
pub(super) const MODERN: &str = "2026-07-28";

/// The versions with one. The first is asked for, and not the later 2025-11-25: with that, a
/// server may close the stream of a request it has not answered, to have the client resume it,
/// which takes longer.
const LEGACY: [&str; 4] = ["2025-06-18", "2025-11-25", "2025-03-26", "2024-11-05"];

// Errors that only a server without a handshake sends.
const HEADER_MISMATCH: i64 = -32020;
const MISSING_CAPABILITY: i64 = -32021;
const UNSUPPORTED_VERSION: i64 = -32022;

/// How long a program has to answer `server/discover` before it is sent `initialize` as well: some
/// ignore what they do not know. An answer that comes later still counts.
const PROBE_LIMIT: Duration = Duration::from_secs(2);

/// How long the answer to `server/discover` may still take after the error for an `initialize` that
/// was sent after it. A new server can handle both at the same time.
const REFUSED_LIMIT: Duration = Duration::from_secs(10);

/// How much of a message from the server an error quotes.
const MAX_QUOTE_CHARS: usize = 500;

/// What to ask a server for.
pub(super) enum Request<'a> {
    /// All its tools, as a list.
    Tools,
    /// The result of this one.
    Call { tool: &'a str, arguments: Value },
}

/// Why there is no answer. The texts can have credentials in them.
#[derive(Debug)]
pub(super) enum Failure {
    /// The server answered with this error.
    Rpc {
        code: i64,
        message: String,
        data: Value,
    },
    /// The server answered with this HTTP status, and no error of the protocol.
    Http {
        status: StatusCode,
        body: String,
    },
    /// The server sent this, which is not a message of the protocol.
    Invalid(String),
    /// There is no connection. Says why.
    Unreachable(String),
    /// The connection failed. Says what the server did.
    Lost(String),
    /// The answer cannot be used. Says what the server did.
    Unusable(String),
    Timeout,
}

/// A message from a server.
#[derive(Debug)]
pub(super) enum Incoming {
    Answer {
        id: Value,
        outcome: Result<Value, Failure>,
    },
    Request {
        id: Value,
        method: String,
    },
    Notification,
}

impl Incoming {
    /// Reads one message, or the list of them that one version of the protocol allowed.
    pub(super) fn parse(raw: &[u8]) -> Result<Vec<Self>, Failure> {
        // All of it: a part could end within a credential.
        let invalid = || Failure::Invalid(String::from_utf8_lossy(raw).into_owned());
        let messages = match serde_json::from_slice(raw) {
            Ok(Value::Array(messages)) => messages,
            Ok(message) => vec![message],
            Err(_) => return Err(invalid()),
        };
        messages
            .into_iter()
            .map(|message| Self::classify(message).ok_or_else(invalid))
            .collect()
    }

    fn classify(mut message: Value) -> Option<Self> {
        let map = message.as_object_mut()?;
        let id = map.get("id").cloned();
        if let Some(method) = map.get("method") {
            let method = method.as_str()?.to_string();
            return Some(match id {
                Some(id) => Self::Request { id, method },
                None => Self::Notification,
            });
        }
        // Some servers send both, one of them as `null`.
        let outcome = match map.remove("error").filter(|error| !error.is_null()) {
            Some(mut error) => Err(Failure::Rpc {
                code: error["code"].as_i64()?,
                message: text(&error, "message").to_string(),
                data: error
                    .get_mut("data")
                    .map(Value::take)
                    .unwrap_or(Value::Null),
            }),
            None => Ok(map.remove("result")?),
        };
        let id = id.unwrap_or(Value::Null);
        Some(Self::Answer { id, outcome })
    }
}

/// The answer to the request `id` of a server, which can only ask whether the client is still
/// there. The client has no other abilities, and says so when it connects.
pub(super) fn reply(id: &Value, method: &str) -> Value {
    match method {
        "ping" => json!({"jsonrpc": "2.0", "id": id, "result": {}}),
        _ => json!({"jsonrpc": "2.0", "id": id,
            "error": {"code": -32601, "message": "Method not found"}}),
    }
}

enum Connection {
    Stdio(Box<Stdio>),
    Http(Http),
}

pub(super) struct Client<'a> {
    server: &'a Server,
    connection: Connection,
    /// Once it is known which version the server speaks.
    version: Option<&'static str>,
    last_id: u64,
    /// The method of the last request.
    method: &'static str,
    /// Whether the last request has no answer yet.
    waiting: bool,
}

impl<'a> Client<'a> {
    /// Starts `server` if it is a program. It has to be ended with [`Client::end`].
    pub(super) fn new(server: &'a Server) -> Result<Self, String> {
        let connection = match &server.transport {
            Transport::Stdio { command, args, env } => Stdio::start(command, args, env)
                .map(|stdio| Connection::Stdio(Box::new(stdio)))
                .map_err(|e| format!("cannot start the MCP server {:?}: {e}", server.name))?,
            Transport::Http { url, headers } => {
                Connection::Http(Http::new(url.clone(), headers.clone(), server.timeout)?)
            }
        };
        Ok(Self {
            server,
            connection,
            version: None,
            last_id: 0,
            method: "",
            waiting: false,
        })
    }

    /// Ends the connection, and the server if it was started.
    pub(super) async fn end(self) {
        match self.connection {
            Connection::Stdio(mut stdio) => stdio.end().await,
            Connection::Http(http) => {
                let unanswered = self.waiting.then_some(self.last_id);
                http.end(self.version, unanswered).await;
            }
        }
    }

    pub(super) async fn run(&mut self, request: &Request<'_>) -> Result<Value, Failure> {
        self.connect().await?;
        match request {
            Request::Tools => {
                let mut tools = self.tools().await?;
                tools.retain(|tool| self.is_usable(tool));
                Ok(Value::Array(tools))
            }
            Request::Call { tool, arguments } => {
                let headers = self.headers_for(tool, arguments).await?;
                let params = json!({"name": tool, "arguments": arguments});
                let result = self.ask("tools/call", params, &headers).await?;
                if !result["content"].is_array() && result.get("structuredContent").is_none() {
                    return Err(Failure::Unusable("sent a result without content".into()));
                }
                Ok(result)
            }
        }
    }

    // ----- connecting -----

    /// Finds out which version the server speaks, with the handshake if that has one.
    async fn connect(&mut self) -> Result<(), Failure> {
        let discover = self.request(Some(MODERN), "server/discover", json!({}));
        let probe = self.last_id;
        let found = match &mut self.connection {
            Connection::Http(http) => {
                let headers = HeaderMap::new();
                http.request(Some(MODERN), probe, &discover, &headers).await
            }
            Connection::Stdio(stdio) => {
                stdio.send(&discover).await;
                match tokio::time::timeout(PROBE_LIMIT, stdio.answer(&[probe])).await {
                    Ok(Ok((_, outcome))) => outcome,
                    // It names no request, but there is only this one.
                    Ok(Err(e @ Failure::Rpc { .. })) => Err(e),
                    Ok(Err(e)) => return self.start_again(e).await,
                    Err(_) => return self.connect_to_slow(probe).await,
                }
            }
        };
        if is_modern(found)? {
            self.version = Some(MODERN);
            return Ok(());
        }
        match self.handshake().await {
            // It can also end after it has refused the probe.
            Err(e @ Failure::Lost(_)) => self.start_again(e).await,
            done => done,
        }
    }

    async fn handshake(&mut self) -> Result<(), Failure> {
        let initialize = self.initialize();
        let id = self.last_id;
        let answer = match &mut self.connection {
            Connection::Http(http) => {
                let headers = HeaderMap::new();
                http.request(None, id, &initialize, &headers).await
            }
            Connection::Stdio(stdio) => {
                stdio.send(&initialize).await;
                stdio.answer(&[id]).await?.1
            }
        };
        self.initialized(answer?).await
    }

    /// Goes on after `failure`, which ended the connection before the handshake was done. Some
    /// programs end when the first message is not `initialize`, so if this one has ended, it is
    /// started again to get that.
    async fn start_again(&mut self, failure: Failure) -> Result<(), Failure> {
        let (Connection::Stdio(stdio), Transport::Stdio { command, args, env }) =
            (&mut self.connection, &self.server.transport)
        else {
            return Err(failure);
        };
        if !stdio.has_ended() {
            return Err(failure);
        }
        stdio.end().await;
        **stdio = Stdio::start(command, args, env)
            .map_err(|e| Failure::Lost(format!("cannot be started again: {e}")))?;
        self.handshake().await
    }

    /// Goes on with a program that has not answered the request `probe` yet: it is either slow to
    /// start or for an earlier version.
    async fn connect_to_slow(&mut self, probe: u64) -> Result<(), Failure> {
        let initialize = self.initialize();
        let id = self.last_id;
        let both = [probe, id];
        let Connection::Stdio(stdio) = &mut self.connection else {
            unreachable!("only programs are sent both requests");
        };
        stdio.send(&initialize).await;
        // Whether the probe has the answer of a server for an earlier version.
        let mut is_old = false;
        // The error for `initialize`, which counts only if the server is not a new one.
        let mut refusal = None;
        while !(is_old && refusal.is_some()) {
            let limit = match refusal {
                Some(_) => REFUSED_LIMIT,
                // The caller has a limit that is over earlier.
                None => self.server.timeout,
            };
            let answer = tokio::time::timeout(limit, stdio.answer(&both));
            let (answered, outcome) = match answer.await {
                Err(_) => break,
                Ok(Ok(answer)) => answer,
                // It names no request. The first of these is for the first request.
                Ok(Err(e @ Failure::Rpc { .. })) if is_old => (id, Err(e)),
                Ok(Err(e @ Failure::Rpc { .. })) => (probe, Err(e)),
                Ok(Err(e)) => return self.start_again(e).await,
            };
            if answered == probe {
                if is_modern(outcome).inspect_err(|_| self.method = "server/discover")? {
                    self.version = Some(MODERN);
                    return Ok(());
                }
                is_old = true;
            } else {
                match outcome {
                    Ok(result) => return self.initialized(result).await,
                    Err(e) => refusal = Some(e),
                }
            }
        }
        Err(refusal.unwrap_or(Failure::Timeout))
    }

    fn initialize(&mut self) -> Value {
        let params = json!({
            "protocolVersion": LEGACY[0],
            "capabilities": {},
            "clientInfo": client_info(),
        });
        self.request(None, "initialize", params)
    }

    /// Ends the handshake, which `result` is the answer to.
    async fn initialized(&mut self, result: Value) -> Result<(), Failure> {
        let version = text(&result, "protocolVersion");
        let known = LEGACY.into_iter().find(|v| *v == version).ok_or_else(|| {
            Failure::Unusable(format!(
                "speaks the version {version:?} of the protocol, which barehand does not"
            ))
        })?;
        self.version = Some(known);
        let done = json!({"jsonrpc": "2.0", "method": "notifications/initialized"});
        match &mut self.connection {
            Connection::Stdio(stdio) => stdio.send(&done).await,
            // If that failed, so does the next request.
            Connection::Http(http) => http.notify(known, &done).await,
        }
        Ok(())
    }

    // ----- requests -----

    /// A new request as it is sent to a server that speaks `version`.
    fn request(&mut self, version: Option<&str>, method: &'static str, mut params: Value) -> Value {
        self.last_id += 1;
        self.method = method;
        self.waiting = false;
        if version == Some(MODERN) {
            params["_meta"] = json!({
                "io.modelcontextprotocol/protocolVersion": MODERN,
                "io.modelcontextprotocol/clientInfo": client_info(),
                "io.modelcontextprotocol/clientCapabilities": {},
            });
        }
        json!({"jsonrpc": "2.0", "id": self.last_id, "method": method, "params": params})
    }

    /// Sends a request after [`Client::connect`], and waits for the result.
    async fn ask(
        &mut self,
        method: &'static str,
        params: Value,
        headers: &HeaderMap,
    ) -> Result<Value, Failure> {
        let request = self.request(self.version, method, params);
        let id = self.last_id;
        self.waiting = true;
        let result = match &mut self.connection {
            Connection::Stdio(stdio) => {
                stdio.send(&request).await;
                stdio.answer(&[id]).await?.1
            }
            Connection::Http(http) => http.request(self.version, id, &request, headers).await,
        };
        self.waiting = matches!(result, Err(Failure::Lost(_)));
        let result = result?;
        match result.get("resultType").map(Value::as_str) {
            // Earlier versions do not have it.
            None | Some(Some("complete")) => Ok(result),
            Some(Some("input_required")) => Err(Failure::Unusable(format!(
                "needs more input for {method}, which `barehand mcp` cannot give"
            ))),
            _ => Err(Failure::Unusable(format!(
                "answered {method} with a result of an unknown type"
            ))),
        }
    }

    /// The tools of the server.
    async fn tools(&mut self) -> Result<Vec<Value>, Failure> {
        let mut tools = Vec::new();
        let mut cursor = None;
        let mut seen = BTreeSet::new();
        loop {
            let params = match &cursor {
                Some(cursor) => json!({"cursor": cursor}),
                None => json!({}),
            };
            let mut page = self.ask("tools/list", params, &HeaderMap::new()).await?;
            let Some(Value::Array(found)) = page.get_mut("tools").map(Value::take) else {
                return Err(Failure::Unusable("sent an invalid list of tools".into()));
            };
            tools.extend(found);
            let Some(next) = page["nextCursor"].as_str() else {
                return Ok(tools);
            };
            if !seen.insert(next.to_string()) {
                return Err(Failure::Unusable(
                    "sends the same pages of its tools again and again".into(),
                ));
            }
            cursor = Some(next.to_string());
        }
    }

    /// Whether parameters are repeated as headers.
    fn repeats_parameters(&self) -> bool {
        self.version == Some(MODERN) && matches!(self.connection, Connection::Http(_))
    }

    /// Whether `tool` may be called. Says why not if it wants parameters as headers in an invalid
    /// way.
    fn is_usable(&self, tool: &Value) -> bool {
        if !self.repeats_parameters() {
            return true;
        }
        let Err(why) = check_parameter_headers(&tool["inputSchema"]) else {
            return true;
        };
        let name = text(tool, "name");
        let warning = format!("warning: left out the tool {name:?}: {why}");
        crate::events::try_eprintln!("barehand: {}", self.server.secrets.clean(&warning));
        false
    }

    /// The headers that repeat some of the `arguments`, if the server wants that for `tool`.
    async fn headers_for(&mut self, tool: &str, arguments: &Value) -> Result<HeaderMap, Failure> {
        if !self.repeats_parameters() {
            return Ok(HeaderMap::new());
        }
        let tools = self.tools().await?;
        match tools.iter().find(|t| text(t, "name") == tool) {
            Some(found) => parameter_headers(&found["inputSchema"], arguments)
                .map_err(|e| Failure::Unusable(format!("has an invalid tool {tool:?}: {e}"))),
            // The server says that it does not exist.
            None => Ok(HeaderMap::new()),
        }
    }

    // ----- errors -----

    /// `failure` of the last request in words, without credentials.
    pub(super) fn explain(&self, failure: &Failure) -> String {
        let method = self.method;
        // The credentials go before the cut, which could leave a part of one.
        let clean = |text: &str| collapse_newlines(&self.server.secrets.clean(text));
        let quote = |text: &str| cut(&clean(text), MAX_QUOTE_CHARS);
        let what = match failure {
            Failure::Rpc {
                code,
                message,
                data,
            } => {
                let data = match data {
                    Value::Null => String::new(),
                    Value::String(data) => format!(" ({data})"),
                    data => format!(" ({data})"),
                };
                format!(
                    "answered {method} with the error {code}: {}",
                    quote(&format!("{message}{data}"))
                )
            }
            Failure::Http { status, body } => {
                let body = quote(body);
                let colon = if body.is_empty() { "" } else { ": " };
                format!("answered {method} with HTTP {status}{colon}{body}")
            }
            Failure::Invalid(raw) => format!(
                "sent something that is not a message of the protocol: {}",
                quote(raw)
            ),
            Failure::Unreachable(what) | Failure::Lost(what) | Failure::Unusable(what) => {
                clean(what)
            }
            Failure::Timeout => format!(
                "did not answer {method} within {} s (\"timeout_s\" in its settings)",
                self.server.timeout.as_secs()
            ),
        };
        let mut message = format!("the MCP server {:?} {what}", self.server.name);
        let lost = matches!(
            failure,
            Failure::Lost(_) | Failure::Timeout | Failure::Invalid(_)
        );
        if lost && method == "tools/call" {
            message.push_str("; the tool may have run nevertheless");
        }
        if lost && let Connection::Stdio(stdio) = &self.connection {
            let log = self.server.secrets.clean(&stdio.stderr());
            let log = log.trim();
            if !log.is_empty() {
                message.push_str(&format!("; the end of its log:\n{}", end_of(log)));
            }
        }
        message
    }
}

/// The last lines of `log`.
fn end_of(log: &str) -> &str {
    const MAX_CHARS: usize = 2_000;
    match log.char_indices().rev().nth(MAX_CHARS - 1) {
        Some((at, _)) => log[at..].split_once('\n').map_or(&log[at..], |(_, l)| l),
        None => log,
    }
}

fn client_info() -> Value {
    json!({"name": "barehand", "version": env!("CARGO_PKG_VERSION")})
}

/// Whether the answer to `server/discover` is one of a server without a handshake.
fn is_modern(found: Result<Value, Failure>) -> Result<bool, Failure> {
    let versions = match found {
        Ok(result) => result.get("supportedVersions").cloned(),
        Err(Failure::Rpc {
            code: UNSUPPORTED_VERSION,
            data,
            ..
        }) => data.get("supported").cloned(),
        Err(Failure::Rpc { code, .. }) if code != HEADER_MISMATCH && code != MISSING_CAPABILITY => {
            return Ok(false);
        }
        // Any other version gets the same answer to these.
        Err(Failure::Http { status, .. })
            if !status.is_redirection()
                && status != StatusCode::UNAUTHORIZED
                && status != StatusCode::FORBIDDEN =>
        {
            return Ok(false);
        }
        // No answer, or one that makes no sense, over HTTP.
        Err(Failure::Lost(_) | Failure::Invalid(_) | Failure::Unusable(_)) => return Ok(false),
        Err(e) => return Err(e),
    };
    let Some(Value::Array(versions)) = versions else {
        return Ok(false);
    };
    let versions: Vec<&str> = versions.iter().filter_map(Value::as_str).collect();
    if versions.contains(&MODERN) {
        return Ok(true);
    }
    if versions.iter().any(|v| LEGACY.contains(v)) {
        return Ok(false);
    }
    Err(Failure::Unusable(format!(
        "speaks only the versions {} of the protocol, which barehand does not",
        versions.join(", ")
    )))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn rpc(code: i64, data: Value) -> Result<Value, Failure> {
        Err(Failure::Rpc {
            code,
            message: String::new(),
            data,
        })
    }

    fn http(status: u16) -> Result<Value, Failure> {
        Err(Failure::Http {
            status: StatusCode::from_u16(status).unwrap(),
            body: String::new(),
        })
    }

    #[test]
    fn the_answer_to_the_probe_tells_the_version() {
        let supported = |versions: &[&str]| json!({"supported": versions});
        for (found, modern) in [
            (Ok(json!({"supportedVersions": [MODERN]})), true),
            (Ok(json!({"supportedVersions": ["2025-11-25"]})), false),
            (Ok(json!({})), false),
            (Ok(json!([1])), false),
            (Ok(json!("x")), false),
            (Ok(Value::Null), false),
            (rpc(-32022, json!([1])), false),
            (rpc(-32022, json!("x")), false),
            (rpc(-32022, Value::Null), false),
            (rpc(-32601, Value::Null), false),
            (rpc(-32602, Value::Null), false),
            (rpc(-32000, Value::Null), false),
            (rpc(-32022, supported(&["1999-01-01", MODERN])), true),
            (rpc(-32022, supported(&["2024-11-05"])), false),
            (http(400), false),
            (http(404), false),
            (http(500), false),
            (Err(Failure::Lost(String::new())), false),
            (Err(Failure::Invalid(String::new())), false),
        ] {
            assert_eq!(is_modern(found).unwrap(), modern);
        }
        for found in [
            Ok(json!({"supportedVersions": ["2999-01-01"]})),
            rpc(-32022, supported(&["2999-01-01"])),
            rpc(-32020, Value::Null),
            rpc(-32021, Value::Null),
            http(401),
            http(403),
            http(307),
            Err(Failure::Unreachable(String::new())),
        ] {
            is_modern(found).unwrap_err();
        }
    }

    #[test]
    fn messages_are_told_apart() {
        let parse = |raw: &str| Incoming::parse(raw.as_bytes());
        let [Incoming::Answer { id, outcome: Ok(_) }] =
            &parse(r#"{"jsonrpc":"2.0","id":3,"result":{}}"#).unwrap()[..]
        else {
            panic!("not an answer");
        };
        assert_eq!(id, 3);
        let both = r#"{"id":1,"result":{},"error":null}"#;
        assert!(matches!(
            parse(both).unwrap()[..],
            [Incoming::Answer { outcome: Ok(_), .. }]
        ));
        let batch = r#"[{"method":"ping","id":"a"},{"method":"notifications/message"},
            {"id":null,"error":{"code":-32700,"message":"m"}}]"#;
        let batch = parse(batch).unwrap();
        assert!(matches!(
            &batch[..],
            [
                Incoming::Request { .. },
                Incoming::Notification,
                Incoming::Answer {
                    outcome: Err(_),
                    ..
                },
            ]
        ));
        for raw in [
            "Server started",
            "{}",
            "3",
            "null",
            r#"{"id":1}"#,
            r#"{"id":1,"error":"x"}"#,
            r#"{"id":1,"error":null}"#,
            r#"{"method":1}"#,
        ] {
            let Err(Failure::Invalid(quoted)) = parse(raw) else {
                panic!("{raw} was accepted");
            };
            assert_eq!(quoted, raw);
        }
    }

    #[test]
    fn the_end_of_a_log_starts_with_a_whole_line() {
        assert_eq!(end_of("a\nb"), "a\nb");
        let long = format!("{}\nlast one\nlast", "x".repeat(5_000));
        assert_eq!(end_of(&long), "last one\nlast");
        assert_eq!(end_of(&"é".repeat(5_000)).chars().count(), 2_000);
    }
}
