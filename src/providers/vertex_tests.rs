//! Tests of requests to Claude on Vertex AI against a mock server. They are not in `tests/`,
//! because a release build has no way to send a Google access token to another server.

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use axum::body::{Body, Bytes};
use axum::http::{HeaderMap, Response, Uri};
use base64::Engine as _;
use base64::prelude::BASE64_URL_SAFE_NO_PAD;
use serde_json::{Value, json};
use tempfile::TempDir;
use tokio_util::sync::CancellationToken;

use super::client::build_client;
use super::retry::Retried;
use super::{
    Abandoned, AnthropicProvider, AnyProvider, ModelErrorKind, NormalizedResponse, SendContext,
};
use crate::config::{CacheState, Config, GOOGLE_ADC, Meta, ProviderKind};
use crate::{Agent, ModelSwitch};

const SSE: &str = include_str!("../../tests/fixtures/anthropic_text.sse");
const RSA_KEY: &str = include_str!("../../tests/fixtures/throwaway_rsa_key.pem");
const PATH: &str = "/v1/projects/my-project/locations/global/publishers/anthropic/models/\
                    claude-sonnet-5-6";

#[derive(Clone)]
struct Request {
    path: String,
    headers: HeaderMap,
    body: Vec<u8>,
}

impl Request {
    fn header(&self, name: &str) -> Option<&str> {
        self.headers.get(name).map(|v| v.to_str().unwrap())
    }

    fn json(&self) -> Value {
        serde_json::from_slice(&self.body).unwrap()
    }

    /// The fields of a form.
    fn form(&self) -> Vec<(String, String)> {
        let query = std::str::from_utf8(&self.body).unwrap();
        let url = reqwest::Url::parse(&format!("http://form/?{query}")).unwrap();
        url.query_pairs().into_owned().collect()
    }
}

/// The type of a reply that never comes.
const HANG: &str = "hang";

struct Reply(u16, &'static str, String);

impl Reply {
    fn json(status: u16, body: &Value) -> Self {
        Self(status, "application/json", body.to_string())
    }

    fn text() -> Self {
        Self(200, "text/event-stream", SSE.to_string())
    }

    fn redirect(to: &str) -> Self {
        Self(307, "location", to.to_string())
    }

    fn unauthorized() -> Self {
        let message = "Request had invalid authentication credentials.";
        Self::error(401, "UNAUTHENTICATED", message)
    }

    fn error(code: u16, status: &str, message: &str) -> Self {
        let error = json!({"code": code, "message": message, "status": status});
        Self::json(code, &json!({"error": error}))
    }

    /// Token number `n`, valid for `expires_in` seconds.
    fn token(n: usize, expires_in: u64) -> Self {
        let token = format!("ACCESS-{n}");
        Self::json(
            200,
            &json!({"access_token": token, "expires_in": expires_in, "token_type": "Bearer"}),
        )
    }
}

/// A server that records its requests. Ends with the runtime of the test.
struct Server {
    base: String,
    requests: Arc<Mutex<Vec<Request>>>,
}

impl Server {
    /// `reply` gets each request and how many there were of the same path before it.
    async fn start(reply: impl Fn(&Request, usize) -> Reply + Send + Sync + 'static) -> Self {
        let requests: Arc<Mutex<Vec<Request>>> = Arc::default();
        let (seen, reply) = (requests.clone(), Arc::new(reply));
        let app = axum::Router::new().fallback(move |uri: Uri, headers: HeaderMap, body: Bytes| {
            let request = Request {
                path: uri.to_string(),
                headers,
                body: body.to_vec(),
            };
            let mut seen = seen.lock().unwrap();
            let before = seen.iter().filter(|r| r.path == request.path).count();
            let Reply(status, kind, mut text) = reply(&request, before);
            // As Google does.
            if status >= 400 && request.path.ends_with(":streamRawPredict") {
                text = format!("[{text}\n]");
            }
            seen.push(request);
            drop(seen);
            let hangs = kind == HANG;
            let response = Response::builder().status(status);
            let response = match kind {
                "location" => response.header("location", text).body(Body::empty()),
                kind => response.header("content-type", kind).body(text.into()),
            };
            async move {
                if hangs {
                    std::future::pending::<()>().await;
                }
                response.unwrap()
            }
        });
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let base = format!("http://{}", listener.local_addr().unwrap());
        tokio::spawn(async move { axum::serve(listener, app).await });
        Self { base, requests }
    }

    /// Google, with tokens that are valid for an hour, and `reply` for the requests to Vertex AI.
    async fn google(reply: impl Fn(&Request, usize) -> Reply + Send + Sync + 'static) -> Self {
        Self::start(move |request, before| match request.path.as_str() {
            "/token" => Reply::token(before + 1, 3599),
            _ => reply(request, before),
        })
        .await
    }

    fn requests(&self, token: bool) -> Vec<Request> {
        let requests = self.requests.lock().unwrap();
        let of_kind = requests.iter().filter(|r| (r.path == "/token") == token);
        of_kind.cloned().collect()
    }

    /// Those for an access token.
    fn token_requests(&self) -> Vec<Request> {
        self.requests(true)
    }

    fn model_requests(&self) -> Vec<Request> {
        self.requests(false)
    }

    /// The `Authorization` header of each request to Vertex AI.
    fn bearers(&self) -> Vec<String> {
        let requests = self.model_requests();
        let bearers = requests.iter().map(|r| r.header("authorization").unwrap());
        bearers.map(str::to_string).collect()
    }
}

fn user_credentials() -> Value {
    json!({
        "type": "authorized_user",
        "client_id": "CLIENT-ID",
        "client_secret": "CLIENT-SECRET",
        "refresh_token": "REFRESH/TOKEN+1",
        "universe_domain": "googleapis.com",
    })
}

fn service_account() -> Value {
    json!({
        "type": "service_account",
        "client_email": "robot@my-project.iam.gserviceaccount.com",
        "private_key_id": "KEY-ID",
        "private_key": RSA_KEY,
        "token_uri": "https://oauth2.googleapis.com/token",
    })
}

struct Setup {
    dir: TempDir,
    credentials: PathBuf,
    provider: AnthropicProvider,
    cfg: Config,
}

fn vertex_config() -> Config {
    let mut cfg = Config::defaults(false);
    cfg.provider = ProviderKind::Anthropic;
    cfg.auth = GOOGLE_ADC.into();
    cfg.model = Some("claude-sonnet-5-6".into());
    cfg.vertex.project = Some("my-project".into());
    // Fails instead of waiting.
    cfg.unbounded_connection_retries = false;
    cfg
}

fn setup(credentials: &Value, server: &Server) -> Setup {
    let dir = TempDir::new().unwrap();
    let path = dir.path().join("credentials.json");
    std::fs::write(&path, credentials.to_string()).unwrap();
    Setup {
        provider: AnthropicProvider::vertex_for_test(path.clone(), &server.base),
        dir,
        credentials: path,
        cfg: vertex_config(),
    }
}

impl Setup {
    async fn send(&self) -> Retried<NormalizedResponse> {
        send(&self.provider, &self.cfg, false).await
    }

    async fn error(&self) -> ModelErrorKind {
        self.send().await.result.unwrap_err().kind
    }
}

async fn send(
    provider: &AnthropicProvider,
    cfg: &Config,
    single: bool,
) -> Retried<NormalizedResponse> {
    send_until(provider, cfg, single, CancellationToken::new(), None).await
}

async fn send_until(
    provider: &AnthropicProvider,
    cfg: &Config,
    single: bool,
    cancel: CancellationToken,
    on_abandoned: Abandoned<'_>,
) -> Retried<NormalizedResponse> {
    let meta = Meta::new(String::new(), String::new(), 0.0, None);
    let mut ctx = SendContext {
        cfg,
        meta: &meta,
        system_prompt: "Be brief.",
        tools: &[],
        items: &[json!({"role": "user", "content": "hi"})],
        workdir: Path::new(""),
        images_dir: Path::new(""),
        trace: None,
        observer: None,
        on_abandoned,
        cancel,
    };
    provider.send_with(&mut ctx, single).await
}

fn auth_message(kind: ModelErrorKind) -> String {
    match kind {
        ModelErrorKind::AuthMissing { message } => message,
        other => panic!("{other:?}"),
    }
}

fn config_message(kind: ModelErrorKind) -> String {
    match kind {
        ModelErrorKind::InvalidConfig { message } => message,
        other => panic!("{other:?}"),
    }
}

#[tokio::test]
async fn a_request_has_the_model_in_the_url_and_the_version_in_the_body() {
    let server = Server::google(|request, _| {
        if request.path.ends_with(":streamRawPredict") {
            return Reply::text();
        }
        Reply::json(
            200,
            &json!({
                "id": "msg_vrtx_1", "type": "message", "role": "assistant",
                "model": "claude-sonnet-5-6", "content": [{"type": "text", "text": "Hello"}],
                "stop_reason": "end_turn", "usage": {"input_tokens": 3, "output_tokens": 1},
            }),
        )
    })
    .await;
    let mut credentials = user_credentials();
    credentials["quota_project_id"] = json!("billed-project");
    let mut setup = setup(&credentials, &server);
    // A name for the API that is not a field of the body on Vertex AI.
    let extra = [
        ("model", json!("claude-sonnet-5-6")),
        ("top_k", json!(5)),
        ("cache_control", json!({"type": "ephemeral", "ttl": "1h"})),
    ];
    setup.cfg.model = Some("claude-opus-5-6".into());
    for (name, value) in extra {
        setup.cfg.request_extra.insert(name.into(), value);
    }
    for stream in [true, false] {
        setup.cfg.stream = stream;
        let reply = setup.send().await.result.unwrap();
        assert!(reply.output.to_string().contains("Hello"));
    }

    let sent = server.model_requests();
    let paths: Vec<&str> = sent.iter().map(|r| r.path.as_str()).collect();
    assert_eq!(
        paths,
        [
            format!("{PATH}:streamRawPredict"),
            format!("{PATH}:rawPredict")
        ]
    );
    for (request, stream) in sent.iter().zip([true, false]) {
        assert_eq!(request.header("authorization"), Some("Bearer ACCESS-1"));
        assert_eq!(request.header("content-type"), Some("application/json"));
        let project = request.header("x-goog-user-project");
        assert_eq!(project, Some("billed-project"));
        for absent in ["anthropic-version", "x-api-key"] {
            assert_eq!(request.header(absent), None, "{absent}");
        }
        let body = request.json();
        assert_eq!(body["anthropic_version"], "vertex-2023-10-16");
        assert_eq!(body.get("model"), None);
        assert_eq!(body["stream"], stream);
        assert_eq!(body["top_k"], 5);
        assert_eq!(body["cache_control"]["ttl"], "1h");
        assert_eq!(body["system"], "Be brief.");
        assert_eq!(body["thinking"], json!({"type": "adaptive"}));
    }

    // One token for both, with exactly what Google documents for a refresh token.
    let [token] = &server.token_requests()[..] else {
        panic!("not one request for a token");
    };
    let form = [
        ("grant_type", "refresh_token"),
        ("client_id", "CLIENT-ID"),
        ("client_secret", "CLIENT-SECRET"),
        ("refresh_token", "REFRESH/TOKEN+1"),
    ];
    assert_eq!(token.form(), form.map(|(k, v)| (k.into(), v.into())));
    assert_eq!(token.header("authorization"), None);
}

/// An older model with other limits than the configured one, by the kind of ID that it has here.
#[tokio::test]
async fn the_limits_are_those_of_the_model_in_the_url() {
    let server = Server::google(|_, _| Reply::text()).await;
    let mut setup = setup(&user_credentials(), &server);
    setup.cfg.model = Some("claude-sonnet-4-6".into());
    setup.send().await.result.unwrap();
    let replaced = json!("claude-opus-4@20250514");
    setup.cfg.request_extra.insert("model".into(), replaced);
    setup.send().await.result.unwrap();
    let sent = server.model_requests();
    assert!(sent[1].path.contains("/claude-opus-4@20250514:"));
    let [configured, replaced] = [0, 1].map(|n| sent[n].json());
    assert_eq!(configured["max_tokens"], 64_000);
    assert_eq!(configured["thinking"], json!({"type": "adaptive"}));
    assert_eq!(replaced["max_tokens"], 32_000);
    assert_eq!(replaced["thinking"]["type"], "enabled");
}

/// The rest of the body is that of the Anthropic API, and a request there is as it was.
#[tokio::test]
async fn only_the_model_and_the_version_differ_from_the_anthropic_api() {
    let server = Server::google(|_, _| Reply::text()).await;
    let vertex = setup(&user_credentials(), &server);
    vertex.send().await.result.unwrap();

    let mut cfg = vertex.cfg.clone();
    cfg.auth = "api_key".into();
    cfg.api_base = Some(server.base.clone());
    let api = AnthropicProvider::new(build_client(&server.base).unwrap(), Some("KEY".into()));
    send(&api, &cfg, false).await.result.unwrap();

    let [on_vertex, on_api] = &server.model_requests()[..] else {
        panic!("not two requests");
    };
    assert_eq!(on_api.path, "/v1/messages");
    assert_eq!(on_api.header("x-api-key"), Some("KEY"));
    assert_eq!(on_api.header("anthropic-version"), Some("2023-06-01"));
    assert_eq!(on_api.header("authorization"), None);
    let (mut on_vertex, mut on_api) = (on_vertex.json(), on_api.json());
    let model = on_api.as_object_mut().unwrap().shift_remove("model");
    assert_eq!(model, Some(json!("claude-sonnet-5-6")));
    on_vertex
        .as_object_mut()
        .unwrap()
        .shift_remove("anthropic_version");
    assert_eq!(on_vertex, on_api);
}

#[tokio::test]
#[allow(deprecated)] // the ring provider, as in `client.rs`
async fn a_service_account_signs_its_request_for_a_token() {
    use rustls::pki_types::{PrivateKeyDer, pem::PemObject as _};
    let server = Server::google(|_, _| Reply::text()).await;
    let setup = setup(&service_account(), &server);
    setup.send().await.result.unwrap();
    assert_eq!(server.bearers(), ["Bearer ACCESS-1"]);
    let form = server.token_requests()[0].form();
    let [(grant_type, jwt_bearer), (assertion, jwt)] = &form[..] else {
        panic!("{form:?}");
    };
    assert_eq!(grant_type, "grant_type");
    assert_eq!(jwt_bearer, "urn:ietf:params:oauth:grant-type:jwt-bearer");
    assert_eq!(assertion, "assertion");
    let (signed, signature) = jwt.rsplit_once('.').unwrap();
    let (header, claims) = signed.split_once('.').unwrap();
    let decode = |part: &str| BASE64_URL_SAFE_NO_PAD.decode(part).unwrap();
    let parse = |part: &str| serde_json::from_slice::<Value>(&decode(part)).unwrap();
    assert_eq!(
        parse(header),
        json!({"alg": "RS256", "typ": "JWT", "kid": "KEY-ID"})
    );
    let claims = parse(claims);
    assert_eq!(claims["iss"], "robot@my-project.iam.gserviceaccount.com");
    // Google's, although the request went to the mock server.
    assert_eq!(claims["aud"], "https://oauth2.googleapis.com/token");
    assert_eq!(
        claims["scope"],
        "https://www.googleapis.com/auth/cloud-platform"
    );
    let time = |name: &str| claims[name].as_u64().unwrap();
    assert_eq!(time("exp") - time("iat"), 3600);
    let now = crate::journal::now_ts() as u64;
    assert!(now.abs_diff(time("iat")) < 60);

    let key = PrivateKeyDer::from_pem_slice(RSA_KEY.as_bytes()).unwrap();
    let key = rustls::crypto::ring::sign::any_supported_type(&key).unwrap();
    // The public key itself, without the algorithm in front of it: the last field.
    let info = key.public_key().unwrap();
    let start = info.windows(4).position(|w| w == [0x30, 0x82, 0x01, 0x0a]);
    let algorithms = rustls::crypto::ring::default_provider().signature_verification_algorithms;
    let valid = algorithms.all.iter().any(|algorithm| {
        algorithm.signature_alg_id() == rustls::pki_types::alg_id::RSA_PKCS1_SHA256
            && algorithm
                .verify_signature(
                    &info[start.unwrap()..],
                    signed.as_bytes(),
                    &decode(signature),
                )
                .is_ok()
    });
    assert!(valid, "the signature is wrong");
}

#[tokio::test]
async fn a_token_that_expired_is_renewed_before_the_next_request() {
    let server = Server::start(|request, before| match request.path.as_str() {
        // The first one is over at once.
        "/token" => Reply::token(before + 1, if before == 0 { 0 } else { 3599 }),
        _ => Reply::text(),
    })
    .await;
    let setup = setup(&user_credentials(), &server);
    for _ in 0..3 {
        setup.send().await.result.unwrap();
    }
    assert_eq!(
        server.bearers(),
        ["Bearer ACCESS-1", "Bearer ACCESS-2", "Bearer ACCESS-2"]
    );
    assert_eq!(server.token_requests().len(), 2);
}

#[tokio::test]
async fn a_refused_token_is_replaced_once_and_the_request_repeated() {
    let server = Server::google(|request, _| match request.header("authorization") {
        Some("Bearer ACCESS-1") => Reply::unauthorized(),
        _ => Reply::text(),
    })
    .await;
    let setup = setup(&user_credentials(), &server);
    setup.send().await.result.unwrap();
    assert_eq!(server.bearers(), ["Bearer ACCESS-1", "Bearer ACCESS-2"]);
    let sent = server.model_requests();
    assert_eq!(sent[0].body, sent[1].body);
    // The new one is kept.
    setup.send().await.result.unwrap();
    assert_eq!(server.bearers().len(), 3);
    assert_eq!(server.token_requests().len(), 2);
}

#[tokio::test]
async fn a_second_401_ends_with_a_clear_error() {
    for stream in [true, false] {
        let server = Server::google(|_, _| Reply::unauthorized()).await;
        let mut setup = setup(&user_credentials(), &server);
        setup.cfg.stream = stream;
        let message = auth_message(setup.error().await);
        assert_eq!(
            message,
            "Vertex AI refused a new access token for the Google credentials (HTTP 401): Request \
             had invalid authentication credentials."
        );
        assert_eq!(server.bearers(), ["Bearer ACCESS-1", "Bearer ACCESS-2"]);
        // A later request does not try the refused one again.
        auth_message(setup.error().await);
        assert_eq!(
            server.bearers()[2..],
            ["Bearer ACCESS-3", "Bearer ACCESS-4"]
        );
    }
}

/// A problem that passes, between the two, does not allow another new token.
#[tokio::test]
async fn a_second_401_after_a_retry_ends_too() {
    let server = Server::google(|_, before| match before {
        1 => Reply::error(503, "UNAVAILABLE", "busy"),
        _ => Reply::unauthorized(),
    })
    .await;
    let setup = setup(&user_credentials(), &server);
    let message = auth_message(setup.error().await);
    assert!(message.contains("refused a new access token"), "{message}");
    assert_eq!(
        server.bearers(),
        ["Bearer ACCESS-1", "Bearer ACCESS-2", "Bearer ACCESS-2"]
    );
    assert_eq!(server.token_requests().len(), 2);
    // The next request may get one again.
    auth_message(setup.error().await);
    assert_eq!(server.bearers()[3..].len(), 2);
}

#[tokio::test]
async fn a_single_request_is_not_repeated() {
    let server = Server::google(|_, _| Reply::unauthorized()).await;
    let setup = setup(&user_credentials(), &server);
    for n in 1..3 {
        let result = send(&setup.provider, &setup.cfg, true).await.result;
        let message = auth_message(result.unwrap_err().kind);
        assert!(message.contains("refused the access token"), "{message}");
        // But the refused token is dropped.
        assert_eq!(
            server.bearers().last().unwrap(),
            &format!("Bearer ACCESS-{n}")
        );
        assert_eq!(server.bearers().len(), n);
    }
}

#[tokio::test]
async fn a_token_does_not_follow_a_redirect() {
    let other = Server::google(|_, _| Reply::text()).await;
    let to = other.base.clone();
    let server = Server::google(move |_, _| Reply::redirect(&format!("{to}/v1"))).await;
    let error = setup(&user_credentials(), &server).error().await;
    assert!(
        matches!(error, ModelErrorKind::HttpStatus { status: 307, .. }),
        "{error:?}"
    );
    assert_eq!(server.model_requests().len(), 1);

    // Nor do the credentials.
    let to = other.base.clone();
    let server = Server::start(move |_, _| Reply::redirect(&format!("{to}/token"))).await;
    let message = auth_message(setup(&user_credentials(), &server).error().await);
    assert!(message.contains("HTTP 307"), "{message}");
    assert_eq!(server.token_requests().len(), 1);
    assert!(other.requests.lock().unwrap().is_empty());
}

#[tokio::test]
async fn a_token_does_not_go_to_a_custom_api_base() {
    let server = Server::google(|_, _| Reply::text()).await;
    let mut setup = setup(&user_credentials(), &server);
    setup.cfg.api_base = Some(server.base.clone());
    let message = config_message(setup.error().await);
    assert!(message.contains("remove api_base"), "{message}");
    // Nor with a configuration for the Anthropic API.
    setup.cfg.auth = "none".into();
    config_message(setup.error().await);
    setup.cfg.api_base = None;
    config_message(setup.error().await);
    // Nor to another header, or to a place that a name in the configuration leads to.
    setup.cfg = vertex_config();
    let headers = &mut setup.cfg.extra_headers;
    headers.insert("Authorization".into(), "Bearer OTHER".into());
    config_message(setup.error().await);
    setup.cfg = vertex_config();
    setup.cfg.vertex.location = "evil.example/".into();
    config_message(setup.error().await);
    assert!(server.requests.lock().unwrap().is_empty());

    // A provider without Google credentials sends nothing to Vertex AI.
    let api = AnthropicProvider::new(build_client("").unwrap(), Some("KEY".into()));
    let result = send(&api, &vertex_config(), false).await.result;
    config_message(result.unwrap_err().kind);
}

#[tokio::test]
async fn the_token_endpoint_in_the_file_is_not_used() {
    let other = Server::google(|_, _| Reply::text()).await;
    let server = Server::google(|_, _| Reply::text()).await;
    for mut credentials in [user_credentials(), service_account()] {
        for name in ["token_uri", "token_url", "auth_uri", "universe_domain_url"] {
            credentials[name] = json!(format!("{}/token", other.base));
        }
        setup(&credentials, &server).send().await.result.unwrap();
    }
    assert_eq!(server.token_requests().len(), 2);
    assert!(other.requests.lock().unwrap().is_empty());
}

#[tokio::test]
async fn refused_credentials_are_an_error_without_anything_secret() {
    let server = Server::start(|request, _| {
        // Whatever it was asked with, also as it was sent: `REFRESH%2FTOKEN%2B1`.
        let form = request.form();
        let secrets: Vec<&str> = form.iter().map(|(_, value)| value.as_str()).collect();
        let sent = String::from_utf8(request.body.clone()).unwrap();
        let description = format!("Token\n has been revoked: {} {sent}", secrets.join(" "));
        let error = json!({"error": "invalid_grant", "error_description": description});
        Reply::json(400, &error)
    })
    .await;
    for (credentials, advice) in [
        (
            user_credentials(),
            "Run `gcloud auth application-default login`",
        ),
        (service_account(), "Check that the key still exists"),
    ] {
        let message = auth_message(setup(&credentials, &server).error().await);
        assert!(message.contains("invalid_grant"), "{message}");
        assert!(message.contains("has been revoked"), "{message}");
        assert!(message.contains(advice), "{message}");
        assert!(!message.contains('\n'), "{message}");
        for secret in ["CLIENT-SECRET", "REFRESH", "TOKEN", "eyJ"] {
            assert!(!message.contains(secret), "{message}");
        }
    }
    assert!(server.model_requests().is_empty());
    assert_eq!(server.token_requests().len(), 2, "it is not asked again");
}

#[tokio::test]
async fn an_answer_without_a_token_is_not_quoted() {
    let server = Server::start(|_, _| Reply::json(200, &json!({"id_token": "ID-TOKEN"}))).await;
    let mut setup = setup(&user_credentials(), &server);
    setup.cfg.retry_budget_s = Some(0.0);
    let error = setup.send().await.result.unwrap_err().to_string();
    assert!(error.contains("sent no access token"), "{error}");
    assert!(!error.contains("ID-TOKEN"), "{error}");
}

#[tokio::test]
async fn a_busy_token_endpoint_is_asked_again() {
    let server = Server::start(|request, before| match request.path.as_str() {
        "/token" if before == 0 => Reply::json(503, &json!({"error": "unavailable"})),
        "/token" => Reply::token(before + 1, 3599),
        _ => Reply::text(),
    })
    .await;
    let setup = setup(&user_credentials(), &server);
    setup.send().await.result.unwrap();
    assert_eq!(server.token_requests().len(), 2);
    assert_eq!(server.bearers(), ["Bearer ACCESS-2"]);
}

/// So a new login works in a session that is open.
#[tokio::test]
async fn the_file_is_read_again_for_a_new_token() {
    let server = Server::start(|request, before| match request.path.as_str() {
        "/token" => Reply::token(before + 1, 0),
        _ => Reply::text(),
    })
    .await;
    let setup = setup(&user_credentials(), &server);
    setup.send().await.result.unwrap();
    let mut new = user_credentials();
    new["refresh_token"] = json!("NEW-LOGIN");
    std::fs::write(&setup.credentials, new.to_string()).unwrap();
    setup.send().await.result.unwrap();
    let form = server.token_requests()[1].form();
    assert!(form.contains(&("refresh_token".into(), "NEW-LOGIN".into())));
    std::fs::remove_file(&setup.credentials).unwrap();
    let message = auth_message(setup.error().await);
    assert!(message.contains("cannot read"), "{message}");
}

/// Every file below `dir` with its content.
fn files(dir: &Path) -> Vec<(PathBuf, String)> {
    let mut found = Vec::new();
    for entry in std::fs::read_dir(dir).unwrap() {
        let path = entry.unwrap().path();
        if path.is_dir() {
            found.extend(files(&path));
        } else {
            let content = std::fs::read(&path).unwrap();
            found.push((path, String::from_utf8_lossy(&content).into_owned()));
        }
    }
    found
}

/// Runs a whole session, with errors that quote the token.
#[tokio::test]
async fn credentials_are_in_no_file_of_a_session() {
    let server = Server::google(|request, before| match before {
        0 => Reply::unauthorized(),
        1 => {
            let quoted = format!("overloaded: {:?}", request.header("authorization"));
            Reply::json(529, &json!({"error": {"message": quoted}}))
        }
        2 => Reply::text(),
        _ => {
            let quoted = format!("not allowed: {:?}", request.header("authorization"));
            Reply::json(403, &json!({"error": {"message": quoted}}))
        }
    })
    .await;
    for credentials in [user_credentials(), service_account()] {
        server.requests.lock().unwrap().clear();
        let setup = setup(&credentials, &server);
        let root = TempDir::new().unwrap();
        let mut cfg = setup.cfg.clone();
        cfg.workdir = root.path().to_path_buf();
        let mut agent = Agent::create(root.path().join("sessions"), cfg)
            .barehand_home(root.path())
            .provider(AnyProvider::Anthropic(setup.provider))
            .build()
            .unwrap();
        agent.start().unwrap();
        agent.submit_user_message("hi").unwrap();
        agent.run_turn(false).await.unwrap();
        // The cost is known: the global endpoint has Anthropic's prices, and the refused requests
        // cost nothing.
        assert!(agent.meta().cost_known && agent.meta().cost_usd > 0.0);
        assert!(agent.meta().usage_is_complete());
        agent.submit_user_message("again").unwrap();
        let _ = agent.run_turn(false).await;
        drop(agent);
        assert!(server.bearers().len() >= 4);

        let files = files(root.path());
        let has = |name: &str, text: &str| {
            let mut named = files.iter().filter(|(path, _)| path.ends_with(name));
            named.any(|(_, content)| content.contains(text))
        };
        // They are the files to look at, and the errors are in them.
        assert!(has("config.json", GOOGLE_ADC));
        assert!(has("transcript.json", "Hello"));
        assert!(has("journal.jsonl", "not allowed"));
        assert!(has("requests.jsonl", ""));
        assert!(has("blobs.jsonl", "vertex-2023-10-16"));
        let key_line = RSA_KEY.lines().nth(5).unwrap();
        for (path, content) in &files {
            for secret in ["ACCESS-", "CLIENT-SECRET", "REFRESH", "eyJ", key_line] {
                assert!(
                    !content.contains(secret),
                    "{secret} is in {}",
                    path.display()
                );
            }
        }
        drop(setup.dir);
    }
}

#[tokio::test]
async fn another_address_does_not_get_the_google_sign_in() {
    let server = Server::google(|_, _| Reply::text()).await;
    let setup = setup(&user_credentials(), &server);
    let root = TempDir::new().unwrap();
    crate::auth::save_api_key(root.path(), "anthropic", "KEY").unwrap();
    let mut agent = Agent::create(root.path().join("sessions"), setup.cfg)
        .barehand_home(root.path())
        .provider(AnyProvider::Anthropic(setup.provider))
        .build()
        .unwrap();
    let local = ModelSwitch {
        provider: Some(ProviderKind::OpenaiChat),
        api_base: Some("http://localhost:1/v1".into()),
        no_key: true,
        ..ModelSwitch::default()
    };
    agent.switch(local).unwrap();
    assert_eq!(agent.config().auth, "none");
    let recorded = &agent.meta().provider_settings[&ProviderKind::Anthropic];
    assert_eq!(recorded.auth, GOOGLE_ADC);
    let api = ModelSwitch {
        provider: Some(ProviderKind::Anthropic),
        api_base: Some("https://api.anthropic.com".into()),
        ..ModelSwitch::default()
    };
    agent.switch(api).unwrap();
    assert_eq!(agent.config().auth, "api_key");
    assert!(!agent.config().uses_vertex());
}

#[tokio::test]
async fn a_request_can_be_cancelled_while_it_waits_for_a_token() {
    let server = Server::start(|request, before| match request.path.as_str() {
        "/token" if before == 0 => Reply(200, HANG, String::new()),
        "/token" => Reply::token(before + 1, 3599),
        _ => Reply::text(),
    })
    .await;
    let setup = setup(&user_credentials(), &server);
    let cancel = CancellationToken::new();
    let abandoned = AtomicUsize::new(0);
    let count = || {
        abandoned.fetch_add(1, Ordering::SeqCst);
    };
    let (sent, ()) = tokio::join!(
        send_until(
            &setup.provider,
            &setup.cfg,
            false,
            cancel.clone(),
            Some(&count)
        ),
        async {
            while server.token_requests().is_empty() {
                tokio::time::sleep(Duration::from_millis(5)).await;
            }
            cancel.cancel();
        }
    );
    assert!(sent.result.unwrap_err().is_cancelled());
    assert!(server.model_requests().is_empty());
    assert_eq!(abandoned.load(Ordering::SeqCst), 0, "nothing can be billed");
    // The next request is not held up by it.
    setup.send().await.result.unwrap();
    assert_eq!(server.bearers(), ["Bearer ACCESS-2"]);
}

/// JSON can write any character as an escape, and an error can have JSON inside of a string.
#[tokio::test]
async fn an_escaped_token_is_not_shown_either() {
    let inner = r#"{"error": {"message": "no: \u0041CCESS-\u0031"}}"#;
    let nested = json!({"error": {"message": inner}}).to_string();
    for body in [inner.to_string(), nested] {
        let server = Server::google(move |_, _| Reply(403, "application/json", body.clone())).await;
        let error = setup(&user_credentials(), &server).send().await.result;
        let error = error.unwrap_err();
        assert_eq!(error.to_string(), "HTTP 403: no: <redacted>");
        assert!(!format!("{error:?}").contains("CCESS-"), "{error:?}");
    }
}

#[tokio::test]
async fn an_error_inside_a_reply_shows_no_token() {
    let server = Server::google(|request, _| {
        let quoted = request.header("authorization").unwrap();
        let error = json!({"type": format!("not {quoted}"), "message": format!("no: {quoted}")});
        let event = json!({"type": "error", "error": error});
        let events = format!("event: error\ndata: {event}\n\n");
        Reply(200, "text/event-stream", events)
    })
    .await;
    let mut setup = setup(&user_credentials(), &server);
    setup.cfg.stream_max_retries = 0;
    let error = setup.send().await.result.unwrap_err();
    assert_eq!(
        error.to_string(),
        "stream failure (not Bearer <redacted>): no: Bearer <redacted>"
    );
    assert!(!format!("{error:?}").contains("ACCESS-"), "{error:?}");
}

/// Neither error says anything about the history.
#[tokio::test]
async fn an_error_about_the_setup_leaves_an_edit_of_the_transcript_alone() {
    for (bad_sign_in, stream) in [(true, true), (false, true), (false, false)] {
        let server = Server::start(move |request, before| match request.path.as_str() {
            "/token" if bad_sign_in && before > 0 => {
                Reply::json(400, &json!({"error": "invalid_grant"}))
            }
            "/token" => Reply::token(before + 1, 0),
            _ if before == 0 => Reply::text(),
            _ => {
                let message = "The project is not allowed to use this model.";
                Reply::error(400, "FAILED_PRECONDITION", message)
            }
        })
        .await;
        let mut setup = setup(&user_credentials(), &server);
        setup.cfg.stream = stream;
        let root = TempDir::new().unwrap();
        let mut agent = Agent::create(root.path().join("sessions"), setup.cfg)
            .barehand_home(root.path())
            .provider(AnyProvider::Anthropic(setup.provider))
            .build()
            .unwrap();
        agent.submit_user_message("hi").unwrap();
        agent.run_turn(false).await.unwrap();
        let transcript = agent.session().transcript_path();
        let text = std::fs::read_to_string(&transcript).unwrap();
        let edited = text.replace("Hello, world.", "Goodbye, moon.");
        assert_ne!(text, edited);
        std::fs::write(&transcript, edited).unwrap();
        agent.submit_user_message("again").unwrap();
        let outcome = agent.run_turn(false).await;
        let (transcript, journal) = (
            std::fs::read_to_string(&transcript).unwrap(),
            std::fs::read_to_string(agent.session().dir.join("log/journal.jsonl")).unwrap(),
        );
        let expected = if bad_sign_in {
            "invalid_grant"
        } else {
            "\"HTTP 400: The project is not allowed to use this model.\""
        };
        assert!(journal.contains(expected), "{outcome:?}\n{journal}");
        assert!(transcript.contains("Goodbye, moon."), "{transcript}");
        assert!(transcript.contains("again"), "{transcript}");
        assert!(!transcript.contains("rejected"), "{transcript}");
    }
}

/// Vertex AI has the same status for its limit of 30 MB as for a problem with the setup.
#[tokio::test]
async fn a_request_over_the_size_limit_is_compacted() {
    for stream in [true, false] {
        let server = Server::google(|_, before| match before {
            2 => {
                let message = "The message size (30037042 bytes) exceeds 30.000MB limit.";
                Reply::error(400, "FAILED_PRECONDITION", message)
            }
            _ => Reply::text(),
        })
        .await;
        let mut setup = setup(&user_credentials(), &server);
        setup.cfg.stream = stream;
        setup.cfg.compaction.enabled = true;
        setup.cfg.compaction.keep_recent_tokens = Some(500);
        let root = TempDir::new().unwrap();
        let mut agent = Agent::create(root.path().join("sessions"), setup.cfg)
            .barehand_home(root.path())
            .provider(AnyProvider::Anthropic(setup.provider))
            .build()
            .unwrap();
        let long = "LONG ".repeat(4000);
        for message in ["hi", &long] {
            agent.submit_user_message(message).unwrap();
            agent.run_turn(false).await.unwrap();
        }
        agent.submit_user_message("again").unwrap();
        let outcome = agent.run_turn(false).await.unwrap();
        assert_eq!(outcome.text, "Hello, world.", "{outcome:?}");
        // The third turn was refused, summarized, and sent again.
        let sent = server.model_requests();
        let long = |n: usize| sent[n].json()["messages"].to_string().contains(&long);
        assert_eq!(sent.len(), 5);
        assert!(long(2) && !long(4));
    }
}

/// Each project and location has a prompt cache of its own.
#[tokio::test]
async fn a_session_that_goes_on_in_another_project_is_cold() {
    let server = Server::google(|_, _| Reply::text()).await;
    let setup = setup(&user_credentials(), &server);
    let root = TempDir::new().unwrap();
    let mut agent = Agent::create(root.path().join("sessions"), setup.cfg.clone())
        .barehand_home(root.path())
        .provider(AnyProvider::Anthropic(setup.provider))
        .build()
        .unwrap();
    agent.submit_user_message("hi").unwrap();
    agent.run_turn(false).await.unwrap();
    let dir = agent.session().dir.clone();
    let a_second_later = agent.meta().last_call_ts + 1.0;
    drop(agent);

    let mut project = setup.cfg.clone();
    project.vertex.project = Some("other".into());
    let mut location = setup.cfg.clone();
    location.vertex.location = "us".into();
    let mut api = setup.cfg.clone();
    api.auth = "none".into();
    let open = |cfg: &Config| {
        let provider = AnthropicProvider::vertex_for_test(setup.credentials.clone(), &server.base);
        Agent::open(&dir)
            .config(cfg.clone())
            .barehand_home(root.path())
            .provider(AnyProvider::Anthropic(provider))
            .build()
            .unwrap()
    };
    for (cfg, warm) in [
        (&project, false),
        (&location, false),
        (&api, false),
        (&setup.cfg, true),
    ] {
        let state = open(cfg).cache_state(a_second_later);
        assert_eq!(matches!(state, CacheState::Warm { .. }), warm, "{state:?}");
    }

    // Nor does it read the entries of the first call.
    let mut agent = open(&project);
    agent.submit_user_message("again").unwrap();
    agent.run_turn(false).await.unwrap();
    let journal = std::fs::read_to_string(dir.join("log/journal.jsonl")).unwrap();
    let events = journal
        .lines()
        .map(|line| serde_json::from_str(line).unwrap());
    let calls: Vec<Value> = events
        .filter(|e: &Value| e["kind"] == "model_call")
        .collect();
    let [first, second] = &calls[..] else {
        panic!("{journal}");
    };
    assert_eq!(second["backend"], json!(agent.meta().last_call_backend));
    assert!(first["backend"].is_string() && first["backend"] != second["backend"]);
}
