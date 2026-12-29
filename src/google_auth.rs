//! Access tokens for Google Cloud, from Application Default Credentials: the file that
//! `gcloud auth application-default login` writes, or the key of a service account.
//!
//! See https://docs.cloud.google.com/docs/authentication/application-default-credentials and
//! https://developers.google.com/identity/protocols/oauth2/service-account (checked 2026-12-24).
//!
//! The credentials are secret, and so is what is made from them. They go to [`TOKEN_URL`] and
//! nowhere else, whatever `token_uri` in the file says. No type here has `Debug`, and no error has
//! anything from the file but the name of a known type of credentials.

use std::ffi::OsString;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use base64::Engine as _;
use base64::prelude::BASE64_URL_SAFE_NO_PAD;
use reqwest::StatusCode;
use reqwest::header::{ACCEPT, HeaderValue, RETRY_AFTER};
use rustls::SignatureScheme;
use rustls::pki_types::PrivateKeyDer;
use rustls::pki_types::pem::PemObject as _;
use rustls::sign::Signer;
use serde_json::{Value, json};
use tokio::sync::Mutex;

use crate::auth::AuthError;
use crate::providers::client::LazyClient;
use crate::providers::retry::{connection_error, parse_retry_after};
use crate::providers::{ModelError, ModelErrorKind};

const CREDENTIALS_ENV: &str = "GOOGLE_APPLICATION_CREDENTIALS";
const LOGIN: &str = "gcloud auth application-default login";

/// The host of [`TOKEN_URL`].
pub(crate) const TOKEN_HOST: &str = "oauth2.googleapis.com";
/// Also the audience of the signed request for a token.
const TOKEN_URL: &str = "https://oauth2.googleapis.com/token";
const SCOPE: &str = "https://www.googleapis.com/auth/cloud-platform";
/// How long a signed request for a token is valid, in seconds. Google allows no more.
const ASSERTION_LIFETIME_S: u64 = 3600;
const TOKEN_TIMEOUT: Duration = Duration::from_secs(30);
/// How long before its end a token is replaced.
const RENEW_EARLY: Duration = Duration::from_secs(300);
/// How much of an error description from Google is shown.
const MAX_DESCRIPTION: usize = 300;

/// An access token.
#[derive(Clone)]
pub(crate) struct Token {
    secret: Arc<str>,
    /// The value of the `Authorization` header. Marked as sensitive.
    pub(crate) bearer: HeaderValue,
    /// The project that the credentials name for quota and billing: `x-goog-user-project`.
    pub(crate) quota_project: Option<HeaderValue>,
}

impl Token {
    /// `text` without the token.
    pub(crate) fn redact(&self, text: &str) -> String {
        redact(text, &self.secret)
    }
}

/// `text` without `secret`, also where a character of it is written as in a JSON string (`\u0041`,
/// `\/`) or in a form (`%2F`). Reading an error decodes the former. Tokens and credentials have no
/// character that starts one of these.
fn redact(text: &str, secret: &str) -> String {
    let mut redacted = String::with_capacity(text.len());
    let mut rest = text;
    while let Some(next) = rest.chars().next() {
        match secret.chars().try_fold(rest, strip_char) {
            Some(after) if !secret.is_empty() => {
                redacted.push_str("<redacted>");
                rest = after;
            }
            _ => {
                redacted.push(next);
                rest = &rest[next.len_utf8()..];
            }
        }
    }
    redacted
}

/// What follows `c` at the start of `text`, however it is written there.
fn strip_char(text: &str, c: char) -> Option<&str> {
    if let Some(rest) = text.strip_prefix(c) {
        return Some(rest);
    }
    if let Some(code) = text.strip_prefix('%') {
        return strip_code(code, 2, c);
    }
    // More than one if the JSON is itself in a JSON string.
    let escaped = text.trim_start_matches('\\');
    if escaped.len() == text.len() {
        return None;
    }
    let code = escaped.strip_prefix('u');
    code.and_then(|code| strip_code(code, 4, c))
        .or_else(|| escaped.strip_prefix(c))
}

/// What follows the number of `c`, in hexadecimal `digits`, at the start of `text`.
fn strip_code(text: &str, digits: usize, c: char) -> Option<&str> {
    let (code, rest) = text.split_at_checked(digits)?;
    let is_hex = code.bytes().all(|b| b.is_ascii_hexdigit());
    (is_hex && u32::from_str_radix(code, 16) == Ok(c.into())).then_some(rest)
}

struct Cached {
    token: Token,
    /// This and `expires_at` are by the system's clock, which goes on while the computer sleeps.
    renew_at: SystemTime,
    expires_at: SystemTime,
}

/// Gets access tokens and keeps the current one in memory.
pub(crate) struct GoogleAuth {
    client: LazyClient,
    source: Source,
    cached: Mutex<Option<Cached>>,
    /// Instead of [`TOKEN_URL`].
    #[cfg(test)]
    token_url: String,
}

impl GoogleAuth {
    /// Finds the credentials and checks that they are of a supported type. Sends nothing.
    /// `client` must not follow redirects.
    pub(crate) fn new(client: LazyClient) -> Result<Self, AuthError> {
        Ok(Self {
            client,
            source: checked_source().map_err(AuthError::Google)?,
            cached: Mutex::new(None),
            #[cfg(test)]
            token_url: TOKEN_URL.to_string(),
        })
    }

    /// With the credentials in the file `path`, and `token_url` in place of [`TOKEN_URL`].
    #[cfg(test)]
    pub(crate) fn for_test(client: LazyClient, path: PathBuf, token_url: String) -> Self {
        Self {
            client,
            source: Source::Env(path),
            cached: Mutex::new(None),
            token_url,
        }
    }

    #[cfg(not(test))]
    fn token_url(&self) -> &str {
        TOKEN_URL
    }

    #[cfg(test)]
    fn token_url(&self) -> &str {
        &self.token_url
    }

    /// The token in memory, or a new one if there is none or its end is near.
    pub(crate) async fn token(&self) -> Result<Token, ModelError> {
        // Held while a token is fetched, so that two requests do not both get one.
        let mut cached = self.cached.lock().await;
        if let Some(cached) = &*cached
            && SystemTime::now() < cached.renew_at
        {
            return Ok(cached.token.clone());
        }
        let new = match (self.fetch().await, &*cached) {
            (Ok(new), _) => new,
            // The old one still works, and the next request tries again.
            (Err(e), Some(old))
                if !matches!(e.kind, ModelErrorKind::AuthMissing { .. })
                    && SystemTime::now() < old.expires_at =>
            {
                return Ok(old.token.clone());
            }
            (Err(e), _) => return Err(e),
        };
        let token = new.token.clone();
        *cached = Some(new);
        Ok(token)
    }

    /// Makes the next [`Self::token`] get a new one, unless that has happened since `refused` was
    /// given out.
    pub(crate) async fn forget(&self, refused: &Token) {
        let mut cached = self.cached.lock().await;
        if cached
            .as_ref()
            .is_some_and(|cached| cached.token.secret == refused.secret)
        {
            *cached = None;
        }
    }

    async fn fetch(&self) -> Result<Cached, ModelError> {
        let refused = |message| ModelError::new(ModelErrorKind::AuthMissing { message });
        // Read each time: a new login works without a restart.
        let credentials = self.source.read().map_err(refused)?;
        let asked_at = SystemTime::now();
        let grant = credentials.grant(asked_at).map_err(refused)?;
        let client = self.client.get().await?;
        let request = client
            .post(self.token_url())
            .header(ACCEPT, "application/json")
            .form(&grant);
        let answer = async {
            let resp = request.send().await?;
            let status = resp.status();
            let retry_after = resp
                .headers()
                .get(RETRY_AFTER)
                .and_then(|v| v.to_str().ok())
                .and_then(|v| parse_retry_after(v, SystemTime::now()));
            Ok((status, retry_after, resp.bytes().await?))
        };
        let (status, retry_after, body) = match tokio::time::timeout(TOKEN_TIMEOUT, answer).await {
            Ok(Ok(answer)) => answer,
            Ok(Err(e)) => return Err(while_getting_a_token(connection_error(&e, false))),
            Err(_) => {
                return Err(while_getting_a_token(ModelError::new(
                    ModelErrorKind::Connection {
                        message: format!("no answer for {TOKEN_TIMEOUT:?}"),
                        is_local_refused: false,
                        is_tls_cert: false,
                        is_network_down: false,
                    },
                )));
            }
        };
        if status.is_success() {
            // The error would quote the answer.
            return credentials.accept(&body, asked_at).ok_or_else(|| {
                ModelError::new(ModelErrorKind::JsonDecode {
                    message: "Google's token endpoint sent no access token".to_string(),
                })
            });
        }
        let reason = refusal(status, &body, &grant);
        Err(ModelError::new(match status.as_u16() {
            // These pass. Any other status must not look like an answer of the model's API,
            // where an HTTP 400 can mean that the history is wrong.
            code @ (408 | 429 | 500..=599) => ModelErrorKind::HttpStatus {
                status: code,
                body: format!("Google's token endpoint: {reason}"),
                retry_after,
            },
            _ => ModelErrorKind::AuthMissing {
                message: format!(
                    "Google refused {}: {reason}. {}",
                    credentials.name(),
                    credentials.advice()
                ),
            },
        }))
    }
}

/// Says that the connection was not one to the model's API.
fn while_getting_a_token(mut error: ModelError) -> ModelError {
    if let ModelErrorKind::Connection { message, .. } = &mut error.kind {
        *message = format!("getting a Google access token from {TOKEN_HOST}: {message}");
    }
    error
}

/// What the token endpoint said, without anything secret in `grant`, which it was asked with.
fn refusal(status: StatusCode, body: &[u8], grant: &[(&str, String)]) -> String {
    let body: Value = serde_json::from_slice(body).unwrap_or_default();
    let said = ["error", "error_description"]
        .iter()
        .filter_map(|key| body.get(key)?.as_str());
    let mut said = said.collect::<Vec<_>>().join(", ");
    // First, so that none is left inside of a secret.
    said.retain(|c| !c.is_control());
    for (key, value) in grant {
        if !matches!(*key, "grant_type" | "client_id") {
            said = redact(&said, value);
        }
    }
    let said: String = said.chars().take(MAX_DESCRIPTION).collect();
    let said = said.trim_end_matches('.');
    if said.is_empty() {
        format!("HTTP {}", status.as_u16())
    } else {
        format!("HTTP {}, {said}", status.as_u16())
    }
}

/// Whether there are credentials that can be used. Sends nothing.
pub(crate) fn check() -> Result<(), String> {
    checked_source().map(|_| ())
}

fn checked_source() -> Result<Source, String> {
    let source = Source::find(|name| std::env::var_os(name))?;
    source.read()?;
    Ok(source)
}

/// Which file has the credentials.
enum Source {
    /// The one that [`CREDENTIALS_ENV`] names.
    Env(PathBuf),
    /// The one that [`LOGIN`] writes.
    Login(PathBuf),
}

impl Source {
    /// Looks where Google's libraries do, but does not ask the metadata server of a cloud VM.
    fn find(env: impl Fn(&str) -> Option<OsString>) -> Result<Self, String> {
        let env = |name: &str| env(name).filter(|value| !value.is_empty());
        if let Some(path) = env(CREDENTIALS_ENV) {
            return Ok(Self::Env(path.into()));
        }
        let dir = env("CLOUDSDK_CONFIG")
            .map(PathBuf::from)
            .or_else(|| Some(Path::new(&env("HOME")?).join(".config/gcloud")))
            .ok_or("no Google credentials: HOME is not set")?;
        Ok(Self::Login(
            dir.join("application_default_credentials.json"),
        ))
    }

    fn read(&self) -> Result<Credentials, String> {
        let (Self::Env(path) | Self::Login(path)) = self;
        let raw = std::fs::read(path).map_err(|e| match self {
            Self::Login(_) if e.kind() == std::io::ErrorKind::NotFound => format!(
                "no Google credentials: run `{LOGIN}`, or set {CREDENTIALS_ENV} to the file \
                 with the key of a service account"
            ),
            _ => format!("cannot read {self}: {}", e.kind()),
        })?;
        Credentials::parse(&raw).map_err(|e| format!("cannot use {self}: {e}"))
    }
}

impl std::fmt::Display for Source {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            // Not its value, which can be the credentials themselves by mistake.
            Self::Env(_) => write!(f, "the Google credentials that {CREDENTIALS_ENV} names"),
            Self::Login(path) => write!(f, "the Google credentials in {}", path.display()),
        }
    }
}

/// What the file has.
struct Credentials {
    kind: Kind,
    quota_project: Option<HeaderValue>,
}

enum Kind {
    User {
        client_id: String,
        client_secret: String,
        refresh_token: String,
    },
    ServiceAccount {
        email: String,
        key_id: Option<String>,
        key: Box<dyn Signer>,
    },
}

impl Credentials {
    fn parse(raw: &[u8]) -> Result<Self, String> {
        /// Those that Google's libraries also take.
        const UNSUPPORTED: &[&str] = &[
            "external_account",
            "external_account_authorized_user",
            "impersonated_service_account",
            "gdch_service_account",
        ];
        // Not its message, which can quote the file.
        let file: Value = serde_json::from_slice(raw)
            .map_err(|e| format!("invalid JSON (line {}, column {})", e.line(), e.column()))?;
        let field = |name: &str| {
            let value = file.get(name).and_then(Value::as_str);
            value.filter(|v| !v.is_empty()).map(str::to_string)
        };
        let need = |name: &str| field(name).ok_or_else(|| format!("it has no {name}"));
        let kind = match file.get("type").and_then(Value::as_str) {
            Some("authorized_user") => Kind::User {
                client_id: need("client_id")?,
                client_secret: need("client_secret")?,
                refresh_token: need("refresh_token")?,
            },
            Some("service_account") => Kind::ServiceAccount {
                email: need("client_email")?,
                key_id: field("private_key_id"),
                key: rsa_signer(&need("private_key")?)?,
            },
            other => {
                let what = match other.filter(|name| UNSUPPORTED.contains(name)) {
                    Some(name) => format!("credentials of the type {name} are not supported"),
                    None => "it is not a file of a known type".to_string(),
                };
                return Err(format!(
                    "{what}. Use the ones that `{LOGIN}` writes, or the key of a service account"
                ));
            }
        };
        // Its token endpoint and its Vertex AI have other addresses.
        if field("universe_domain").is_some_and(|domain| domain != "googleapis.com") {
            return Err("it is for another cloud than googleapis.com".to_string());
        }
        let quota_project = field("quota_project_id")
            .map(|id| HeaderValue::from_str(&id))
            .transpose()
            .map_err(|_| "its quota_project_id is invalid")?;
        Ok(Self {
            kind,
            quota_project,
        })
    }

    /// The form that asks for a token.
    fn grant(&self, now: SystemTime) -> Result<Vec<(&'static str, String)>, String> {
        Ok(match &self.kind {
            Kind::User {
                client_id,
                client_secret,
                refresh_token,
            } => vec![
                ("grant_type", "refresh_token".to_string()),
                ("client_id", client_id.clone()),
                ("client_secret", client_secret.clone()),
                ("refresh_token", refresh_token.clone()),
            ],
            Kind::ServiceAccount { email, key_id, key } => {
                let now = now.duration_since(UNIX_EPOCH).map_or(0, |d| d.as_secs());
                let mut header = json!({"alg": "RS256", "typ": "JWT"});
                if let Some(id) = key_id {
                    header["kid"] = json!(id);
                }
                let claims = json!({
                    "iss": email,
                    "scope": SCOPE,
                    "aud": TOKEN_URL,
                    "iat": now,
                    "exp": now + ASSERTION_LIFETIME_S,
                });
                let encode = |part: &[u8]| BASE64_URL_SAFE_NO_PAD.encode(part);
                let signed = format!(
                    "{}.{}",
                    encode(header.to_string().as_bytes()),
                    encode(claims.to_string().as_bytes())
                );
                let signature = key
                    .sign(signed.as_bytes())
                    .map_err(|_| "cannot sign with the private key of the service account")?;
                vec![
                    (
                        "grant_type",
                        "urn:ietf:params:oauth:grant-type:jwt-bearer".to_string(),
                    ),
                    ("assertion", format!("{signed}.{}", encode(&signature))),
                ]
            }
        })
    }

    /// The token in the answer `body` to a request made at `asked_at`.
    fn accept(&self, body: &[u8], asked_at: SystemTime) -> Option<Cached> {
        let body: Value = serde_json::from_slice(body).ok()?;
        let secret = body.get("access_token")?.as_str()?;
        if secret.is_empty() {
            return None;
        }
        let mut bearer = HeaderValue::from_str(&format!("Bearer {secret}")).ok()?;
        bearer.set_sensitive(true);
        let lifetime = body.get("expires_in").and_then(Value::as_u64).unwrap_or(0);
        let lifetime = Duration::from_secs(lifetime.min(24 * 3600));
        Some(Cached {
            token: Token {
                secret: secret.into(),
                bearer,
                quota_project: self.quota_project.clone(),
            },
            renew_at: asked_at + (lifetime - RENEW_EARLY.min(lifetime / 2)),
            expires_at: asked_at + lifetime,
        })
    }

    fn name(&self) -> &'static str {
        match self.kind {
            Kind::User { .. } => "the credentials of the Google account",
            Kind::ServiceAccount { .. } => "the key of the service account",
        }
    }

    fn advice(&self) -> String {
        match self.kind {
            Kind::User { .. } => format!("Run `{LOGIN}` to sign in again"),
            Kind::ServiceAccount { .. } => {
                "Check that the key still exists and that the clock of this computer is right"
                    .to_string()
            }
        }
    }
}

/// Signs with the RSA key `pem`, with SHA-256 and the PKCS #1 padding.
fn rsa_signer(pem: &str) -> Result<Box<dyn Signer>, String> {
    PrivateKeyDer::from_pem_slice(pem.as_bytes())
        .ok()
        .and_then(|der| rustls::crypto::ring::sign::any_supported_type(&der).ok())
        .and_then(|key| key.choose_scheme(&[SignatureScheme::RSA_PKCS1_SHA256]))
        .ok_or_else(|| "its private_key is not an RSA key in PEM format".to_string())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn user() -> Value {
        json!({
            "type": "authorized_user",
            "client_id": "ID",
            "client_secret": "CLIENT-SECRET",
            "refresh_token": "REFRESH",
        })
    }

    fn parse(file: &Value) -> Result<Credentials, String> {
        Credentials::parse(file.to_string().as_bytes())
    }

    #[test]
    fn the_file_is_looked_for_where_google_libraries_do() {
        let find = |vars: &[(&str, &str)]| {
            let source = Source::find(|name| {
                let var = vars.iter().find(|(key, _)| *key == name);
                var.map(|(_, value)| value.into())
            });
            source.map(|source| match source {
                Source::Env(path) => format!("env {}", path.display()),
                Source::Login(path) => format!("login {}", path.display()),
            })
        };
        let home = ("HOME", "/me");
        let default = "login /me/.config/gcloud/application_default_credentials.json";
        assert_eq!(find(&[home]).unwrap(), default);
        assert_eq!(find(&[home, (CREDENTIALS_ENV, "")]).unwrap(), default);
        let gcloud = ("CLOUDSDK_CONFIG", "/gcloud");
        assert_eq!(
            find(&[home, gcloud]).unwrap(),
            "login /gcloud/application_default_credentials.json"
        );
        let key = (CREDENTIALS_ENV, "/key.json");
        assert_eq!(find(&[home, gcloud, key]).unwrap(), "env /key.json");
        assert!(find(&[]).is_err());
    }

    #[test]
    fn a_missing_file_says_how_to_sign_in_and_shows_no_value_of_a_variable() {
        let dir = tempfile::tempdir().unwrap();
        let missing = dir.path().join("SECRET.json");
        let error = Source::Login(missing.clone()).read().err().unwrap();
        assert!(error.contains(LOGIN), "{error}");
        // Someone may have put the key itself there.
        let error = Source::Env(missing).read().err().unwrap();
        assert!(error.contains(CREDENTIALS_ENV), "{error}");
        assert!(!error.contains("SECRET"), "{error}");
    }

    #[test]
    fn other_credentials_are_a_clear_error() {
        let error = |change: &dyn Fn(&mut Value)| {
            let mut file = user();
            change(&mut file);
            let error = parse(&file).err().unwrap();
            assert!(!error.contains("SECRET"), "{error}");
            error
        };
        for kind in [
            "external_account",
            "impersonated_service_account",
            "gdch_service_account",
        ] {
            let error = error(&|file| file["type"] = json!(kind));
            assert!(error.contains(kind), "{error}");
            assert!(error.contains("not supported"), "{error}");
            assert!(error.contains(LOGIN), "{error}");
        }
        let unknown = error(&|file| file["type"] = json!("SECRET"));
        assert!(unknown.contains("not a file of a known type"), "{unknown}");
        // Such as the file of an OAuth client.
        let none = error(&|file| *file = json!({"installed": {"client_secret": "SECRET"}}));
        assert!(none.contains("not a file of a known type"), "{none}");
        let field = error(&|file| file["refresh_token"] = json!(""));
        assert_eq!(field, "it has no refresh_token");
        let cloud = error(&|file| file["universe_domain"] = json!("example.goog"));
        assert!(cloud.contains("another cloud"), "{cloud}");
        let project = error(&|file| file["quota_project_id"] = json!("a\nb"));
        assert!(project.contains("quota_project_id"), "{project}");
        let key = error(&|file| {
            *file =
                json!({"type": "service_account", "client_email": "a", "private_key": "SECRET"});
        });
        assert!(key.contains("not an RSA key"), "{key}");
        let broken = Credentials::parse(b"{\"refresh_token\": \"SECRET\" 1}");
        let broken = broken.err().unwrap();
        assert!(broken.contains("line 1") && !broken.contains("SECRET"));
    }

    #[test]
    fn a_secret_is_removed_however_it_is_written() {
        let secret = "1/aB+9";
        for written in [
            "1/aB+9",
            r"1\/aB+9",
            r"\u0031/\u0061B\u002b9",
            r"\u0031\u002F\u0061\u0042\u002B\u0039",
            // JSON inside of a JSON string, once and twice.
            r"1\\\/aB\\u002b9",
            r"\\\\u0031/aB+9",
            "1%2FaB%2B9",
            "1%2faB%2b9",
        ] {
            let text = format!("é{written}{written}, \\n%");
            let want = "é<redacted><redacted>, \\n%";
            assert_eq!(redact(&text, secret), want, "{written}");
        }
        for other in [
            "1/aB+8",
            "1/aB",
            "1%2FaB%2",
            "1%é",
            r"1\u002",
            r"1\u+02faB+9",
            r"\",
            "",
        ] {
            assert_eq!(redact(other, secret), other);
        }
        assert_eq!(redact("text", ""), "text");
    }

    /// Near the end of a token, when Google cannot be reached.
    #[tokio::test]
    async fn a_token_is_used_until_its_end_if_there_is_no_new_one() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("credentials.json");
        std::fs::write(&path, user().to_string()).unwrap();
        // Nothing listens there.
        let base = "http://127.0.0.1:1";
        let client = LazyClient::new(base);
        let auth = GoogleAuth::for_test(client, path.clone(), format!("{base}/token"));
        let error = auth.token().await.err().unwrap();
        assert!(error.to_string().contains(TOKEN_HOST), "{error}");
        assert!(matches!(error.kind, ModelErrorKind::Connection { .. }));

        let body = br#"{"access_token": "OLD", "expires_in": 3600}"#;
        let minutes = |n: u64| Duration::from_secs(60 * n);
        let mut got = Vec::new();
        for age in [57, 61] {
            let asked_at = SystemTime::now() - minutes(age);
            let old = parse(&user()).unwrap().accept(body, asked_at);
            *auth.cached.lock().await = old;
            got.push(auth.token().await.ok().map(|token| token.redact("OLD")));
        }
        assert_eq!(got, [Some("<redacted>".to_string()), None]);

        // Not if the credentials cannot be used any more.
        let asked_at = SystemTime::now() - minutes(57);
        *auth.cached.lock().await = parse(&user()).unwrap().accept(body, asked_at);
        std::fs::remove_file(path).unwrap();
        assert!(auth.token().await.is_err());
    }

    #[test]
    fn a_token_is_replaced_before_its_end() {
        let credentials = parse(&user()).unwrap();
        let renewed_after = |expires_in: Value| {
            let body = json!({"access_token": "a", "expires_in": expires_in}).to_string();
            let cached = credentials.accept(body.as_bytes(), UNIX_EPOCH).unwrap();
            assert!(cached.token.bearer.is_sensitive());
            let after = cached.renew_at.duration_since(UNIX_EPOCH).unwrap();
            after.as_secs()
        };
        assert_eq!(renewed_after(json!(3600)), 3300);
        assert_eq!(renewed_after(json!(100)), 50);
        // Not kept if it is not known how long it is valid.
        assert_eq!(renewed_after(Value::Null), 0);
        // Without an overflow.
        assert!(renewed_after(json!(u64::MAX)) <= 24 * 3600);
        for body in [
            "",
            "{}",
            r#"{"access_token": 1}"#,
            r#"{"access_token": ""}"#,
            r#"{"access_token": "a\nb"}"#,
        ] {
            assert!(credentials.accept(body.as_bytes(), UNIX_EPOCH).is_none());
        }
    }
}
