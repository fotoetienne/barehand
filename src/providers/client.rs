//! TLS-configured `reqwest` client builder.

use std::sync::Arc;

use reqwest::Url;
use rustls::RootCertStore;
use rustls::pki_types::CertificateDer;

/// Where the trust roots came from.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RootSource {
    Native,
    WebpkiFallback,
}

/// Build a root store from native certs, falling back to `webpki-roots` when
/// none of them parse.
pub fn select_roots(native: Vec<CertificateDer<'static>>) -> (RootCertStore, RootSource) {
    let mut store = RootCertStore::empty();
    if store.add_parsable_certificates(native).0 == 0 {
        store.extend(webpki_roots::TLS_SERVER_ROOTS.iter().cloned());
        (store, RootSource::WebpkiFallback)
    } else {
        (store, RootSource::Native)
    }
}

/// True only for `127.0.0.1`, `::1`, and `localhost`.
pub fn is_loopback_api_base(api_base: &str) -> bool {
    let Ok(url) = Url::parse(api_base) else {
        return false;
    };
    matches!(
        url.host_str().map(str::to_ascii_lowercase).as_deref(),
        Some("localhost" | "127.0.0.1" | "[::1]")
    )
}

pub fn user_agent() -> String {
    format!("barehand/{}", env!("CARGO_PKG_VERSION"))
}

/// How the trust roots were chosen, for diagnostics.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RootDiagnostics {
    pub source: RootSource,
    /// Errors hit while loading native certificates.
    pub native_errors: usize,
}

/// Connect timeout applied to every request.
pub const CONNECT_TIMEOUT: std::time::Duration = std::time::Duration::from_secs(30);

pub fn build_client(api_base: &str) -> Result<reqwest::Client, reqwest::Error> {
    build_client_with_diagnostics(api_base).map(|(c, _)| c)
}

/// The system's certificates and how many could not be read.
#[cfg(not(test))]
fn native_certs() -> (Vec<CertificateDer<'static>>, usize) {
    let native = rustls_native_certs::load_native_certs();
    (native.certs, native.errors.len())
}

/// Read once per test process: macOS takes a while to evaluate them, and crash tests open
/// hundreds of sessions.
#[cfg(test)]
fn native_certs() -> (Vec<CertificateDer<'static>>, usize) {
    static CERTS: std::sync::OnceLock<(Vec<CertificateDer<'static>>, usize)> =
        std::sync::OnceLock::new();
    CERTS
        .get_or_init(|| {
            let native = rustls_native_certs::load_native_certs();
            (native.certs, native.errors.len())
        })
        .clone()
}

/// Like [`build_client`], also reporting which roots were selected so callers
/// can log a silent fallback to `webpki-roots` (which drops custom corporate CAs).
#[allow(deprecated)] // the plan pins the ring provider via `builder_with_provider`
pub fn build_client_with_diagnostics(
    api_base: &str,
) -> Result<(reqwest::Client, RootDiagnostics), reqwest::Error> {
    let (native, native_errors) = native_certs();
    let (roots, source) = select_roots(native);
    let tls = rustls::ClientConfig::builder_with_provider(Arc::new(
        rustls::crypto::ring::default_provider(),
    ))
    .with_safe_default_protocol_versions()
    .expect("ring provider supports the default protocol versions")
    .with_root_certificates(roots)
    .with_no_client_auth();

    let mut builder = reqwest::Client::builder()
        .use_preconfigured_tls(tls)
        .user_agent(user_agent())
        .connect_timeout(CONNECT_TIMEOUT)
        // A redirect would forward custom headers (such as the cache-key
        // `session_id`) and re-POST the whole prompt to another host.
        .redirect(reqwest::redirect::Policy::none());
    if is_loopback_api_base(api_base) {
        builder = builder.no_proxy();
    }
    Ok((
        builder.build()?,
        RootDiagnostics {
            source,
            native_errors,
        },
    ))
}
