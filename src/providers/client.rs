//! TLS-configured `reqwest` client builder.

use std::sync::{Arc, LazyLock, Once, OnceLock};

use reqwest::Url;
use rustls::RootCertStore;
use rustls::pki_types::CertificateDer;
use tokio_util::sync::CancellationToken;

use super::{ModelError, ModelErrorKind};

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

/// The trust roots, and how they were chosen.
struct Roots {
    store: Arc<RootCertStore>,
    diagnostics: RootDiagnostics,
}

impl Roots {
    fn load() -> Self {
        let native = rustls_native_certs::load_native_certs();
        let (store, source) = select_roots(native.certs);
        Self {
            store: Arc::new(store),
            diagnostics: RootDiagnostics {
                source,
                native_errors: native.errors.len(),
            },
        }
    }
}

/// Loads a value once, for everyone who needs it.
struct Loader<T> {
    load: fn() -> T,
    value: OnceLock<T>,
    started: Once,
    /// Cancelled when the thread of [`Loader::start`] is done, also without a value.
    ended: CancellationToken,
}

impl<T: Send + Sync + 'static> Loader<T> {
    fn new(load: fn() -> T) -> Self {
        Self {
            load,
            value: OnceLock::new(),
            started: Once::new(),
            ended: CancellationToken::new(),
        }
    }

    /// The value. Blocks while it is loaded, here or by another thread.
    fn get(&self) -> &T {
        self.value.get_or_init(self.load)
    }

    /// Starts to load the value on a thread of its own. Nothing waits for that thread when the
    /// process ends, as the runtime would for one of its blocking threads.
    fn start(&'static self) {
        self.started.call_once(|| {
            // Also dropped if the thread panics or cannot be started. `get` then loads the value.
            let ended = self.ended.clone().drop_guard();
            let _ = std::thread::Builder::new()
                .name("certificates".into())
                .spawn(move || {
                    let _ended = ended;
                    self.get();
                });
        });
    }

    /// Waits until [`Loader::get`] does not block, without blocking the runtime. Only if the
    /// thread has failed, `get` still has to load the value.
    async fn ready(&'static self) {
        if self.value.get().is_none() {
            self.start();
            self.ended.cancelled().await;
        }
    }
}

/// Those of this process. On macOS it can take more than a second to load them.
static ROOTS: LazyLock<Loader<Roots>> = LazyLock::new(|| Loader::new(Roots::load));

/// Starts to load the certificates of the system in the background. Whoever needs them waits until
/// they are there.
pub fn preload_roots() {
    ROOTS.start();
}

/// Waits until the certificates of the system are loaded. After that, [`build_client`] does not
/// block, unless the thread that loads them has failed, and it has to do that itself.
pub async fn roots_loaded() {
    ROOTS.ready().await;
}

/// Loads the certificates of the system if that is not done yet, and blocks until they are there.
pub fn load_roots() {
    ROOTS.get();
}

/// A client that is built for its first request, so that nothing before that waits for the
/// certificates of the system. Clones share it.
#[derive(Clone)]
pub struct LazyClient(Arc<Inner>);

struct Inner {
    api_base: String,
    client: OnceLock<reqwest::Client>,
}

impl LazyClient {
    /// A client as [`build_client`] makes it.
    pub fn new(api_base: impl Into<String>) -> Self {
        Self(Arc::new(Inner {
            api_base: api_base.into(),
            client: OnceLock::new(),
        }))
    }

    /// Whether [`LazyClient::get`] has nothing to wait for.
    pub(crate) fn is_ready(&self) -> bool {
        self.0.client.get().is_some() || ROOTS.value.get().is_some()
    }

    /// The client, after a wait for the certificates if they are not loaded yet. Cancel-safe.
    pub async fn get(&self) -> Result<reqwest::Client, ModelError> {
        if let Some(client) = self.0.client.get() {
            return Ok(client.clone());
        }
        roots_loaded().await;
        let client = build_client(&self.0.api_base).map_err(|e| {
            ModelError::new(ModelErrorKind::InvalidConfig {
                message: format!("cannot set up HTTP: {}", e.without_url()),
            })
        })?;
        Ok(self.0.client.get_or_init(|| client).clone())
    }
}

impl From<reqwest::Client> for LazyClient {
    fn from(client: reqwest::Client) -> Self {
        Self(Arc::new(Inner {
            api_base: String::new(),
            client: OnceLock::from(client),
        }))
    }
}

/// Like [`build_client`], also reporting which roots were selected so callers
/// can log a silent fallback to `webpki-roots` (which drops custom corporate CAs).
#[allow(deprecated)] // the plan pins the ring provider via `builder_with_provider`
pub fn build_client_with_diagnostics(
    api_base: &str,
) -> Result<(reqwest::Client, RootDiagnostics), reqwest::Error> {
    let roots = ROOTS.get();
    let tls = rustls::ClientConfig::builder_with_provider(Arc::new(
        rustls::crypto::ring::default_provider(),
    ))
    .with_safe_default_protocol_versions()
    .expect("ring provider supports the default protocol versions")
    .with_root_certificates(roots.store.clone())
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
    Ok((builder.build()?, roots.diagnostics))
}

#[cfg(test)]
mod tests {
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::sync::{Mutex, mpsc};

    use super::*;

    fn leaked(load: fn() -> usize) -> &'static Loader<usize> {
        Box::leak(Box::new(Loader::new(load)))
    }

    #[tokio::test]
    async fn a_value_is_loaded_once_and_waiting_for_it_blocks_nothing_else() {
        static LOADS: AtomicUsize = AtomicUsize::new(0);
        static GATE: Mutex<Option<mpsc::Receiver<()>>> = Mutex::new(None);
        let (open, gate) = mpsc::channel();
        *GATE.lock().unwrap() = Some(gate);
        let loader = leaked(|| {
            let gate = GATE.lock().unwrap().take().unwrap();
            gate.recv().unwrap();
            LOADS.fetch_add(1, Ordering::SeqCst) + 1
        });
        loader.start();
        loader.start();
        // On the only thread of this runtime. One that gives up leaves the others alone.
        assert!(futures_util::FutureExt::now_or_never(loader.ready()).is_none());
        let waiting = [loader, loader].map(|l| {
            tokio::spawn(async move {
                l.ready().await;
                *l.value.get().unwrap()
            })
        });
        tokio::task::yield_now().await;
        assert!(waiting.iter().all(|w| !w.is_finished()));
        open.send(()).unwrap();
        for waiting in waiting {
            assert_eq!(waiting.await.unwrap(), 1);
        }
        loader.ready().await;
        assert_eq!(*loader.get(), 1);
        assert_eq!(LOADS.load(Ordering::SeqCst), 1);
    }

    #[tokio::test]
    async fn after_a_panic_in_the_background_the_value_is_loaded_in_place() {
        static LOADS: AtomicUsize = AtomicUsize::new(0);
        let loader = leaked(|| match LOADS.fetch_add(1, Ordering::SeqCst) {
            0 => panic!("the first time"),
            n => n,
        });
        loader.ready().await;
        assert_eq!(*loader.get(), 1);
    }

    #[tokio::test]
    async fn a_client_is_built_when_it_is_needed() {
        let lazy = LazyClient::new("https://example.com");
        assert!(lazy.0.client.get().is_none());
        lazy.get().await.unwrap();
        assert!(lazy.clone().0.client.get().is_some());
    }
}
