//! The single unified retry loop every provider's `send` runs inside.
//!
//! One `loop`, never nested. [`barehand_core::retry::RetryState`] owns every
//! decision; this module maps errors to its classes, sleeps (cancellably), and
//! reports total sleep so callers can exclude it from model latency.

use std::error::Error as StdError;
use std::io;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, SystemTime};

use barehand_core::retry::{
    JITTER_MAX_PERMILLE, JITTER_MIN_PERMILLE, RetryDecision, RetryErrorClass, RetryLimits,
    RetryState,
};
use rand::Rng;
use serde_json::Value;
use tokio_util::sync::CancellationToken;

use super::{ModelError, ModelErrorKind, StreamEvent};
use crate::config::Config;

pub type Observer<'a> = Option<&'a (dyn Fn(StreamEvent) + Send + Sync)>;

/// Handed to each attempt so it can record that response bytes arrived.
#[derive(Debug, Clone, Default)]
pub struct ResponseStarted(Arc<AtomicBool>);

impl ResponseStarted {
    pub fn mark(&self) {
        self.0.store(true, Ordering::SeqCst);
    }
    pub fn get(&self) -> bool {
        self.0.load(Ordering::SeqCst)
    }
}

/// Result of the loop plus the time spent sleeping between attempts.
#[derive(Debug)]
pub struct Retried<T> {
    pub result: Result<T, ModelError>,
    /// Total backoff sleep; callers subtract it from `model_latency_s`.
    pub retry_sleep: Duration,
    /// How long after the start of the loop the last attempt began: the waits and the failed
    /// attempts before it.
    pub last_attempt_after: Duration,
}

impl<T> Retried<T> {
    /// For a request that failed before its first attempt.
    pub(crate) fn not_sent(err: ModelError) -> Self {
        Self {
            result: Err(err),
            retry_sleep: Duration::ZERO,
            last_attempt_after: Duration::ZERO,
        }
    }
}

pub fn limits_from_config(cfg: &Config) -> RetryLimits {
    RetryLimits {
        request_max: cfg.request_max_retries,
        stream_max: cfg.stream_max_retries,
        unbounded_connection: cfg.unbounded_connection_retries,
        // Negative or NaN budgets mean "no retrying", never "unlimited".
        budget_ms: cfg.retry_budget_s.map(|s| {
            if s.is_nan() || s <= 0.0 {
                0
            } else {
                (s * 1000.0).min(u64::MAX as f64) as u64
            }
        }),
    }
}

/// Map a provider error onto the pure state machine's classes.
pub fn classify(kind: &ModelErrorKind) -> RetryErrorClass {
    fn ms(d: &Option<Duration>) -> Option<u64> {
        // Round up so a sub-millisecond excess over 600 s still fails fast and
        // the server's minimum delay is never shortened.
        d.map(|d| u64::try_from(d.as_nanos().div_ceil(1_000_000)).unwrap_or(u64::MAX))
    }
    // Quota exhaustion is never retried (design spec section 7, retry rule 5), even as a 429.
    if kind.is_unretryable_quota() {
        return RetryErrorClass::Fatal;
    }
    match kind {
        ModelErrorKind::HttpStatus {
            status,
            retry_after,
            ..
        } => match *status {
            408 | 409 | 429 => RetryErrorClass::StreamRetryable {
                retry_after_ms: ms(retry_after),
            },
            500..=599 if retry_after.is_some() => RetryErrorClass::StreamRetryable {
                retry_after_ms: ms(retry_after),
            },
            500..=599 => RetryErrorClass::Transient,
            _ => RetryErrorClass::Fatal,
        },
        ModelErrorKind::StreamFailure {
            code,
            body,
            retry_after,
        } => {
            if code.as_deref().is_some_and(is_fatal_stream_code)
                || super::is_validation_failure(code.as_deref(), body)
            {
                RetryErrorClass::Fatal
            } else {
                RetryErrorClass::StreamRetryable {
                    retry_after_ms: ms(retry_after),
                }
            }
        }
        ModelErrorKind::StreamInterrupted { .. } => RetryErrorClass::StreamRetryable {
            retry_after_ms: None,
        },
        ModelErrorKind::Connection {
            is_local_refused,
            is_tls_cert,
            is_network_down,
            ..
        } => {
            if *is_tls_cert {
                RetryErrorClass::TlsCert
            } else if *is_local_refused {
                RetryErrorClass::LocalRefused
            } else if *is_network_down {
                RetryErrorClass::NetworkDown
            } else {
                RetryErrorClass::Transient
            }
        }
        ModelErrorKind::JsonDecode { .. } => RetryErrorClass::Json,
        ModelErrorKind::AuthMissing { .. }
        | ModelErrorKind::InvalidConfig { .. }
        | ModelErrorKind::Cancelled => RetryErrorClass::Fatal,
    }
}

/// Stream-failure codes where repeating the request cannot help.
// TODO(phase4): replace this allowlist with the Phase 4 error classifiers.
fn is_fatal_stream_code(code: &str) -> bool {
    matches!(
        code,
        "context_length_exceeded"
            | "invalid_prompt"
            | "invalid_request_error"
            | "invalid_api_key"
            | "authentication_error"
            | "permission_error"
            | "insufficient_quota"
            | "model_not_found"
            | "billing_hard_limit_reached"
            | "content_policy_violation"
            | "content_filter"
            | "validation_error"
            | "invalid_request"
            | "unauthorized"
            | "permission_denied"
            | "not_found_error"
            // OpenRouter puts the upstream HTTP status in `code`.
            | "400"
            | "401"
            | "402"
            | "403"
            | "404"
            | "413"
            | "422"
    )
}

/// Run `attempt` until it succeeds or the retry state machine gives up.
///
/// `attempt` is an async closure, so it may borrow mutable state (such as a
/// call trace) across the future it returns. It receives a fresh [`ResponseStarted`] each time and must call
/// [`ResponseStarted::mark`] once response bytes have arrived.
pub async fn run_with_retry<T>(
    cfg: &Config,
    observer: Observer<'_>,
    cancel: &CancellationToken,
    attempt: impl AsyncFnMut(ResponseStarted) -> Result<T, ModelError>,
) -> Retried<T> {
    run_with_retry_jittered(cfg, observer, cancel, attempt, || {
        rand::rng().random_range(JITTER_MIN_PERMILLE..=JITTER_MAX_PERMILLE)
    })
    .await
}

/// [`run_with_retry`] with the jitter source (per mille) injected, so tests
/// can pin it. Sleeps use `tokio::time`, so tests may pause the clock.
pub async fn run_with_retry_jittered<T>(
    cfg: &Config,
    observer: Observer<'_>,
    cancel: &CancellationToken,
    mut attempt: impl AsyncFnMut(ResponseStarted) -> Result<T, ModelError>,
    mut jitter_permille: impl FnMut() -> u32,
) -> Retried<T> {
    let mut state = RetryState::new(limits_from_config(cfg));
    let mut retry_sleep = Duration::ZERO;
    let loop_start = tokio::time::Instant::now();
    loop {
        let last_attempt_after = loop_start.elapsed();
        let started = ResponseStarted::default();
        let outcome = tokio::select! {
            biased;
            _ = cancel.cancelled() => Err(ModelError::cancelled()),
            r = attempt(started.clone()) => r,
        };
        let err = match outcome {
            Ok(v) => {
                return Retried {
                    result: Ok(v),
                    retry_sleep,
                    last_attempt_after,
                };
            }
            Err(e) => e,
        };
        if err.is_cancelled() {
            return Retried {
                result: Err(err),
                retry_sleep,
                last_attempt_after,
            };
        }
        state.set_jitter_permille(jitter_permille());
        // The budget counts retry sleep only, never time spent in attempts.
        let elapsed_ms = u64::try_from(retry_sleep.as_millis()).unwrap_or(u64::MAX);
        let network_waits = state.connection_retries();
        match state.on_error(classify(&err.kind), started.get(), elapsed_ms) {
            RetryDecision::Fail(_) => {
                return Retried {
                    result: Err(err),
                    retry_sleep,
                    last_attempt_after,
                };
            }
            RetryDecision::Retry {
                sleep_ms,
                emit_reset,
            } => {
                if let Some(obs) = observer {
                    let waits = state.connection_retries();
                    if emit_reset {
                        obs(StreamEvent::Reset);
                    }
                    obs(StreamEvent::Retrying {
                        error: err.to_string(),
                        delay_ms: sleep_ms,
                        network_wait: (waits > network_waits).then_some(waits),
                    });
                }
                let slept = tokio::time::Instant::now();
                let cancelled = tokio::select! {
                    biased;
                    _ = cancel.cancelled() => true,
                    _ = tokio::time::sleep(Duration::from_millis(sleep_ms)) => false,
                };
                retry_sleep += slept.elapsed();
                if cancelled {
                    return Retried {
                        result: Err(ModelError::cancelled()),
                        retry_sleep,
                        last_attempt_after,
                    };
                }
            }
        }
    }
}

/// Parse a `Retry-After` header: positive decimal seconds or an IMF-fixdate.
/// Dates in the past give `None`.
pub fn parse_retry_after(value: &str, now: SystemTime) -> Option<Duration> {
    let value = value.trim();
    if let Ok(secs) = value.parse::<f64>() {
        // Clamp so absurd values stay representable; they still exceed 600s.
        // Infinity and overflow still mean "far too long", so they fail fast.
        return (secs > 0.0).then(|| Duration::from_secs_f64(secs.min(1e9)));
    }
    let when = httpdate::parse_http_date(value).ok()?;
    when.duration_since(now).ok().filter(|d| !d.is_zero())
}

/// Find a positive `retry_after_ms` in an error body, at the top level or
/// nested under `error` / `response`.
pub fn retry_after_ms_from_body(body: &str) -> Option<Duration> {
    fn find(v: &Value, depth: usize) -> Option<f64> {
        let map = v.as_object()?;
        if let Some(ms) = map.get("retry_after_ms").and_then(Value::as_f64) {
            return Some(ms);
        }
        if depth == 0 {
            return None;
        }
        ["error", "response"]
            .iter()
            .find_map(|k| map.get(*k).and_then(|v| find(v, depth - 1)))
    }
    let value: Value = serde_json::from_str(body).ok()?;
    let ms = find(&value, 2)?;
    (ms.is_finite() && ms > 0.0).then(|| Duration::from_secs_f64((ms / 1000.0).min(1e9)))
}

/// What a `reqwest::Error` chain says about the failure.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct ConnectionFlags {
    pub is_local_refused: bool,
    pub is_tls_cert: bool,
    pub is_network_down: bool,
}

/// Walk an error's `source()` chain (and `io::Error` payloads, whose own
/// `source()` skips the wrapped error) for `rustls::Error` and `io::ErrorKind`.
pub fn inspect_error_chain(err: &(dyn StdError + 'static), loopback: bool) -> ConnectionFlags {
    let mut flags = ConnectionFlags::default();
    visit(err, loopback, &mut flags, 0);
    flags
}

fn visit(
    err: &(dyn StdError + 'static),
    loopback: bool,
    flags: &mut ConnectionFlags,
    depth: usize,
) {
    if depth > 16 {
        return;
    }
    if let Some(tls) = err.downcast_ref::<rustls::Error>() {
        use rustls::Error::{InvalidCertificate, NoCertificatesPresented};
        if matches!(tls, InvalidCertificate(_) | NoCertificatesPresented) {
            flags.is_tls_cert = true;
        }
    }
    if let Some(io_err) = err.downcast_ref::<io::Error>() {
        match io_err.kind() {
            io::ErrorKind::ConnectionRefused if loopback => flags.is_local_refused = true,
            io::ErrorKind::NetworkUnreachable
            | io::ErrorKind::HostUnreachable
            | io::ErrorKind::NetworkDown => flags.is_network_down = true,
            _ => {}
        }
        if let Some(inner) = io_err.get_ref() {
            visit(inner, loopback, flags, depth + 1);
        }
    }
    if let Some(src) = err.source() {
        visit(src, loopback, flags, depth + 1);
    }
}

/// Build a `Connection` error from a `reqwest::Error`.
pub fn connection_error(err: &reqwest::Error, loopback: bool) -> ModelError {
    let mut flags = inspect_error_chain(err, loopback);
    // DNS failures surface as a connect error whose chain has no io kind.
    if err.is_connect() && !flags.is_local_refused && is_dns_failure_text(&format!("{err:?}")) {
        flags.is_network_down = true;
    }
    ModelError::new(ModelErrorKind::Connection {
        message: redact_url(err),
        is_local_refused: flags.is_local_refused,
        is_tls_cert: flags.is_tls_cert,
        is_network_down: flags.is_network_down,
    })
}

/// Heuristic for DNS failures, which carry no `io::ErrorKind` we can match.
/// A miss falls back to `Transient`, which still retries.
pub fn is_dns_failure_text(debug: &str) -> bool {
    let text = debug.to_ascii_lowercase();
    text.contains("dns error") || text.contains("failed to lookup")
}

/// `reqwest::Error`'s display embeds the request URL, which may carry
/// query-string credentials. Replace it before the text can be logged.
fn redact_url(err: &reqwest::Error) -> String {
    let text = err.to_string();
    match err.url() {
        Some(url) => text.replace(url.as_str(), "<url redacted>"),
        None => text,
    }
}
