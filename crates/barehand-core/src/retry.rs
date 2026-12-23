//! Pure retry decision state machine for the unified provider retry loop.
//!
//! The async loop in `src/providers/retry.rs` maps each provider error to a
//! [`RetryErrorClass`], asks [`RetryState::on_error`] what to do, and follows the
//! answer. Everything here is `std`-only; jitter is an input, never drawn here.

/// `Retry-After` values above this fail fast instead of sleeping.
pub const MAX_RETRY_AFTER_MS: u64 = 600_000;
/// Localhost `ConnectionRefused` stops after this many attempts.
pub const LOCAL_REFUSED_MAX_ATTEMPTS: u32 = 3;
/// Malformed JSON bodies retry once.
pub const JSON_MAX_RETRIES: u32 = 1;
/// Fixed sleep before a JSON-decode retry.
pub const JSON_BACKOFF_MS: u64 = 200;

const REQUEST_BASE_MS: u64 = 200;
/// Caps the request backoff, which the plan leaves unbounded (`0.2s * 2^n`).
const REQUEST_CAP_MS: u64 = 60_000;
const STREAM_BASE_MS: u64 = 500;
const STREAM_CAP_MS: u64 = 30_000;
const CONNECTION_BASE_MS: u64 = 5_000;
const CONNECTION_CAP_MS: u64 = 60_000;

pub const JITTER_MIN_PERMILLE: u32 = 900;
pub const JITTER_NONE_PERMILLE: u32 = 1_000;
pub const JITTER_MAX_PERMILLE: u32 = 1_100;

/// What kind of failure the provider reported, already stripped of text.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RetryErrorClass {
    /// 4xx other than 408/409/429, auth, anything we must not repeat.
    Fatal,
    /// TLS certificate validation failed.
    TlsCert,
    /// HTTP 5xx or a transient network error without a `Retry-After`.
    /// Counts against the request budget before the response starts, and
    /// against the stream budget after.
    Transient,
    /// Mid-stream drop, retryable stream failure, 408/409/429, or 5xx with
    /// `Retry-After`.
    StreamRetryable { retry_after_ms: Option<u64> },
    /// Malformed JSON body.
    Json,
    /// `ConnectionRefused` against a loopback API base.
    LocalRefused,
    /// Network down or DNS failure.
    NetworkDown,
}

/// Why a retry was refused.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FailReason {
    NonRetryable,
    TlsCert,
    RetryAfterTooLong,
    LocalRefusedCap,
    Exhausted,
    BudgetExceeded,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RetryDecision {
    /// Sleep `sleep_ms`, then try again. `emit_reset` is exactly
    /// `response_started`.
    Retry {
        sleep_ms: u64,
        emit_reset: bool,
    },
    Fail(FailReason),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RetryLimits {
    pub request_max: u32,
    pub stream_max: u32,
    pub unbounded_connection: bool,
    /// Total retry backoff allowed, measured on the caller's `elapsed_ms`
    /// clock (accumulated sleep, not request time).
    pub budget_ms: Option<u64>,
}

#[derive(Debug, Clone)]
pub struct RetryState {
    limits: RetryLimits,
    request_retries: u32,
    stream_retries: u32,
    connection_retries: u32,
    json_retries: u32,
    local_refused: u32,
    jitter_permille: u32,
}

/// `min(5s * 2^min(n, 4), 60s)`. Total over every `u32`.
pub fn connection_backoff_ms(n: u32) -> u64 {
    (CONNECTION_BASE_MS << n.min(4)).min(CONNECTION_CAP_MS)
}

/// `min(0.5s * 2^n, 30s)` before jitter. Total over every `u32`.
pub fn stream_backoff_ms(n: u32) -> u64 {
    (STREAM_BASE_MS << n.min(7)).min(STREAM_CAP_MS)
}

/// `min(0.2s * 2^n, 60s)` before jitter. Total over every `u32`.
pub fn request_backoff_ms(n: u32) -> u64 {
    (REQUEST_BASE_MS << n.min(9)).min(REQUEST_CAP_MS)
}

fn apply_jitter(ms: u64, permille: u32) -> u64 {
    ms.saturating_mul(u64::from(permille)) / 1_000
}

/// Consume one retry from a counter, returning the prior count.
fn take(counter: &mut u32, max: u32) -> Option<u32> {
    let n = *counter;
    if n >= max {
        return None;
    }
    *counter = n.saturating_add(1);
    Some(n)
}

impl RetryState {
    pub fn new(limits: RetryLimits) -> Self {
        Self {
            limits,
            request_retries: 0,
            stream_retries: 0,
            connection_retries: 0,
            json_retries: 0,
            local_refused: 0,
            jitter_permille: JITTER_NONE_PERMILLE,
        }
    }

    /// Set the jitter multiplier (per mille) for the next decision, clamped to
    /// `900..=1100`. The caller draws it from its RNG.
    pub fn set_jitter_permille(&mut self, permille: u32) {
        self.jitter_permille = permille.clamp(JITTER_MIN_PERMILLE, JITTER_MAX_PERMILLE);
    }

    pub fn request_retries(&self) -> u32 {
        self.request_retries
    }
    pub fn stream_retries(&self) -> u32 {
        self.stream_retries
    }
    pub fn connection_retries(&self) -> u32 {
        self.connection_retries
    }
    pub fn json_retries(&self) -> u32 {
        self.json_retries
    }

    pub fn on_error(
        &mut self,
        err: RetryErrorClass,
        response_started: bool,
        elapsed_ms: u64,
    ) -> RetryDecision {
        // Decide on a copy so a budget failure leaves the counters untouched.
        let mut next = self.clone();
        let decision = next.decide(err, response_started);
        if let (RetryDecision::Retry { sleep_ms, .. }, Some(budget)) =
            (decision, self.limits.budget_ms)
            && elapsed_ms.saturating_add(sleep_ms) > budget
        {
            return RetryDecision::Fail(FailReason::BudgetExceeded);
        }
        *self = next;
        decision
    }

    fn decide(&mut self, err: RetryErrorClass, response_started: bool) -> RetryDecision {
        let jitter = self.jitter_permille;
        match err {
            RetryErrorClass::Fatal => RetryDecision::Fail(FailReason::NonRetryable),
            RetryErrorClass::TlsCert => RetryDecision::Fail(FailReason::TlsCert),
            RetryErrorClass::Json => match take(&mut self.json_retries, JSON_MAX_RETRIES) {
                Some(_) => RetryDecision::Retry {
                    sleep_ms: JSON_BACKOFF_MS,
                    emit_reset: response_started,
                },
                None => RetryDecision::Fail(FailReason::Exhausted),
            },
            RetryErrorClass::StreamRetryable { retry_after_ms } => {
                if retry_after_ms.is_some_and(|ms| ms > MAX_RETRY_AFTER_MS) {
                    return RetryDecision::Fail(FailReason::RetryAfterTooLong);
                }
                match take(&mut self.stream_retries, self.limits.stream_max) {
                    Some(n) => {
                        let backoff = apply_jitter(stream_backoff_ms(n), jitter);
                        // The server's `Retry-After` is deliberately not jittered.
                        RetryDecision::Retry {
                            sleep_ms: backoff.max(retry_after_ms.unwrap_or(0)),
                            emit_reset: response_started,
                        }
                    }
                    None => RetryDecision::Fail(FailReason::Exhausted),
                }
            }
            RetryErrorClass::NetworkDown if self.limits.unbounded_connection => {
                let n = self.connection_retries;
                self.connection_retries = n.saturating_add(1);
                RetryDecision::Retry {
                    sleep_ms: connection_backoff_ms(n),
                    emit_reset: response_started,
                }
            }
            RetryErrorClass::LocalRefused
            | RetryErrorClass::NetworkDown
            | RetryErrorClass::Transient => {
                if err == RetryErrorClass::LocalRefused {
                    self.local_refused = self.local_refused.saturating_add(1);
                    if self.local_refused >= LOCAL_REFUSED_MAX_ATTEMPTS {
                        return RetryDecision::Fail(FailReason::LocalRefusedCap);
                    }
                }
                let (counter, max, base): (&mut u32, u32, fn(u32) -> u64) = if response_started {
                    (
                        &mut self.stream_retries,
                        self.limits.stream_max,
                        stream_backoff_ms,
                    )
                } else {
                    (
                        &mut self.request_retries,
                        self.limits.request_max,
                        request_backoff_ms,
                    )
                };
                match take(counter, max) {
                    Some(n) => RetryDecision::Retry {
                        sleep_ms: apply_jitter(base(n), jitter),
                        emit_reset: response_started,
                    },
                    None => RetryDecision::Fail(FailReason::Exhausted),
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn limits(request_max: u32, stream_max: u32) -> RetryLimits {
        RetryLimits {
            request_max,
            stream_max,
            unbounded_connection: false,
            budget_ms: None,
        }
    }

    /// More errors than any test here needs. The loops stop there, so that a retry that never
    /// ends fails the test instead of hanging it.
    const MANY: u32 = 20;

    /// Retries allowed until the first refusal, at most `MANY`.
    fn count_retries(st: &mut RetryState, err: RetryErrorClass, started: bool) -> u32 {
        for retries in 0..MANY {
            match st.on_error(err, started, 0) {
                RetryDecision::Retry { emit_reset, .. } => assert_eq!(emit_reset, started),
                RetryDecision::Fail(_) => return retries,
            }
        }
        MANY
    }

    #[test]
    fn request_and_stream_caps_are_independent() {
        let mut st = RetryState::new(limits(4, 5));
        assert_eq!(count_retries(&mut st, RetryErrorClass::Transient, false), 4);
        // Stream budget is untouched by the request retries.
        assert_eq!(count_retries(&mut st, RetryErrorClass::Transient, true), 5);
    }

    #[test]
    fn getters_report_each_counter() {
        let mut st = RetryState::new(RetryLimits {
            unbounded_connection: true,
            ..limits(4, 5)
        });
        // JSON errors retry only once, so that counter is read at both 0 and 1.
        assert_eq!(st.json_retries(), 0);
        for (err, started, times) in [
            (RetryErrorClass::Transient, false, 2),
            (RetryErrorClass::Transient, true, 3),
            (RetryErrorClass::NetworkDown, false, 4),
            (RetryErrorClass::Json, false, 1),
        ] {
            for _ in 0..times {
                st.on_error(err, started, 0);
            }
        }
        assert_eq!(st.request_retries(), 2);
        assert_eq!(st.stream_retries(), 3);
        assert_eq!(st.connection_retries(), 4);
        assert_eq!(st.json_retries(), 1);
    }

    #[test]
    fn network_down_uses_the_request_cap_unless_unbounded() {
        let mut st = RetryState::new(limits(4, 5));
        assert_eq!(
            count_retries(&mut st, RetryErrorClass::NetworkDown, false),
            4
        );
        assert_eq!(st.connection_retries(), 0);
    }

    #[test]
    fn backoff_formulas() {
        assert_eq!(request_backoff_ms(0), 200);
        assert_eq!(request_backoff_ms(3), 1_600);
        assert_eq!(stream_backoff_ms(0), 500);
        assert_eq!(stream_backoff_ms(10), 30_000);
        assert_eq!(connection_backoff_ms(0), 5_000);
        assert_eq!(connection_backoff_ms(u32::MAX), 60_000);
    }

    #[test]
    fn retry_after_wins_when_larger_and_over_600s_fails() {
        let mut st = RetryState::new(limits(4, 5));
        let d = st.on_error(
            RetryErrorClass::StreamRetryable {
                retry_after_ms: Some(10_000),
            },
            false,
            0,
        );
        assert_eq!(
            d,
            RetryDecision::Retry {
                sleep_ms: 10_000,
                emit_reset: false
            }
        );
        let d = st.on_error(
            RetryErrorClass::StreamRetryable {
                retry_after_ms: Some(600_001),
            },
            false,
            0,
        );
        assert_eq!(d, RetryDecision::Fail(FailReason::RetryAfterTooLong));
    }

    #[test]
    fn retry_after_exactly_at_cap_retries_with_full_delay() {
        let mut st = RetryState::new(limits(4, 5));
        let d = st.on_error(
            RetryErrorClass::StreamRetryable {
                retry_after_ms: Some(MAX_RETRY_AFTER_MS),
            },
            false,
            0,
        );
        assert_eq!(
            d,
            RetryDecision::Retry {
                sleep_ms: MAX_RETRY_AFTER_MS,
                emit_reset: false
            }
        );
    }

    #[test]
    fn local_refused_stops_at_three_attempts() {
        let mut st = RetryState::new(limits(4, 5));
        assert!(matches!(
            st.on_error(RetryErrorClass::LocalRefused, false, 0),
            RetryDecision::Retry { .. }
        ));
        assert!(matches!(
            st.on_error(RetryErrorClass::LocalRefused, false, 0),
            RetryDecision::Retry { .. }
        ));
        assert_eq!(
            st.on_error(RetryErrorClass::LocalRefused, false, 0),
            RetryDecision::Fail(FailReason::LocalRefusedCap)
        );
    }

    #[test]
    fn budget_bounds_unbounded_connection_retries() {
        let mut st = RetryState::new(RetryLimits {
            unbounded_connection: true,
            budget_ms: Some(30_000),
            ..limits(0, 0)
        });
        let mut elapsed = 0;
        let mut refused = None;
        for _ in 0..MANY {
            match st.on_error(RetryErrorClass::NetworkDown, false, elapsed) {
                RetryDecision::Retry { sleep_ms, .. } => elapsed += sleep_ms,
                RetryDecision::Fail(r) => {
                    refused = Some(r);
                    break;
                }
            }
        }
        assert_eq!(refused, Some(FailReason::BudgetExceeded));
        assert!(elapsed <= 30_000);
    }

    #[test]
    fn retry_ending_exactly_at_budget_is_allowed() {
        let mut st = RetryState::new(RetryLimits {
            budget_ms: Some(1_000),
            ..limits(4, 5)
        });
        // The first request backoff is 200 ms: one past the budget fails, and leaves
        // the counters alone, so the same backoff then fits exactly.
        assert_eq!(
            st.on_error(RetryErrorClass::Transient, false, 801),
            RetryDecision::Fail(FailReason::BudgetExceeded)
        );
        assert_eq!(
            st.on_error(RetryErrorClass::Transient, false, 800),
            RetryDecision::Retry {
                sleep_ms: 200,
                emit_reset: false
            }
        );
    }

    #[test]
    fn json_retries_once() {
        let mut st = RetryState::new(limits(4, 5));
        assert!(matches!(
            st.on_error(RetryErrorClass::Json, false, 0),
            RetryDecision::Retry { sleep_ms: 200, .. }
        ));
        assert_eq!(
            st.on_error(RetryErrorClass::Json, false, 0),
            RetryDecision::Fail(FailReason::Exhausted)
        );
    }

    #[test]
    fn jitter_is_clamped() {
        let mut st = RetryState::new(limits(4, 5));
        st.set_jitter_permille(5_000);
        assert_eq!(
            st.on_error(RetryErrorClass::Transient, false, 0),
            RetryDecision::Retry {
                sleep_ms: 220,
                emit_reset: false
            }
        );
    }
}

#[cfg(kani)]
mod proofs {
    use super::*;

    fn any_class() -> RetryErrorClass {
        match kani::any::<u8>() % 7 {
            0 => RetryErrorClass::Fatal,
            1 => RetryErrorClass::TlsCert,
            2 => RetryErrorClass::Transient,
            3 => RetryErrorClass::StreamRetryable {
                // Representative values: none, zero, below, at, and above the cap.
                // Fully symbolic u64 here makes the jitter arithmetic too slow.
                retry_after_ms: match kani::any::<u8>() % 5 {
                    0 => None,
                    1 => Some(0),
                    2 => Some(10_000),
                    3 => Some(MAX_RETRY_AFTER_MS),
                    _ => Some(MAX_RETRY_AFTER_MS + 1),
                },
            },
            4 => RetryErrorClass::Json,
            5 => RetryErrorClass::LocalRefused,
            _ => RetryErrorClass::NetworkDown,
        }
    }

    fn any_cap() -> u32 {
        let n: u32 = kani::any();
        kani::assume(n <= 5);
        n
    }

    fn any_jitter() -> u32 {
        match kani::any::<u8>() % 3 {
            0 => JITTER_MIN_PERMILLE,
            1 => JITTER_NONE_PERMILLE,
            _ => JITTER_MAX_PERMILLE,
        }
    }

    #[kani::proof]
    #[kani::unwind(15)]
    fn verify_retry_independent_bounds() {
        let (req, stream) = (any_cap(), any_cap());
        let mut st = RetryState::new(RetryLimits {
            request_max: req,
            stream_max: stream,
            unbounded_connection: false,
            budget_ms: None,
        });
        let mut retries = 0u32;
        for _ in 0..14 {
            st.set_jitter_permille(any_jitter());
            let class = any_class();
            let started: bool = kani::any();
            match st.on_error(class, started, kani::any()) {
                RetryDecision::Retry { .. } => retries += 1,
                RetryDecision::Fail(_) => break,
            }
        }
        assert!(st.request_retries() <= req);
        assert!(st.stream_retries() <= stream);
        assert!(st.json_retries() <= JSON_MAX_RETRIES);
        assert_eq!(st.connection_retries(), 0);
        assert!(retries <= req + stream + JSON_MAX_RETRIES);
    }

    #[kani::proof]
    #[kani::unwind(8)]
    fn verify_retry_localhost_and_fail_fast() {
        let (req, stream) = (any_cap(), any_cap());
        let limits = RetryLimits {
            request_max: req,
            stream_max: stream,
            unbounded_connection: kani::any(),
            budget_ms: None,
        };

        // Localhost refusal: at most 3 attempts in total.
        let mut st = RetryState::new(limits);
        let mut attempts = 1u32;
        for _ in 0..6 {
            match st.on_error(RetryErrorClass::LocalRefused, kani::any(), 0) {
                RetryDecision::Retry { .. } => attempts += 1,
                RetryDecision::Fail(_) => break,
            }
        }
        assert!(attempts <= LOCAL_REFUSED_MAX_ATTEMPTS);

        // Fail-fast classes fail on attempt 1 and leave every counter untouched.
        let mut st = RetryState::new(limits);
        let started: bool = kani::any();
        assert_eq!(
            st.on_error(RetryErrorClass::TlsCert, started, 0),
            RetryDecision::Fail(FailReason::TlsCert)
        );
        assert_eq!(
            st.on_error(RetryErrorClass::Fatal, started, 0),
            RetryDecision::Fail(FailReason::NonRetryable)
        );
        let ms: u64 = kani::any();
        kani::assume(ms > MAX_RETRY_AFTER_MS);
        assert_eq!(
            st.on_error(
                RetryErrorClass::StreamRetryable {
                    retry_after_ms: Some(ms)
                },
                started,
                0
            ),
            RetryDecision::Fail(FailReason::RetryAfterTooLong)
        );
        assert_eq!(
            st.request_retries()
                + st.stream_retries()
                + st.connection_retries()
                + st.json_retries(),
            0
        );
    }

    #[kani::proof]
    #[kani::unwind(9)]
    fn verify_retry_reset_event_exact() {
        let mut st = RetryState::new(RetryLimits {
            request_max: any_cap(),
            stream_max: any_cap(),
            unbounded_connection: kani::any(),
            budget_ms: if kani::any() { Some(kani::any()) } else { None },
        });
        for _ in 0..8 {
            st.set_jitter_permille(any_jitter());
            let started: bool = kani::any();
            match st.on_error(any_class(), started, kani::any()) {
                RetryDecision::Retry { emit_reset, .. } => assert_eq!(emit_reset, started),
                RetryDecision::Fail(_) => {}
            }
        }
    }

    #[kani::proof]
    #[kani::unwind(14)]
    fn verify_retry_backoff_and_budget() {
        let n: u32 = kani::any();
        let c = connection_backoff_ms(n);
        assert!((CONNECTION_BASE_MS..=CONNECTION_CAP_MS).contains(&c));
        assert!(stream_backoff_ms(n) <= STREAM_CAP_MS);
        assert!(stream_backoff_ms(n) >= STREAM_BASE_MS);
        assert!(request_backoff_ms(n) <= REQUEST_CAP_MS);
        assert!(request_backoff_ms(n) >= REQUEST_BASE_MS);

        // Unbounded connection retries still terminate under a budget.
        let budget: u64 = kani::any();
        kani::assume(budget <= 300_000);
        let mut st = RetryState::new(RetryLimits {
            request_max: any_cap(),
            stream_max: any_cap(),
            unbounded_connection: true,
            budget_ms: Some(budget),
        });
        let mut elapsed = 0u64;
        let mut failed = false;
        for _ in 0..12 {
            match st.on_error(RetryErrorClass::NetworkDown, kani::any(), elapsed) {
                RetryDecision::Retry { sleep_ms, .. } => {
                    assert!(elapsed + sleep_ms <= budget);
                    elapsed += sleep_ms;
                }
                RetryDecision::Fail(reason) => {
                    assert_eq!(reason, FailReason::BudgetExceeded);
                    failed = true;
                    break;
                }
            }
        }
        assert!(failed);
    }
}
