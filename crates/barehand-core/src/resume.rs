//! Pure choice between resending a session whose prompt cache is gone and continuing in a
//! fresh session that reads the old one from disk.

use crate::cache_state::CacheState;

/// What a fresh session is assumed to read from the old one before it can act, in tokens. With a
/// savepoint this was measured; without one it is an assumption.
pub const FRESH_READ_WITH_SAVEPOINT: u64 = 18_000;
pub const FRESH_READ_WITHOUT_SAVEPOINT: u64 = 40_000;

/// The context sizes above which a cold session is continued in a fresh one.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ResumeLimits {
    pub with_savepoint: u64,
    pub without_savepoint: u64,
}

impl ResumeLimits {
    pub fn limit(&self, has_savepoint: bool) -> u64 {
        if has_savepoint {
            self.with_savepoint
        } else {
            self.without_savepoint
        }
    }
}

/// Whether a prompt to a session with `context_tokens` of history is cheaper in a fresh session.
/// Only for a cache that is known to be gone: resending a warm one is cheap, and an unknown one
/// may be warm.
pub fn resumes_fresh(
    cache: CacheState,
    context_tokens: u64,
    has_savepoint: bool,
    limits: ResumeLimits,
) -> bool {
    matches!(cache, CacheState::Cold { .. }) && context_tokens > limits.limit(has_savepoint)
}

/// What resending `context_tokens` costs, in tokens at the uncached input rate, when each is
/// billed at `rate` times that rate.
pub fn reopen_estimate(context_tokens: u64, rate: f64) -> u64 {
    // Saturates, and is 0 for a NaN.
    (context_tokens as f64 * rate).round() as u64
}

/// What a fresh session costs until it can act, in the same unit: its own first request of
/// `startup_tokens` and what it reads of the old session, written to the cache at `write_rate`
/// times the input rate.
pub fn fresh_estimate(startup_tokens: u64, has_savepoint: bool, write_rate: f64) -> u64 {
    let read = if has_savepoint {
        FRESH_READ_WITH_SAVEPOINT
    } else {
        FRESH_READ_WITHOUT_SAVEPOINT
    };
    (startup_tokens.saturating_add(read) as f64 * write_rate).round() as u64
}

#[cfg(test)]
mod tests {
    use super::*;
    use CacheState::{Cold, Unknown, Warm};

    #[test]
    fn only_a_cold_session_above_its_limit_resumes_fresh() {
        let limits = ResumeLimits {
            with_savepoint: 100_000,
            without_savepoint: 150_000,
        };
        let expired = Cold { secs_since: 10.0 };
        let other_request = Cold { secs_since: 0.0 };
        let warm = Warm { secs_left: 10.0 };
        for (cache, context, savepoint, fresh) in [
            (expired, 100_000, true, false),
            (expired, 100_001, true, true),
            (expired, 100_001, false, false),
            (expired, 150_000, false, false),
            (expired, 150_001, false, true),
            (expired, 150_001, true, true),
            (expired, 0, true, false),
            (other_request, 100_001, true, true),
            (other_request, 150_001, false, true),
            (other_request, 150_000, false, false),
            (warm, 100_001, true, false),
            (warm, 1_000_000, true, false),
            (warm, 1_000_000, false, false),
            (Unknown, 100_001, true, false),
            (Unknown, 1_000_000, true, false),
            (Unknown, 1_000_000, false, false),
        ] {
            assert_eq!(
                resumes_fresh(cache, context, savepoint, limits),
                fresh,
                "{cache:?} {context} savepoint={savepoint}"
            );
        }
    }

    #[test]
    fn estimates_are_in_input_tokens() {
        assert_eq!(reopen_estimate(310_000, 2.0), 620_000);
        assert_eq!(reopen_estimate(310_000, 0.1), 31_000);
        assert_eq!(reopen_estimate(100, f64::NAN), 0);
        assert_eq!(fresh_estimate(2_000, true, 2.0), 40_000);
        assert_eq!(fresh_estimate(2_000, false, 1.25), 52_500);
        assert_eq!(fresh_estimate(2_000, false, 1.0), 42_000);
    }
}
