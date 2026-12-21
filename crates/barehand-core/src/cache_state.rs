//! Pure estimate of whether a session's prompt cache is still warm.

/// What is known about a session's prompt cache at some moment.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum CacheState {
    /// The last call's cache has not expired yet.
    Warm { secs_left: f64 },
    /// The next request writes the whole context again. `secs_since` counts from the expiry;
    /// it is `0.0` when something other than time made the cache useless.
    Cold { secs_since: f64 },
    /// No accepted call yet, nothing recorded about what it sent, or the provider does not say
    /// when the cache expires.
    Unknown,
}

/// The state of a cache that was last written or read at `last_call_ts` and lives for `ttl_s`
/// from then on: `Cold` from exactly `last_call_ts + ttl_s`. `Unknown` without a last call
/// (`last_call_ts <= 0`).
///
/// A `now` before `last_call_ts` (the clock was set back) counts as `last_call_ts`, so
/// `secs_left` is never more than `ttl_s`.
pub fn cache_state(now: f64, last_call_ts: f64, ttl_s: u64) -> CacheState {
    if !now.is_finite() || !last_call_ts.is_finite() || last_call_ts <= 0.0 {
        return CacheState::Unknown;
    }
    let ttl = ttl_s as f64;
    let expiry = last_call_ts + ttl;
    if now < expiry {
        CacheState::Warm {
            secs_left: (expiry - now).min(ttl),
        }
    } else {
        CacheState::Cold {
            secs_since: now - expiry,
        }
    }
}

/// What a session knows about its last accepted call, which decides its [`CacheState`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CacheClock {
    pub last_call_ts: f64,
    pub ttl_s: u64,
    /// The provider documents `ttl_s`. Without that, a cache older than `ttl_s` may be alive or
    /// not, so its state is `Unknown`, never `Cold`.
    pub ttl_documented: bool,
    /// The running binary made the last call. Another version may send other tool schemas,
    /// which breaks the byte match whatever the time.
    pub same_version: bool,
    /// The next request goes to the same provider and model, with the same system prompt, as
    /// the last call. `None` if there was none, or if it is not known what it sent.
    pub same_request: Option<bool>,
}

impl CacheClock {
    pub fn state(&self, now: f64) -> CacheState {
        let timed = cache_state(now, self.last_call_ts, self.ttl_s);
        if !self.same_version || self.same_request == Some(false) {
            return match timed {
                CacheState::Cold { .. } => timed,
                _ => CacheState::Cold { secs_since: 0.0 },
            };
        }
        match timed {
            _ if self.same_request.is_none() => CacheState::Unknown,
            CacheState::Cold { .. } if !self.ttl_documented => CacheState::Unknown,
            _ => timed,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use CacheState::{Cold, Unknown, Warm};

    #[test]
    fn warm_until_the_ttl_ends() {
        assert_eq!(
            cache_state(1_000.0, 1_000.0, 300),
            Warm { secs_left: 300.0 }
        );
        assert_eq!(cache_state(1_299.0, 1_000.0, 300), Warm { secs_left: 1.0 });
        assert_eq!(cache_state(1_300.0, 1_000.0, 300), Cold { secs_since: 0.0 });
        assert_eq!(
            cache_state(1_310.0, 1_000.0, 300),
            Cold { secs_since: 10.0 }
        );
    }

    #[test]
    fn a_clock_set_back_does_not_extend_the_ttl() {
        assert_eq!(cache_state(500.0, 1_000.0, 300), Warm { secs_left: 300.0 });
    }

    #[test]
    fn without_a_last_call_or_a_valid_time_the_state_is_unknown() {
        assert_eq!(cache_state(1_000.0, 0.0, 300), Unknown);
        assert_eq!(cache_state(f64::NAN, 1_000.0, 300), Unknown);
        assert_eq!(cache_state(1_000.0, f64::INFINITY, 300), Unknown);
    }

    #[test]
    fn an_undocumented_ttl_never_reports_cold_by_time() {
        let clock = CacheClock {
            last_call_ts: 1_000.0,
            ttl_s: 300,
            ttl_documented: false,
            same_version: true,
            same_request: Some(true),
        };
        assert_eq!(clock.state(1_299.0), Warm { secs_left: 1.0 });
        assert_eq!(clock.state(1_300.0), Unknown);
        let documented = CacheClock {
            ttl_documented: true,
            ..clock
        };
        assert_eq!(documented.state(1_300.0), Cold { secs_since: 0.0 });
    }

    #[test]
    fn another_version_is_cold_at_any_time() {
        let clock = CacheClock {
            last_call_ts: 1_000.0,
            ttl_s: 300,
            ttl_documented: false,
            same_version: false,
            same_request: Some(true),
        };
        assert_eq!(clock.state(1_001.0), Cold { secs_since: 0.0 });
        assert_eq!(clock.state(1_310.0), Cold { secs_since: 10.0 });
        let uncalled = CacheClock {
            last_call_ts: 0.0,
            ..clock
        };
        assert_eq!(uncalled.state(1_000.0), Cold { secs_since: 0.0 });
    }

    #[test]
    fn another_request_is_cold_and_an_unrecorded_one_unknown_at_any_time() {
        for ttl_documented in [false, true] {
            let clock = CacheClock {
                last_call_ts: 1_000.0,
                ttl_s: 300,
                ttl_documented,
                same_version: true,
                same_request: Some(false),
            };
            assert_eq!(clock.state(1_001.0), Cold { secs_since: 0.0 });
            assert_eq!(clock.state(1_310.0), Cold { secs_since: 10.0 });
            let unrecorded = CacheClock {
                same_request: None,
                ..clock
            };
            assert_eq!(unrecorded.state(1_001.0), Unknown);
            assert_eq!(unrecorded.state(1_310.0), Unknown);
            let other_version = CacheClock {
                same_version: false,
                ..unrecorded
            };
            assert_eq!(other_version.state(1_001.0), Cold { secs_since: 0.0 });
        }
    }
}
