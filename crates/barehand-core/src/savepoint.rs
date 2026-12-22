//! Pure choice whether to ask an idle session for a savepoint before its prompt cache expires.

use crate::cache_state::CacheState;

/// With less time than this left, the request could reach the API after the expiry and pay for the
/// whole context at the full rate.
const MIN_SECS_LEFT: f64 = 15.0;

/// What the choice depends on.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SavepointFacts {
    /// The cache now. Only one that stays warm for a moment makes the request cheap.
    pub cache: CacheState,
    /// The next request does not start with what the last one sent, so it cannot read the cache.
    pub prefix_changed: bool,
    /// Tools, thinking, or other settings are not those of the last request, or that is not
    /// known. Some of them are part of what the cache matches.
    pub settings_changed: bool,
    /// The configuration adds fields to requests that replace the history, or that can have the
    /// API run tools itself.
    pub request_overridden: bool,
    /// A prompt after the expiry would continue in a fresh session, which starts from the
    /// savepoint. Otherwise nobody reads it.
    pub resumes_fresh: bool,
    /// The last turn ended normally, or the user interrupted it.
    pub idle: bool,
    /// The session has reached its cost cap.
    pub at_cost_cap: bool,
    /// The turn counter now, and right after the last attempt (0 without one).
    pub turn: u64,
    pub attempt_turn: u64,
    /// A user message waits to be sent.
    pub input_queued: bool,
}

/// The condition that kept a savepoint from being asked for.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SavepointStop {
    CacheNotWarm,
    PrefixChanged,
    SettingsChanged,
    RequestExtra,
    WouldReopen,
    NotIdle,
    CostCap,
    NoActivity,
    InputQueued,
}

impl SavepointStop {
    /// The name in the journal.
    pub fn name(self) -> &'static str {
        match self {
            Self::CacheNotWarm => "cache_not_warm",
            Self::PrefixChanged => "prefix_changed",
            Self::SettingsChanged => "settings_changed",
            Self::RequestExtra => "request_extra",
            Self::WouldReopen => "would_reopen",
            Self::NotIdle => "not_idle",
            Self::CostCap => "cost_cap",
            Self::NoActivity => "no_activity",
            Self::InputQueued => "input_queued",
        }
    }
}

/// The first condition that speaks against asking, or `None` to ask.
pub fn savepoint_stop(facts: &SavepointFacts) -> Option<SavepointStop> {
    [
        (
            !matches!(facts.cache, CacheState::Warm { secs_left } if secs_left >= MIN_SECS_LEFT),
            SavepointStop::CacheNotWarm,
        ),
        (!facts.idle, SavepointStop::NotIdle),
        (facts.at_cost_cap, SavepointStop::CostCap),
        (facts.turn <= facts.attempt_turn, SavepointStop::NoActivity),
        (!facts.resumes_fresh, SavepointStop::WouldReopen),
        (facts.request_overridden, SavepointStop::RequestExtra),
        (facts.prefix_changed, SavepointStop::PrefixChanged),
        (facts.settings_changed, SavepointStop::SettingsChanged),
        (facts.input_queued, SavepointStop::InputQueued),
    ]
    .into_iter()
    .find_map(|(applies, stop)| applies.then_some(stop))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_condition_must_hold() {
        let go = SavepointFacts {
            cache: CacheState::Warm { secs_left: 15.0 },
            prefix_changed: false,
            settings_changed: false,
            request_overridden: false,
            resumes_fresh: true,
            idle: true,
            at_cost_cap: false,
            turn: 5,
            attempt_turn: 4,
            input_queued: false,
        };
        assert_eq!(savepoint_stop(&go), None);
        let never_asked = SavepointFacts {
            turn: 1,
            attempt_turn: 0,
            ..go
        };
        assert_eq!(savepoint_stop(&never_asked), None);
        let cold = CacheState::Cold { secs_since: 0.0 };
        let too_late = CacheState::Warm { secs_left: 14.9 };
        for (facts, stop) in [
            (
                SavepointFacts {
                    cache: too_late,
                    ..go
                },
                "cache_not_warm",
            ),
            (SavepointFacts { cache: cold, ..go }, "cache_not_warm"),
            (
                SavepointFacts {
                    cache: CacheState::Unknown,
                    ..go
                },
                "cache_not_warm",
            ),
            (
                SavepointFacts {
                    prefix_changed: true,
                    ..go
                },
                "prefix_changed",
            ),
            (
                SavepointFacts {
                    settings_changed: true,
                    ..go
                },
                "settings_changed",
            ),
            (
                SavepointFacts {
                    request_overridden: true,
                    ..go
                },
                "request_extra",
            ),
            (
                SavepointFacts {
                    resumes_fresh: false,
                    ..go
                },
                "would_reopen",
            ),
            (SavepointFacts { idle: false, ..go }, "not_idle"),
            (
                SavepointFacts {
                    at_cost_cap: true,
                    ..go
                },
                "cost_cap",
            ),
            (
                SavepointFacts {
                    attempt_turn: 5,
                    ..go
                },
                "no_activity",
            ),
            (
                SavepointFacts {
                    turn: 0,
                    attempt_turn: 0,
                    ..go
                },
                "no_activity",
            ),
            (
                SavepointFacts {
                    input_queued: true,
                    ..go
                },
                "input_queued",
            ),
        ] {
            assert_eq!(savepoint_stop(&facts).map(SavepointStop::name), Some(stop));
        }
    }
}
