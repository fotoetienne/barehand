//! Asking the model for a savepoint shortly before the prompt cache of an idle session expires,
//! so that a later fresh session can start from it. The design is in `docs/cache-awareness.md`
//! ("Decision 1").

use barehand_core::cache_state::CacheState;
use barehand_core::resume::{ResumeLimits, resumes_fresh};
use barehand_core::savepoint::{SavepointFacts, SavepointStop, savepoint_stop};
use serde_json::json;

use crate::agent::{Agent, AgentError};
use crate::config::SessionStatus;
use crate::journal::now_ts;
use crate::resume::{SAVEPOINT_MARKER, format_age};

/// What came of asking the model for a savepoint.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SavepointOutcome {
    /// The reply is a savepoint.
    Written,
    /// The model answered something else, normally that there is nothing to save.
    Declined,
    // The reply was thrown away:
    Empty,
    CutOff,
    /// It holds a tool call, which was not run.
    ToolCall,
    Refused,
    // There was no reply:
    Cancelled,
    Failed(String),
    /// There was a reply, usable or not, but then the session could not be saved.
    NotSaved(String),
}

/// One request for a savepoint.
#[derive(Debug, Clone, PartialEq)]
pub struct SavepointAttempt {
    pub outcome: SavepointOutcome,
    /// `None` if there was no reply, or its cost is unknown.
    pub cost_usd: Option<f64>,
}

impl SavepointOutcome {
    fn name(&self) -> &'static str {
        match self {
            Self::Written => "written",
            Self::Declined => "declined",
            Self::Empty => "empty",
            Self::CutOff => "cut_off",
            Self::ToolCall => "tool_call",
            Self::Refused => "refused",
            Self::Cancelled => "cancelled",
            Self::Failed(_) => "failed",
            Self::NotSaved(_) => "not_saved",
        }
    }
}

fn request_note(secs_left: f64) -> String {
    format!(
        "[harness] the prompt cache for this session expires in about {}. If this work could be \
         picked up later, reply with a savepoint and no tool calls. Start with the line \
         {SAVEPOINT_MARKER}, then: goal, current state, decisions and why, what was ruled out, \
         next step, open questions, key paths. If there is nothing worth saving, reply \"no \
         savepoint\".",
        format_age(secs_left)
    )
}

impl Agent {
    /// If `auto_savepoint` is on, decides whether to ask the model for a savepoint now, does so
    /// with one request, and journals both as `savepoint_check`. `None` if it was not asked.
    ///
    /// Call it once per expiry, `savepoint_lead` seconds before it, while nothing else runs.
    /// Headless runs never do. `may_resume_fresh` says whether the next prompt would be allowed to
    /// continue in a fresh session if it found the cache cold.
    pub async fn check_savepoint(
        &mut self,
        may_resume_fresh: bool,
    ) -> Result<Option<SavepointAttempt>, AgentError> {
        if !self.config().auto_savepoint {
            return Ok(None);
        }
        // First, because the cache can expire meanwhile.
        self.wait_until_ready().await;
        if self.cancel_token().is_cancelled() {
            return Ok(Some(SavepointAttempt {
                outcome: SavepointOutcome::Cancelled,
                cost_usd: None,
            }));
        }
        // What the next prompt would find: another process may have worked on the files.
        self.sync_with_disk()?;
        self.sync_transcript("between turns")?;
        let now = now_ts();
        let cache = self.cache_state(now);
        let cfg = self.config();
        let meta = self.meta();
        let limits = ResumeLimits {
            with_savepoint: cfg.resume_fresh_tokens_with_savepoint,
            without_savepoint: cfg.resume_fresh_tokens,
        };
        let expiry = meta.last_call_ts + meta.cache_ttl_s(cfg) as f64;
        let context_tokens = self.context_tokens();
        let facts = SavepointFacts {
            cache,
            // There would be a savepoint then.
            resumes_fresh: may_resume_fresh
                && !cfg.no_tools
                && resumes_fresh(self.cache_state(expiry), context_tokens, true, limits),
            idle: matches!(
                meta.status,
                SessionStatus::Idle | SessionStatus::Replied | SessionStatus::Interrupted
            ),
            at_cost_cap: self.cost_stop().is_some(),
            turn: meta.turn,
            attempt_turn: meta.savepoint_attempt_turn,
            input_queued: self.has_queued_messages(),
            prefix_changed: self.next_request_changes_prefix(),
            settings_changed: self.next_request_changes_settings(),
            request_overridden: self.config().extra_rules_out_savepoints(),
        };
        let mut stop = savepoint_stop(&facts);
        let mut result = None;
        if stop.is_none()
            && let CacheState::Warm { secs_left } = cache
        {
            // Another session of the chain may have spent what was left meanwhile.
            result = match self.leave_chain() {
                Err(e) => Some(Err(e)),
                Ok(()) if self.cost_stop().is_some() => {
                    stop = Some(SavepointStop::CostCap);
                    None
                }
                Ok(()) => Some(self.request_savepoint(&request_note(secs_left)).await),
            };
        }
        let outcome = match &result {
            Some(Ok(attempt)) => Some(attempt.outcome.name()),
            Some(Err(_)) => Some("error"),
            None => None,
        };
        self.journal(
            "savepoint_check",
            json!({
                "ran": result.is_some(),
                "stopped_by": stop.map(SavepointStop::name),
                "outcome": outcome,
                "context_tokens": context_tokens,
                "limit_tokens": limits.with_savepoint,
            }),
        );
        result.transpose()
    }
}
