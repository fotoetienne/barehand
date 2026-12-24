//! Progress reminders: when the model has written no text for a while, the next request asks it
//! for a short note. The design is in `docs/design-spec.md`, section 9.
//!
//! Off unless `progress_updates` is set. A reminder is a message at the end of a request that is
//! made anyway, and it stays in the history, so what was sent before does not change.

use std::time::{Duration, Instant};

use crate::agent::Agent;

/// Replies without text, and time without text, after which the model is reminded. The time only
/// counts if there was such a reply: while a command runs, the model cannot write.
const MAX_SILENT_REPLIES: u32 = 5;
const MAX_SILENCE: Duration = Duration::from_secs(60);
/// In one user turn, however often the model writes text.
const MAX_REMINDERS: u32 = 3;

/// In a headless run, a reply that is only a note would end the run.
pub(crate) const REMINDER: &str = "[harness] you have not written anything to the user for a \
while. In your next reply, say in one or two sentences what you are doing and what you have found \
so far, and go on with your next tool call in that same reply. A reply without a tool call ends \
the turn, so only leave it out if you are done.";

/// How long the model has written no text in this user turn, which is one
/// [`Agent::run_turn`].
pub(crate) struct Silence {
    since: Instant,
    replies: u32,
    reminders: u32,
}

impl Silence {
    /// The user turn starts.
    pub(crate) fn new(now: Instant) -> Self {
        Self {
            since: now,
            replies: 0,
            reminders: 0,
        }
    }

    /// The model replied, with this text or none. Text ends the silence.
    pub(crate) fn after_reply(&mut self, text: &str, now: Instant) {
        if text.trim().is_empty() {
            self.replies += 1;
        } else {
            self.restart(now);
        }
    }

    /// Whether the request that is about to be made gets a reminder. After one, the model has as
    /// long again before the next.
    pub(crate) fn take_reminder(&mut self, now: Instant) -> bool {
        let too_long = self.replies >= MAX_SILENT_REPLIES
            || self.replies > 0 && now.saturating_duration_since(self.since) >= MAX_SILENCE;
        if !too_long || self.reminders >= MAX_REMINDERS {
            return false;
        }
        self.reminders += 1;
        self.restart(now);
        true
    }

    fn restart(&mut self, now: Instant) {
        self.since = now;
        self.replies = 0;
    }
}

impl Agent {
    /// Without tools, a turn is one reply, unless that is cut off.
    pub(crate) fn wants_reminders(&self) -> bool {
        self.config().progress_updates && !self.config().no_tools
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const SECOND: Duration = Duration::from_secs(1);

    #[test]
    fn five_replies_without_text_are_too_many() {
        let now = Instant::now();
        let mut silence = Silence::new(now);
        for text in ["", " \n", "", ""] {
            silence.after_reply(text, now);
            assert!(!silence.take_reminder(now));
        }
        silence.after_reply("", now);
        assert!(silence.take_reminder(now));
        // The count starts again.
        assert!(!silence.take_reminder(now));
        for _ in 0..4 {
            silence.after_reply("", now);
            assert!(!silence.take_reminder(now));
        }
        silence.after_reply("", now);
        assert!(silence.take_reminder(now));
    }

    #[test]
    fn a_minute_without_text_is_too_long() {
        let start = Instant::now();
        let mut silence = Silence::new(start);
        silence.after_reply("", start + 59 * SECOND);
        assert!(!silence.take_reminder(start + 59 * SECOND));
        assert!(silence.take_reminder(start + 60 * SECOND));
        // The clock starts again.
        silence.after_reply("", start + 61 * SECOND);
        assert!(!silence.take_reminder(start + 119 * SECOND));
        assert!(silence.take_reminder(start + 120 * SECOND));
    }

    #[test]
    fn a_slow_command_after_text_is_no_silence() {
        let start = Instant::now();
        let mut silence = Silence::new(start);
        for n in 0..10 {
            let now = start + n * 90 * SECOND;
            silence.after_reply("running the tests", now);
            assert!(!silence.take_reminder(now + 89 * SECOND));
        }
        // The reply after that has none, and the user has waited since the last text.
        let now = start + 900 * SECOND;
        silence.after_reply("", now);
        assert!(silence.take_reminder(now));
    }

    #[test]
    fn text_ends_the_silence() {
        let start = Instant::now();
        let mut silence = Silence::new(start);
        for _ in 0..4 {
            silence.after_reply("", start);
        }
        let later = start + 50 * SECOND;
        silence.after_reply("found it", later);
        for _ in 0..4 {
            silence.after_reply("", later);
        }
        assert!(!silence.take_reminder(later + 59 * SECOND));
        assert!(silence.take_reminder(later + 60 * SECOND));
    }

    #[test]
    fn a_user_turn_has_three_reminders_at_most() {
        let mut now = Instant::now();
        let mut silence = Silence::new(now);
        let mut reminders = 0;
        for _ in 0..10 {
            now += 60 * SECOND;
            silence.after_reply("", now);
            reminders += u32::from(silence.take_reminder(now));
            // Text does not bring more of them.
            silence.after_reply("still at it", now);
        }
        assert_eq!(reminders, 3);
    }
}
