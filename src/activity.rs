//! What a turn is waiting for, and for how long: the label of the prompt while it runs. Compiled
//! only with the `cli` feature.

use std::sync::{Mutex, MutexGuard, PoisonError};
use std::time::{Duration, Instant};

use crate::events::AgentEvent;

/// How long each frame of the spinner stays.
const FRAME: Duration = Duration::from_millis(200);

/// One column each.
const FRAMES: [char; 10] = ['⠋', '⠙', '⠹', '⠸', '⠼', '⠴', '⠦', '⠧', '⠇', '⠏'];

#[derive(Clone, Copy, PartialEq, Eq)]
enum Phase {
    /// Anything that is not one of the others, such as saving or compaction.
    Working,
    /// A model call has sent nothing yet. The model may be thinking: not every provider says so.
    Waiting,
    Thinking,
    Writing,
    /// A tool call.
    Running,
    /// A failed request is sent again, or waits for that.
    Retrying,
}

impl Phase {
    fn name(self) -> &'static str {
        match self {
            Self::Working => "working",
            Self::Waiting => "waiting for model",
            Self::Thinking => "thinking",
            Self::Writing => "writing",
            Self::Running => "running",
            Self::Retrying => "retrying",
        }
    }
}

/// Follows a turn. The agent reports to it, and the thread with the editor reads it.
pub(crate) struct Activity(Mutex<State>);

struct State {
    phase: Phase,
    /// When the phase began.
    since: Instant,
    /// Messages that wait for the next model call.
    queued: usize,
    spinner: bool,
    /// What the frames of the spinner are counted from, so that it does not jump with the phase.
    first_frame: Instant,
}

impl Activity {
    pub(crate) fn new() -> Self {
        let now = Instant::now();
        Self(Mutex::new(State {
            phase: Phase::Working,
            since: now,
            queued: 0,
            spinner: true,
            first_frame: now,
        }))
    }

    fn state(&self) -> MutexGuard<'_, State> {
        self.0.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// A turn starts. `spinner`: the label has one.
    pub(crate) fn start_turn(&self, spinner: bool) {
        let mut state = self.state();
        state.spinner = spinner;
        state.start(Phase::Working);
    }

    pub(crate) fn set_queued(&self, queued: usize) {
        self.state().queued = queued;
    }

    /// A model call of the turn starts, or is over.
    pub(crate) fn model_call(&self, starts: bool) {
        self.state().start(if starts {
            Phase::Waiting
        } else {
            Phase::Working
        });
    }

    pub(crate) fn event(&self, event: &AgentEvent) {
        let mut state = self.state();
        match event {
            AgentEvent::StreamReset { .. } => state.start(Phase::Waiting),
            AgentEvent::ReasoningDelta { .. } => state.go_on(Phase::Thinking),
            AgentEvent::TextDelta { .. } => state.go_on(Phase::Writing),
            AgentEvent::Retry { .. } => state.go_on(Phase::Retrying),
            AgentEvent::ToolCall { .. } => state.start(Phase::Running),
            AgentEvent::ToolResult { .. } => state.start(Phase::Working),
            _ => {}
        }
    }

    /// The label as it is now.
    pub(crate) fn label(&self) -> String {
        self.state().label(Instant::now())
    }
}

impl State {
    fn start(&mut self, phase: Phase) {
        self.phase = phase;
        self.since = Instant::now();
    }

    /// Unlike [`State::start`], lets the time go on if this is the phase already.
    fn go_on(&mut self, phase: Phase) {
        if self.phase != phase {
            self.start(phase);
        }
    }

    fn label(&self, now: Instant) -> String {
        let mut label = String::new();
        if self.spinner {
            let frame = now.duration_since(self.first_frame).as_millis() / FRAME.as_millis();
            label.push(FRAMES[(frame % FRAMES.len() as u128) as usize]);
            label.push(' ');
        }
        label.push_str(self.phase.name());
        label.push(' ');
        label.push_str(&format_time(now.duration_since(self.since)));
        if self.queued > 0 {
            label.push_str(&format!(" | {} queued", self.queued));
        }
        label
    }
}

/// Such as `42s`, `1m 12s`, or `1h 3m`.
fn format_time(time: Duration) -> String {
    let s = time.as_secs();
    match (s / 3600, s / 60 % 60, s % 60) {
        (0, 0, s) => format!("{s}s"),
        (0, m, s) => format!("{m}m {s}s"),
        (h, m, _) => format!("{h}h {m}m"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use unicode_width::UnicodeWidthStr;

    #[test]
    fn times_are_short() {
        for (s, expected) in [
            (0, "0s"),
            (42, "42s"),
            (60, "1m 0s"),
            (72, "1m 12s"),
            (3599, "59m 59s"),
            (3780, "1h 3m"),
            (100 * 3600, "100h 0m"),
        ] {
            assert_eq!(format_time(Duration::from_millis(s * 1000 + 999)), expected);
        }
    }

    fn delta(reasoning: bool) -> AgentEvent {
        let (turn, text) = (1, "x".to_string());
        if reasoning {
            AgentEvent::ReasoningDelta { turn, text }
        } else {
            AgentEvent::TextDelta { turn, text }
        }
    }

    #[test]
    fn each_event_leads_to_its_phase() {
        let activity = Activity::new();
        activity.start_turn(false);
        assert_eq!(activity.label(), "working 0s");
        activity.model_call(true);
        assert_eq!(activity.label(), "waiting for model 0s");
        let retry = AgentEvent::Retry {
            turn: 1,
            error: String::new(),
            delay_ms: 1,
        };
        for (event, expected) in [
            (delta(true), "thinking 0s"),
            // The end of a part says nothing about what comes next.
            (AgentEvent::ReasoningPartDone { turn: 1 }, "thinking 0s"),
            (delta(false), "writing 0s"),
            (AgentEvent::StreamReset { turn: 1 }, "waiting for model 0s"),
            (retry, "retrying 0s"),
            (delta(false), "writing 0s"),
        ] {
            activity.event(&event);
            assert_eq!(activity.label(), expected, "{event:?}");
        }
        activity.model_call(false);
        activity.set_queued(2);
        assert_eq!(activity.label(), "working 0s | 2 queued");
    }

    #[test]
    fn the_time_is_that_of_the_phase() {
        let activity = Activity::new();
        let earlier = Instant::now().checked_sub(Duration::from_secs(20)).unwrap();
        activity.event(&delta(true));
        activity.state().since = earlier;
        activity.event(&delta(true));
        assert!(activity.label().ends_with("thinking 20s"));
        activity.event(&delta(false));
        assert!(activity.label().ends_with("writing 0s"));
        // Another call is another wait.
        activity.model_call(true);
        activity.state().since = earlier;
        activity.model_call(true);
        assert!(activity.label().ends_with("waiting for model 0s"));
    }

    #[test]
    fn the_spinner_moves_every_200_ms_and_has_one_column() {
        let activity = Activity::new();
        let state = activity.state();
        let at = |ms| state.label(state.first_frame + Duration::from_millis(ms));
        assert_eq!(at(0), "⠋ working 0s");
        assert_eq!(at(199), at(0));
        assert_eq!(at(200), "⠙ working 0s");
        assert_eq!(at(2000), "⠋ working 2s");
        for frame in FRAMES {
            assert_eq!(frame.to_string().width(), 1);
        }
    }
}
