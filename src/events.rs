//! Structured events of a run, and the JSONL writer behind `barehand --json`.
//!
//! The schema is documented in `docs/design-spec.md` ("Headless JSONL events").

use std::io::Write;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Condvar, Mutex, MutexGuard, mpsc};
use std::time::Duration;

use barehand_core::truncate::middle_truncate_utf8;
use serde::Serialize;
use tokio_util::sync::CancellationToken;

use crate::agent::Agent;
use crate::config::{Meta, ProviderKind, SessionStatus};
use crate::journal::now_ts;
use crate::providers::StreamEvent;

/// Characters of tool output kept in [`AgentEvent::ToolResult`]; the full text is in the
/// file at `output_path`.
const OUTPUT_SUMMARY_CHARS: usize = 2_000;

/// The `action` of the [`AgentEvent::Recovery`] that says where an edit was saved.
pub(crate) const UNDO_SWITCH: &str = "undo_switch";

/// The `action` of the [`AgentEvent::Recovery`] about an image that a queued message goes without.
pub(crate) const IMAGE_NOT_STORED: &str = "image_not_stored";

/// The `action` of the [`AgentEvent::Recovery`] about an automatic compaction that starts, one that
/// is done, and one that failed.
pub(crate) const COMPACTING: &str = "compact_start";
pub(crate) const COMPACTED: &str = "compact";
pub(crate) const COMPACTION_FAILED: &str = "compact_failed";

/// The `action` of the [`AgentEvent::Recovery`] about a snapshot for `/undo` that could not be taken.
pub(crate) const SNAPSHOT_FAILED: &str = "snapshot_failed";
/// The action of the event for a login shell that commands cannot have a snapshot of.
pub(crate) const SHELL_SNAPSHOT_FAILED: &str = "shell_snapshot_failed";

/// Like [`UNDO_SWITCH`], for an edit in the format of the provider used before a switch.
pub(crate) const STALE_EDIT: &str = "stale_edit";

/// Like [`UNDO_SWITCH`], for an edit that was found right before a save replaced it.
pub(crate) const REPLACED_EDIT: &str = "replaced_edit";

/// Token and cost counters accumulated over the whole session, earlier runs included.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct UsageTotals {
    pub model_calls: u64,
    /// Includes cached and cache-write tokens.
    pub input_tokens: u64,
    pub cached_tokens: u64,
    pub cache_write_tokens: u64,
    pub output_tokens: u64,
    pub reasoning_tokens: u64,
    /// Whether the usage of every response is known. `false` once a call did not report it, or
    /// a call was cut short by a failure, a cancellation, or a crash: the counts may then be
    /// too low.
    pub complete: bool,
    /// `None` when `complete` is `false` or the price of any call is unknown.
    pub cost_usd: Option<f64>,
}

/// No calls: nothing is missing and nothing was spent.
impl Default for UsageTotals {
    fn default() -> Self {
        Self {
            model_calls: 0,
            input_tokens: 0,
            cached_tokens: 0,
            cache_write_tokens: 0,
            output_tokens: 0,
            reasoning_tokens: 0,
            complete: true,
            cost_usd: Some(0.0),
        }
    }
}

impl From<&Meta> for UsageTotals {
    fn from(meta: &Meta) -> Self {
        Self {
            model_calls: meta.model_calls,
            input_tokens: meta.input_tokens,
            cached_tokens: meta.cached_tokens,
            cache_write_tokens: meta.cache_write_tokens,
            output_tokens: meta.output_tokens,
            reasoning_tokens: meta.reasoning_tokens,
            complete: meta.usage_is_complete(),
            cost_usd: (meta.cost_known && meta.usage_is_complete()).then_some(meta.cost_usd),
        }
    }
}

/// Something that happened during a run. Serializes to an object tagged by `type`.
#[derive(Debug, Clone, PartialEq, Serialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum AgentEvent {
    SessionStart {
        session_id: String,
        session_dir: String,
        provider: ProviderKind,
        model: String,
    },
    TextDelta {
        turn: u64,
        text: String,
    },
    ReasoningDelta {
        turn: u64,
        text: String,
    },
    ReasoningPartDone {
        turn: u64,
    },
    /// The response failed midway and is requested again: discard the deltas since the last
    /// `response_completed`.
    StreamReset {
        turn: u64,
    },
    ResponseCompleted {
        turn: u64,
    },
    /// A failed request is sent again after `delay_ms`.
    Retry {
        turn: u64,
        error: String,
        delay_ms: u64,
    },
    /// Usage of one model call, and the session totals after it. Also of a summary for compaction,
    /// whose input is not the context of the session.
    Usage {
        turn: u64,
        model: String,
        /// Whether the response carried its usage. Otherwise the counts below are 0.
        reported: bool,
        input_tokens: u64,
        cached_tokens: u64,
        cache_write_tokens: u64,
        output_tokens: u64,
        reasoning_tokens: u64,
        cost_usd: Option<f64>,
        latency_s: f64,
        total: UsageTotals,
    },
    /// The whole text of an accepted reply, also when the response was not streamed.
    AssistantMessage {
        turn: u64,
        text: String,
    },
    ToolCall {
        turn: u64,
        call_id: String,
        tool: String,
        /// `None` when the arguments hold no command.
        command: Option<String>,
        /// The raw JSON arguments.
        arguments: String,
    },
    ToolResult {
        turn: u64,
        call_id: String,
        tool: String,
        command: Option<String>,
        /// `None` when nothing ran, or a signal or the timeout ended the command.
        exit_code: Option<i32>,
        /// The command hit its timeout.
        killed: bool,
        duration_s: f64,
        /// What the model sees, middle-truncated.
        output: String,
        output_path: Option<String>,
        /// Why the harness could not run the call, or lost its result.
        error: Option<String>,
    },
    Error {
        turn: u64,
        message: String,
    },
    /// The harness repaired something and the run goes on.
    Recovery {
        turn: u64,
        action: &'static str,
        message: String,
    },
    /// Always the last event.
    SessionEnd {
        /// `None` when the session could not be created or opened.
        session_id: Option<String>,
        status: SessionStatus,
        summary: String,
        exit_code: i32,
        turns: u64,
        usage: UsageTotals,
    },
}

impl AgentEvent {
    pub fn session_start(agent: &Agent) -> Self {
        Self::SessionStart {
            session_id: agent.meta().session_id.clone(),
            session_dir: agent.session().dir.to_string_lossy().into_owned(),
            provider: agent.config().provider,
            model: agent.config().request_model().to_string(),
        }
    }

    /// `agent` is `None` when no session could be created or opened.
    pub fn session_end(
        agent: Option<&Agent>,
        status: SessionStatus,
        summary: &str,
        exit_code: i32,
    ) -> Self {
        Self::SessionEnd {
            session_id: agent.map(|a| a.meta().session_id.clone()),
            status,
            summary: summary.to_string(),
            exit_code,
            turns: agent.map_or(0, |a| a.meta().turn),
            usage: agent.map_or_else(UsageTotals::default, |a| a.meta().into()),
        }
    }

    /// The event for a streamed piece of the response of `turn`.
    pub fn from_stream(turn: u64, ev: &StreamEvent) -> Self {
        match ev {
            StreamEvent::TextDelta(t) => Self::TextDelta {
                turn,
                text: t.clone(),
            },
            StreamEvent::ReasoningDelta(t) => Self::ReasoningDelta {
                turn,
                text: t.clone(),
            },
            StreamEvent::ReasoningPartDone => Self::ReasoningPartDone { turn },
            StreamEvent::Reset => Self::StreamReset { turn },
            StreamEvent::Completed => Self::ResponseCompleted { turn },
            StreamEvent::Retrying {
                error, delay_ms, ..
            } => Self::Retry {
                turn,
                error: error.clone(),
                delay_ms: *delay_ms,
            },
        }
    }
}

/// Shortens tool output for [`AgentEvent::ToolResult`].
pub(crate) fn summarize_output(text: &str) -> String {
    middle_truncate_utf8(text, OUTPUT_SUMMARY_CHARS, "\n…[truncated]…\n")
}

#[derive(Serialize)]
struct Line<'a, E> {
    ts: f64,
    #[serde(flatten)]
    event: &'a E,
}

/// Bytes of events that may wait for a reader that is behind.
const MAX_QUEUED_BYTES: usize = 16 * 1024 * 1024;
/// How much is written between progress updates: the smallest `PIPE_BUF`, so a write to a full
/// pipe ends as soon as the reader has made that little room. (`O_NONBLOCK` would do the same
/// but is shared with every process that inherited this stdout.)
const WRITE_CHUNK: usize = 512;

/// Writes events as JSON lines on its own thread, flushing after each one, so a reader that
/// stops draining never blocks the run.
///
/// Nothing here fails the run. When a write fails, or the reader falls too far behind, that
/// is reported once on stderr and later events are dropped: a reader never sees a gap
/// followed by more events.
pub struct JsonlWriter {
    lines: mpsc::Sender<Vec<u8>>,
    shared: Arc<Shared>,
    limit: usize,
    /// See [`JsonlWriter::give_up_after`].
    stall: Option<Duration>,
}

#[derive(Default)]
struct Shared {
    state: Mutex<QueueState>,
    /// Signalled whenever bytes were written or the writer gave up.
    progress: Condvar,
    /// Cancelled once `closed` is set.
    gave_up: CancellationToken,
}

#[derive(Default)]
struct QueueState {
    /// Bytes queued and not yet written and flushed.
    pending: usize,
    /// The part of `pending` that belongs to events larger than the limit.
    pending_oversized: usize,
    /// No further events are accepted.
    closed: bool,
}

impl Shared {
    fn lock(&self) -> MutexGuard<'_, QueueState> {
        self.state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
    }

    fn give_up(&self) {
        self.lock().closed = true;
        self.gave_up.cancel();
    }

    /// Gives up if the reader takes nothing for `stall` while more than `limit` bytes wait.
    fn watch(&self, limit: usize, stall: Duration) {
        let mut st = self.lock();
        while st.pending > limit && !st.closed {
            let before = st.pending;
            let (next, waited) = self
                .progress
                .wait_timeout_while(st, stall, |s| s.pending == before)
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            st = next;
            if waited.timed_out() {
                drop(st);
                self.give_up();
                warn(TOO_FAR_BEHIND);
                return;
            }
        }
    }
}

const TOO_FAR_BEHIND: &str = "the reader of stdout is too far behind; no more events are written";

/// Prints `barehand: message` on stderr for a process whose stderr may be a pipe to another
/// program: it never panics when nobody reads it any more, and waits only a second when the
/// pipe is full, so a diagnostic cannot hold up a session.
pub fn print_diagnostic(message: &str) {
    let _ = write_diagnostic(message);
}

/// `std::eprint!` without the panic when stderr cannot be written. The terminal of an
/// interactive session may be gone, and the session must still be saved.
#[cfg(feature = "cli")]
macro_rules! try_eprint {
    ($($arg:tt)*) => {{
        use std::io::Write as _;
        let _ = write!(std::io::stderr(), $($arg)*);
    }};
}

/// `std::eprintln!` without the panic, see [`try_eprint`].
#[cfg(feature = "cli")]
macro_rules! try_eprintln {
    ($($arg:tt)*) => {{
        use std::io::Write as _;
        let _ = writeln!(std::io::stderr(), $($arg)*);
    }};
}

#[cfg(feature = "cli")]
pub(crate) use {try_eprint, try_eprintln};

/// [`print_diagnostic`], which ignores the result.
fn write_diagnostic(message: &str) -> std::io::Result<()> {
    let line = format!("barehand: {message}\n");
    within(DIAGNOSTIC_WAIT, move || {
        std::io::stderr().write_all(line.as_bytes())
    })
    .unwrap_or_else(|| Err(std::io::ErrorKind::TimedOut.into()))
}

const DIAGNOSTIC_WAIT: Duration = Duration::from_secs(1);

/// Runs `work` on its own thread and waits at most `limit` for its result.
fn within<T: Send + 'static>(
    limit: Duration,
    work: impl FnOnce() -> T + Send + 'static,
) -> Option<T> {
    let (done, finished) = mpsc::channel();
    std::thread::spawn(move || {
        let _ = done.send(work());
    });
    finished.recv_timeout(limit).ok()
}

/// Fails if the warning was not printed, also when that took too long.
fn write_warning(message: &str) -> std::io::Result<()> {
    write_diagnostic(&format!("warning: {message}"))
}

fn warn(message: &str) {
    let _ = write_warning(message);
}

/// Prints the report of an edit of `transcript.json` that was set aside, and ignores every other
/// event. For [`crate::agent::AgentBuilder::print_edits_set_aside`].
pub(crate) struct SetAsidePrinter<W> {
    write: W,
    failed: AtomicBool,
}

/// How [`SetAsidePrinter::stderr`] prints.
pub(crate) type WriteWarning = fn(&str) -> std::io::Result<()>;

impl SetAsidePrinter<WriteWarning> {
    pub(crate) fn stderr() -> Self {
        Self::new(write_warning)
    }
}

impl<W: Fn(&str) -> std::io::Result<()>> SetAsidePrinter<W> {
    pub(crate) fn new(write: W) -> Self {
        Self {
            write,
            failed: AtomicBool::new(false),
        }
    }

    pub(crate) fn event(&self, event: &AgentEvent) {
        if let AgentEvent::Recovery {
            action: UNDO_SWITCH | STALE_EDIT | REPLACED_EDIT,
            message,
            ..
        } = event
            && (self.write)(message).is_err()
        {
            self.failed.store(true, Ordering::SeqCst);
        }
    }

    /// Whether every report so far was printed.
    pub(crate) fn delivered(&self) -> bool {
        !self.failed.load(Ordering::SeqCst)
    }
}

impl JsonlWriter {
    pub fn new(out: impl Write + Send + 'static) -> Self {
        Self::with_limit(out, MAX_QUEUED_BYTES)
    }

    fn with_limit(out: impl Write + Send + 'static, limit: usize) -> Self {
        Self::with_report(out, limit, warn)
    }

    /// `report` gets the message of a failed write.
    fn with_report(
        mut out: impl Write + Send + 'static,
        limit: usize,
        report: impl FnOnce(&str) + Send + 'static,
    ) -> Self {
        let (lines, queue) = mpsc::channel::<Vec<u8>>();
        let shared = Arc::new(Shared::default());
        let state = shared.clone();
        std::thread::spawn(move || {
            for line in queue {
                if let Err(e) = write_line(&mut out, &line, line.len() > limit, &state) {
                    state.give_up();
                    // Before `drain` can return: the process may exit then.
                    report(&format!("cannot write events to stdout: {e}"));
                    let mut st = state.lock();
                    (st.pending, st.pending_oversized) = (0, 0);
                    drop(st);
                    state.progress.notify_all();
                    return;
                }
            }
        });
        Self {
            lines,
            shared,
            limit,
            stall: None,
        }
    }

    /// Lets events larger than the queue wait on top of its limit for a reader that keeps
    /// reading: it counts as too far behind once it takes nothing for `stall` while they wait.
    /// Without this, such an event goes out only when nothing else waits, and the next event
    /// fits only after most of it was read.
    pub fn give_up_after(mut self, stall: Duration) -> Self {
        self.stall = Some(stall);
        self
    }

    /// Returns once events are no longer accepted: a write failed or the reader fell too far
    /// behind. Cancel-safe.
    pub async fn closed(&self) {
        self.shared.gave_up.cancelled().await;
    }

    /// Queues `event`, which must serialize to an object. Never waits for the reader.
    pub fn write(&self, event: &impl Serialize) {
        let line = Line {
            ts: now_ts(),
            event,
        };
        let Ok(mut bytes) = serde_json::to_vec(&line) else {
            return;
        };
        bytes.push(b'\n');
        let mut st = self.shared.lock();
        if st.closed {
            return;
        }
        let oversized = bytes.len() > self.limit;
        let too_far_behind = if self.stall.is_some() {
            // `watch` decides about the oversized ones.
            !oversized && st.pending - st.pending_oversized + bytes.len() > self.limit
        } else {
            // A single event larger than the limit still goes out when nothing else waits.
            st.pending > 0 && st.pending + bytes.len() > self.limit
        };
        if too_far_behind {
            // Under the same lock, so no later event follows the one dropped here.
            st.closed = true;
            drop(st);
            self.shared.gave_up.cancel();
            warn(TOO_FAR_BEHIND);
            return;
        }
        st.pending += bytes.len();
        if oversized {
            st.pending_oversized += bytes.len();
        }
        // Sent under the lock, so the order is that of the accounting.
        let _ = self.lines.send(bytes);
        drop(st);
        if oversized && let Some(stall) = self.stall {
            let (shared, limit) = (self.shared.clone(), self.limit);
            std::thread::spawn(move || shared.watch(limit, stall));
        }
    }

    /// Whether every event so far was written and flushed. Waits at most `limit` for that, also
    /// when the reader makes progress.
    pub fn delivered(&self, limit: Duration) -> bool {
        let (st, _) = self
            .shared
            .progress
            .wait_timeout_while(self.shared.lock(), limit, |s| s.pending > 0)
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        st.pending == 0 && !st.closed
    }

    /// Waits until everything queued is written. With `stall`, gives up once the reader has
    /// taken nothing for that long. Returns whether the queue emptied.
    pub fn drain(&self, stall: Option<Duration>) -> bool {
        let mut st = self.shared.lock();
        while st.pending > 0 {
            let before = st.pending;
            let unchanged = |s: &mut QueueState| s.pending == before;
            st = match stall {
                None => self
                    .shared
                    .progress
                    .wait_while(st, unchanged)
                    .unwrap_or_else(std::sync::PoisonError::into_inner),
                Some(limit) => {
                    let (st, waited) = self
                        .shared
                        .progress
                        .wait_timeout_while(st, limit, unchanged)
                        .unwrap_or_else(std::sync::PoisonError::into_inner);
                    if waited.timed_out() {
                        return false;
                    }
                    st
                }
            };
        }
        true
    }
}

/// Writes and flushes one line, reporting progress as the reader takes it.
fn write_line(
    out: &mut impl Write,
    line: &[u8],
    oversized: bool,
    shared: &Shared,
) -> std::io::Result<()> {
    for chunk in line.chunks(WRITE_CHUNK) {
        out.write_all(chunk)?;
        // Each time: `Stdout` holds back a partial line.
        out.flush()?;
        let mut st = shared.lock();
        st.pending -= chunk.len();
        if oversized {
            st.pending_oversized -= chunk.len();
        }
        drop(st);
        shared.progress.notify_all();
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::{Value, json};

    /// Records writes, what was flushed, and fails once `fail` is set.
    #[derive(Clone, Default)]
    struct Sink(Arc<Mutex<SinkState>>);

    #[derive(Default)]
    struct SinkState {
        pending: Vec<u8>,
        flushed: Vec<u8>,
        fail: bool,
    }

    impl Write for Sink {
        fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
            let mut st = self.0.lock().unwrap();
            if st.fail {
                return Err(std::io::ErrorKind::BrokenPipe.into());
            }
            st.pending.extend_from_slice(buf);
            Ok(buf.len())
        }
        fn flush(&mut self) -> std::io::Result<()> {
            let mut st = self.0.lock().unwrap();
            let pending = std::mem::take(&mut st.pending);
            st.flushed.extend(pending);
            Ok(())
        }
    }

    fn lines(sink: &Sink) -> Vec<Value> {
        String::from_utf8(sink.0.lock().unwrap().flushed.clone())
            .unwrap()
            .lines()
            .map(|l| serde_json::from_str(l).unwrap())
            .collect()
    }

    #[test]
    fn a_report_that_could_not_be_printed_is_not_delivered() {
        let printed = Mutex::new(Vec::new());
        let broken = AtomicBool::new(false);
        let printer = SetAsidePrinter::new(|message: &str| {
            if broken.load(Ordering::SeqCst) {
                return Err(std::io::ErrorKind::BrokenPipe.into());
            }
            printed.lock().unwrap().push(message.to_string());
            Ok(())
        });
        let recovery = |action| AgentEvent::Recovery {
            turn: 0,
            action,
            message: action.to_string(),
        };
        for action in [UNDO_SWITCH, "resume", STALE_EDIT, REPLACED_EDIT] {
            printer.event(&recovery(action));
        }
        let expected = [UNDO_SWITCH, STALE_EDIT, REPLACED_EDIT];
        assert_eq!(*printed.lock().unwrap(), expected);
        assert!(printer.delivered());
        broken.store(true, Ordering::SeqCst);
        printer.event(&recovery("resume"));
        assert!(printer.delivered());
        printer.event(&recovery(UNDO_SWITCH));
        assert!(!printer.delivered());
    }

    #[test]
    fn each_event_is_one_flushed_line_with_type_and_ts() {
        let sink = Sink::default();
        let w = JsonlWriter::new(sink.clone());
        w.write(&AgentEvent::TextDelta {
            turn: 1,
            text: "two\nlines \u{2028}".into(),
        });
        assert!(w.drain(None));
        assert_eq!(lines(&sink).len(), 1, "flushed before the next event");
        w.write(&AgentEvent::SessionEnd {
            session_id: None,
            status: SessionStatus::StoppedMaxTurns,
            summary: "s".into(),
            exit_code: 2,
            turns: 3,
            usage: UsageTotals::default(),
        });
        assert!(w.drain(None));
        let got = lines(&sink);
        assert_eq!(got.len(), 2);
        assert!(got.iter().all(|l| l["ts"].as_f64().unwrap() > 0.0));
        assert_eq!(got[0]["type"], "text_delta");
        assert_eq!(got[0]["text"], "two\nlines \u{2028}");
        assert_eq!(got[1]["type"], "session_end");
        assert_eq!(got[1]["status"], "stopped_max_turns");
        assert_eq!(got[1]["usage"]["cost_usd"], 0.0);
    }

    #[test]
    fn a_failed_write_drops_later_events() {
        let sink = Sink::default();
        let w = JsonlWriter::new(sink.clone());
        sink.0.lock().unwrap().fail = true;
        w.write(&AgentEvent::ResponseCompleted { turn: 1 });
        assert!(w.drain(None));
        sink.0.lock().unwrap().fail = false;
        w.write(&AgentEvent::ResponseCompleted { turn: 2 });
        assert!(w.drain(None));
        assert!(lines(&sink).is_empty());
    }

    #[test]
    fn a_failed_write_is_reported_before_the_queue_counts_as_drained() {
        let sink = Sink::default();
        sink.0.lock().unwrap().fail = true;
        let (gate, opened) = mpsc::channel::<()>();
        let (reports, reported) = mpsc::channel();
        let w = JsonlWriter::with_report(sink, MAX_QUEUED_BYTES, move |m| {
            reports.send(m.to_string()).unwrap();
            let _ = opened.recv();
        });
        w.write(&AgentEvent::ResponseCompleted { turn: 1 });
        let message = reported.recv_timeout(Duration::from_secs(30)).unwrap();
        assert!(message.contains("cannot write events"), "{message}");
        assert!(
            !w.drain(Some(Duration::from_millis(50))),
            "still being reported"
        );
        drop(gate);
        assert!(w.drain(None));
    }

    /// Blocks every write until the gate opens.
    struct Gated(mpsc::Receiver<()>, Sink);

    impl Write for Gated {
        fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
            // An error means the gate was dropped, which opens it for good.
            let _ = self.0.recv();
            self.1.write(buf)
        }
        fn flush(&mut self) -> std::io::Result<()> {
            self.1.flush()
        }
    }

    #[test]
    fn a_stuck_reader_never_blocks_and_gets_whole_lines_without_a_gap() {
        let sink = Sink::default();
        let (gate, opened) = mpsc::channel();
        let w = JsonlWriter::with_limit(Gated(opened, sink.clone()), 1_000);
        for turn in 0..100 {
            w.write(&AgentEvent::ResponseCompleted { turn });
        }
        assert!(!w.drain(Some(Duration::from_millis(20))), "nothing is read");
        drop(gate);
        assert!(w.drain(None));
        // The queue has room again, but the stream already has missing events.
        w.write(&AgentEvent::ResponseCompleted { turn: 100 });
        assert!(w.drain(None));
        let turns: Vec<u64> = lines(&sink)
            .iter()
            .map(|l| l["turn"].as_u64().unwrap())
            .collect();
        assert!(turns.len() > 1 && turns.len() < 100, "{turns:?}");
        assert_eq!(turns, (0..turns.len() as u64).collect::<Vec<_>>());
    }

    #[tokio::test]
    async fn a_failed_write_closes_before_it_is_reported() {
        let sink = Sink::default();
        sink.0.lock().unwrap().fail = true;
        let (_gate, opened) = mpsc::channel::<()>();
        // Like a stderr that nobody reads.
        let w = JsonlWriter::with_report(sink, MAX_QUEUED_BYTES, move |_| {
            let _ = opened.recv();
        });
        w.write(&AgentEvent::ResponseCompleted { turn: 1 });
        tokio::time::timeout(Duration::from_secs(30), w.closed())
            .await
            .unwrap();
    }

    #[tokio::test]
    async fn a_reader_stuck_in_an_oversized_event_is_given_up() {
        let big = AgentEvent::TextDelta {
            turn: 1,
            text: "x".repeat(5_000),
        };
        let stall = Duration::from_millis(50);
        let (gate, opened) = mpsc::channel();
        let w = JsonlWriter::with_limit(Gated(opened, Sink::default()), 1_000);
        let w = w.give_up_after(stall);
        w.write(&big);
        tokio::time::timeout(Duration::from_secs(30), w.closed())
            .await
            .unwrap();
        drop(gate);

        // One that reads it is not.
        let sink = Sink::default();
        let w = JsonlWriter::with_limit(sink.clone(), 1_000).give_up_after(stall);
        w.write(&big);
        assert!(w.drain(None));
        assert!(tokio::time::timeout(stall * 4, w.closed()).await.is_err());
        w.write(&big);
        assert!(w.drain(None));
        assert_eq!(lines(&sink).len(), 2);
    }

    #[test]
    fn events_around_an_oversized_one_wait_for_a_reader_that_reads() {
        let small = |turn| AgentEvent::ResponseCompleted { turn };
        let big = AgentEvent::TextDelta {
            turn: 2,
            text: "x".repeat(5_000),
        };
        let sink = Sink::default();
        let (gate, opened) = mpsc::channel();
        let w = JsonlWriter::with_limit(Gated(opened, sink.clone()), 1_000)
            .give_up_after(Duration::from_secs(60));
        // All queued before any of it is read.
        w.write(&small(1));
        w.write(&big);
        w.write(&small(3));
        drop(gate);
        assert!(w.drain(None));
        let turns: Vec<Value> = lines(&sink).iter().map(|l| l["turn"].clone()).collect();
        assert_eq!(json!(turns), json!([1, 2, 3]));
        assert!(!w.shared.lock().closed);

        // The limit still holds for the others.
        let (_gate, opened) = mpsc::channel::<()>();
        let w = JsonlWriter::with_limit(Gated(opened, Sink::default()), 1_000)
            .give_up_after(Duration::from_secs(60));
        w.write(&big);
        for turn in 0..100 {
            w.write(&small(turn));
        }
        assert!(w.shared.lock().closed);
    }

    #[test]
    fn a_blocked_diagnostic_is_not_waited_for() {
        let (_gate, opened) = mpsc::channel::<()>();
        let started = std::time::Instant::now();
        within(Duration::from_millis(20), move || {
            let _ = opened.recv();
        });
        assert!(started.elapsed() < Duration::from_secs(20));
    }

    #[test]
    fn a_slow_reader_counts_as_progress_within_a_line() {
        let (gate, opened) = mpsc::channel();
        let w = JsonlWriter::new(Gated(opened, Sink::default()));
        w.write(&AgentEvent::TextDelta {
            turn: 1,
            text: "x".repeat(4_096),
        });
        let total = w.shared.lock().pending;
        for written in 1..=3 {
            gate.send(()).unwrap();
            let (st, waited) = w
                .shared
                .progress
                .wait_timeout_while(w.shared.lock(), Duration::from_secs(30), |s| {
                    s.pending > total - written * WRITE_CHUNK
                })
                .unwrap();
            assert!(!waited.timed_out(), "{written}");
            assert_eq!(st.pending, total - written * WRITE_CHUNK);
        }
        drop(gate);
        assert!(w.drain(None));
    }

    #[test]
    fn only_flushed_events_are_delivered() {
        let event = AgentEvent::TextDelta {
            turn: 1,
            text: "hi".into(),
        };
        let (gate, opened) = mpsc::channel();
        let w = JsonlWriter::new(Gated(opened, Sink::default()));
        w.write(&event);
        assert!(!w.delivered(Duration::from_millis(10)));
        gate.send(()).unwrap();
        assert!(w.delivered(Duration::from_secs(30)));

        // A failed write empties the queue without delivering it.
        let sink = Sink::default();
        sink.0.lock().unwrap().fail = true;
        let w = JsonlWriter::with_report(sink, MAX_QUEUED_BYTES, |_| {});
        w.write(&event);
        assert!(!w.delivered(Duration::from_secs(30)));
        assert!(w.drain(None));
    }

    #[test]
    fn stream_events_map_to_tagged_events() {
        let tag = |ev| serde_json::to_value(AgentEvent::from_stream(4, &ev)).unwrap();
        assert_eq!(
            tag(StreamEvent::ReasoningDelta("r".into())),
            json!({"type": "reasoning_delta", "turn": 4, "text": "r"})
        );
        assert_eq!(
            tag(StreamEvent::Reset),
            json!({"type": "stream_reset", "turn": 4})
        );
        assert_eq!(
            tag(StreamEvent::Retrying {
                error: "e".into(),
                delay_ms: 5,
                network_wait: Some(1),
            }),
            json!({"type": "retry", "turn": 4, "error": "e", "delay_ms": 5})
        );
    }

    #[test]
    fn long_output_is_summarized() {
        let s = summarize_output(&"é".repeat(5_000));
        assert!(s.chars().count() < 2_100 && s.contains("[truncated]"));
        assert_eq!(summarize_output("short"), "short");
    }
}
