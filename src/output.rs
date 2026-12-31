//! What the interactive loop prints while a turn runs: the reply, one line and a short preview
//! per tool call, and the full output for `/output`. Compiled only with the `cli` feature.

use std::fs::File;
use std::io::{IsTerminal, Read, Seek, SeekFrom, Write};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, MutexGuard, PoisonError, mpsc};
use std::time::Duration;

use tokio::sync::oneshot;
use unicode_width::UnicodeWidthChar;

use crate::cli::{Sig, Signals};
use crate::events::{
    AgentEvent, COMPACTED, COMPACTING, COMPACTION_FAILED, IMAGE_NOT_STORED, REPLACED_EDIT,
    SHELL_SNAPSHOT_FAILED, SNAPSHOT_FAILED, STALE_EDIT, SetAsidePrinter, UNDO_SWITCH, WriteWarning,
    try_eprintln,
};
use crate::markdown::{BOLD, DIM, Markdown, RED, RESET, sanitize, sanitize_part};

/// Output of up to this many lines is shown whole.
const PREVIEW_LINES: usize = 5;
/// How many lines of longer output are shown from its start, and from its end.
const PREVIEW_ENDS: usize = 2;
const PREVIEW_INDENT: &str = "    ";
const TAB: &str = "    ";

/// Columns kept free after a command for its exit code and duration.
const RESULT_WIDTH: usize = 26;

/// About how much `/output` reads and prints between looks at the signals.
const SHOW_CHUNK: usize = 64 * 1024;

/// How long a control sequence `/output` recognizes. It bounds the memory for one without an end.
const MAX_HELD: usize = 1024 * 1024;

/// How much `/output` shows at most during a turn, from the end. A single line can be huge.
const END_LINES: usize = 200;
const END_BYTES: usize = 32 * 1024;

/// How far before that end it looks for the start of a control sequence that reaches into it: as long
/// as one can be that is recognized.
const END_LEAD: usize = MAX_HELD - 1;

/// How long a stopped `/output`, or a session that ends, waits for a write that is still going on.
const STOP_WAIT: Duration = Duration::from_millis(200);

/// Prints the events of a turn. Nothing printed is ever taken back.
pub(crate) struct Printer {
    styled: bool,
    state: Arc<Mutex<State>>,
}

/// Prints the events of one opened session.
pub(crate) struct SessionPrinter<W = WriteWarning> {
    printer: Arc<Printer>,
    /// Reports edits of `transcript.json` that were set aside. Not shared between sessions: a
    /// report that could not be printed counts against its own session only.
    set_aside: SetAsidePrinter<W>,
}

impl SessionPrinter {
    pub(crate) fn new(printer: Arc<Printer>) -> Self {
        Self {
            printer,
            set_aside: SetAsidePrinter::stderr(),
        }
    }
}

impl<W: Fn(&str) -> std::io::Result<()>> SessionPrinter<W> {
    pub(crate) fn event(&self, event: AgentEvent) {
        if let AgentEvent::Recovery {
            action: UNDO_SWITCH | STALE_EDIT | REPLACED_EDIT,
            ..
        } = &event
        {
            self.printer.lock().end_line();
            self.set_aside.event(&event);
        } else if let AgentEvent::Recovery {
            action:
                IMAGE_NOT_STORED
                | COMPACTING
                | COMPACTED
                | COMPACTION_FAILED
                | SNAPSHOT_FAILED
                | SHELL_SNAPSHOT_FAILED,
            message,
            ..
        } = &event
        {
            self.printer.lock().end_line();
            self.printer
                .note(&format!("barehand: {}", sanitize(message)));
        } else {
            self.printer.event(event);
        }
    }

    /// Whether every report of an edit that was set aside was printed. If not, the next process
    /// makes it again.
    pub(crate) fn delivered(&self) -> bool {
        self.set_aside.delivered()
    }
}

/// Writes on a thread of its own and waits for it, as events are printed while the turn is
/// polled: a write that blocks would keep a signal from being handled.
struct Abandonable {
    chunks: mpsc::Sender<Vec<u8>>,
    results: mpsc::Receiver<std::io::Result<()>>,
    /// The session is about to end.
    ending: Arc<AtomicBool>,
    /// A write was not waited for, so nothing after it can be printed either.
    gave_up: bool,
}

impl Abandonable {
    fn new(mut out: impl Write + Send + 'static, ending: Arc<AtomicBool>) -> Self {
        let (chunks, queue) = mpsc::channel::<Vec<u8>>();
        let (done, results) = mpsc::channel();
        std::thread::spawn(move || {
            for chunk in queue {
                let result = out.write_all(&chunk).and_then(|()| out.flush());
                if done.send(result).is_err() {
                    return;
                }
            }
        });
        Self {
            chunks,
            results,
            ending,
            gave_up: false,
        }
    }
}

impl Write for Abandonable {
    fn write(&mut self, chunk: &[u8]) -> std::io::Result<usize> {
        if self.gave_up || self.chunks.send(chunk.to_vec()).is_err() {
            return Err(std::io::ErrorKind::BrokenPipe.into());
        }
        loop {
            match self.results.recv_timeout(STOP_WAIT) {
                Ok(result) => return result.map(|()| chunk.len()),
                Err(mpsc::RecvTimeoutError::Timeout) if !self.ending.load(Ordering::SeqCst) => {}
                Err(_) => {
                    self.gave_up = true;
                    return Err(std::io::ErrorKind::TimedOut.into());
                }
            }
        }
    }

    /// Every write is flushed.
    fn flush(&mut self) -> std::io::Result<()> {
        Ok(())
    }
}

/// Output that waits for the editor to print it above its prompt, which is on the screen while a
/// turn runs. Only the [`Printer`] adds to it.
pub(crate) struct Above {
    text: Mutex<String>,
    /// Asks the editor to print what is new.
    redraw: Box<dyn Fn() + Send + Sync>,
}

impl Above {
    pub(crate) fn new(redraw: impl Fn() + Send + Sync + 'static) -> Self {
        Self {
            text: Mutex::default(),
            redraw: Box::new(redraw),
        }
    }

    fn text(&self) -> MutexGuard<'_, String> {
        self.text.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// Where the line starts that has no end yet.
    fn open_at(text: &str) -> usize {
        text.rfind('\n').map_or(0, |at| at + 1)
    }

    fn push(&self, text: &str) {
        if !text.is_empty() {
            self.text().push_str(text);
            (self.redraw)();
        }
    }

    /// Adds whole lines in front of the line that has no end yet.
    fn insert(&self, lines: &str) {
        {
            let mut text = self.text();
            let at = Self::open_at(&text);
            text.insert_str(at, lines);
        }
        (self.redraw)();
    }

    /// The line that has no end yet, such as that of a running tool call. The prompt shows it.
    pub(crate) fn open_line(&self) -> String {
        let text = self.text();
        text[Self::open_at(&text)..].to_string()
    }

    pub(crate) fn has_lines(&self) -> bool {
        self.text().contains('\n')
    }

    /// Removes and returns the lines that are complete.
    pub(crate) fn take_lines(&self) -> String {
        let mut text = self.text();
        let at = Self::open_at(&text);
        text.drain(..at).collect()
    }
}

struct State {
    out: Box<dyn Write + Send>,
    /// Set while the editor is on the screen, which then prints everything.
    above: Option<Arc<Above>>,
    reply: Markdown,
    /// The current response sent text in pieces, so its full text is not printed again.
    streamed: bool,
    /// The line of a running tool call still lacks its result.
    line_open: bool,
    /// The last one of `calls` has not finished.
    running: bool,
    /// Every tool call shown by this process. Call `n` is at `n - 1`.
    calls: Vec<Call>,
}

struct Call {
    command: String,
    /// `None` while it runs.
    result: Option<CallResult>,
}

#[derive(Clone)]
struct CallResult {
    /// Such as `exit 0, 1.2s`.
    summary: String,
    source: Source,
}

#[derive(Clone)]
enum Source {
    File(String),
    /// Nothing ran; this says why.
    Text(String),
}

/// How [`Printer::show`] ended.
#[derive(Debug, PartialEq, Eq)]
pub(crate) enum Shown {
    /// Also after `Ctrl-C`.
    Done,
    /// `SIGTERM` or `SIGHUP` arrived.
    Terminate(Sig),
}

impl Printer {
    /// Prints to stdout: formatted on a terminal unless `NO_COLOR` is set, else plain text.
    /// Once `ending` is set, a reader that stopped reading is not waited for any more.
    pub(crate) fn stdout(ending: Arc<AtomicBool>) -> Self {
        let out = Abandonable::new(std::io::stdout(), ending);
        Self::new(styled_stdout(), Box::new(out))
    }

    fn new(styled: bool, out: Box<dyn Write + Send>) -> Self {
        Self {
            styled,
            state: Arc::new(Mutex::new(State {
                out,
                above: None,
                reply: Markdown::new(styled),
                streamed: false,
                line_open: false,
                running: false,
                calls: Vec::new(),
            })),
        }
    }

    fn lock(&self) -> MutexGuard<'_, State> {
        lock(&self.state)
    }

    /// Prints a line of the user interface. It comes after an `/output` that was stopped while
    /// nobody read it.
    pub(crate) fn line(&self, text: &str) {
        let mut st = self.lock();
        let line = format!("{text}\n");
        match &st.above {
            Some(above) => above.insert(&line),
            None => {
                st.print(&line);
            }
        }
    }

    /// Prints a line about the session: on stderr, or above the prompt if there is one.
    pub(crate) fn note(&self, text: &str) {
        let above = self.lock().above.clone();
        match above {
            Some(above) => above.insert(&format!("{text}\n")),
            None => try_eprintln!("{text}"),
        }
    }

    /// Hands everything to the editor from now on.
    pub(crate) fn print_above(&self, above: Arc<Above>) {
        self.lock().above = Some(above);
    }

    /// Prints directly again, starting with what the editor has left.
    pub(crate) fn print_directly(&self) {
        let mut st = self.lock();
        if let Some(above) = st.above.take() {
            let rest = std::mem::take(&mut *above.text());
            st.print(&rest);
        }
    }

    /// Shows a message that waits for the next model call. `message` is how the prompt shows it.
    pub(crate) fn queued(&self, message: &str) {
        self.line(&format!("{}\n{message}", self.style(DIM, "[queued]")));
    }

    fn style(&self, style: &str, text: &str) -> String {
        if self.styled {
            format!("{style}{text}{RESET}")
        } else {
            text.to_string()
        }
    }

    /// Prints what is still held when a turn is over, however it ended.
    pub(crate) fn end_turn(&self) {
        let mut st = self.lock();
        st.end_line();
        st.end_reply();
        st.streamed = false;
        st.running = false;
    }

    fn event(&self, event: AgentEvent) {
        let mut st = self.lock();
        match event {
            AgentEvent::TextDelta { text, .. } => {
                st.streamed |= !text.trim().is_empty();
                let ready = st.reply.push(&text);
                st.print(&ready);
            }
            AgentEvent::StreamReset { .. } => {
                if st.reply.has_text() {
                    st.print(&format!("{}\n", self.style(DIM, "[retrying]")));
                }
                st.reply = Markdown::new(self.styled);
                st.streamed = false;
            }
            AgentEvent::ResponseCompleted { .. } => st.end_reply(),
            AgentEvent::AssistantMessage { text, .. } => {
                if !std::mem::take(&mut st.streamed) {
                    let ready = st.reply.push(&text);
                    st.print(&ready);
                    st.end_reply();
                }
            }
            AgentEvent::ToolCall {
                tool,
                command,
                arguments,
                ..
            } => {
                st.end_reply();
                st.streamed = false;
                let command = match command {
                    Some(command) if tool == "bash" => format!("$ {command}"),
                    _ => format!("{tool} {arguments}"),
                };
                let command = sanitize(&command);
                let number = format!("[{}]", st.calls.len() + 1);
                let room = terminal_width().saturating_sub(number.len() + 1 + RESULT_WIDTH);
                let line = clip(&command.trim_end().replace('\n', " ↵ "), room.max(20));
                // The rest of the line follows with the result.
                let line = format!("{} {}", self.style(DIM, &number), self.style(BOLD, &line));
                st.print(&line);
                st.line_open = true;
                st.running = true;
                st.calls.push(Call {
                    command,
                    result: None,
                });
            }
            AgentEvent::ToolResult {
                exit_code,
                killed,
                duration_s,
                output,
                output_path,
                error,
                ..
            } => {
                let summary = match exit_code {
                    _ if error.is_some() => format!("failed, {duration_s:.1}s"),
                    _ if killed => format!("timed out, {duration_s:.1}s"),
                    code => summary(code, duration_s),
                };
                let result = self.result(exit_code, &summary);
                st.print(&format!("  {result}\n"));
                st.line_open = false;
                st.running = false;
                let number = st.calls.len();
                let width = terminal_width().saturating_sub(5).max(20);
                for line in preview(&output, output_path.is_some(), number, width) {
                    let line = self.style(DIM, &line);
                    st.print(&format!("{PREVIEW_INDENT}{line}\n"));
                }
                if let Some(call) = st.calls.last_mut() {
                    call.result = Some(CallResult {
                        summary,
                        source: output_path.map_or(Source::Text(output), Source::File),
                    });
                }
            }
            _ => {}
        }
    }

    /// Prints the full output of call `arg`, or of the last one. A signal stops it.
    pub(crate) async fn show(&self, arg: Option<&str>, signals: &mut Signals) -> Shown {
        let (command, result) = match self.find(arg) {
            Ok(found) => found,
            Err(e) => {
                try_eprintln!("barehand: {e}");
                return Shown::Done;
            }
        };
        let mut body: Box<dyn Read> = match &result.source {
            Source::Text(text) => Box::new(std::io::Cursor::new(format!("{command}\n{text}"))),
            // The file starts with the command.
            Source::File(path) => {
                // A background process may still write to it, so only what is there now.
                match File::open(path).and_then(|f| Ok((f.metadata()?.len(), f))) {
                    Ok((len, file)) => Box::new(file.take(len)),
                    Err(e) => {
                        try_eprintln!("barehand: cannot read {path}: {e}");
                        return Shown::Done;
                    }
                }
            }
        };
        let mut parts = Parts::new();
        let mut more = true;
        while more {
            let mut raw = Vec::new();
            let mut limited = (&mut body).take(SHOW_CHUNK as u64);
            if let Err(e) = limited.read_to_end(&mut raw) {
                try_eprintln!("barehand: cannot read the output: {e}");
                more = false;
            }
            more &= !raw.is_empty();
            let mut chunk = parts.push(&raw, more);
            if !more {
                if !parts.line_ended {
                    chunk.push('\n');
                    parts.line_ended = true;
                }
                let summary = self.style(DIM, &format!("({})", result.summary));
                chunk.push_str(&format!("{summary}\n"));
            }
            match self.print_part(chunk, parts.line_ended, signals).await {
                Printed::Yes => {}
                Printed::Stopped(sig) if sig.ends_session() => return Shown::Terminate(sig),
                Printed::Stopped(_) | Printed::Failed => return Shown::Done,
            }
        }
        Shown::Done
    }

    /// What `/output` does during a turn: prints the end of the output of call `arg`, or of the last
    /// one that has finished, in one block.
    pub(crate) fn show_end(&self, arg: Option<&str>) {
        match self.end_block(arg) {
            Ok(block) => self.line(&block),
            Err(e) => self.note(&format!("barehand: {e}")),
        }
    }

    fn end_block(&self, arg: Option<&str>) -> Result<String, String> {
        let (number, command, result) = self.find_finished(arg)?;
        let (end, path) = match &result.source {
            Source::Text(text) => {
                let text = format!("{command}\n{text}");
                (end_of(std::io::Cursor::new(&text), text.len() as u64), None)
            }
            // The file starts with the command.
            Source::File(path) => {
                let end = File::open(path).and_then(|f| {
                    let len = f.metadata()?.len();
                    end_of(f, len)
                });
                (end, Some(sanitize(path)))
            }
        };
        let (mut block, cut) = end.map_err(|e| match &path {
            Some(path) => format!("cannot read {path}: {e}"),
            None => format!("cannot read the output: {e}"),
        })?;
        if cut {
            let rest = match path {
                Some(path) => {
                    format!("everything is in {path}, and /output {number} shows it after the turn")
                }
                None => format!("/output {number} shows everything after the turn"),
            };
            let note = format!("… only the end is shown; {rest}");
            block.push_str(&format!("{}\n", self.style(DIM, &note)));
        }
        block.push_str(&self.style(DIM, &format!("({})", result.summary)));
        Ok(block)
    }

    /// Prints a part of an output. `line_ended`: it does not end in the middle of a line. If a
    /// signal stops it, that line is ended.
    pub(crate) async fn print_part(
        &self,
        text: String,
        line_ended: bool,
        signals: &mut Signals,
    ) -> Printed {
        let stop = Arc::new(AtomicBool::new(false));
        let mut written = self.start_print(text, (!line_ended).then(|| stop.clone()));
        let sig = tokio::select! {
            biased;
            sig = signals.next() => sig,
            ok = &mut written => {
                return if ok.is_ok_and(|w| w.ok) {
                    Printed::Yes
                } else {
                    Printed::Failed
                };
            }
        };
        stop.store(true, Ordering::SeqCst);
        // So that the prompt comes after this chunk, unless nobody reads it. Then the thread
        // ends the line itself, before anything else can be printed.
        if let Ok(Ok(done)) = tokio::time::timeout(STOP_WAIT, written).await
            && !line_ended
            && !done.ended_line
        {
            self.end_line_soon().await;
        }
        Printed::Stopped(sig)
    }

    /// Ends the line, but does not wait long for that.
    pub(crate) async fn end_line_soon(&self) {
        let newline = self.start_print("\n".to_string(), None);
        let _ = tokio::time::timeout(STOP_WAIT, newline).await;
    }

    /// Prints how a command of the user ended, after its output.
    pub(crate) fn command_ended(&self, exit_code: Option<i32>, seconds: f64) {
        self.line(&self.result(exit_code, &summary(exit_code, seconds)));
    }

    /// How a command ended, as it is printed.
    fn result(&self, exit_code: Option<i32>, summary: &str) -> String {
        let style = if exit_code == Some(0) { DIM } else { RED };
        self.style(style, &format!("({summary})"))
    }

    /// Prints on a thread of its own, since a reader that stopped reading blocks the write.
    /// With `stop`, `text` ends in the middle of a line, which the thread ends too if `stop` is
    /// set by then.
    fn start_print(
        &self,
        text: String,
        stop: Option<Arc<AtomicBool>>,
    ) -> oneshot::Receiver<Written> {
        let (tx, rx) = oneshot::channel();
        let state = self.state.clone();
        std::thread::spawn(move || {
            let mut st = lock(&state);
            let ok = st.print(&text);
            let ended_line = stop.is_some_and(|s| s.load(Ordering::SeqCst)) && st.print("\n");
            drop(st);
            let _ = tx.send(Written { ok, ended_line });
        });
        rx
    }

    /// Like [`Self::find`], during a turn: also returns the number of the call, and one that runs is
    /// neither the last one nor without output.
    fn find_finished(&self, arg: Option<&str>) -> Result<(usize, String, CallResult), String> {
        let (number, running) = {
            let st = self.lock();
            let running = st.running.then_some(st.calls.len());
            let number = match arg {
                Some(arg) => arg.parse().ok(),
                None => match st.calls.iter().rposition(|call| call.result.is_some()) {
                    Some(at) => Some(at + 1),
                    None => running,
                },
            };
            (number, running)
        };
        if let Some(n) = running.filter(|_| number == running) {
            return Err(format!(
                "tool call {n} is still running; /output {n} works when it has finished"
            ));
        }
        let (command, result) = match number {
            Some(n) => self.find(Some(&n.to_string()))?,
            None => self.find(arg)?,
        };
        Ok((number.unwrap_or_default(), command, result))
    }

    fn find(&self, arg: Option<&str>) -> Result<(String, CallResult), String> {
        let st = self.lock();
        let count = st.calls.len();
        let number = match arg {
            None => count,
            Some(arg) => arg
                .parse()
                .map_err(|_| "usage: /output [number of a tool call]".to_string())?,
        };
        if count == 0 {
            return Err("no tool call has run yet".into());
        }
        let call = number
            .checked_sub(1)
            .and_then(|i: usize| st.calls.get(i))
            .ok_or_else(|| match count {
                1 => format!("no tool call {number}; the only one is 1"),
                _ => format!("no tool call {number}; they go from 1 to {count}"),
            })?;
        let result = call
            .result
            .clone()
            .ok_or_else(|| format!("tool call {number} has no output"))?;
        Ok((call.command.clone(), result))
    }
}

fn lock(state: &Mutex<State>) -> MutexGuard<'_, State> {
    state.lock().unwrap_or_else(PoisonError::into_inner)
}

/// The last lines of `body`, which has `len` bytes, safe to print and with a newline at the end. Also
/// returns whether something in front of them is missing.
fn end_of(mut body: impl Read + Seek, len: u64) -> std::io::Result<(String, bool)> {
    let start = len.saturating_sub(END_BYTES as u64);
    let lead = start.min(END_LEAD as u64);
    body.seek(SeekFrom::Start(start - lead))?;
    let mut parts = Parts::new();
    let mut raw = Vec::new();
    (&mut body).take(lead).read_to_end(&mut raw)?;
    // Only for what it holds back: the start of a character or control sequence.
    // In chunks, since `Parts` gives up a sequence once it has [`MAX_HELD`] bytes to handle.
    for chunk in raw.chunks(SHOW_CHUNK) {
        parts.push(chunk, true);
    }
    raw.clear();
    let mut whole_line = start == 0 || parts.line_ended;
    // A background process may still write to it, so only what was there.
    body.take(len - start).read_to_end(&mut raw)?;
    let mut text = parts.push(&raw, false);
    let over = text.len().saturating_sub(END_BYTES);
    let from = (over..text.len())
        .find(|&at| text.is_char_boundary(at))
        .unwrap_or(over);
    if from > 0 {
        whole_line = text[..from].ends_with('\n');
        text.drain(..from);
    }
    let mut cut = start > 0 || from > 0;
    if !whole_line {
        text.insert(0, '…');
    }
    if !text.ends_with('\n') {
        text.push('\n');
    }
    // The newline at the end ends the last line.
    if let Some((at, _)) = text.rmatch_indices('\n').nth(END_LINES) {
        text.drain(..=at);
        cut = true;
    }
    Ok((text, cut))
}

/// Such as `exit 0, 1.2s`.
fn summary(exit_code: Option<i32>, seconds: f64) -> String {
    match exit_code {
        Some(code) => format!("exit {code}, {seconds:.1}s"),
        None => format!("killed by a signal, {seconds:.1}s"),
    }
}

/// How [`Printer::print_part`] ended.
#[derive(Debug, PartialEq, Eq)]
pub(crate) enum Printed {
    Yes,
    /// Nobody reads it any more.
    Failed,
    Stopped(Sig),
}

/// Makes the output of a command safe to print, part by part.
pub(crate) struct Parts {
    /// The start of a character whose end was not read yet.
    raw: Vec<u8>,
    /// The start of a control sequence whose end was not read yet.
    held: String,
    /// What was returned so far does not end in the middle of a line.
    pub(crate) line_ended: bool,
}

impl Parts {
    pub(crate) fn new() -> Self {
        Self {
            raw: Vec::new(),
            held: String::new(),
            line_ended: true,
        }
    }

    /// What can be printed after `bytes` were read. Without `more`, they were the last ones.
    pub(crate) fn push(&mut self, bytes: &[u8], more: bool) -> String {
        self.raw.extend_from_slice(bytes);
        let whole = if more {
            whole_chars(&self.raw)
        } else {
            self.raw.len()
        };
        self.held
            .push_str(&String::from_utf8_lossy(&self.raw[..whole]));
        self.raw.drain(..whole);
        let (text, used) = sanitize_part(&self.held, more && self.held.len() < MAX_HELD);
        self.held.drain(..used);
        if let Some(last) = text.chars().last() {
            self.line_ended = last == '\n';
        }
        text
    }
}

/// What a thread of [`Printer::start_print`] did.
struct Written {
    ok: bool,
    ended_line: bool,
}

impl State {
    /// Returns whether it worked.
    fn print(&mut self, text: &str) -> bool {
        if let Some(above) = &self.above {
            above.push(text);
            return true;
        }
        self.out
            .write_all(text.as_bytes())
            .and_then(|()| self.out.flush())
            .is_ok()
    }

    fn end_reply(&mut self) {
        let rest = self.reply.finish();
        self.print(&rest);
    }

    fn end_line(&mut self) {
        if std::mem::take(&mut self.line_open) {
            self.print("\n");
        }
    }
}

/// Where `raw` ends without the start of a character that needs more bytes than there are.
fn whole_chars(raw: &[u8]) -> usize {
    (raw.len().saturating_sub(3)..raw.len())
        .find(|at| {
            let needs = match raw[*at] {
                0xc0..=0xdf => 2,
                0xe0..=0xef => 3,
                0xf0..=0xf7 => 4,
                _ => 1,
            };
            at + needs > raw.len()
        })
        .unwrap_or(raw.len())
}

/// The lines to show below tool call `number`. With `ran`, `output` ends with a line that
/// repeats the exit code and duration. Whenever something is missing, a line says how to see it.
fn preview(output: &str, ran: bool, number: usize, width: usize) -> Vec<String> {
    let text = sanitize(output);
    let mut lines: Vec<&str> = text.trim_end().split('\n').map(str::trim_end).collect();
    if ran {
        lines.pop();
    }
    while lines.last().is_some_and(|l| l.is_empty()) {
        lines.pop();
    }
    let mut shown: Vec<String> = lines.iter().map(|l| clip(l, width)).collect();
    let hint = format!("… /output {number} shows everything");
    if shown.len() > PREVIEW_LINES {
        shown.splice(PREVIEW_ENDS..lines.len() - PREVIEW_ENDS, [hint]);
    } else {
        // The harness marks what it left out with a line such as `…[truncated]…`.
        let truncated = ran && lines.iter().any(|l| l.starts_with("…["));
        let clipped = lines
            .iter()
            .zip(&shown)
            .any(|(line, shown)| line.replace('\t', TAB) != *shown);
        if truncated || clipped {
            shown.push(hint);
        }
    }
    shown
}

/// Cuts `text` to `width` columns, with `…` in place of what is missing.
fn clip(text: &str, width: usize) -> String {
    let text = text.replace('\t', TAB);
    let mut used = 0;
    // Where to cut so that the `…` still fits.
    let mut cut = 0;
    for (at, c) in text.char_indices() {
        if used < width {
            cut = at;
        }
        used += c.width().unwrap_or(0);
        if used > width {
            return format!("{}…", &text[..cut]);
        }
    }
    text
}

/// Whether to format what goes to the terminal on stdout.
pub(crate) fn styled_stdout() -> bool {
    let set = |name| std::env::var_os(name).is_some_and(|v| !v.is_empty());
    let dumb = std::env::var_os("TERM").is_none_or(|t| t.is_empty() || t == "dumb");
    std::io::stdout().is_terminal() && !dumb && !set("NO_COLOR")
}

/// The width of the terminal on stdout, 80 when it cannot be read.
pub(crate) fn terminal_width() -> usize {
    terminal_size().0
}

/// The columns and rows of the terminal on stdout, 80 and 24 when they cannot be read.
pub(crate) fn terminal_size() -> (usize, usize) {
    // SAFETY: TIOCGWINSZ fills a zeroed winsize on a valid fd.
    let mut ws: libc::winsize = unsafe { std::mem::zeroed() };
    let ok = unsafe { libc::ioctl(1, libc::TIOCGWINSZ, &mut ws) } == 0;
    let or = |size: u16, default| {
        if ok && size > 0 {
            usize::from(size)
        } else {
            default
        }
    };
    (or(ws.ws_col, 80), or(ws.ws_row, 24))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lines_go_above_the_prompt_and_the_open_line_into_it() {
        let sink = Sink::default();
        let p = Printer::new(false, Box::new(sink.clone()));
        let above = Arc::new(Above::new(|| {}));
        p.print_above(above.clone());
        p.lock().print("one\n[1] $ cmd");
        assert!(above.has_lines());
        p.note("a note");
        p.queued("> hi");
        assert_eq!(above.take_lines(), "one\na note\n[queued]\n> hi\n");
        assert_eq!(above.open_line(), "[1] $ cmd");
        assert!(!above.has_lines());
        assert!(sink.0.lock().unwrap().is_empty());
        // What is left is printed when the prompt is gone.
        p.print_directly();
        p.lock().print("  (exit 0)\n");
        assert_eq!(*sink.0.lock().unwrap(), b"[1] $ cmd  (exit 0)\n");
    }

    #[derive(Clone, Default)]
    struct Sink(Arc<Mutex<Vec<u8>>>);

    impl Write for Sink {
        fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
            self.0.lock().unwrap().write(buf)
        }
        fn flush(&mut self) -> std::io::Result<()> {
            Ok(())
        }
    }

    fn printer(styled: bool) -> (Printer, impl Fn() -> String) {
        let sink = Sink::default();
        let p = Printer::new(styled, Box::new(sink.clone()));
        (p, move || {
            String::from_utf8(std::mem::take(&mut *sink.0.lock().unwrap())).unwrap()
        })
    }

    fn delta(text: &str) -> AgentEvent {
        AgentEvent::TextDelta {
            turn: 1,
            text: text.into(),
        }
    }

    fn message(text: &str) -> AgentEvent {
        AgentEvent::AssistantMessage {
            turn: 1,
            text: text.into(),
        }
    }

    fn call(command: &str) -> AgentEvent {
        AgentEvent::ToolCall {
            turn: 1,
            call_id: "c".into(),
            tool: "bash".into(),
            command: Some(command.into()),
            arguments: "{}".into(),
        }
    }

    fn result(output: &str, exit_code: Option<i32>, killed: bool) -> AgentEvent {
        AgentEvent::ToolResult {
            turn: 1,
            call_id: "c".into(),
            tool: "bash".into(),
            command: None,
            exit_code,
            killed,
            duration_s: 1.25,
            output: output.into(),
            output_path: Some("/nonexistent".into()),
            error: None,
        }
    }

    #[test]
    fn a_retry_drops_held_text_and_marks_the_break() {
        for styled in [true, false] {
            let (p, out) = printer(styled);
            p.event(delta("shown\n\nheld"));
            p.event(AgentEvent::StreamReset { turn: 1 });
            p.event(delta("again"));
            p.event(AgentEvent::ResponseCompleted { turn: 1 });
            p.event(message("again"));
            p.end_turn();
            assert_eq!(sanitize(&out()), "shown\n\n[retrying]\nagain\n");
            // Without any text there is nothing to separate.
            p.event(AgentEvent::StreamReset { turn: 2 });
            // Text that was only held still gets the line.
            p.event(delta("held"));
            p.event(AgentEvent::StreamReset { turn: 2 });
            assert_eq!(sanitize(&out()), "[retrying]\n");
        }
    }

    #[test]
    fn a_reply_is_printed_once() {
        let (p, out) = printer(false);
        // Streamed before a retry, but not after it.
        p.event(delta("par"));
        p.event(AgentEvent::StreamReset { turn: 1 });
        p.event(message("whole"));
        p.event(call("ls"));
        p.event(result("[exit 0, 1.2s]", Some(0), false));
        p.event(delta("second"));
        p.event(AgentEvent::ResponseCompleted { turn: 2 });
        p.event(message("second"));
        p.event(message("third"));
        p.end_turn();
        assert_eq!(
            out(),
            "[retrying]\nwhole\n[1] $ ls  (exit 0, 1.2s)\nsecond\nthird\n"
        );
    }

    #[test]
    fn the_end_of_a_turn_prints_what_is_held() {
        let (p, out) = printer(true);
        p.event(delta("cut *o"));
        assert_eq!(out(), "");
        p.end_turn();
        assert_eq!(out(), "cut *o\n");
        p.event(call("sleep 9"));
        p.end_turn();
        assert_eq!(sanitize(&out()), "[1] $ sleep 9\n");
        assert!(p.find(None).is_err_and(|e| e.contains("no output")));
    }

    #[test]
    fn tool_calls_show_their_state_and_a_preview() {
        let (p, out) = printer(false);
        p.event(call("cat <<X\n\x1b[2Ja\nX"));
        assert_eq!(out(), "[1] $ cat <<X ↵ a ↵ X");
        p.event(result(
            "a\n\x1b[31mb\x1b[0m\n[exit 1, 1.2s]",
            Some(1),
            false,
        ));
        assert_eq!(out(), "  (exit 1, 1.2s)\n    a\n    b\n");
        p.event(call("seq 9"));
        p.event(result(
            "1\n2\n3\n4\n5\n6\n7\n8\n9\n[killed after 1s timeout]",
            None,
            true,
        ));
        assert_eq!(
            out(),
            "[2] $ seq 9  (timed out, 1.2s)\n    1\n    2\n    … /output 2 shows everything\n    8\n    9\n"
        );
        // Few lines, but not all of the text.
        for (output, shown) in [
            (format!("{}\n[exit 0, 1.2s]", "y".repeat(200)), "y…"),
            ("a\n…[truncated]…\nb\n[exit 0, 1.2s]".to_string(), "b"),
        ] {
            assert_eq!(
                preview(&output, true, 7, 20).last().unwrap(),
                "… /output 7 shows everything"
            );
            assert!(
                preview(&output, true, 7, 20)
                    .iter()
                    .any(|l| l.ends_with(shown))
            );
        }
        assert_eq!(preview("a\tb\n[exit 0, 1.2s]", true, 7, 20), ["a    b"]);
        p.event(call(&"x".repeat(500)));
        p.event(result("[exit -1, 1.2s]", None, false));
        let line = out();
        assert!(line.contains("x…  (killed by a signal, 1.2s)\n"), "{line}");
        assert!(line.chars().count() < 500);
        // The full command is kept for `/output`.
        assert_eq!(p.find(Some("3")).unwrap().0.len(), 502);
    }

    #[test]
    fn a_failed_report_counts_against_its_own_session_only() {
        let (p, out) = printer(false);
        let printer = Arc::new(p);
        let open = |works: bool| SessionPrinter {
            printer: printer.clone(),
            set_aside: SetAsidePrinter::new(move |_: &str| {
                works
                    .then_some(())
                    .ok_or_else(|| std::io::Error::other("closed"))
            }),
        };
        let report = AgentEvent::Recovery {
            turn: 1,
            action: REPLACED_EDIT,
            message: "saved".into(),
        };
        let (failing, working) = (open(false), open(true));
        failing.event(call("ls"));
        failing.event(report.clone());
        working.event(report);
        assert!(!failing.delivered());
        assert!(working.delivered());
        // The report does not go on the open line of a tool call.
        assert_eq!(out(), "[1] $ ls\n");
    }

    #[test]
    fn an_image_left_out_of_a_message_is_reported() {
        let (p, _) = printer(false);
        let above = Arc::new(Above::new(|| {}));
        p.print_above(above.clone());
        let session = SessionPrinter::new(Arc::new(p));
        session.event(call("ls"));
        session.event(AgentEvent::Recovery {
            turn: 1,
            action: IMAGE_NOT_STORED,
            message: "a\x1b[2J.png is not sent".into(),
        });
        let lines = above.take_lines();
        assert!(lines.starts_with("[1] $ ls\nbarehand: a"), "{lines:?}");
        assert!(
            lines.ends_with(".png is not sent\n") && !lines.contains('\x1b'),
            "{lines:?}"
        );
    }

    #[test]
    fn unknown_call_numbers_are_errors() {
        let (p, _) = printer(false);
        assert_eq!(p.find(None).err().unwrap(), "no tool call has run yet");
        p.event(call("a"));
        p.event(result("[exit 0, 1.2s]", Some(0), false));
        assert!(p.find(None).is_ok() && p.find(Some("1")).is_ok());
        let err = |arg| p.find(Some(arg)).err().unwrap();
        assert_eq!(err("2"), "no tool call 2; the only one is 1");
        assert_eq!(err("x"), "usage: /output [number of a tool call]");
        p.event(call("b"));
        assert_eq!(err("0"), "no tool call 0; they go from 1 to 2");
    }

    #[test]
    fn during_a_turn_only_finished_calls_have_an_output() {
        let (p, out) = printer(false);
        let err = |arg| p.find_finished(arg).err().unwrap();
        assert_eq!(err(None), "no tool call has run yet");
        p.event(call("a"));
        let running = "tool call 1 is still running; /output 1 works when it has finished";
        assert_eq!(err(None), running);
        // A note ends the line of the call, but not the call.
        p.lock().end_line();
        assert_eq!(err(Some("1")), running);
        let mut ended = result("not run\x1b[2J", None, false);
        if let AgentEvent::ToolResult { output_path, .. } = &mut ended {
            *output_path = None;
        }
        p.event(ended);
        p.event(call("b"));
        assert!(err(Some("2")).starts_with("tool call 2 is still running"));
        assert_eq!(err(Some("3")), "no tool call 3; they go from 1 to 2");
        assert_eq!(err(Some("x")), "usage: /output [number of a tool call]");
        out();
        p.show_end(None);
        assert_eq!(out(), "$ a\nnot run\n(killed by a signal, 1.2s)\n");
        p.end_turn();
        assert_eq!(err(Some("2")), "tool call 2 has no output");
    }

    #[test]
    fn the_end_of_an_output_is_limited() {
        let end = |text: &[u8]| end_of(std::io::Cursor::new(text), text.len() as u64).unwrap();
        assert_eq!(end(b""), ("\n".into(), false));
        assert_eq!(end(b"$ a\nb"), ("$ a\nb\n".into(), false));
        let lines = |from: usize| (from..=300).map(|n| format!("{n}\n")).collect::<String>();
        assert_eq!(end(lines(101).as_bytes()), (lines(101), false));
        assert_eq!(end(lines(100).as_bytes()), (lines(101), true));
        // A carriage return is a new line too.
        let progress = lines(1).replace('\n', "\r");
        assert_eq!(end(progress.as_bytes()), (lines(101), true));
        // One long line, cut in a character.
        let (text, cut) = end("日本".repeat(END_BYTES).as_bytes());
        assert!(cut && text.len() <= END_BYTES + 8, "{}", text.len());
        assert!(text.starts_with('…') && !text.contains('\u{fffd}'));
        // Bytes that are not text become longer.
        let (text, cut) = end(&vec![0xff; END_BYTES]);
        assert!(cut && text.len() <= END_BYTES + 8, "{}", text.len());
    }

    #[test]
    fn the_end_of_an_output_has_no_rest_of_a_control_sequence() {
        let link = "\x1b]8;;file:///home/u/src/main.rs\x1b\\";
        let long = format!("\x1b]0;{}\x07", "t".repeat(20 * END_BYTES));
        for sequence in ["\x1b[1;31m", link, &long] {
            // The cut is at each byte of the sequence.
            for inside in (0..=sequence.len()).step_by(sequence.len().div_ceil(50)) {
                let after = "x".repeat(END_BYTES.saturating_sub(inside));
                let text = format!("{}{sequence}{after}", "a".repeat(1000));
                let body = std::io::Cursor::new(&text);
                let (end, _) = end_of(body, text.len() as u64).unwrap();
                let end = end.trim_start_matches(['…', 'a']);
                assert!(end.trim_end().chars().all(|c| c == 'x'), "at {inside}");
            }
        }
    }

    #[test]
    fn only_a_cut_line_is_marked_as_one() {
        let end = |text: &str| end_of(std::io::Cursor::new(text), text.len() as u64).unwrap();
        let line = format!("{}\n", "x".repeat(END_BYTES / 4 - 1));
        assert_eq!(end(&line.repeat(5)), (line.repeat(4), true));
        let (text, cut) = end(&format!("{}y\n", line.repeat(5)));
        assert!(cut && text.starts_with("…x"));
        // Bytes that are not text become longer, so that something has to go after decoding.
        for (before, mark) in [("aa\n", ""), ("aaa", "…")] {
            let line = "b".repeat(END_BYTES - 3_001);
            let raw = [before.as_bytes(), line.as_bytes(), &[0xff; 1000], b"\n"].concat();
            assert!(raw.len() < END_BYTES);
            let len = raw.len() as u64;
            let expected = format!("{mark}{line}{}\n", "\u{fffd}".repeat(1000));
            let end = end_of(std::io::Cursor::new(raw), len).unwrap();
            assert_eq!(end, (expected, true));
        }
    }

    /// Such bytes become three times as long, and more than [`MAX_HELD`] together.
    #[test]
    fn bytes_that_are_not_text_do_not_hide_a_cut_control_sequence() {
        let mut text = vec![0xff; 400_000];
        text.extend(b"\x1b[31m");
        // The cut is after `ESC[`.
        text.extend("x".repeat(END_BYTES - "31m".len()).bytes());
        let len = text.len() as u64;
        let (end, cut) = end_of(std::io::Cursor::new(text), len).unwrap();
        assert!(cut);
        assert_eq!(end, format!("…{}\n", "x".repeat(END_BYTES - 3)));
    }

    #[test]
    fn whole_chars_leaves_out_a_cut_character() {
        for (raw, len) in [
            (&b"abc"[..], 3),
            (b"", 0),
            ("aé".as_bytes(), 3),
            (&"aé".as_bytes()[..2], 1),
            (&"a日".as_bytes()[..3], 1),
            (&"a😀".as_bytes()[..4], 1),
            // Stray bytes are not waited for.
            (b"a\x80\x80\x80", 4),
        ] {
            assert_eq!(whole_chars(raw), len, "{raw:?}");
        }
    }

    #[tokio::test]
    async fn show_joins_chunks_of_a_long_line() {
        let link = "\x1b]8;;file:///home/u/src/main.rs\x1b\\main.rs\x1b]8;;\x1b\\";
        // A sequence longer than a chunk.
        let long = format!("a\x1b]8;;{}\x1b\\b", "x".repeat(3 * SHOW_CHUNK));
        shows_whole(&long).await;
        // Without newlines, with them, and with a hyperlink in both.
        for unit in [
            "日本\x1b[31mé😀x",
            "日本\x1b[31mé\r\n😀x",
            link,
            &format!("{link}\n"),
        ] {
            // So that every byte of the unit falls on a chunk border once.
            for shift in 0..unit.len() {
                let text = "x".repeat(shift) + &unit.repeat(2 * SHOW_CHUNK / unit.len());
                shows_whole(&text).await;
            }
        }
    }

    async fn shows_whole(text: &str) {
        let file = tempfile::NamedTempFile::new().unwrap();
        std::fs::write(file.path(), text).unwrap();
        let (p, out) = printer(false);
        p.event(call("a"));
        let mut ev = result("[exit 0, 1.2s]", Some(0), false);
        if let AgentEvent::ToolResult { output_path, .. } = &mut ev {
            *output_path = Some(file.path().to_string_lossy().into_owned());
        }
        p.event(ev);
        out();
        let _serial = crate::agent::SIGNAL_TESTS.lock().await;
        let mut signals = Signals::new().unwrap();
        assert_eq!(p.show(None, &mut signals).await, Shown::Done);
        let expected = format!("{}\n(exit 0, 1.2s)\n", sanitize(text));
        // With a newline of its own only when the text lacks one.
        let expected = expected.replace("\n\n(exit", "\n(exit");
        assert!(out() == expected, "a chunk border garbled the text");
    }

    #[test]
    fn clip_counts_columns() {
        assert_eq!(clip("abcde", 5), "abcde");
        assert_eq!(clip("abcdef", 5), "abcd…");
        assert_eq!(clip("日本語", 6), "日本語");
        assert_eq!(clip("日本語", 5), "日本…");
        assert_eq!(clip("日本語", 4), "日…");
        assert_eq!(clip("\tx", 5), "    x");
    }
}
