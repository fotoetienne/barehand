//! What the interactive loop prints while a turn runs: the reply, one line and a short preview
//! per tool call, and the full output for `/output`. Compiled only with the `cli` feature.

use std::fs::File;
use std::io::{IsTerminal, Read, Write};
use std::sync::{Mutex, MutexGuard, PoisonError};

use unicode_width::UnicodeWidthChar;

use crate::cli::Signals;
use crate::events::AgentEvent;
use crate::markdown::{BOLD, DIM, Markdown, RED, RESET, sanitize};

/// Output of up to this many lines is shown whole.
const PREVIEW_LINES: usize = 5;
/// How many lines of longer output are shown from its start, and from its end.
const PREVIEW_ENDS: usize = 2;
const PREVIEW_INDENT: &str = "    ";

/// Columns kept free after a command for its exit code and duration.
const RESULT_WIDTH: usize = 26;

/// About how much `/output` reads and prints between looks at the signals.
const SHOW_CHUNK: usize = 64 * 1024;

/// Prints the events of a turn. Nothing printed is ever taken back.
pub(crate) struct Printer {
    styled: bool,
    state: Mutex<State>,
}

struct State {
    out: Box<dyn Write + Send>,
    reply: Markdown,
    /// The current response sent text in pieces, so its full text is not printed again.
    streamed: bool,
    /// The line of a running tool call still lacks its result.
    line_open: bool,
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
    /// `SIGTERM` arrived.
    Terminate,
}

impl Printer {
    /// Prints to stdout: formatted on a terminal unless `NO_COLOR` is set, else plain text.
    pub(crate) fn stdout() -> Self {
        let set = |name| std::env::var_os(name).is_some_and(|v| !v.is_empty());
        let dumb = std::env::var_os("TERM").is_none_or(|t| t.is_empty() || t == "dumb");
        let styled = std::io::stdout().is_terminal() && !dumb && !set("NO_COLOR");
        Self::new(styled, Box::new(std::io::stdout()))
    }

    fn new(styled: bool, out: Box<dyn Write + Send>) -> Self {
        Self {
            styled,
            state: Mutex::new(State {
                out,
                reply: Markdown::new(styled),
                streamed: false,
                line_open: false,
                calls: Vec::new(),
            }),
        }
    }

    fn lock(&self) -> MutexGuard<'_, State> {
        self.state.lock().unwrap_or_else(PoisonError::into_inner)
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
    }

    pub(crate) fn event(&self, event: AgentEvent) {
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
                let ending = match exit_code {
                    _ if error.is_some() => "failed".to_string(),
                    _ if killed => "timed out".to_string(),
                    Some(code) => format!("exit {code}"),
                    None => "killed by a signal".to_string(),
                };
                let summary = format!("{ending}, {duration_s:.1}s");
                let style = if exit_code == Some(0) { DIM } else { RED };
                let result = self.style(style, &format!("({summary})"));
                st.print(&format!("  {result}\n"));
                st.line_open = false;
                let number = st.calls.len();
                for line in preview(&output, output_path.is_some(), number) {
                    let line = clip(&line, terminal_width().saturating_sub(5).max(20));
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
            // An event counts as delivered once it was passed here, and this one is not
            // repeated later.
            AgentEvent::Recovery {
                action: "undo_switch",
                message,
                ..
            } => {
                st.end_line();
                eprintln!("barehand: {}", sanitize(&message));
            }
            _ => {}
        }
    }

    /// Prints the full output of call `arg`, or of the last one. A signal stops it.
    pub(crate) async fn show(&self, arg: Option<&str>, signals: &mut Signals) -> Shown {
        let (command, result) = match self.find(arg) {
            Ok(found) => found,
            Err(e) => {
                eprintln!("barehand: {e}");
                return Shown::Done;
            }
        };
        let mut body: Box<dyn Read> = match &result.source {
            Source::Text(text) => {
                self.lock().print(&format!("{command}\n"));
                Box::new(std::io::Cursor::new(text.clone()))
            }
            // The file starts with the command.
            Source::File(path) => {
                // A background process may still write to it, so only what is there now.
                match File::open(path).and_then(|f| Ok((f.metadata()?.len(), f))) {
                    Ok((len, file)) => Box::new(file.take(len)),
                    Err(e) => {
                        eprintln!("barehand: cannot read {path}: {e}");
                        return Shown::Done;
                    }
                }
            }
        };
        let mut raw = Vec::new();
        let mut line_ended = true;
        let mut more = true;
        while more {
            tokio::select! {
                biased;
                _ = signals.int.recv() => return Shown::Done,
                _ = signals.term.recv() => return Shown::Terminate,
                () = tokio::task::yield_now() => {}
            }
            let start = raw.len();
            let mut limited = (&mut body).take(SHOW_CHUNK as u64);
            if let Err(e) = limited.read_to_end(&mut raw) {
                eprintln!("barehand: cannot read the output: {e}");
                more = false;
            }
            more &= raw.len() > start;
            // What follows may belong to the end of this chunk.
            let rest = raw.split_off(if more { complete(&raw) } else { raw.len() });
            let mut chunk = sanitize(&String::from_utf8_lossy(&raw));
            raw = rest;
            line_ended = chunk.chars().last().map_or(line_ended, |c| c == '\n');
            if !more && !line_ended {
                chunk.push('\n');
            }
            if !self.lock().print(&chunk) {
                return Shown::Done;
            }
        }
        let summary = self.style(DIM, &format!("({})", result.summary));
        self.lock().print(&format!("{summary}\n"));
        Shown::Done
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

impl State {
    /// Returns whether it worked.
    fn print(&mut self, text: &str) -> bool {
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

/// How much of `raw` can be printed before the bytes after it are known: not a character, a
/// control sequence, or a `\r\n` that may be cut in the middle.
fn complete(raw: &[u8]) -> usize {
    let tail = raw.len().saturating_sub(64);
    if let Some(at) = raw[tail..].iter().rposition(|b| matches!(b, 0x1b | b'\r')) {
        return tail + at;
    }
    // The start of the last character, when it needs more bytes than there are.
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
/// repeats the exit code and duration.
fn preview(output: &str, ran: bool, number: usize) -> Vec<String> {
    let text = sanitize(output);
    let mut lines: Vec<&str> = text.trim_end().split('\n').map(str::trim_end).collect();
    if ran {
        lines.pop();
    }
    while lines.last().is_some_and(|l| l.is_empty()) {
        lines.pop();
    }
    let mut shown: Vec<String> = lines.iter().map(ToString::to_string).collect();
    if shown.len() > PREVIEW_LINES {
        let hint = format!("… /output {number} shows everything");
        shown.splice(PREVIEW_ENDS..lines.len() - PREVIEW_ENDS, [hint]);
    }
    shown
}

/// Cuts `text` to `width` columns, with `…` in place of what is missing.
fn clip(text: &str, width: usize) -> String {
    let text = text.replace('\t', "    ");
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

/// The width of the terminal on stdout, 80 when it cannot be read.
fn terminal_width() -> usize {
    // SAFETY: TIOCGWINSZ fills a zeroed winsize on a valid fd.
    let mut ws: libc::winsize = unsafe { std::mem::zeroed() };
    let ok = unsafe { libc::ioctl(1, libc::TIOCGWINSZ, &mut ws) } == 0;
    if ok && ws.ws_col > 0 {
        usize::from(ws.ws_col)
    } else {
        80
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Arc;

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
        p.event(call(&"x".repeat(500)));
        p.event(result("[exit -1, 1.2s]", None, false));
        let line = out();
        assert!(line.contains("x…  (killed by a signal, 1.2s)\n"), "{line}");
        assert!(line.chars().count() < 500);
        // The full command is kept for `/output`.
        assert_eq!(p.find(Some("3")).unwrap().0.len(), 502);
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
    fn a_chunk_ends_before_anything_cut_in_the_middle() {
        for (raw, len) in [
            (&b"abc"[..], 3),
            (b"", 0),
            (b"ab\r", 2),
            (b"ab\x1b[3", 2),
            ("aé".as_bytes(), 3),
            (&"aé".as_bytes()[..2], 1),
            (&"a日".as_bytes()[..3], 1),
            (&"a😀".as_bytes()[..4], 1),
            // Stray bytes are not waited for.
            (b"a\x80\x80\x80", 4),
        ] {
            assert_eq!(complete(raw), len, "{raw:?}");
        }
    }

    #[tokio::test]
    async fn show_joins_chunks_of_a_long_line() {
        // Characters, sequences, and line ends all fall on chunk borders somewhere.
        let unit = "日本\x1b[31mé\r\n😀x";
        let text = unit.repeat(20_000);
        let file = tempfile::NamedTempFile::new().unwrap();
        std::fs::write(file.path(), &text).unwrap();
        let (p, out) = printer(false);
        p.event(call("a"));
        let mut ev = result("[exit 0, 1.2s]", Some(0), false);
        if let AgentEvent::ToolResult { output_path, .. } = &mut ev {
            *output_path = Some(file.path().to_string_lossy().into_owned());
        }
        p.event(ev);
        out();
        let mut signals = Signals::new().unwrap();
        assert_eq!(p.show(None, &mut signals).await, Shown::Done);
        let expected = format!("{}\n(exit 0, 1.2s)\n", sanitize(&text));
        assert!(out() == expected);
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
