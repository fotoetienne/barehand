//! What the user types in the interactive loop: a multiline editor with persistent history on
//! a terminal, plain lines otherwise. Compiled only with the `cli` feature.
//!
//! The terminal is in raw mode only while the editor is on the screen: while [`Input::read`]
//! waits, and during a turn ([`TypeAhead`]). `Ctrl-C` then sends the `SIGINT` that the terminal
//! would send. Afterwards, it keeps the keys for the next prompt ([`Input::hold_keys`]), or is in its
//! normal mode while a command, its output, or a turn without the editor has the terminal.

use std::borrow::Cow;
use std::io::{BufRead, IsTerminal, Read as _, Write};
use std::os::unix::fs::{OpenOptionsExt, PermissionsExt};
use std::os::unix::process::ExitStatusExt;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicPtr, Ordering};
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};
use std::time::Duration;

use crossterm::event::{self, Event};
use nu_ansi_term::Style;
use reedline::{
    Color, Completer, EditCommand, EditMode, Emacs, FileBackedHistory, Highlighter, History,
    HistoryItem, KeyCode, KeyModifiers, Prompt, PromptEditMode, PromptHistorySearch, Reedline,
    ReedlineEvent, ReedlineMenu, ReedlineRawEvent, Signal, StyledText, Suggestion,
    ValidationResult, Validator, default_emacs_keybindings, kitty_protocol_available,
};
use tokio::sync::mpsc::{UnboundedReceiver, UnboundedSender};
use tokio::sync::oneshot;
use tokio_util::sync::CancellationToken;
use unicode_segmentation::UnicodeSegmentation;
use unicode_width::UnicodeWidthStr;

use crate::activity::{Activity, Label};
use crate::agent::Agent;
use crate::attach;
use crate::cli::{Sig, Signals};
use crate::complete::{self, Completion, CompletionList};
use crate::events::{try_eprint, try_eprintln};
use crate::login_shell;
use crate::lookup;
use crate::markdown::{BOLD, DIM, RESET, sanitize};
use crate::output::{Above, Printer, styled_stdout, terminal_size, terminal_width};
use crate::picker::{Picker, Row, Step};

/// In front of the first line of a message.
const MARKER: &str = "> ";
/// In front of its other lines.
const INDENT: &str = "  ";
const MARKER_STYLE: &str = "\x1b[1;32m";

/// Prompts kept in the history file.
const HISTORY_LIMIT: usize = 10_000;

/// How long to wait for another process that is using the history file.
const HISTORY_LOCK: Duration = Duration::from_secs(1);

/// How long the loop waits for a message to reach the history file.
const HISTORY_SAVE: Duration = Duration::from_secs(2);

/// How long an interrupted editor may take to give the terminal back. It looks for the
/// interruption every 100 ms, but a terminal that does not answer its queries holds it up for
/// 2 s each.
const EDITOR_STOP: Duration = Duration::from_secs(5);

/// How long a signal that this process sent to itself may take to arrive.
const LATE_SIGNAL: Duration = Duration::from_millis(100);

/// How long a program that has the terminal may take to end when the session does.
const PROGRAM_STOP: Duration = Duration::from_secs(1);

/// How often the list of sessions looks whether it is to stop, or the terminal has another size.
const PICKER_POLL: Duration = Duration::from_millis(100);

/// How often to look whether the terminal is gone. The editor does not notice it, and `SIGHUP`
/// may be ignored or come late.
const HANGUP_CHECK: Duration = Duration::from_secs(1);

/// How waiting for input ended.
pub(crate) enum Read {
    Text(String),
    /// End of input, or `Ctrl-D` on an empty prompt.
    Eof,
    /// `Ctrl-C` or `SIGINT`: what was typed is gone.
    Interrupted,
    /// `SIGTERM` or `SIGHUP`.
    Terminate(Sig),
}

/// What the user entered while a turn runs.
pub(crate) enum Typed {
    Text {
        text: String,
        /// The turn had been cancelled before.
        after_cancel: bool,
    },
    /// `Ctrl-D` on an empty prompt.
    Eof,
}

/// How prompts look, so that they are easy to find in the scrollback.
#[derive(Clone, Copy)]
struct Look {
    /// A person at a terminal reads the prompts. If not, there are no separators.
    terminal: bool,
    styled: bool,
}

impl Look {
    fn detect() -> Self {
        let terminal = std::io::stdin().is_terminal()
            && std::io::stdout().is_terminal()
            && std::io::stderr().is_terminal();
        Self {
            terminal,
            styled: terminal && styled_stdout(),
        }
    }

    fn style(self, style: &str, text: &str) -> String {
        if self.styled {
            format!("{style}{text}{RESET}")
        } else {
            text.to_string()
        }
    }

    fn marker(self) -> String {
        self.style(MARKER_STYLE, MARKER)
    }

    /// The line between the output of a turn and the next prompt. One column stays free, because
    /// some terminals wrap a line that fills the last one.
    fn separator(self, width: usize) -> String {
        let dash = if self.styled { "─" } else { "-" };
        self.style(DIM, &dash.repeat(width.saturating_sub(1).max(1)))
    }

    /// Prints the separator for the current width of the terminal, on stderr like the prompt.
    fn print_separator(self) {
        if self.terminal {
            // Not `eprintln`, which panics when the terminal is gone.
            let _ = writeln!(std::io::stderr(), "{}", self.separator(terminal_width()));
        }
    }

    /// Prints a submitted message again if it filled the screen. The editor then showed only its
    /// end, over whatever was there, the separator included.
    fn reprint_tall(self, text: &str) {
        if self.terminal && fills_screen(text) {
            let mut err = std::io::stderr();
            // The whole screen belongs to the message, so it can be cleared.
            let _ = write!(err, "\x1b[H\x1b[J");
            self.print_separator();
            let _ = writeln!(err, "{}", self.message(text));
        }
    }

    /// A message as the editor would have left it on the screen.
    fn message(self, text: &str) -> String {
        let text = sanitize(text);
        let lines: Vec<String> = text.split('\n').map(|l| self.style(BOLD, l)).collect();
        format!("{}{}", self.marker(), lines.join(&format!("\n{INDENT}")))
    }
}

/// Whether a message fills the screen, so that the editor draws over everything else on it.
fn fills_screen(text: &str) -> bool {
    let (columns, rows) = terminal_size();
    editor_rows(text, columns) >= rows
}

/// The rows `reedline` counts for a message on a terminal with this many columns.
pub(crate) fn editor_rows(text: &str, columns: usize) -> usize {
    text.split('\n')
        .map(|line| {
            let width = INDENT.width() + mask_controls(line).width();
            width.div_ceil(columns).max(1)
        })
        .sum()
}

/// The rows a terminal with this many columns needs for a line. Unlike `reedline`, which only
/// divides the width, this knows that a wide character is not split at the edge. What is drawn as
/// one character, such as an emoji of several code points, counts as one.
fn wrapped_rows(line: &str, columns: usize) -> usize {
    let (mut rows, mut used) = (1, 0);
    for width in line.graphemes(true).map(UnicodeWidthStr::width) {
        if used + width > columns {
            rows += 1;
            used = 0;
        }
        used += width;
    }
    rows
}

pub(crate) struct Input {
    source: Source,
    /// Stdin is a terminal, or was one at the start.
    from_terminal: bool,
    look: Look,
    /// Something was printed since the last separator, other than empty or abandoned prompts.
    separate: bool,
    /// While the terminal keeps the keys between prompts. See [`Input::hold_keys`].
    held: Option<TerminalGuard>,
}

/// Where input comes from.
enum Source {
    Lines(UnboundedReceiver<String>),
    Editor(Box<Editor>),
}

impl Input {
    /// The editor reads keys from stdin and draws on stderr. It is not used when stdout is not a
    /// terminal.
    pub(crate) fn new(home: &Path) -> Self {
        let look = Look::detect();
        let dumb = std::env::var_os("TERM").is_none_or(|t| t.is_empty() || t == "dumb");
        let from_terminal = std::io::stdin().is_terminal();
        let terminal = from_terminal && std::io::stdout().is_terminal();
        let source = if dumb || !terminal || stdin_cannot_be_polled() {
            Source::Lines(spawn_text_reader())
        } else {
            Source::Editor(Box::new(Editor {
                history: home.join("history"),
                history_on: false,
                look,
                separator: Arc::default(),
                unsaved: Vec::new(),
                message: None,
                draft: String::new(),
                answer: None,
                control: Arc::default(),
            }))
        };
        Self {
            source,
            from_terminal,
            look,
            separate: true,
            held: None,
        }
    }

    /// Has the terminal keep what is typed for the next prompt once the editor or the list closes,
    /// until [`Input::release_keys`]. In its normal mode it would act on some keys
    /// itself: Linux drops `Ctrl-D`, and `Enter` would only start a new line in the next prompt.
    fn hold_keys(&mut self) -> std::io::Result<()> {
        if self.held.is_none() {
            self.held = Some(TerminalGuard::new()?);
        }
        *lock_hold() = true;
        Ok(())
    }

    /// Puts the terminal in its normal mode until the next prompt, for what uses the terminal or
    /// prints a lot. The user then sees what they type, and can suspend it.
    pub(crate) fn release_keys(&mut self) {
        if self.held.is_some() {
            release_keys();
            self.held = None;
        }
    }

    /// Drops what was typed for the next prompt. Comes after a `Ctrl-C` between prompts, which also
    /// abandons what was typed before it.
    pub(crate) fn drop_keys(&self) {
        if matches!(self.source, Source::Editor(_)) {
            drop_keys();
        }
    }

    /// Turns the history file on or off, for the messages read from now on.
    pub(crate) fn set_history(&mut self, on: bool) {
        if let Source::Editor(e) = &mut self.source
            && e.history_on != on
        {
            e.history_on = on;
            e.message = None;
        }
    }

    /// Has `Tab` complete what `agent` can use, in the messages read from now on.
    pub(crate) fn set_completion(&mut self, agent: &Agent) {
        if let Source::Editor(e) = &mut self.source {
            let completion = Completion::new(agent);
            let current = e.control.completion.completion.lock();
            *current.unwrap_or_else(PoisonError::into_inner) = Some(completion);
        }
    }

    /// What sets the label at the right end of the prompt, which only the editor has.
    pub(crate) fn control(&self) -> Option<Arc<Control>> {
        match &self.source {
            Source::Lines(_) => None,
            Source::Editor(e) => Some(e.control.clone()),
        }
    }

    /// Puts the editor on the screen while a turn runs, below everything `printer` prints. `None`
    /// if there is no editor, if it draws elsewhere because stderr is not the terminal on stdout, or if
    /// this process is in the background, where using the terminal would stop it.
    /// [`Input::end_type_ahead`] comes after it.
    ///
    /// The label of the prompt is that of `activity`, which can change it at any time.
    pub(crate) fn type_ahead(
        &mut self,
        printer: &Printer,
        activity: Arc<Activity>,
    ) -> Option<TypeAhead> {
        let usable = self.look.terminal && same_terminal() && in_foreground() && !hung_up();
        if usable && matches!(self.source, Source::Editor(_)) {
            // If it fails, so does the editor.
            let _ = self.hold_keys();
        }
        let ahead = match &mut self.source {
            Source::Editor(e) if usable => e.type_ahead(printer, activity).ok(),
            _ => None,
        };
        if ahead.is_none() {
            self.release_keys();
        }
        ahead
    }

    /// Takes the editor off the screen. The draft stays for the next prompt. Returns what the user
    /// entered that [`TypeAhead::next`] did not return, and `stopped`, which says how the turn was
    /// stopped, with the signals that came meanwhile.
    pub(crate) async fn end_type_ahead(
        &mut self,
        mut ahead: TypeAhead,
        printer: &Printer,
        signals: &mut Signals,
        mut stopped: Option<Sig>,
    ) -> (Vec<Typed>, Option<Sig>) {
        // As in `drive_turn`: a second signal ends the process at once.
        let caught = |stopped: &mut Option<Sig>, sig: Sig| {
            if stopped.is_some() && sig != Sig::Hup {
                exit_now(sig.exit_code());
            }
            if !stopped.is_some_and(Sig::ends_session) {
                *stopped = Some(sig);
            }
        };
        let control = ahead.control.clone();
        control.stop();
        // Until the editor has stopped, nothing else can use the terminal, however long that
        // takes. Only a session that ends does not wait for it.
        let deadline = tokio::time::sleep(EDITOR_STOP);
        tokio::pin!(deadline);
        let mut hangup_check = tokio::time::interval(HANGUP_CHECK);
        let mut editor = None;
        // `draft` is there if the editor has failed before.
        while ahead.draft.is_none() {
            let ending = stopped.is_some_and(Sig::ends_session);
            tokio::select! {
                biased;
                done = &mut ahead.editor => {
                    match done.unwrap_or_else(|_| Err(Failed::panicked())) {
                        Ok(done) => editor = Some(done),
                        Err(failed) => ahead.draft = Some(failed.report(printer)),
                    }
                    break;
                }
                sig = signals.next() => {
                    caught(&mut stopped, sig);
                    if !ending {
                        deadline.as_mut().reset(tokio::time::Instant::now() + EDITOR_STOP);
                    }
                }
                () = &mut deadline, if ending => {
                    restore_terminal();
                    break;
                }
                // The editor never stops then, and there is no terminal to give back.
                _ = hangup_check.tick() => if hung_up() {
                    break;
                },
            }
        }
        // The signal of a `Ctrl-C` in the last moment belongs to the turn too. At the prompt it
        // would clear the draft.
        if control.late_interrupt.swap(false, Ordering::SeqCst) {
            let end = tokio::time::Instant::now() + LATE_SIGNAL;
            while let Ok(sig) = tokio::time::timeout_at(end, signals.next()).await {
                caught(&mut stopped, sig);
            }
        }
        printer.print_directly();
        if let Source::Editor(e) = &mut self.source {
            // If it is lost, the next prompt builds another one, with the same draft.
            e.message = editor;
            e.draft = ahead.draft.take().unwrap_or_default();
            if let Some(text) = control.take_returned().filter(|_| !e.has_draft()) {
                e.draft = text;
            }
        }
        let typed = std::iter::from_fn(|| ahead.typed.try_recv().ok()).collect();
        (typed, stopped)
    }

    /// A message as the prompt shows it.
    pub(crate) fn look(&self) -> impl Fn(&str) -> String + use<> {
        let look = self.look;
        move |text| look.message(text)
    }

    /// Puts `text` into the next prompt, unless there is a draft. Returns whether an editor is
    /// there to do that.
    pub(crate) fn draft(&mut self, text: &str) -> bool {
        let Source::Editor(e) = &mut self.source else {
            return false;
        };
        if !e.has_draft() {
            e.draft = text.to_string();
        }
        true
    }

    /// Returns the text of a message that was not sent: to the next prompt, or by printing it if
    /// there is no editor.
    pub(crate) fn give_back(&mut self, text: &str) {
        if !self.draft(text) {
            try_eprintln!("barehand: not sent, enter it again: {}", sanitize(text));
        }
    }

    /// Adds a message that [`Input::message`] did not read to the history.
    pub(crate) async fn remember(&mut self, text: &str) {
        let Source::Editor(e) = &mut self.source else {
            return;
        };
        if text.trim().is_empty() {
            return;
        }
        if e.history_on {
            let (tx, rx) = oneshot::channel();
            let (path, owned) = (e.history.clone(), text.to_string());
            // On a thread, so a file held by another process cannot block the loop.
            std::thread::spawn(move || {
                let saved = append_history(&path, &owned);
                if let Err(err) = &saved {
                    warn_history(&path, err);
                }
                let _ = tx.send(saved.is_ok());
            });
            if matches!(tokio::time::timeout(HISTORY_SAVE, rx).await, Ok(Ok(true))) {
                return;
            }
        }
        // Not in the file, so hand it to the editor when it next reads.
        e.unsaved.push(text.to_string());
    }

    /// Shows a message that [`Input::message`] did not read. `initial`: it comes from the command
    /// line, so it is not on the screen yet.
    pub(crate) fn echo(&mut self, text: &str, initial: bool) {
        if self.look.terminal {
            if self.separate {
                self.look.print_separator();
            }
            try_eprintln!("{}", self.look.message(text));
            self.separate = true;
        } else {
            try_eprint!("{MARKER}");
            if initial {
                try_eprintln!("{text}");
            }
        }
    }

    /// Something was printed since the last prompt, so the next one needs a separator.
    pub(crate) fn printed(&mut self) {
        self.separate = true;
    }

    /// Reads the next message.
    pub(crate) async fn message(&mut self, signals: &mut Signals) -> Read {
        let read = self.read(&self.look.marker(), true, signals).await;
        // Nothing answers an empty message or an abandoned draft.
        self.separate = match (&read, &self.source) {
            (Read::Text(text), _) => !text.trim().is_empty(),
            (_, Source::Editor(e)) => e.separator.lost.load(Ordering::Relaxed),
            _ => false,
        };
        read
    }

    /// Whether [`Input::pick`] can be used: only where the editor is.
    pub(crate) fn can_pick(&self) -> bool {
        matches!(self.source, Source::Editor(_)) && in_foreground() && !hung_up()
    }

    /// Lets the user pick one of `rows`, on a screen of its own.
    pub(crate) async fn pick(&mut self, rows: Vec<Row>, signals: &mut Signals) -> Picked {
        let failed = |e: std::io::Error| {
            try_eprintln!("barehand: the list of sessions failed ({e})");
            Picked::Failed
        };
        let guard = self.hold_keys().and_then(|()| TerminalGuard::new());
        let _guard = match guard {
            Ok(guard) => guard,
            Err(e) => return failed(e),
        };
        let mut picker = Picker::new(rows, self.look.styled);
        let stop = Arc::new(AtomicBool::new(false));
        let (tx, mut rx) = oneshot::channel();
        let stopped = stop.clone();
        // As in [`Editor::read`].
        std::thread::spawn(move || {
            let _ = tx.send(pick_with(&mut picker, &stopped));
        });
        let stop = || stop.store(true, Ordering::SeqCst);
        let (done, caught) = match wait_for_thread(&mut rx, signals, stop).await {
            Waited::Over(done, caught) => (done, caught),
            Waited::HungUp => {
                stop();
                return Picked::Nothing;
            }
        };
        if done.is_none() {
            // The thread may still end later.
            release_keys();
            restore_terminal();
        }
        match (caught, done) {
            (Some(sig), _) if sig.ends_session() => Picked::Terminate(sig),
            (_, None) => failed(std::io::Error::other("the terminal does not respond")),
            (Some(_), _) => Picked::Nothing,
            // The thread panicked; unwinding restored the terminal.
            (None, Some(Err(_))) => failed(std::io::Error::other("it stopped unexpectedly")),
            (None, Some(Ok(Err(e)))) => failed(e),
            (None, Some(Ok(Ok(Some(row))))) => Picked::Row(row),
            (None, Some(Ok(Ok(None)))) => Picked::Nothing,
        }
    }

    /// Runs `program`, which can use the terminal like this process until it ends, and gives the
    /// terminal back as it was. Without the editor, `program` gets no input: another thread reads
    /// that.
    ///
    /// `Ctrl-C` is the business of `program`. The other signals end it too.
    pub(crate) async fn run_program(
        &mut self,
        mut program: tokio::process::Command,
        signals: &mut Signals,
    ) -> std::io::Result<Ended> {
        self.release_keys();
        let guard = if self.can_pick() {
            Some(TerminalGuard::new()?)
        } else {
            program.stdin(std::process::Stdio::null());
            None
        };
        let mut child = program.spawn()?;
        let mut caught = None;
        let status = loop {
            tokio::select! {
                biased;
                status = child.wait() => break status?,
                sig = signals.next() => if sig.ends_session() {
                    caught = Some(sig);
                    break end_program(&mut child).await?;
                },
            }
        };
        let code = status.code();
        // The `Ctrl-C` that ended it must not abandon the next prompt, however often it was pressed.
        if status.signal() == Some(libc::SIGINT) || code == Some(128 + libc::SIGINT) {
            let end = tokio::time::Instant::now() + LATE_SIGNAL;
            while let Ok(sig) = tokio::time::timeout_at(end, signals.next()).await {
                if sig.ends_session() {
                    caught.get_or_insert(sig);
                }
            }
        }
        if guard.is_some() {
            // A shell reports a signal that ended its child as a code above 128.
            take_back_terminal(code.is_none_or(|code| code > 128));
        }
        Ok(caught.map_or(Ended::Exited(status), Ended::Terminate))
    }

    /// Reads the answer to `question`, which stays out of the history. In the editor, what was typed
    /// before the question was on the screen does not answer it, and is dropped.
    pub(crate) async fn answer(&mut self, question: &str, signals: &mut Signals) -> Read {
        self.separate = true;
        self.read(question, false, signals).await
    }

    async fn read(&mut self, prompt: &str, message: bool, signals: &mut Signals) -> Read {
        let mut separate = message && self.separate;
        if matches!(self.source, Source::Editor(_)) {
            // If it fails, so does the editor, which reports it.
            let _ = self.hold_keys();
        }
        if let Source::Editor(e) = &mut self.source {
            let result = e.read(prompt, message, separate, signals).await;
            if matches!(result, Ok(Read::Eof) | Err(_)) {
                self.release_keys();
            }
            match result {
                Ok(read) => {
                    if matches!(read, Read::Eof) {
                        // As with a pipe, every later read finds the end again.
                        self.source = Source::Lines(tokio::sync::mpsc::unbounded_channel().1);
                    }
                    return read;
                }
                Err(err) => {
                    try_eprintln!(
                        "barehand: the prompt editor failed ({err}); reading plain lines"
                    );
                    if !message {
                        // Typed before the question that is printed below.
                        // SAFETY: tcflush has no preconditions.
                        unsafe { libc::tcflush(0, libc::TCIFLUSH) };
                    }
                    self.source = Source::Lines(spawn_text_reader());
                    separate = message;
                }
            }
        }
        let Source::Lines(lines) = &mut self.source else {
            unreachable!("a failed editor was just replaced");
        };
        if separate {
            self.look.print_separator();
        }
        try_eprint!("{prompt}");
        let _ = std::io::stderr().flush();
        let read = tokio::select! {
            // Whoever ends this process may close its input at the same time.
            biased;
            sig = signals.next() => match sig {
                Sig::Int => Read::Interrupted,
                Sig::Term | Sig::Hup => return Read::Terminate(sig),
            },
            line = lines.recv() => match line {
                Some(line) => Read::Text(line),
                // A pipe whose writer is done looks the same.
                None if self.from_terminal && hung_up() => return read_hung_up(signals),
                None => Read::Eof,
            },
        };
        if !matches!(read, Read::Text(_)) {
            try_eprintln!();
        }
        read
    }
}

impl Drop for Input {
    fn drop(&mut self) {
        // They are only for the editor.
        lookup::stop_all();
        self.release_keys();
    }
}

/// Whether stdin was opened as `/dev/tty` where that device cannot be watched for input. The
/// macOS event queue refuses it, and `crossterm` then waits forever.
fn stdin_cannot_be_polled() -> bool {
    use std::os::unix::fs::MetadataExt;
    if !cfg!(target_os = "macos") {
        return false;
    }
    // SAFETY: fstat fills a zeroed stat.
    let mut stdin: libc::stat = unsafe { std::mem::zeroed() };
    let ok = unsafe { libc::fstat(0, &mut stdin) } == 0;
    ok && std::fs::metadata("/dev/tty").is_ok_and(|tty| tty.rdev() as libc::dev_t == stdin.st_rdev)
}

/// `POLLIN` if there is something to read on stdin, and `POLLHUP` if its other end is gone.
fn stdin_events() -> libc::c_short {
    let mut fd = libc::pollfd {
        fd: 0,
        // macOS reports a hangup only along with an event that was asked for.
        events: libc::POLLIN,
        revents: 0,
    };
    // SAFETY: one valid pollfd, and no waiting.
    if unsafe { libc::poll(&mut fd, 1, 0) } > 0 {
        fd.revents
    } else {
        0
    }
}

/// Whether the terminal on stdin is gone. The editor would never notice.
fn hung_up() -> bool {
    if stdin_events() & libc::POLLHUP != 0 {
        return true;
    }
    // macOS revokes the terminal when the shell that owned it exits. `poll` then reports
    // `POLLNVAL`, but it does so for a live `/dev/tty` too.
    // SAFETY: tcgetattr fills a zeroed termios.
    unsafe {
        let mut mode: libc::termios = std::mem::zeroed();
        libc::tcgetattr(0, &mut mode) != 0
    }
}

/// What reading from a terminal that is gone comes to. The kernel sends `SIGHUP` to the shell,
/// and this process may get it a moment later, or never, so it is not waited for.
fn read_hung_up(signals: &Signals) -> Read {
    if signals.handles_hangup() {
        Read::Terminate(Sig::Hup)
    } else {
        Read::Eof
    }
}

/// Whether stdout and stderr are the same terminal.
fn same_terminal() -> bool {
    // SAFETY: fstat fills a zeroed stat.
    let device = |fd| unsafe {
        let mut stat: libc::stat = std::mem::zeroed();
        (libc::fstat(fd, &mut stat) == 0).then_some(stat.st_rdev)
    };
    device(1).is_some() && device(1) == device(2)
}

/// Sends the `SIGINT` that `Ctrl-C` causes on a terminal in its normal mode: to the process group in
/// the foreground. A terminal that is not the controlling one has none, and the group may have
/// others in it, so only this process gets it then.
fn interrupt() {
    // SAFETY: none of the calls has preconditions.
    unsafe {
        let own_group = libc::tcgetpgrp(0) == libc::getpgrp();
        libc::kill(if own_group { 0 } else { libc::getpid() }, libc::SIGINT);
    }
}

/// Whether this process may change the terminal. From the background, that would stop it.
/// Async-signal-safe.
fn in_foreground() -> bool {
    // SAFETY: neither call has preconditions.
    let (foreground, own) = unsafe { (libc::tcgetpgrp(0), libc::getpgrp()) };
    // -1: stdin is not the controlling terminal, so there is no job control to respect.
    foreground == -1 || foreground == own
}

/// Lines from stdin without their line ending, read on a thread so the loop can keep watching
/// signals. The channel closes at EOF, or when `parse` returns `None`.
pub(crate) fn spawn_stdin_reader<T: Send + 'static>(
    parse: impl Fn(Vec<u8>) -> Option<T> + Send + 'static,
) -> UnboundedReceiver<T> {
    let (tx, rx) = tokio::sync::mpsc::unbounded_channel();
    std::thread::spawn(move || {
        let mut stdin = std::io::stdin().lock();
        loop {
            let mut line = Vec::new();
            match stdin.read_until(b'\n', &mut line) {
                Ok(0) | Err(_) => break,
                Ok(_) => {
                    while matches!(line.last(), Some(b'\n' | b'\r')) {
                        line.pop();
                    }
                    if parse(line).is_none_or(|l| tx.send(l).is_err()) {
                        break;
                    }
                }
            }
        }
    });
    rx
}

/// [`spawn_stdin_reader`] for text. Ends at a line that is not UTF-8.
fn spawn_text_reader() -> UnboundedReceiver<String> {
    spawn_stdin_reader(|line| String::from_utf8(line).ok())
}

// ----- editor -----

pub(crate) struct Editor {
    history: PathBuf,
    history_on: bool,
    look: Look,
    separator: Arc<Separator>,
    /// Messages to recall that are not in the history file.
    unsaved: Vec<String>,
    /// Built on first use, because that asks the terminal what it supports. `None` as well
    /// while a thread is reading with it.
    message: Option<Reedline>,
    /// The draft of an editor that failed, for the next one.
    draft: String,
    /// A second editor for questions, so answers never mix with messages.
    answer: Option<Reedline>,
    control: Arc<Control>,
}

/// Shared with the thread that reads with the editor.
#[derive(Default)]
pub(crate) struct Control {
    /// Makes `reedline` return, which clears it.
    wake: Arc<AtomicBool>,
    /// The thread is to end. Otherwise it only draws the prompt again after a wake-up.
    stopping: AtomicBool,
    /// Shown at the right end of the line with the prompt for a message, except during a turn.
    label: Mutex<Label>,
    /// Has the label during a turn.
    activity: Mutex<Option<Arc<Activity>>>,
    drawn_label: Mutex<DrawnLabel>,
    /// The next draw of the prompt is the last one of a message, which stays on the screen.
    entered: AtomicBool,
    /// The user searches the history. Waking `reedline` would end that.
    searching: AtomicBool,
    /// The prompt for a message is on the screen, and no message was entered yet.
    waiting: AtomicBool,
    /// A turn runs, which `Ctrl-C` interrupts.
    in_turn: AtomicBool,
    /// Wake `reedline` when the search is over.
    wake_later: AtomicBool,
    /// `Ctrl-C` was pressed during this turn. Its signal may arrive later than what was entered
    /// after it.
    interrupted: AtomicBool,
    /// `Ctrl-C` was pressed while the editor was to stop.
    late_interrupt: AtomicBool,
    /// Cancelled along with the turn, by whatever signal.
    cancel: Mutex<CancellationToken>,
    /// Text of a message that was not sent, for when the prompt is empty.
    returned: Mutex<Option<String>>,
    completion: Arc<complete::Shared>,
}

impl Control {
    fn take_returned(&self) -> Option<String> {
        let mut returned = self.returned.lock();
        returned
            .as_mut()
            .map_or_else(|e| e.get_mut().take(), |r| r.take())
    }

    fn stop(&self) {
        // In this order, so that the thread knows why it was woken.
        self.stopping.store(true, Ordering::SeqCst);
        self.wake.store(true, Ordering::SeqCst);
    }

    fn is_stopping(&self) -> bool {
        self.stopping.load(Ordering::SeqCst)
    }

    fn reset(&self) {
        self.stopping.store(false, Ordering::SeqCst);
        self.searching.store(false, Ordering::SeqCst);
        self.waiting.store(false, Ordering::SeqCst);
        self.in_turn.store(false, Ordering::SeqCst);
        self.entered.store(false, Ordering::SeqCst);
        self.wake_later.store(false, Ordering::SeqCst);
        self.wake.store(false, Ordering::SeqCst);
        self.close_list();
    }

    /// The list of completions is not drawn any more. Returns whether it was on the screen.
    fn close_list(&self) -> bool {
        self.completion.open.swap(false, Ordering::SeqCst)
    }

    fn start_turn(&self, cancel: CancellationToken) {
        *self.cancel.lock().unwrap_or_else(PoisonError::into_inner) = cancel;
        self.interrupted.store(false, Ordering::SeqCst);
    }

    /// Whether the turn was cancelled, or is about to be.
    fn is_cancelled(&self) -> bool {
        let cancel = self.cancel.lock().unwrap_or_else(PoisonError::into_inner);
        self.interrupted.load(Ordering::SeqCst) || cancel.is_cancelled()
    }

    /// Wakes `reedline`, but only after a search.
    fn wake_gently(&self) {
        // In this order, so that a search that ends meanwhile cannot miss it.
        self.wake_later.store(true, Ordering::SeqCst);
        if !self.searching.load(Ordering::SeqCst) {
            self.wake.store(true, Ordering::SeqCst);
        }
    }

    fn set_searching(&self, on: bool) {
        self.searching.store(on, Ordering::SeqCst);
        if !on && self.wake_later.swap(false, Ordering::SeqCst) {
            self.wake.store(true, Ordering::SeqCst);
        }
    }

    /// Whether the editor waits for the user, with no keys left that it did not read yet.
    pub(crate) fn is_waiting(&self) -> bool {
        self.waiting.load(Ordering::SeqCst) && stdin_events() & libc::POLLIN == 0
    }

    /// What the label is now.
    fn current_label(&self) -> Label {
        if self.in_turn.load(Ordering::SeqCst) {
            let activity = self.activity.lock().unwrap_or_else(PoisonError::into_inner);
            if let Some(activity) = &*activity {
                return activity.label();
            }
        }
        let label = self.label.lock();
        label.unwrap_or_else(PoisonError::into_inner).clone()
    }

    fn drawn_label(&self) -> MutexGuard<'_, DrawnLabel> {
        self.drawn_label
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
    }

    /// During a turn, brings the label on the screen up to date, and touches nothing else there.
    /// Only for the thread with the editor, while that waits for keys: the terminal has one place to
    /// save the cursor, which `reedline` uses too.
    fn redraw_label(&self) {
        if !self.in_turn.load(Ordering::SeqCst) || self.is_stopping() {
            return;
        }
        // Another process may have stopped this one, and the shell has the terminal now.
        if !in_foreground() {
            return;
        }
        let update = self
            .drawn_label()
            .update(&self.current_label(), terminal_size());
        if let Some(update) = update {
            write_stdout(update.as_bytes());
        }
    }

    /// Changes the label between turns, also while the user types. During a history search it shows
    /// with the next key.
    pub(crate) fn set_label(&self, new: Label) {
        let mut label = self.label.lock().unwrap_or_else(PoisonError::into_inner);
        if *label != new {
            *label = new;
            if !self.searching.load(Ordering::SeqCst) {
                self.wake.store(true, Ordering::SeqCst);
            }
        }
    }
}

/// Where the label is on the screen, for [`Control::redraw_label`].
#[derive(Default)]
struct DrawnLabel {
    /// From the highlighter, which is called before each draw of the draft. The draw that follows
    /// takes it, so one without the draft, as in a history search, has none.
    next: Option<DraftShape>,
    /// `None` if the last draw had no draft, or one for which the row of the label is not certain.
    draft: Option<DraftShape>,
    /// The label on the screen. Empty if it was hidden.
    text: String,
}

/// How a draft is laid out on the screen.
struct DraftShape {
    /// The columns and rows of the terminal.
    size: (usize, usize),
    /// How many rows it takes, wrapped ones included.
    rows: usize,
    /// How many rows the cursor is below the one with the marker.
    cursor_row: usize,
    /// The columns that the marker and the first line take.
    first_line: usize,
    /// `reedline` counts fewer rows than the terminal needs, because a wide character is not split at
    /// the edge. What it draws behind the cursor can then scroll the screen after it has saved where
    /// the cursor is, which ends up in another row of the draft.
    may_scroll: bool,
}

impl DraftShape {
    fn new(text: &str, cursor: usize, size: (usize, usize)) -> Self {
        let first_line = text.split('\n').next().unwrap_or_default();
        let rows = rows_with("", text, size.0);
        Self {
            size,
            rows,
            may_scroll: cursor < text.len() && rows != editor_rows(text, size.0),
            cursor_row: rows_with("", &text[..cursor], size.0) - 1,
            first_line: MARKER.width() + mask_controls(first_line).width(),
        }
    }

    /// What `label` says next to this draft, with a column between them: `sleep 5` and `61k` must not
    /// become `sleep 561k`. `reedline` would hide all of it if a part had no room.
    fn fit(&self, label: &Label) -> String {
        label.fit(self.size.0.saturating_sub(self.first_line + 1))
    }
}

impl DrawnLabel {
    /// A draft of this shape is about to be drawn. What was known before is over also if a prompt
    /// without a label follows, as [`Blank`].
    fn draws(&mut self, draft: DraftShape) {
        *self = Self {
            next: Some(draft),
            ..Self::default()
        };
    }

    /// The prompt is drawn with `label`, and with `above` over the line with the marker. Returns
    /// what the label says then.
    fn drawn(&mut self, label: &Label, above: &str) -> String {
        // The width of a history search is not known yet. `reedline` hides what has no room there.
        let text = match &self.next {
            Some(draft) => draft.fit(label),
            None => label.fit(usize::MAX),
        };
        self.draft = self.next.take().filter(|draft| {
            let columns = draft.size.0;
            let rows = rows_with(above, "", columns);
            // If `reedline` counts fewer, such as for the line of a tool call that wraps, it draws
            // its label in a row above the one with the marker.
            let counted: usize = sanitize(&format!("{above}{MARKER}"))
                .split('\n')
                .map(|line| line.width().div_ceil(columns).max(1))
                .sum();
            rows == counted && rows - 1 + draft.rows < draft.size.1 && !draft.may_scroll
        });
        self.text.clear();
        if self.draft.is_some() {
            self.text.push_str(&text);
        }
        text
    }

    /// What puts `label` in the place of the one on the screen, and the cursor back to where it is.
    /// `None` if there is nothing to do, or it is not known where the label is: the next draw of the
    /// prompt corrects it then.
    fn update(&mut self, label: &Label, size: (usize, usize)) -> Option<String> {
        let draft = self.draft.as_ref().filter(|draft| draft.size == size)?;
        // Hidden like in a draw of the prompt, rather than left there with a time that stands still.
        let label = draft.fit(label);
        if label == self.text {
            return None;
        }
        let width = label.width().max(self.text.width());
        let up = match draft.cursor_row {
            0 => String::new(),
            n => format!("\x1b[{n}A"),
        };
        let column = size.0 - width + 1;
        // Spaces take the place of what is left of a longer label.
        let blank = " ".repeat(width - label.width());
        let update = format!("\x1b7{up}\x1b[{column}G{blank}{label}\x1b8");
        self.text = label;
        Some(update)
    }
}

/// Redraws the label while a turn runs. It is no completer: `reedline` asks one on each pass of its
/// loop, about every 100 ms, whether matches are on their way, and that is the only thing it calls
/// there without a price. After a call of `with_idle_callback`, it asks the terminal where the cursor
/// is before it shows the next key, and a break signal draws the whole prompt again.
struct LabelTick(Arc<Control>);

impl Completer for LabelTick {
    /// [`CompletionList`] finds the matches itself.
    fn complete(&mut self, _: &str, _: usize) -> Vec<Suggestion> {
        Vec::new()
    }

    fn has_pending(&mut self) -> bool {
        self.0.redraw_label();
        false
    }
}

/// Notes that a message was entered. `reedline` asks its validator right before it draws a message
/// for the last time, and not when `Enter` only takes a match of a history search. A transient prompt would do too,
/// but `reedline` would also use it in place of [`Blank`].
struct NotesEnter(Arc<Control>);

impl Validator for NotesEnter {
    fn validate(&self, _: &str) -> ValidationResult {
        self.0.entered.store(true, Ordering::SeqCst);
        ValidationResult::Complete
    }
}

/// The separator in front of a message. It is a part of the prompt, so that `reedline` draws it
/// again whenever it redraws the prompt.
#[derive(Default)]
struct Separator {
    shown: AtomicBool,
    /// The editor may have drawn over an earlier separator, and the last prompt has none.
    lost: AtomicBool,
}

impl Editor {
    /// Whether the next prompt already has text.
    fn has_draft(&self) -> bool {
        let editor = self.message.as_ref();
        !self.draft.is_empty() || editor.is_some_and(|e| !e.current_buffer_contents().is_empty())
    }

    /// With `separate`, a separator goes in front of the prompt.
    async fn read(
        &mut self,
        prompt: &str,
        message: bool,
        separate: bool,
        signals: &mut Signals,
    ) -> std::io::Result<Read> {
        let slot = if message {
            &mut self.message
        } else {
            &mut self.answer
        };
        let editor = slot.take();
        let history = (message && self.history_on).then(|| self.history.clone());
        let (unsaved, draft) = if message {
            (
                std::mem::take(&mut self.unsaved),
                std::mem::take(&mut self.draft),
            )
        } else {
            Default::default()
        };
        let control = self.control.clone();
        control.reset();
        let look = self.look;
        self.separator.shown.store(separate, Ordering::Relaxed);
        self.separator.lost.store(false, Ordering::Relaxed);
        let separator = (message && look.terminal).then(|| self.separator.clone());
        let prompt = IndentedPrompt {
            marker: prompt.to_string(),
            look,
            separator: separator.clone(),
            label: message.then(|| control.clone()),
            above: None,
            drawn: Mutex::default(),
            drop_keys: AtomicBool::new(!message),
        };
        let _guard = TerminalGuard::new()?;
        let (tx, mut rx) = oneshot::channel();
        // Not `spawn_blocking`: the runtime would wait for a thread that is stuck at exit.
        std::thread::spawn(move || {
            let history = history.as_deref();
            let limit = if message { HISTORY_LIMIT } else { 0 };
            let look = Look {
                styled: message && look.styled,
                ..look
            };
            let mut editor = editor.unwrap_or_else(|| {
                let mut editor = build_editor(history, limit, look, separator, control.clone());
                if message {
                    editor = with_completion(editor, look, &control);
                }
                editor
            });
            add_unsaved(&mut editor, unsaved);
            add_draft(&mut editor, draft);
            if message {
                // The draft from during a turn.
                prompt.make_room(editor.current_buffer_contents());
            }
            let read = read_with(&mut editor, history, &prompt, &control);
            if let (true, Ok(Read::Text(text))) = (message, &read) {
                look.reprint_tall(text);
            }
            let _ = tx.send((editor, read));
        });

        let control = &self.control;
        let (done, caught) = match wait_for_thread(&mut rx, signals, || control.stop()).await {
            Waited::Over(done, caught) => (done, caught),
            Waited::HungUp => return Ok(read_hung_up(signals)),
        };
        let result = match done {
            Some(Ok((editor, read))) => {
                *slot = Some(editor);
                read
            }
            // The thread panicked; unwinding restored the terminal.
            Some(Err(_)) => Err(std::io::Error::other("it stopped unexpectedly")),
            None => {
                restore_terminal();
                Err(std::io::Error::other("the terminal does not respond"))
            }
        };
        match caught {
            Some(Sig::Int) => result.map(|_| {
                // The prompt itself takes `Ctrl-C` as a key, so this one came before it.
                drop_keys();
                Read::Interrupted
            }),
            Some(sig) => Ok(Read::Terminate(sig)),
            None => result,
        }
    }

    /// See [`Input::type_ahead`].
    fn type_ahead(
        &mut self,
        printer: &Printer,
        activity: Arc<Activity>,
    ) -> std::io::Result<TypeAhead> {
        let guard = TerminalGuard::new()?;
        let control = self.control.clone();
        *control
            .activity
            .lock()
            .unwrap_or_else(PoisonError::into_inner) = Some(activity);
        control.reset();
        control.late_interrupt.store(false, Ordering::SeqCst);
        control.start_turn(CancellationToken::new());
        control.in_turn.store(true, Ordering::SeqCst);
        // There is always output above the prompt.
        self.separator.shown.store(true, Ordering::Relaxed);
        let look = self.look;
        let separator = look.terminal.then(|| self.separator.clone());
        let waker = control.clone();
        let above = Arc::new(Above::new(move || waker.wake_gently()));
        printer.print_above(above.clone());
        let prompt = IndentedPrompt {
            marker: look.marker(),
            look,
            separator: separator.clone(),
            label: Some(control.clone()),
            above: Some(above.clone()),
            drawn: Mutex::default(),
            drop_keys: AtomicBool::new(false),
        };
        let editor = self.message.take();
        let history = self.history_on.then(|| self.history.clone());
        let unsaved = std::mem::take(&mut self.unsaved);
        let draft = std::mem::take(&mut self.draft);
        let (typed_tx, typed) = tokio::sync::mpsc::unbounded_channel();
        let (done, stopped) = oneshot::channel();
        let shared = control.clone();
        std::thread::spawn(move || {
            let history = history.as_deref();
            let mut editor = editor.unwrap_or_else(|| {
                let control = shared.clone();
                let editor = build_editor(history, HISTORY_LIMIT, look, separator, control);
                with_completion(editor, look, &shared)
            });
            add_unsaved(&mut editor, unsaved);
            add_draft(&mut editor, draft);
            // This is sent before `typed_tx` is dropped, so it is there when `typed` closes.
            let _ = done.send(read_ahead(
                editor, history, &prompt, &shared, &above, &typed_tx,
            ));
        });
        Ok(TypeAhead {
            control,
            typed,
            editor: stopped,
            draft: None,
            _guard: guard,
        })
    }
}

/// How [`wait_for_thread`] ended.
enum Waited<T> {
    /// What the thread sent, or `None` if it does not stop, and the signal that came meanwhile.
    Over(Option<Result<T, oneshot::error::RecvError>>, Option<Sig>),
    /// The terminal is gone, and no signal had come.
    HungUp,
}

/// Waits for what a thread that has the terminal sends to `rx`. A signal has it stopped with `stop`,
/// and it still has to give the terminal back then.
async fn wait_for_thread<T>(
    rx: &mut oneshot::Receiver<T>,
    signals: &mut Signals,
    stop: impl Fn(),
) -> Waited<T> {
    let mut caught: Option<Sig> = None;
    let deadline = tokio::time::sleep(Duration::MAX);
    tokio::pin!(deadline);
    let mut hangup_check = tokio::time::interval(HANGUP_CHECK);
    loop {
        let sig = tokio::select! {
            done = &mut *rx => return Waited::Over(Some(done), caught),
            sig = signals.next() => sig,
            () = &mut deadline => return Waited::Over(None, caught),
            _ = hangup_check.tick() => {
                if !hung_up() {
                    continue;
                }
                if caught.is_none() {
                    return Waited::HungUp;
                }
                return Waited::Over(None, caught);
            }
        };
        if caught.is_none() {
            deadline
                .as_mut()
                .reset(tokio::time::Instant::now() + EDITOR_STOP);
        }
        if !caught.is_some_and(Sig::ends_session) {
            caught = Some(sig);
        }
        stop();
        if hung_up() {
            // The thread never stops then, and there is no terminal to give back.
            return Waited::Over(None, caught);
        }
    }
}

// ----- picker -----

/// How [`Input::pick`] ended.
pub(crate) enum Picked {
    Row(usize),
    /// The user went back, or the terminal is gone, which the next prompt notices.
    Nothing,
    /// `SIGTERM` or `SIGHUP`.
    Terminate(Sig),
    /// It failed, which was printed.
    Failed,
}

/// How [`Input::run_program`] ended.
pub(crate) enum Ended {
    Exited(std::process::ExitStatus),
    /// `SIGTERM` or `SIGHUP`.
    Terminate(Sig),
}

/// Has `child` end, and kills it if it does not soon.
async fn end_program(
    child: &mut tokio::process::Child,
) -> std::io::Result<std::process::ExitStatus> {
    if let Some(pid) = child.id() {
        // SAFETY: the child was not waited for, so the pid is still its own.
        unsafe { libc::kill(pid as libc::pid_t, libc::SIGTERM) };
    }
    if let Ok(status) = tokio::time::timeout(PROGRAM_STOP, child.wait()).await {
        return status;
    }
    child.start_kill()?;
    child.wait().await
}

/// Puts back the terminal settings from before a program had the terminal. If it `crashed`, also
/// undoes what it may have changed with control sequences.
fn take_back_terminal(crashed: bool) {
    if !in_foreground() {
        return;
    }
    if crashed {
        write_stdout(MOUSE_OFF);
        OTHER_SCREEN.store(true, Ordering::SeqCst);
        restore_terminal();
        OTHER_SCREEN.store(false, Ordering::SeqCst);
        return;
    }
    // SAFETY: as in `save_normal_mode`.
    if let Some(normal) = unsafe { NORMAL_MODE.load(Ordering::Acquire).as_ref() } {
        // SAFETY: `normal` is a valid termios.
        unsafe { libc::tcsetattr(0, libc::TCSANOW, normal) };
    }
}

/// Shows `picker` on the current thread until the user is done or `stop` is set. The terminal is as
/// it was before afterwards.
fn pick_with(picker: &mut Picker, stop: &AtomicBool) -> std::io::Result<Option<usize>> {
    let stopping = || stop.load(Ordering::SeqCst);
    while !stopping() {
        match pick_until_suspended(picker, stopping)? {
            Step::Open(row) => return Ok(Some(row)),
            Step::Suspend => {
                suspend(stopping, || {});
                if !stopping() {
                    // The shell may have changed them meanwhile.
                    save_normal_mode()?;
                }
            }
            Step::Stay | Step::Cancel => break,
        }
    }
    Ok(None)
}

/// [`pick_with`] until a key ends the list or suspends it.
fn pick_until_suspended(picker: &mut Picker, stopping: impl Fn() -> bool) -> std::io::Result<Step> {
    let _raw = RawMode::enter(false)?;
    let _screen = OtherScreen::enter();
    let mut drawn = None;
    while !stopping() {
        let size = terminal_size();
        if drawn != Some(size) {
            write_stdout(picker.draw(size.0, size.1).as_bytes());
            drawn = Some(size);
        }
        if !event::poll(PICKER_POLL)? {
            continue;
        }
        match event::read()? {
            Event::Key(key) => match picker.key(key) {
                Step::Stay => {}
                step => return Ok(step),
            },
            Event::Paste(text) => picker.insert(&text),
            _ => {}
        }
        drawn = None;
    }
    Ok(Step::Cancel)
}

/// The editor while a turn runs.
pub(crate) struct TypeAhead {
    control: Arc<Control>,
    typed: UnboundedReceiver<Typed>,
    /// Gets the editor back once it has stopped.
    editor: oneshot::Receiver<Result<Reedline, Failed>>,
    /// What was being typed when the editor failed. Then nothing more comes from `editor`.
    draft: Option<String>,
    _guard: TerminalGuard,
}

impl TypeAhead {
    /// What the user enters next, or `None` once the editor has failed. Cancel-safe.
    pub(crate) async fn next(&mut self) -> Option<Typed> {
        self.typed.recv().await
    }

    /// Called when [`TypeAhead::next`] has returned `None`. Tells the user, keeps the draft for the
    /// next prompt, and has `printer` print without the editor.
    pub(crate) fn give_up(&mut self, printer: &Printer) {
        if self.draft.is_none() {
            let failed = match self.editor.try_recv() {
                Ok(Err(failed)) => failed,
                _ => Failed::panicked(),
            };
            self.draft = Some(failed.report(printer));
        }
        printer.print_directly();
        // The rest of the turn runs without the editor.
        release_keys();
    }

    /// Puts the text of a message that was not sent back into the prompt, once that is empty and
    /// something is printed.
    pub(crate) fn give_back(&self, text: String) {
        let returned = self.control.returned.lock();
        let mut returned = returned.unwrap_or_else(PoisonError::into_inner);
        *returned = Some(match returned.take() {
            Some(earlier) => format!("{earlier}\n{text}"),
            None => text,
        });
    }

    /// Called before each turn, with what cancels it.
    pub(crate) fn start_turn(&self, cancel: CancellationToken) {
        self.control.start_turn(cancel);
    }
}

impl Drop for TypeAhead {
    /// A panic would end the process while the editor has the terminal.
    fn drop(&mut self) {
        if std::thread::panicking() && RAW.load(Ordering::SeqCst) {
            restore_terminal();
        }
    }
}

/// Why the editor stopped during a turn, and what was being typed.
struct Failed {
    error: std::io::Error,
    draft: String,
}

impl Failed {
    fn new(error: std::io::Error, draft: &str) -> Self {
        Self {
            error,
            draft: draft.to_string(),
        }
    }

    /// Unwinding restored the terminal, but the draft is gone.
    fn panicked() -> Self {
        Self::new(std::io::Error::other("it stopped unexpectedly"), "")
    }

    /// Tells the user and returns the draft.
    fn report(self, printer: &Printer) -> String {
        printer.note(&format!(
            "barehand: the prompt editor failed ({}); it is back after the turn",
            self.error
        ));
        self.draft
    }
}

fn add_draft(editor: &mut Reedline, draft: String) {
    if !draft.is_empty() {
        editor.run_edit_commands(&[EditCommand::InsertString(draft)]);
    }
}

fn add_unsaved(editor: &mut Reedline, unsaved: Vec<String>) {
    for text in unsaved {
        let _ = editor
            .history_mut()
            .save(HistoryItem::from_command_line(text));
    }
}

/// Without this, `Tab` does nothing.
fn with_completion(editor: Reedline, look: Look, control: &Control) -> Reedline {
    let list = CompletionList::new(control.completion.clone(), look.marker());
    editor
        .with_menu(ReedlineMenu::EngineCompleter(Box::new(list)))
        // Has the menu asked for a completion when it is activated.
        .with_partial_completions(true)
}

fn build_editor(
    history: Option<&Path>,
    limit: usize,
    look: Look,
    separator: Option<Arc<Separator>>,
    control: Arc<Control>,
) -> Reedline {
    detect_keyboard_protocol();
    let wake = control.wake.clone();
    let mut keys = default_emacs_keybindings();
    // `Shift+Enter` and `Alt+Enter` are bound to this by default.
    keys.add_binding(
        KeyModifiers::CONTROL,
        KeyCode::Char('j'),
        ReedlineEvent::Edit(vec![EditCommand::InsertNewline]),
    );
    // Raw mode takes `Ctrl-Z` away from the shell's job control.
    keys.add_binding(
        KeyModifiers::CONTROL,
        KeyCode::Char('z'),
        ReedlineEvent::ExecuteHostCommand(String::new()),
    );
    keys.add_binding(
        KeyModifiers::CONTROL,
        KeyCode::Char('v'),
        ReedlineEvent::ExecuteHostCommand(PASTE.to_string()),
    );
    keys.add_binding(
        KeyModifiers::NONE,
        KeyCode::Tab,
        ReedlineEvent::Menu(CompletionList::NAME.to_string()),
    );
    let on_disk = history.and_then(|path| {
        open_history(path)
            .inspect_err(|e| warn_history(path, e))
            .ok()
    });
    let history = on_disk
        .unwrap_or_else(|| FileBackedHistory::new(limit).expect("the limit is below usize::MAX"));
    Reedline::create()
        .with_history(Box::new(history))
        .with_edit_mode(Box::new(Keys {
            emacs: Emacs::new(keys),
            separator: separator.clone(),
            control: control.clone(),
            after_tab: false,
        }))
        .with_break_signal(wake)
        .with_highlighter(Box::new(BoldText {
            separator,
            control: control.clone(),
        }))
        .with_validator(Box::new(NotesEnter(control.clone())))
        .with_completer(Box::new(LabelTick(control)))
        // Without colors, `reedline` removes what the highlighter adds.
        .with_ansi_colors(look.styled)
        // The default background can be as light as the text.
        .with_visual_selection_style(Style::new().bold().reverse())
}

/// Reads one prompt on the current thread. The terminal is not in raw mode afterwards.
fn read_with(
    editor: &mut Reedline,
    history: Option<&Path>,
    prompt: &IndentedPrompt,
    control: &Control,
) -> std::io::Result<Read> {
    // Picks up what other sessions added.
    sync_history(editor, history);
    let mut raw = RawMode::for_editor()?;
    loop {
        let signal = editor.read_line(prompt)?;
        if matches!(signal, Signal::ExternalBreak(_)) && !control.is_stopping() {
            // The draft is still there, and the prompt is drawn over the old one.
            continue;
        }
        drop(raw);
        return Ok(match signal {
            Signal::Success(text) => {
                control.waiting.store(false, Ordering::SeqCst);
                // Now rather than on drop: the process may end without unwinding.
                sync_history(editor, history);
                Read::Text(text)
            }
            Signal::CtrlD => Read::Eof,
            Signal::HostCommand(notice) if !notice.is_empty() => {
                write_stdout(b"\n");
                try_eprintln!("{notice}");
                prompt.show_separator();
                raw = RawMode::for_editor()?;
                continue;
            }
            Signal::HostCommand(_) => {
                write_stdout(b"\n");
                suspend(|| control.is_stopping(), || {});
                if !control.is_stopping() {
                    // The shell may have changed them meanwhile.
                    save_normal_mode()?;
                    prompt.show_separator();
                    raw = RawMode::for_editor()?;
                    continue;
                }
                editor.run_edit_commands(&[EditCommand::Clear]);
                Read::Interrupted
            }
            Signal::ExternalBreak(_) => {
                // The next prompt can take the place of this one.
                if let Some(separator) = &prompt.separator {
                    separator.lost.store(true, Ordering::Relaxed);
                }
                editor.run_edit_commands(&[EditCommand::Clear]);
                if control.close_list() {
                    write_stdout(CLEAR_BELOW);
                }
                write_stdout(b"\n");
                Read::Interrupted
            }
            // `CtrlC`; the enum is open. During a history search the draft is still there.
            _ => {
                editor.run_edit_commands(&[EditCommand::Clear]);
                Read::Interrupted
            }
        });
    }
}

/// Reads prompts on the current thread while a turn runs, and prints what is in `above`, until
/// [`Control::stop`]. Returns the editor with the draft, and nothing of the prompt is left on the
/// screen.
fn read_ahead(
    mut editor: Reedline,
    history: Option<&Path>,
    prompt: &IndentedPrompt,
    control: &Control,
    above: &Above,
    typed: &UnboundedSender<Typed>,
) -> Result<Reedline, Failed> {
    let failed = |e, editor: &Reedline| Failed::new(e, editor.current_buffer_contents());
    let mut raw = RawMode::for_editor().map_err(|e| failed(e, &editor))?;
    prompt.make_room(editor.current_buffer_contents());
    loop {
        if editor.current_buffer_contents().is_empty()
            && let Some(text) = control.take_returned()
        {
            prompt.make_room(&text);
            add_draft(&mut editor, text);
        }
        let signal = editor.read_line(prompt);
        match signal.map_err(|e| failed(e, &editor))? {
            // The line of a tool call changed. The prompt is drawn over the old one.
            Signal::ExternalBreak(_) if !control.is_stopping() && !above.has_lines() => {}
            Signal::ExternalBreak(_) => {
                editor = take_down(editor, prompt, control)?;
                write_stdout(above.take_lines().replace('\n', "\r\n").as_bytes());
                if control.is_stopping() {
                    return Ok(editor);
                }
                prompt.make_room(editor.current_buffer_contents());
            }
            Signal::Success(text) => {
                // The cursor is on the line below the text.
                erase(prompt.rows_above_the_end(&text) + 1);
                let after_cancel = control.is_cancelled();
                // First, because the history file can be locked for a while.
                let _ = typed.send(Typed::Text { text, after_cancel });
                sync_history(&mut editor, history);
            }
            Signal::CtrlD => {
                erase(prompt.rows_above_the_end("") + 1);
                let _ = typed.send(Typed::Eof);
            }
            Signal::HostCommand(notice) if !notice.is_empty() => {
                editor = take_down(editor, prompt, control)?;
                let lines = format!("{}{notice}\n", above.take_lines());
                write_stdout(lines.replace('\n', "\r\n").as_bytes());
                // It took a while, and `take_down` may have used up the wake-up.
                if control.is_stopping() {
                    return Ok(editor);
                }
                prompt.make_room(editor.current_buffer_contents());
            }
            Signal::HostCommand(_) => {
                editor = take_down(editor, prompt, control)?;
                drop(raw);
                // In the background, the turn goes on and shows its output.
                suspend(
                    || control.is_stopping(),
                    || write_stdout(above.take_lines().as_bytes()),
                );
                if control.is_stopping() {
                    return Ok(editor);
                }
                raw = save_normal_mode()
                    .and_then(|()| RawMode::for_editor())
                    .map_err(|e| failed(e, &editor))?;
                prompt.make_room(editor.current_buffer_contents());
            }
            // `CtrlC` is a signal during a turn; the enum is open.
            _ => {}
        }
    }
}

/// Removes the prompt from the screen after `reedline` was woken or a host command was entered.
/// The cursor is then where the prompt started, and the draft is still in the editor.
fn take_down(
    mut editor: Reedline,
    prompt: &IndentedPrompt,
    control: &Control,
) -> Result<Reedline, Failed> {
    // A history search has something else than the draft on the screen. The wake-up ends it, and
    // the prompt is drawn once more.
    while control.searching.load(Ordering::SeqCst) {
        control.wake.store(true, Ordering::SeqCst);
        let signal = editor.read_line(prompt);
        signal.map_err(|e| Failed::new(e, editor.current_buffer_contents()))?;
    }
    let list_open = control.close_list();
    let draft = editor.current_buffer_contents().to_string();
    let cursor = editor.current_insertion_point();
    erase(prompt.rows_above_the_end(&draft[..cursor]));
    // `reedline` would draw the next prompt where this one was if the cursor is still near it,
    // over what is printed now. It forgets the place when a message is entered, so it gets an
    // empty one, which does not go into the history.
    editor.run_edit_commands(&[EditCommand::Clear]);
    editor = editor.with_immediately_accept(true);
    loop {
        let signal = editor.read_line(&Blank);
        if let Signal::Success(_) = signal.map_err(|e| Failed::new(e, &draft))? {
            break;
        }
    }
    editor = editor.with_immediately_accept(false);
    erase(1);
    editor.run_edit_commands(&[
        EditCommand::InsertString(draft),
        EditCommand::MoveToPosition {
            position: cursor,
            select: false,
        },
    ]);
    // It is drawn again with the prompt.
    control.completion.open.store(list_open, Ordering::SeqCst);
    Ok(editor)
}

/// Clears the screen from the cursor on.
const CLEAR_BELOW: &[u8] = b"\x1b[J";

/// Clears the screen from so many rows above the cursor on, and moves the cursor there.
fn erase(rows_above: usize) {
    let up = match rows_above {
        0 => String::new(),
        n => format!("\x1b[{n}A"),
    };
    // `tmux` copies the screen to its history when it is cleared from the first cell on, so that
    // cell is cleared separately, as `reedline` does.
    write_stdout(format!("\r{up}\x1b[C\x1b[J\r\x1b[K").as_bytes());
}

/// Stops the process group as `Ctrl-Z` does. Returns once it is back in the foreground, or
/// the thread is to end: a signal sent to a stopped job arrives when it is continued. Calls
/// `meanwhile` again and again while the process runs in the background.
fn suspend(stopping: impl Fn() -> bool, meanwhile: impl Fn()) {
    // The shell gets the terminal.
    leave_holding();
    stop_group();
    while !in_foreground() && !stopping() {
        meanwhile();
        std::thread::sleep(Duration::from_millis(50));
    }
}

/// Stops the process group, and returns once this process was continued. Returns at once if
/// `SIGTSTP` does not stop it: when it is ignored or blocked, or no shell could continue the group.
#[cfg(any(target_os = "linux", target_os = "android"))]
fn stop_group() {
    // Another thread can take a signal for the whole process, which then stops at any time after
    // `kill` has returned. Only a signal for this thread stops the process before the thread goes on.
    // That one waits, blocked, until the group has got its own. The process cannot stop without this
    // thread, so both are there by then, and the `SIGCONT` that ends the stop removes whichever is
    // left: the process does not stop twice.
    // SAFETY: the calls get valid sets, and signal only this thread and its own process group. The
    // mask is put back.
    unsafe {
        let (mut stop, mut mask): (libc::sigset_t, libc::sigset_t) = std::mem::zeroed();
        libc::sigemptyset(&mut stop);
        libc::sigaddset(&mut stop, libc::SIGTSTP);
        libc::pthread_sigmask(libc::SIG_BLOCK, &stop, &mut mask);
        libc::raise(libc::SIGTSTP);
        libc::kill(0, libc::SIGTSTP);
        // Stops here at the latest.
        libc::pthread_sigmask(libc::SIG_SETMASK, &mask, std::ptr::null_mut());
    }
}

/// As on Linux. Here, `kill` itself stops the process, whichever thread the signal is for.
#[cfg(not(any(target_os = "linux", target_os = "android")))]
fn stop_group() {
    // SAFETY: signals the caller's own process group.
    unsafe { libc::kill(0, libc::SIGTSTP) };
}

/// Replaces control characters, so that pasted ones do not reach the terminal while editing. The
/// cursor is a byte offset, so the length stays the same. Those outside ASCII take two bytes.
fn mask_controls(text: &str) -> String {
    text.chars()
        .map(|c| match c {
            '\n' => c,
            c if c.is_ascii_control() => ' ',
            c if c.is_control() => '\u{a0}',
            c => c,
        })
        .collect()
}

/// The host command that `Ctrl-V` is bound to. [`Keys`] replaces it with the text that attaches the
/// image, or else with a command that is the notice to print. An empty command is `Ctrl-Z`.
const PASTE: &str = "paste";

/// The keys of the editor. `Ctrl-L` also removes a separator above an earlier prompt, so the prompt
/// that is drawn next gets one. A host command could do that as well, but `reedline` drops the keys
/// it has read together with one.
///
/// During a turn, `Ctrl-C` does what it does on a terminal in its normal mode. `reedline` does not
/// see it, because it would drop the draft.
struct Keys {
    emacs: Emacs,
    separator: Option<Arc<Separator>>,
    control: Arc<Control>,
    /// The last key was `Tab`, so there may be a list of completions.
    after_tab: bool,
}

impl Keys {
    /// Has `event` close the list of completions first. `reedline` would have some keys, such as
    /// `Enter`, only act on the list. Whether there is a list is not known yet: `reedline` reads all
    /// keys that are there before it handles the first one.
    fn close_list(&mut self, event: ReedlineEvent) -> ReedlineEvent {
        match event {
            ReedlineEvent::Menu(_) => {
                self.after_tab = true;
                ReedlineEvent::Multiple(vec![ReedlineEvent::Esc, event])
            }
            // No keys, or keys that do nothing.
            ReedlineEvent::None
            | ReedlineEvent::Resize(..)
            | ReedlineEvent::Mouse { .. }
            | ReedlineEvent::Repaint => event,
            _ if !std::mem::take(&mut self.after_tab) => event,
            // Closes it on its own.
            ReedlineEvent::Edit(_) => event,
            _ => {
                if matches!(
                    event,
                    ReedlineEvent::CtrlC | ReedlineEvent::ExecuteHostCommand(_)
                ) && self.control.completion.open.load(Ordering::SeqCst)
                {
                    // `reedline` returns without drawing the prompt again.
                    write_stdout(CLEAR_BELOW);
                }
                let closing = ReedlineEvent::Multiple(vec![ReedlineEvent::Esc, event.clone()]);
                // A history search knows no `Multiple`, and has no list.
                ReedlineEvent::UntilFound(vec![closing, event])
            }
        }
    }
}

impl EditMode for Keys {
    fn parse_event(&mut self, event: ReedlineRawEvent) -> ReedlineEvent {
        let event = self.emacs.parse_event(event);
        if matches!(event, ReedlineEvent::CtrlC) && self.control.in_turn.load(Ordering::SeqCst) {
            self.control.interrupted.store(true, Ordering::SeqCst);
            if self.control.is_stopping() {
                self.control.late_interrupt.store(true, Ordering::SeqCst);
            }
            interrupt();
            return ReedlineEvent::None;
        }
        if matches!(&event, ReedlineEvent::ExecuteHostCommand(command) if command == PASTE) {
            let event = match attach::paste() {
                // An image only counts at the start of a word.
                Ok(image) => {
                    ReedlineEvent::Edit(vec![EditCommand::InsertString(format!(" {image} "))])
                }
                Err(e) => ReedlineEvent::ExecuteHostCommand(format!("barehand: {}", sanitize(&e))),
            };
            return self.close_list(event);
        }
        if let (ReedlineEvent::ClearScreen, Some(separator)) = (&event, &self.separator) {
            separator.shown.store(true, Ordering::Relaxed);
        }
        self.close_list(event)
    }

    fn edit_mode(&self) -> PromptEditMode {
        self.emacs.edit_mode()
    }
}

/// Makes the text bold, so a submitted message stands out from the output around it.
struct BoldText {
    separator: Option<Arc<Separator>>,
    /// Learns how the draft is laid out.
    control: Arc<Control>,
}

impl Highlighter for BoldText {
    fn highlight(&self, text: &str, cursor: usize) -> StyledText {
        let shape = DraftShape::new(text, cursor, terminal_size());
        self.control.drawn_label().draws(shape);
        // Called before the prompt is drawn.
        if let Some(separator) = &self.separator {
            let fills = fills_screen(text);
            separator.lost.store(fills, Ordering::Relaxed);
            separator.shown.fetch_or(fills, Ordering::Relaxed);
        }
        let mut styled = StyledText::new();
        styled.push((Style::new().bold(), mask_controls(text)));
        styled
    }
}

/// The marker in front of the first line, [`INDENT`] in front of the others, and the separator
/// above them.
struct IndentedPrompt {
    marker: String,
    look: Look,
    /// `None` for a question.
    separator: Option<Arc<Separator>>,
    /// Has the label, and learns what the editor does. `None` for a question.
    label: Option<Arc<Control>>,
    /// During a turn. The prompt shows its last line while that has no end.
    above: Option<Arc<Above>>,
    /// What was last drawn in front of the marker.
    drawn: Mutex<String>,
    /// Drop the keys typed so far when this is next drawn: they were not meant for a question that
    /// was not on the screen yet.
    drop_keys: AtomicBool,
}

impl IndentedPrompt {
    fn set_searching(&self, on: bool) {
        if let Some(control) = &self.label {
            control.set_searching(on);
        }
    }

    /// How many rows the prompt has above the one where `text` ends, which was drawn with it.
    fn rows_above_the_end(&self, text: &str) -> usize {
        let drawn = self.drawn.lock().unwrap_or_else(PoisonError::into_inner);
        prompt_rows(&drawn, text) - 1
    }

    /// Called before the prompt is drawn below new output. With a `draft` that fills the screen,
    /// `reedline` draws over everything on it, so that is moved to the scrollback first.
    fn make_room(&self, draft: &str) {
        let rows = terminal_size().1;
        if !draft.is_empty() && prompt_rows(&self.render_above(), draft) >= rows {
            write_stdout("\r\n".repeat(rows - 1).as_bytes());
        }
    }

    /// What goes above the line with the marker.
    fn render_above(&self) -> String {
        let mut left = String::new();
        if let Some(above) = &self.above {
            let open = above.open_line();
            if !open.is_empty() {
                left = format!("{open}\n");
            }
        }
        if let Some(separator) = &self.separator
            && separator.shown.load(Ordering::Relaxed)
        {
            left.push_str(&self.look.separator(terminal_width()));
            left.push('\n');
        }
        if !left.is_empty() {
            // `reedline` hides the label if it does not fit next to the last line of this and
            // the input. The reset, which has no width, makes that an empty line instead of
            // the separator.
            left.push_str(RESET);
        }
        left
    }

    fn show_separator(&self) {
        if let Some(separator) = &self.separator {
            separator.shown.store(true, Ordering::Relaxed);
        }
    }
}

/// The rows of a prompt with `above` over the line with the marker.
fn prompt_rows(above: &str, text: &str) -> usize {
    rows_with(above, text, terminal_width())
}

/// [`prompt_rows`] on a terminal with this many columns.
fn rows_with(above: &str, text: &str, columns: usize) -> usize {
    let text = mask_controls(text).replace('\n', &format!("\n{INDENT}"));
    sanitize(&format!("{above}{MARKER}{text}"))
        .split('\n')
        .map(|line| wrapped_rows(line, columns))
        .sum()
}

// `reedline` renders one of the two indicators whenever it draws the prompt.
impl Prompt for IndentedPrompt {
    fn render_prompt_left(&self) -> Cow<'_, str> {
        if let Some(control) = &self.label {
            control.waiting.store(true, Ordering::SeqCst);
        }
        if self.drop_keys.swap(false, Ordering::SeqCst) {
            drop_keys();
        }
        let left = self.render_above();
        let mut drawn = self.drawn.lock().unwrap_or_else(PoisonError::into_inner);
        drawn.clone_from(&left);
        Cow::Owned(left)
    }

    /// Of the separator, which has a style of its own.
    fn get_prompt_color(&self) -> Color {
        Color::Reset
    }

    fn render_prompt_right(&self) -> Cow<'_, str> {
        let Some(control) = &self.label else {
            return Cow::Borrowed("");
        };
        // It would stay next to the message, and could be taken for the cost of that.
        let label = if control.entered.swap(false, Ordering::SeqCst) {
            Label::default()
        } else {
            control.current_label()
        };
        // What `render_prompt_left`, which is called first, has returned.
        let above = self.drawn.lock().unwrap_or_else(PoisonError::into_inner);
        Cow::Owned(control.drawn_label().drawn(&label, &above))
    }

    /// Next to the marker, not on the line with the separator.
    fn right_prompt_on_last_line(&self) -> bool {
        true
    }

    fn get_prompt_right_color(&self) -> Color {
        Color::Reset
    }

    fn render_prompt_indicator(&self, _: PromptEditMode) -> Cow<'_, str> {
        self.set_searching(false);
        Cow::Borrowed(&self.marker)
    }

    fn render_prompt_multiline_indicator(&self) -> Cow<'_, str> {
        Cow::Borrowed(INDENT)
    }

    fn render_prompt_history_search_indicator(&self, search: PromptHistorySearch) -> Cow<'_, str> {
        self.set_searching(true);
        Cow::Owned(format!("{}(history: {}) ", self.marker, search.term))
    }
}

/// A prompt that leaves nothing on the screen but an empty line, for [`take_down`].
struct Blank;

impl Prompt for Blank {
    fn render_prompt_left(&self) -> Cow<'_, str> {
        Cow::Borrowed("")
    }

    fn render_prompt_right(&self) -> Cow<'_, str> {
        Cow::Borrowed("")
    }

    /// Not empty, because `reedline` would count no rows then.
    fn render_prompt_indicator(&self, _: PromptEditMode) -> Cow<'_, str> {
        Cow::Borrowed(" ")
    }

    fn render_prompt_multiline_indicator(&self) -> Cow<'_, str> {
        Cow::Borrowed("")
    }

    fn render_prompt_history_search_indicator(&self, _: PromptHistorySearch) -> Cow<'_, str> {
        Cow::Borrowed("")
    }
}

// ----- history file -----

/// Takes the lock `reedline` takes, but gives up after [`HISTORY_LOCK`]. `reedline` would wait
/// for as long as another process holds it.
fn lock_history(file: &std::fs::File) -> std::io::Result<()> {
    let deadline = std::time::Instant::now() + HISTORY_LOCK;
    loop {
        match file.try_lock() {
            Ok(()) => return Ok(()),
            Err(std::fs::TryLockError::Error(e)) => return Err(e),
            Err(std::fs::TryLockError::WouldBlock) => {}
        }
        if std::time::Instant::now() >= deadline {
            return Err(std::io::Error::other("another process keeps it locked"));
        }
        std::thread::sleep(Duration::from_millis(20));
    }
}

/// Makes sure the history file exists, only its owner can read it, and no other process holds
/// it. `reedline` would create it with the default permissions.
fn prepare_history(path: &Path) -> std::io::Result<()> {
    if let Some(dir) = path.parent() {
        std::fs::create_dir_all(dir)?;
    }
    let file = std::fs::OpenOptions::new()
        .append(true)
        .create(true)
        .mode(0o600)
        .open(path)?;
    let meta = file.metadata()?;
    if !meta.is_file() {
        // The file may be a link to `/dev/null`.
        return Ok(());
    }
    if meta.permissions().mode() & 0o777 != 0o600 {
        file.set_permissions(std::fs::Permissions::from_mode(0o600))?;
    }
    // Released when `file` is dropped.
    lock_history(&file)
}

/// Replaces bytes that are not UTF-8. `reedline` refuses the whole file over one of them.
fn repair_history(path: &Path) -> std::io::Result<()> {
    let mut file = std::fs::OpenOptions::new()
        .read(true)
        .append(true)
        .open(path)?;
    lock_history(&file)?;
    let mut raw = Vec::new();
    file.read_to_end(&mut raw)?;
    if let Cow::Owned(repaired) = String::from_utf8_lossy(&raw) {
        file.set_len(0)?;
        file.write_all(repaired.as_bytes())?;
    }
    Ok(())
}

fn open_history(path: &Path) -> std::io::Result<FileBackedHistory> {
    prepare_history(path)?;
    let open = || FileBackedHistory::with_file(HISTORY_LIMIT, path.to_path_buf());
    // The error does not say whether the text was the problem. If not, the repair changes
    // nothing and the second attempt fails alike.
    open()
        .or_else(|_| {
            repair_history(path)?;
            open()
        })
        .map_err(std::io::Error::other)
}

fn append_history(path: &Path, text: &str) -> std::io::Result<()> {
    let mut history = open_history(path)?;
    history
        .save(HistoryItem::from_command_line(text))
        .map_err(std::io::Error::other)?;
    history.sync()
}

fn sync_history(editor: &mut Reedline, path: Option<&Path>) {
    let Some(path) = path else { return };
    let synced = prepare_history(path).and_then(|()| match editor.sync_history() {
        Err(e) if e.kind() == std::io::ErrorKind::InvalidData => {
            repair_history(path)?;
            editor.sync_history()
        }
        synced => synced,
    });
    if let Err(e) = synced {
        warn_history(path, &e);
    }
}

/// Warns once per run: a file that cannot be used would fail around every prompt.
fn warn_history(path: &Path, e: &std::io::Error) {
    static WARNED: AtomicBool = AtomicBool::new(false);
    if !WARNED.swap(true, Ordering::Relaxed) {
        try_eprintln!(
            "barehand: warning: cannot use the prompt history {}: {e}",
            path.display()
        );
    }
}

// ----- terminal state -----

/// The terminal settings from before the editor last took over; null before the first time. A
/// signal handler reads it, so replaced settings are leaked, not freed.
static NORMAL_MODE: AtomicPtr<libc::termios> = AtomicPtr::new(std::ptr::null_mut());

/// The terminal is in raw mode.
static RAW: AtomicBool = AtomicBool::new(false);

/// Ends the process at once. Unlike [`std::process::exit`], gives the terminal back first if the
/// editor has it.
pub(crate) fn exit_now(code: i32) -> ! {
    // Kept until the end, so that the thread with the editor does not change the mode after this.
    let mut hold = lock_hold();
    *hold = false;
    if RAW.load(Ordering::SeqCst) || HOLDING.load(Ordering::SeqCst) {
        restore_terminal();
    }
    lookup::stop_all();
    login_shell::stop_all();
    std::process::exit(code);
}

/// Whether [`RawMode`] is to leave the terminal holding the keys. Locked while the mode changes,
/// because a thread that was given up can still leave raw mode later.
static HOLD: Mutex<bool> = Mutex::new(false);

/// The terminal holds the keys: it is neither in raw mode nor in its normal one.
static HOLDING: AtomicBool = AtomicBool::new(false);

/// Drops all keys and pasted texts that were not handled yet, also those that `crossterm` has read
/// already. Only call it while no other thread reads.
fn drop_keys() {
    while event::poll(Duration::ZERO).unwrap_or(false) && event::read().is_ok() {}
}

fn lock_hold() -> std::sync::MutexGuard<'static, bool> {
    HOLD.lock().unwrap_or_else(PoisonError::into_inner)
}

/// See [`Input::release_keys`].
fn release_keys() {
    let mut hold = lock_hold();
    *hold = false;
    let left = restore_from_holding();
    drop(hold);
    if left {
        write_if_possible(PASTE_OFF);
    }
}

/// Like raw mode, except that `Ctrl-C` and `Ctrl-\` still send their signals, and that output looks
/// as usual. Nothing is echoed: the prompt shows what was typed. Bracketed paste stays on, or each
/// line of a pasted text would be entered on its own.
fn start_holding() {
    // SAFETY: as in `save_normal_mode`.
    let Some(normal) = (unsafe { NORMAL_MODE.load(Ordering::Acquire).as_ref() }) else {
        return;
    };
    let mut mode = *normal;
    // SAFETY: `mode` is a valid termios.
    unsafe { libc::cfmakeraw(&mut mode) };
    mode.c_oflag = normal.c_oflag;
    // Without `NOFLSH`, a `Ctrl-C` in a pasted text would drop its start, with the mark that keeps the
    // rest of it together. See [`drop_keys`].
    mode.c_lflag |= normal.c_lflag & libc::ISIG | libc::NOFLSH;
    // The prompt suspends `barehand` itself. Now, the shell would get the terminal in this mode.
    mode.c_cc[libc::VSUSP] = libc::_POSIX_VDISABLE;
    #[cfg(target_os = "macos")]
    {
        mode.c_cc[libc::VDSUSP] = libc::_POSIX_VDISABLE;
    }
    HOLDING.store(true, Ordering::SeqCst);
    // SAFETY: `mode` is a valid termios.
    unsafe { libc::tcsetattr(0, libc::TCSANOW, &mode) };
}

/// Puts the terminal in its normal mode if it holds the keys. In the background, that would stop this
/// process, so [`HOLDING`] stays set: a shell may give the terminal back in that mode, which must not
/// be recorded as the normal one. Changes the shell makes to the settings meanwhile can be missed.
fn leave_holding() {
    if restore_from_holding() {
        write_if_possible(PASTE_OFF);
    }
}

/// [`leave_holding`] without turning off bracketed paste, which is left to do if this returns true.
fn restore_from_holding() -> bool {
    if !HOLDING.load(Ordering::SeqCst) || !in_foreground() {
        return false;
    }
    // SAFETY: as in `save_normal_mode`.
    if let Some(normal) = unsafe { NORMAL_MODE.load(Ordering::Acquire).as_ref() } {
        // SAFETY: `normal` is a valid termios.
        unsafe { libc::tcsetattr(0, libc::TCSANOW, normal) };
    }
    HOLDING.store(false, Ordering::SeqCst);
    true
}

const PASTE_OFF: &[u8] = b"\x1b[?2004l";

/// The terminal supports the kitty keyboard protocol, with which it reports `Shift+Enter`.
static KEYBOARD_PROTOCOL: AtomicBool = AtomicBool::new(false);

const KEYBOARD_ON: &[u8] = b"\x1b[>1u";
const KEYBOARD_OFF: &[u8] = b"\x1b[<1u";

/// Asks the terminal, unless it has said yes before. Only call it while no other thread reads.
fn detect_keyboard_protocol() {
    if !KEYBOARD_PROTOCOL.load(Ordering::SeqCst) {
        KEYBOARD_PROTOCOL.store(kitty_protocol_available(), Ordering::SeqCst);
    }
}

/// Writes `sequence` to the terminal, unless it does not take any output for a while.
fn write_if_possible(sequence: &[u8]) {
    let mut fd = libc::pollfd {
        fd: 1,
        events: libc::POLLOUT,
        revents: 0,
    };
    // SAFETY: one valid pollfd.
    unsafe { libc::poll(&mut fd, 1, 100) };
    write_nonblocking(&[sequence]);
}

/// Writes to stdout as much as it takes without waiting. Async-signal-safe.
fn write_nonblocking(sequences: &[&[u8]]) {
    // SAFETY: the buffers are valid.
    unsafe {
        let flags = libc::fcntl(1, libc::F_GETFL);
        if flags != -1 && libc::fcntl(1, libc::F_SETFL, flags | libc::O_NONBLOCK) != -1 {
            for sequence in sequences {
                libc::write(1, sequence.as_ptr().cast(), sequence.len());
            }
            // Others, such as the shell, can share it.
            libc::fcntl(1, libc::F_SETFL, flags);
        }
    }
}

/// Records the current settings, unless they are those of [`start_holding`]. Only call it while the
/// editor is not reading.
fn save_normal_mode() -> std::io::Result<()> {
    if HOLDING.load(Ordering::SeqCst) {
        return Ok(());
    }
    // SAFETY: tcgetattr fills a zeroed termios.
    let mut now: libc::termios = unsafe { std::mem::zeroed() };
    if unsafe { libc::tcgetattr(0, &mut now) } != 0 {
        return Err(std::io::Error::last_os_error());
    }
    let key = |t: &libc::termios| (t.c_iflag, t.c_oflag, t.c_cflag, t.c_lflag, t.c_cc);
    // SAFETY: null, or a leaked box that is never written again.
    let saved = unsafe { NORMAL_MODE.load(Ordering::Acquire).as_ref() };
    // Leaks only when something changed, not at every prompt.
    if saved.is_none_or(|t| key(t) != key(&now)) {
        NORMAL_MODE.store(Box::into_raw(Box::new(now)), Ordering::Release);
    }
    Ok(())
}

/// The terminal in raw mode, with bracketed paste, until this is dropped, which leaves it in its
/// normal mode or holding the keys. [`save_normal_mode`] comes first.
///
/// `reedline` could do this, and turn on the keyboard protocol, but it undoes it all whenever it
/// returns, also when it was only woken to draw the prompt again. In between, the terminal would act
/// on keys itself: `Ctrl-D` would be lost, and `Enter` would not send the message, but `Shift+Enter`
/// would. It puts back the mode it finds, which is now the raw one.
struct RawMode {
    /// The keyboard protocol is on too.
    keyboard: bool,
}

impl RawMode {
    /// With the keyboard protocol if the terminal supports it. [`build_editor`] comes first.
    fn for_editor() -> std::io::Result<Self> {
        Self::enter(KEYBOARD_PROTOCOL.load(Ordering::SeqCst))
    }

    fn enter(keyboard: bool) -> std::io::Result<Self> {
        // SAFETY: as in `save_normal_mode`.
        let Some(normal) = (unsafe { NORMAL_MODE.load(Ordering::Acquire).as_ref() }) else {
            return Err(std::io::Error::other("the terminal settings are not known"));
        };
        let mut raw = *normal;
        // `exit_now` keeps it, so that this cannot change the mode after it.
        let hold = lock_hold();
        // SAFETY: `raw` is a valid termios.
        let set = unsafe {
            libc::cfmakeraw(&mut raw);
            libc::tcsetattr(0, libc::TCSANOW, &raw)
        };
        if set != 0 {
            return Err(std::io::Error::last_os_error());
        }
        RAW.store(true, Ordering::SeqCst);
        HOLDING.store(false, Ordering::SeqCst);
        drop(hold);
        write_stdout(b"\x1b[?2004h");
        if keyboard {
            write_stdout(KEYBOARD_ON);
        }
        Ok(Self { keyboard })
    }
}

impl Drop for RawMode {
    fn drop(&mut self) {
        // Also when the terminal is to hold the keys: with the protocol, `Ctrl-C` would not send its
        // signal. Before the mode changes, and before the lock, because writing can block.
        if self.keyboard {
            write_stdout(KEYBOARD_OFF);
        }
        let hold = lock_hold();
        let holds = *hold;
        // SAFETY: as in `save_normal_mode`.
        let normal = unsafe { NORMAL_MODE.load(Ordering::Acquire).as_ref() };
        if holds {
            start_holding();
        } else if let Some(normal) = normal {
            // SAFETY: `normal` is a valid termios.
            unsafe { libc::tcsetattr(0, libc::TCSANOW, normal) };
        }
        RAW.store(false, Ordering::SeqCst);
        // Writing can block, and `exit_now` must not wait for that.
        drop(hold);
        if !holds {
            write_stdout(PASTE_OFF);
        }
    }
}

/// [`OtherScreen`] is on.
static OTHER_SCREEN: AtomicBool = AtomicBool::new(false);

const LEAVE_OTHER_SCREEN: &[u8] = b"\x1b[?1049l";

/// Has the terminal no longer report the mouse.
const MOUSE_OFF: &[u8] = b"\x1b[?1000l\x1b[?1002l\x1b[?1003l\x1b[?1006l";

/// The second screen of the terminal, which leaves what is on the first one and in the scrollback
/// as it is, until this is dropped.
struct OtherScreen;

impl OtherScreen {
    fn enter() -> Self {
        OTHER_SCREEN.store(true, Ordering::SeqCst);
        write_stdout(b"\x1b[?1049h\x1b[H\x1b[J");
        Self
    }
}

impl Drop for OtherScreen {
    fn drop(&mut self) {
        write_stdout(LEAVE_OTHER_SCREEN);
        OTHER_SCREEN.store(false, Ordering::SeqCst);
    }
}

/// A terminal that is gone is noticed elsewhere.
fn write_stdout(sequence: &[u8]) {
    let mut out = std::io::stdout();
    let _ = out.write_all(sequence).and_then(|()| out.flush());
}

/// Signals that end the process at once by default, which would leave the terminal raw.
/// [`Signals`] handles the others.
const FATAL: [libc::c_int; 1] = [libc::SIGQUIT];

/// While it lives, [`FATAL`] signals restore the terminal before they end the process.
struct TerminalGuard([libc::sighandler_t; FATAL.len()]);

impl TerminalGuard {
    fn new() -> std::io::Result<Self> {
        save_normal_mode()?;
        Ok(Self(FATAL.map(|sig| {
            // SAFETY: the handler only makes async-signal-safe calls.
            let old =
                unsafe { libc::signal(sig, restore_and_die as *const () as libc::sighandler_t) };
            if old == libc::SIG_IGN {
                // `nohup`: keep ignoring it.
                // SAFETY: as above.
                unsafe { libc::signal(sig, old) };
            }
            old
        })))
    }
}

impl Drop for TerminalGuard {
    fn drop(&mut self) {
        for (sig, old) in FATAL.into_iter().zip(self.0) {
            // SAFETY: puts back the action that was there before.
            unsafe { libc::signal(sig, old) };
        }
    }
}

/// Undoes everything the editor changes: raw mode, bracketed paste, the keyboard protocol, and
/// a hidden cursor. Also leaves [`OtherScreen`]. Does not wait for a terminal that takes no more output. Async-signal-safe.
fn restore_terminal() {
    const RESET: &[u8] = b"\x1b[?2004l\x1b[<1u\x1b[?25h\r\n";
    // SAFETY: as in `save_normal_mode`.
    if let Some(t) = unsafe { NORMAL_MODE.load(Ordering::Acquire).as_ref() }
        && in_foreground()
    {
        // SAFETY: `t` is a valid termios.
        unsafe { libc::tcsetattr(0, libc::TCSANOW, t) };
        if OTHER_SCREEN.load(Ordering::SeqCst) {
            write_nonblocking(&[LEAVE_OTHER_SCREEN, RESET]);
        } else {
            write_nonblocking(&[RESET]);
        }
    }
}

extern "C" fn restore_and_die(sig: libc::c_int) {
    // First, because it can take about 10 ms, and other threads go on meanwhile: after the terminal
    // is restored, the editor could change it again.
    login_shell::stop_all();
    restore_terminal();
    // SAFETY: `signal` and `raise` are async-signal-safe.
    unsafe {
        libc::signal(sig, libc::SIG_DFL);
        libc::raise(sig);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const STYLED: Look = Look {
        terminal: true,
        styled: true,
    };
    const PLAIN: Look = Look {
        terminal: true,
        styled: false,
    };

    #[tokio::test]
    async fn a_pending_hangup_comes_before_the_end_of_input() {
        let _serial = crate::agent::SIGNAL_TESTS.lock().await;
        // Without the priority, each round fails half of the time.
        for _ in 0..20 {
            let mut signals = Signals::with_pending_hangup().await;
            let mut input = Input {
                source: Source::Lines(tokio::sync::mpsc::unbounded_channel().1),
                from_terminal: false,
                look: PLAIN,
                separate: false,
                held: None,
            };
            let read = input.message(&mut signals).await;
            assert!(matches!(read, Read::Terminate(Sig::Hup)));
        }
    }

    #[test]
    fn separators_fit_the_terminal() {
        for width in [2, 20, 80, 300] {
            let line = "─".repeat(width - 1);
            assert_eq!(STYLED.separator(width), format!("{DIM}{line}{RESET}"));
            assert_eq!(PLAIN.separator(width), "-".repeat(width - 1));
        }
        assert_eq!(PLAIN.separator(1), "-");
    }

    #[test]
    fn rows_count_wrapped_lines() {
        for (text, rows) in [
            ("", 1),
            ("12345678", 1),
            ("123456789", 2),
            ("a\n\nb\n", 4),
            ("日本語日", 1),
            ("日本語日本", 2),
        ] {
            assert_eq!(editor_rows(text, 10), rows, "{text:?}");
        }
    }

    #[test]
    fn a_wide_character_is_not_split_at_the_edge() {
        for (line, rows) in [
            ("", 1),
            ("12345", 1),
            ("123456", 2),
            ("日本", 1),
            ("日本語", 2),
            // Ten columns, but one stays free at the end of each full row.
            ("日本語日本", 3),
            ("e\u{301}2345", 1),
            // Three code points, drawn as one wide character.
            ("123👩\u{200d}💻", 1),
            ("1234👩\u{200d}💻", 2),
        ] {
            assert_eq!(wrapped_rows(line, 5), rows, "{line:?}");
        }
    }

    #[test]
    fn the_label_is_replaced_where_it_is() {
        let size = (20, 5);
        let one = |text: &str| Label::new([text.to_string()]);
        let drawn = |text: &str, cursor: usize, label: &str, above: &str| {
            let mut drawn = DrawnLabel::default();
            drawn.draws(DraftShape::new(text, cursor, size));
            drawn.drawn(&one(label), above);
            drawn
        };
        let mut label = drawn("ab", 2, "run 9s", "");
        assert_eq!(label.update(&one("run 9s"), size), None);
        let longer = Some("\x1b7\x1b[14Grun 10s\x1b8".to_string());
        assert_eq!(label.update(&one("run 10s"), size), longer);
        let shorter = Some("\x1b7\x1b[14G    end\x1b8".to_string());
        assert_eq!(label.update(&one("end"), size), shorter);
        // The terminal has another size, or the next draw has no draft.
        assert_eq!(label.update(&one("run"), (30, 5)), None);
        label.drawn(&one("run"), "");
        assert_eq!(label.update(&one("end"), size), None);
        // The next prompt has no label.
        let mut label = drawn("ab", 2, "run", "");
        label.draws(DraftShape::new("", 0, size));
        assert_eq!(label.update(&one("end"), size), None);

        // The cursor is in the second row of a wrapped line below the marker.
        let text = format!("ab\n{}", "x".repeat(25));
        let mut label = drawn(&text, text.len(), "one", "");
        let update = Some("\x1b7\x1b[2A\x1b[18Gtwo\x1b8".to_string());
        assert_eq!(label.update(&one("two"), size), update);

        // One that has no room any more is removed, as in a draw of the prompt, and comes back.
        let text = "x".repeat(11);
        let mut label = drawn(&text, 11, "run 9s", "");
        let gone = Some("\x1b7\x1b[15G      \x1b8".to_string());
        assert_eq!(label.update(&one("run 10s"), size), gone);
        assert_eq!(label.update(&one("run 11s"), size), None);
        let back = Some("\x1b7\x1b[18Gend\x1b8".to_string());
        assert_eq!(label.update(&one("end"), size), back);

        // `reedline` counts two rows and the terminal needs three, which matters for what is behind
        // the cursor.
        let text = format!("a\nx{}x", "日".repeat(18));
        assert_eq!((rows_with("", &text, 20), editor_rows(&text, 20)), (4, 3));
        assert_eq!(drawn(&text, 3, "one", "").update(&one("two"), size), None);
        let size = (20, 9);
        let mut label = DrawnLabel::default();
        label.draws(DraftShape::new(&text, text.len(), size));
        label.drawn(&one("one"), "");
        assert!(label.update(&one("two"), size).is_some());

        // The same for the line of a tool call above the marker.
        let wide = format!("x{}x\n---\n", "日".repeat(19));
        assert_eq!(rows_with(&wide, "", 20), 5);
        let ascii = format!("{}\n---\n", "x".repeat(40));
        for (above, known) in [(wide, false), (ascii, true)] {
            label.draws(DraftShape::new("ab", 2, size));
            label.drawn(&one("one"), &above);
            assert_eq!(label.update(&one("two"), size).is_some(), known, "{above}");
        }

        // With what is above it, the draft fills the screen.
        let size = (20, 5);
        assert!(
            drawn("a\nb\nc", 5, "one", "")
                .update(&one("two"), size)
                .is_some()
        );
        let mut label = drawn("a\nb\nc", 5, "one", "open\n---\n");
        assert_eq!(label.update(&one("two"), size), None);

        // The last part goes first, and comes back.
        let parts = |time: &str| Label::new([time.to_string(), "context 82%".to_string()]);
        let mut label = DrawnLabel::default();
        for (text, expected) in [
            ("", "9s | context 82%"),
            ("a", "9s | context 82%"),
            ("ab", "9s"),
            ("a", "9s | context 82%"),
        ] {
            label.draws(DraftShape::new(text, text.len(), size));
            assert_eq!(label.drawn(&parts("9s"), ""), expected, "{text:?}");
        }
        let shorter = Some(format!("\x1b7\x1b[5G{}10s\x1b8", " ".repeat(13)));
        assert_eq!(label.update(&parts("10s"), size), shorter);
        // Without a draft, as in a history search, `reedline` decides.
        assert_eq!(label.drawn(&parts("9s"), ""), "9s | context 82%");
    }

    #[test]
    fn an_echoed_message_has_a_marker_and_an_indent() {
        assert_eq!(PLAIN.message("one\n  two\x1b[2J"), "> one\n    two");
        assert_eq!(
            STYLED.message("one\ntwo"),
            format!("{MARKER_STYLE}> {RESET}{BOLD}one{RESET}\n  {BOLD}two{RESET}")
        );
    }

    #[test]
    fn the_editor_draws_bold_text_with_an_indent() {
        let separator = Some(Arc::new(Separator::default()));
        let prompt = IndentedPrompt {
            marker: STYLED.marker(),
            look: STYLED,
            separator: separator.clone(),
            label: None,
            above: None,
            drawn: Mutex::default(),
            drop_keys: AtomicBool::new(false),
        };
        let bold = BoldText {
            separator,
            control: Arc::default(),
        };
        assert_eq!(prompt.render_prompt_left(), "");
        prompt.show_separator();
        assert!(prompt.render_prompt_left().ends_with("─\x1b[0m\n\x1b[0m"));
        let text = "a\tb\ncé\u{9b}\x1b[2J";
        // The cursor can be after any character.
        for (cursor, _) in text.char_indices() {
            let render = |styled| {
                let (before, after) = bold
                    .highlight(text, cursor)
                    .render_around_insertion_point(cursor, &prompt, styled, None);
                before + &after
            };
            assert_eq!(render(false), "a b\n  cé\u{a0} [2J");
            assert_eq!(sanitize(&render(true)), "a b\n  cé\u{a0} [2J");
        }
        let (before, _) = bold
            .highlight("ab", 2)
            .render_around_insertion_point(2, &prompt, true, None);
        assert_eq!(before, format!("{BOLD}ab{RESET}"));
    }

    fn mode(path: &Path) -> u32 {
        std::fs::metadata(path).unwrap().permissions().mode() & 0o777
    }

    #[test]
    fn history_is_private_multiline_and_shared() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("home").join("history");
        append_history(&path, "one\ntwo").unwrap();
        assert_eq!(mode(&path), 0o600);

        std::fs::set_permissions(&path, std::fs::Permissions::from_mode(0o644)).unwrap();
        append_history(&path, "three").unwrap();
        assert_eq!(mode(&path), 0o600, "a readable file is made private");

        let history = open_history(&path).unwrap();
        let newest = history.load(reedline::HistoryItemId(1)).unwrap();
        assert_eq!(newest.command_line, "three");
        let oldest = history.load(reedline::HistoryItemId(0)).unwrap();
        assert_eq!(oldest.command_line, "one\ntwo");
    }

    #[test]
    fn history_drops_the_oldest_prompts_over_the_limit() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("history");
        let old: String = (0..HISTORY_LIMIT).map(|i| format!("p{i}\n")).collect();
        std::fs::write(&path, old).unwrap();
        append_history(&path, "newest").unwrap();
        let raw = std::fs::read_to_string(&path).unwrap();
        let lines: Vec<&str> = raw.lines().collect();
        assert_eq!(lines.len(), HISTORY_LIMIT);
        assert_eq!((lines[0], lines[HISTORY_LIMIT - 1]), ("p1", "newest"));
    }

    #[test]
    fn a_bad_byte_does_not_disable_the_history() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("history");
        std::fs::write(&path, b"old\nbad\xff\n").unwrap();
        append_history(&path, "new").unwrap();
        let raw = std::fs::read_to_string(&path).unwrap();
        assert_eq!(raw, "old\nbad\u{fffd}\nnew\n");
    }

    #[test]
    fn a_history_linked_to_a_device_leaves_the_device_alone() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("history");
        std::os::unix::fs::symlink("/dev/null", &path).unwrap();
        let before = mode(Path::new("/dev/null"));
        append_history(&path, "x").unwrap();
        assert_eq!(mode(Path::new("/dev/null")), before);
    }
}
