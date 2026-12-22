//! What the user types in the interactive loop: a multiline editor with persistent history on
//! a terminal, plain lines otherwise. Compiled only with the `cli` feature.
//!
//! The terminal is in raw mode only while [`Input::read`] waits. During a turn it is in its
//! normal mode, so `Ctrl-C` arrives as `SIGINT` and `bash` commands find it unchanged.

use std::borrow::Cow;
use std::io::{BufRead, IsTerminal, Read as _, Write};
use std::os::unix::fs::{OpenOptionsExt, PermissionsExt};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicPtr, Ordering};
use std::sync::{Arc, Mutex, PoisonError};
use std::time::Duration;

use reedline::{
    EditCommand, Emacs, FileBackedHistory, History, HistoryItem, KeyCode, KeyModifiers, Prompt,
    PromptEditMode, PromptHistorySearch, Reedline, ReedlineEvent, Signal,
    default_emacs_keybindings,
};
use tokio::sync::mpsc::UnboundedReceiver;

use crate::cli::Signals;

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

/// How often to look whether the terminal is gone. Only matters when `SIGHUP` is ignored.
const HANGUP_CHECK: Duration = Duration::from_secs(1);

/// How waiting for input ended.
pub(crate) enum Read {
    Text(String),
    /// End of input, or `Ctrl-D` on an empty prompt.
    Eof,
    /// `Ctrl-C` or `SIGINT`: what was typed is gone.
    Interrupted,
    /// `SIGTERM`.
    Terminate,
}

/// Where input comes from.
pub(crate) enum Input {
    Lines(UnboundedReceiver<String>),
    Editor(Box<Editor>),
}

impl Input {
    /// The editor needs a terminal on both ends: it reads keys from stdin and draws on stdout.
    pub(crate) fn new(home: &Path) -> Self {
        let dumb = std::env::var_os("TERM").is_none_or(|t| t.is_empty() || t == "dumb");
        let terminal = std::io::stdin().is_terminal() && std::io::stdout().is_terminal();
        if dumb || !terminal || stdin_cannot_be_polled() {
            return Self::Lines(spawn_text_reader());
        }
        Self::Editor(Box::new(Editor {
            history: home.join("history"),
            history_on: false,
            unsaved: Vec::new(),
            message: None,
            answer: None,
            control: Arc::default(),
        }))
    }

    /// Turns the history file on or off, for the messages read from now on.
    pub(crate) fn set_history(&mut self, on: bool) {
        if let Self::Editor(e) = self
            && e.history_on != on
        {
            e.history_on = on;
            e.message = None;
        }
    }

    /// What sets the label at the right end of the prompt, which only the editor has.
    pub(crate) fn control(&self) -> Option<Arc<Control>> {
        match self {
            Self::Lines(_) => None,
            Self::Editor(e) => Some(e.control.clone()),
        }
    }

    /// Adds a message that [`Input::message`] did not read to the history.
    pub(crate) async fn remember(&mut self, text: &str) {
        let Self::Editor(e) = self else { return };
        if text.trim().is_empty() {
            return;
        }
        if e.history_on {
            let (tx, rx) = tokio::sync::oneshot::channel();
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

    /// Reads the next message.
    pub(crate) async fn message(&mut self, signals: &mut Signals) -> Read {
        self.read("> ", true, signals).await
    }

    /// Reads the answer to `question`, which stays out of the history.
    pub(crate) async fn answer(&mut self, question: &str, signals: &mut Signals) -> Read {
        self.read(question, false, signals).await
    }

    async fn read(&mut self, prompt: &str, message: bool, signals: &mut Signals) -> Read {
        if let Self::Editor(e) = self {
            match e.read(prompt, message, signals).await {
                Ok(read) => {
                    if matches!(read, Read::Eof) {
                        // As with a pipe, every later read finds the end again.
                        *self = Self::Lines(tokio::sync::mpsc::unbounded_channel().1);
                    }
                    return read;
                }
                Err(err) => {
                    eprintln!("barehand: the prompt editor failed ({err}); reading plain lines");
                    *self = Self::Lines(spawn_text_reader());
                }
            }
        }
        let Self::Lines(lines) = self else {
            unreachable!("a failed editor was just replaced");
        };
        eprint!("{prompt}");
        let _ = std::io::stderr().flush();
        let read = tokio::select! {
            line = lines.recv() => line.map_or(Read::Eof, Read::Text),
            _ = signals.int.recv() => Read::Interrupted,
            _ = signals.term.recv() => return Read::Terminate,
        };
        if !matches!(read, Read::Text(_)) {
            eprintln!();
        }
        read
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
    stdin_events() & libc::POLLHUP != 0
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
    /// Messages to recall that are not in the history file.
    unsaved: Vec<String>,
    /// Built on first use, because that asks the terminal what it supports. `None` as well
    /// while a thread is reading with it.
    message: Option<Reedline>,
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
    /// Shown at the right end of the line with the prompt for a message.
    label: Mutex<String>,
    /// The user searches the history. Waking `reedline` would end that.
    searching: AtomicBool,
    /// The prompt for a message is on the screen, and no message was entered yet.
    waiting: AtomicBool,
}

impl Control {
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
        self.wake.store(false, Ordering::SeqCst);
    }

    /// Whether the editor waits for the user, with no keys left that it did not read yet.
    pub(crate) fn is_waiting(&self) -> bool {
        self.waiting.load(Ordering::SeqCst) && stdin_events() & libc::POLLIN == 0
    }

    /// Changes the label, also while the user types. During a history search it shows with the
    /// next key.
    pub(crate) fn set_label(&self, text: &str) {
        let mut label = self.label.lock().unwrap_or_else(PoisonError::into_inner);
        if *label != text {
            *label = text.to_string();
            if !self.searching.load(Ordering::SeqCst) {
                self.wake.store(true, Ordering::SeqCst);
            }
        }
    }
}

impl Editor {
    async fn read(
        &mut self,
        prompt: &str,
        message: bool,
        signals: &mut Signals,
    ) -> std::io::Result<Read> {
        let slot = if message {
            &mut self.message
        } else {
            &mut self.answer
        };
        let editor = slot.take();
        let history = (message && self.history_on).then(|| self.history.clone());
        let unsaved = if message {
            std::mem::take(&mut self.unsaved)
        } else {
            Vec::new()
        };
        let control = self.control.clone();
        control.reset();
        let prompt = PlainPrompt {
            text: prompt.to_string(),
            label: message.then(|| control.clone()),
        };
        let _guard = TerminalGuard::new()?;
        let (tx, mut rx) = tokio::sync::oneshot::channel();
        // Not `spawn_blocking`: the runtime would wait for a thread that is stuck at exit.
        std::thread::spawn(move || {
            let history = history.as_deref();
            let limit = if message { HISTORY_LIMIT } else { 0 };
            let mut editor =
                editor.unwrap_or_else(|| build_editor(history, limit, control.wake.clone()));
            for text in unsaved {
                let _ = editor
                    .history_mut()
                    .save(HistoryItem::from_command_line(text));
            }
            let read = read_with(&mut editor, history, &prompt, &control);
            let _ = tx.send((editor, read));
        });

        // The signal that ends the wait, `true` for `SIGTERM`. The thread still has to give
        // the terminal back.
        let mut caught: Option<bool> = None;
        let deadline = tokio::time::sleep(Duration::MAX);
        tokio::pin!(deadline);
        let mut hangup_check = tokio::time::interval(HANGUP_CHECK);
        let done = loop {
            let term = tokio::select! {
                done = &mut rx => break Some(done),
                _ = signals.int.recv() => false,
                _ = signals.term.recv() => true,
                () = &mut deadline => break None,
                _ = hangup_check.tick() => {
                    if caught.is_none() && hung_up() {
                        return Ok(Read::Eof);
                    }
                    continue;
                }
            };
            if caught.is_none() {
                deadline
                    .as_mut()
                    .reset(tokio::time::Instant::now() + EDITOR_STOP);
            }
            caught = Some(term || caught == Some(true));
            self.control.stop();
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
            Some(true) => Ok(Read::Terminate),
            Some(false) => result.map(|_| Read::Interrupted),
            None => result,
        }
    }
}

fn build_editor(history: Option<&Path>, limit: usize, wake: Arc<AtomicBool>) -> Reedline {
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
    let on_disk = history.and_then(|path| {
        open_history(path)
            .inspect_err(|e| warn_history(path, e))
            .ok()
    });
    let history = on_disk
        .unwrap_or_else(|| FileBackedHistory::new(limit).expect("the limit is below usize::MAX"));
    Reedline::create()
        .with_history(Box::new(history))
        .with_edit_mode(Box::new(Emacs::new(keys)))
        .with_break_signal(wake)
        .with_ansi_colors(false)
        // Lets terminals that support it report `Shift+Enter`.
        .use_kitty_keyboard_enhancement(true)
}

/// Reads one prompt on the current thread. The terminal is back in its normal mode afterwards.
fn read_with(
    editor: &mut Reedline,
    history: Option<&Path>,
    prompt: &PlainPrompt,
    control: &Control,
) -> std::io::Result<Read> {
    // Picks up what other sessions added.
    sync_history(editor, history);
    let mut raw = RawMode::enter()?;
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
            Signal::HostCommand(_) => {
                println!();
                suspend(control);
                if !control.is_stopping() {
                    // The shell may have changed them meanwhile.
                    save_normal_mode()?;
                    raw = RawMode::enter()?;
                    continue;
                }
                editor.run_edit_commands(&[EditCommand::Clear]);
                Read::Interrupted
            }
            Signal::ExternalBreak(_) => {
                editor.run_edit_commands(&[EditCommand::Clear]);
                println!();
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

/// Stops the process group as `Ctrl-Z` does. Returns once it is back in the foreground, or
/// the thread is to end: a signal sent to a stopped job arrives when it is continued.
fn suspend(control: &Control) {
    // SAFETY: signals the caller's own process group.
    unsafe { libc::kill(0, libc::SIGTSTP) };
    // Another thread may take the signal, so the stop can come a moment after `kill` returns.
    std::thread::sleep(Duration::from_millis(50));
    while !in_foreground() && !control.is_stopping() {
        std::thread::sleep(Duration::from_millis(50));
    }
}

/// `> ` in front of the first line and an indent of the same width in front of the others.
struct PlainPrompt {
    text: String,
    label: Option<Arc<Control>>,
}

impl PlainPrompt {
    fn set_searching(&self, on: bool) {
        if let Some(control) = &self.label {
            control.searching.store(on, Ordering::SeqCst);
        }
    }
}

// `reedline` renders one of the two indicators whenever it draws the prompt.
impl Prompt for PlainPrompt {
    fn render_prompt_left(&self) -> Cow<'_, str> {
        if let Some(control) = &self.label {
            control.waiting.store(true, Ordering::SeqCst);
        }
        Cow::Borrowed(&self.text)
    }

    fn render_prompt_right(&self) -> Cow<'_, str> {
        self.label.as_ref().map_or(Cow::Borrowed(""), |control| {
            let label = control.label.lock();
            Cow::Owned(label.unwrap_or_else(PoisonError::into_inner).clone())
        })
    }

    fn render_prompt_indicator(&self, _: PromptEditMode) -> Cow<'_, str> {
        self.set_searching(false);
        Cow::Borrowed("")
    }

    fn render_prompt_multiline_indicator(&self) -> Cow<'_, str> {
        Cow::Borrowed("  ")
    }

    fn render_prompt_history_search_indicator(&self, search: PromptHistorySearch) -> Cow<'_, str> {
        self.set_searching(true);
        Cow::Owned(format!("(history: {}) ", search.term))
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
        eprintln!(
            "barehand: warning: cannot use the prompt history {}: {e}",
            path.display()
        );
    }
}

// ----- terminal state -----

/// The terminal settings from before the editor last took over; null before the first time. A
/// signal handler reads it, so replaced settings are leaked, not freed.
static NORMAL_MODE: AtomicPtr<libc::termios> = AtomicPtr::new(std::ptr::null_mut());

/// Records the current settings. Only call it while the editor is not reading.
fn save_normal_mode() -> std::io::Result<()> {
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

/// The terminal in raw mode, with bracketed paste, until this is dropped. [`save_normal_mode`]
/// comes first.
///
/// `reedline` could do both, but it undoes them whenever it returns, also when it was only woken to
/// draw the prompt again. In between, the terminal would act on keys itself: `Ctrl-D` would be
/// lost, and `Enter` would not send the message. It puts back the mode it finds, which is now the
/// raw one.
struct RawMode;

impl RawMode {
    fn enter() -> std::io::Result<Self> {
        // SAFETY: as in `save_normal_mode`.
        let Some(normal) = (unsafe { NORMAL_MODE.load(Ordering::Acquire).as_ref() }) else {
            return Err(std::io::Error::other("the terminal settings are not known"));
        };
        let mut raw = *normal;
        // SAFETY: `raw` is a valid termios.
        let set = unsafe {
            libc::cfmakeraw(&mut raw);
            libc::tcsetattr(0, libc::TCSANOW, &raw)
        };
        if set != 0 {
            return Err(std::io::Error::last_os_error());
        }
        write_stdout(b"\x1b[?2004h");
        Ok(Self)
    }
}

impl Drop for RawMode {
    fn drop(&mut self) {
        write_stdout(b"\x1b[?2004l");
        // SAFETY: as in `save_normal_mode`.
        if let Some(normal) = unsafe { NORMAL_MODE.load(Ordering::Acquire).as_ref() } {
            // SAFETY: `normal` is a valid termios.
            unsafe { libc::tcsetattr(0, libc::TCSANOW, normal) };
        }
    }
}

/// A terminal that is gone is noticed elsewhere.
fn write_stdout(sequence: &[u8]) {
    let mut out = std::io::stdout();
    let _ = out.write_all(sequence).and_then(|()| out.flush());
}

/// Signals that end the process at once by default, which would leave the terminal raw.
/// `SIGINT` and `SIGTERM` have handlers of their own.
const FATAL: [libc::c_int; 2] = [libc::SIGHUP, libc::SIGQUIT];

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
/// a hidden cursor. Async-signal-safe.
fn restore_terminal() {
    const RESET: &[u8] = b"\x1b[?2004l\x1b[<1u\x1b[?25h\r\n";
    // SAFETY: as in `save_normal_mode`.
    if let Some(t) = unsafe { NORMAL_MODE.load(Ordering::Acquire).as_ref() }
        && in_foreground()
    {
        // SAFETY: `t` is a valid termios and `RESET` a valid buffer.
        unsafe {
            libc::tcsetattr(0, libc::TCSANOW, t);
            libc::write(1, RESET.as_ptr().cast(), RESET.len());
        }
    }
}

extern "C" fn restore_and_die(sig: libc::c_int) {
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
