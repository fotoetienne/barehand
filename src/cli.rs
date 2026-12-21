//! Interactive terminal loop: streaming output, slash commands, signal handling, and the
//! folder trust prompt. Compiled only with the `cli` feature.
//!
//! Input is read line by line from stdin, so the loop works on a terminal (the terminal does
//! the line editing) and from a pipe alike.

use std::io::{BufRead, IsTerminal, Write};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};

use serde_json::{Value, json};
use tokio::sync::mpsc::UnboundedReceiver;

use crate::StreamEvent;
use crate::agent::{Agent, AgentBuilder, AgentError, TurnOutcome, trust_decision};
use crate::config::{Config, PromptOverride, ProviderKind, SessionStatus};
use crate::journal::status_name;
use crate::session::{Session, write_json_atomic};

/// Loads the effective configuration for a new session (`None`) or for the session in a
/// directory, with command-line overrides applied. Warnings are the loader's business.
pub type ConfigLoader = Box<dyn Fn(Option<&Path>) -> Result<Config, String>>;

/// Which session to start in.
pub enum Start {
    New,
    /// The most recent session whose working directory is the current one.
    Continue,
    Resume {
        prefix: String,
        fork: bool,
    },
}

pub struct Options {
    pub home: PathBuf,
    pub load_config: ConfigLoader,
    pub start: Start,
    /// System prompt change for the session started in and for new ones (`/new`). Sessions
    /// switched to later keep their own prompt.
    pub prompt_override: Option<PromptOverride>,
    /// Sent as the first message, before anything is read from stdin. Never a slash command.
    pub initial_prompt: Option<String>,
}

const HELP: &str = "\
/model [provider] <name>  switch model (and provider)
/new                      start a new session
/resume [prefix]          list sessions, or switch to the one starting with prefix
/fork                     continue in a copy of this session
/context                  show context size and cache state
/cost                     show tokens and cost so far
/exit                     leave (Ctrl-D also works)
Ctrl-C interrupts the running turn; the session stays resumable.";

// ----- signals at the end -----

/// Makes `SIGINT` and `SIGTERM` end the process at once with `128 + signal`. Called when the
/// run is over and saved: there is nothing left to cancel, and writing the result may block
/// on a reader that stopped draining stdout.
#[cfg(unix)]
pub fn exit_on_signals() {
    extern "C" fn exit_now(sig: libc::c_int) {
        // SAFETY: `_exit` is async-signal-safe.
        unsafe { libc::_exit(128 + sig) }
    }
    for sig in [libc::SIGINT, libc::SIGTERM] {
        // SAFETY: the handler only calls `_exit`.
        unsafe { libc::signal(sig, exit_now as *const () as libc::sighandler_t) };
    }
}

#[cfg(not(unix))]
pub fn exit_on_signals() {}

// ----- streaming output -----

/// Writes streamed text to stdout and takes it back on `StreamEvent::Reset`.
///
/// On a terminal the discarded text is erased, counting rows that the terminal wrapped.
/// When stdout is not a terminal the text already written cannot be taken back: a
/// `[retrying]` marker goes to stderr and the retried reply follows the failed partial on
/// stdout.
pub struct StreamPrinter {
    tty: bool,
    state: Mutex<PrinterState>,
}

#[derive(Default)]
struct PrinterState {
    /// Where the cursor is relative to the start of the response.
    cursor: Cursor,
    /// Text is on the current line or screen (cleared by `Completed` and `Reset`).
    printed: bool,
    /// Some text of this turn was shown and kept.
    streamed: bool,
}

/// Tracks how many terminal rows printed text spans, wrapping included.
#[derive(Default, Debug, PartialEq, Eq)]
pub struct Cursor {
    /// Rows below the row where the response began.
    pub rows: usize,
    col: usize,
}

impl Cursor {
    /// Moves over `text` printed on a terminal `width` columns wide. Every character counts
    /// as one column, and a character that would pass the last column wraps first.
    pub fn advance(&mut self, text: &str, width: usize) {
        let width = width.max(1);
        for c in text.chars() {
            match c {
                '\n' => {
                    self.rows += 1;
                    self.col = 0;
                }
                '\r' => self.col = 0,
                '\t' => self.col = ((self.col / 8 + 1) * 8).min(width),
                c if c.is_control() => {}
                _ => {
                    if self.col >= width {
                        self.rows += 1;
                        self.col = 0;
                    }
                    self.col += 1;
                }
            }
        }
    }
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

/// The bytes that erase `lines` printed lines and the current partial line on a terminal.
pub fn reset_sequence(lines: usize) -> String {
    let mut out = String::from("\r");
    if lines > 0 {
        out.push_str(&format!("\x1b[{lines}A"));
    }
    out.push_str("\x1b[J");
    out
}

impl StreamPrinter {
    pub fn new(tty: bool) -> Self {
        Self {
            tty,
            state: Mutex::new(PrinterState::default()),
        }
    }

    /// Whether any text of the current turn reached the terminal and stayed there.
    pub fn streamed(&self) -> bool {
        self.lock().streamed
    }

    fn lock(&self) -> std::sync::MutexGuard<'_, PrinterState> {
        self.state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
    }

    /// Forgets the turn's output state before the next turn.
    pub fn begin_turn(&self) {
        *self.lock() = PrinterState::default();
    }

    /// Ends the line when the turn stopped in the middle of one.
    pub fn end_line(&self) {
        let mut st = self.lock();
        if st.printed {
            println!();
            st.printed = false;
            st.cursor = Cursor::default();
        }
    }

    pub fn event(&self, ev: StreamEvent) {
        let mut st = self.lock();
        match ev {
            StreamEvent::TextDelta(t) => {
                st.cursor.advance(&t, terminal_width());
                st.printed = true;
                st.streamed = true;
                let mut out = std::io::stdout().lock();
                let _ = out.write_all(t.as_bytes());
                let _ = out.flush();
            }
            StreamEvent::Reset => {
                if self.tty {
                    let mut out = std::io::stdout().lock();
                    let _ = out.write_all(reset_sequence(st.cursor.rows).as_bytes());
                    let _ = out.flush();
                } else if st.printed {
                    eprintln!("\n[retrying]");
                }
                st.cursor = Cursor::default();
                st.printed = false;
                st.streamed = false;
            }
            StreamEvent::Completed => {
                if st.printed {
                    println!();
                    st.printed = false;
                    st.cursor = Cursor::default();
                }
            }
            StreamEvent::ReasoningDelta(_)
            | StreamEvent::ReasoningPartDone
            | StreamEvent::Retrying { .. } => {}
        }
    }
}

// ----- stdin -----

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

// ----- folder trust -----

/// Records a trust decision for `workdir` in `$BAREHAND_HOME/config.json`, keeping every
/// other key.
pub fn record_trust(home: &Path, workdir: &Path, trusted: bool) -> Result<(), AgentError> {
    std::fs::create_dir_all(home)?;
    // Two processes answering at once must not drop each other's entry: the whole
    // read-modify-write runs under an exclusive lock on a sidecar file (the config itself
    // is replaced by rename, so it cannot carry the lock).
    let lock = std::fs::OpenOptions::new()
        .create(true)
        .truncate(false)
        .write(true)
        .open(home.join("config.lock"))?;
    lock.lock()?;
    let path = home.join("config.json");
    let mut root = match std::fs::read_to_string(&path) {
        Ok(raw) => serde_json::from_str::<Value>(&raw)
            .map_err(|e| AgentError::Other(format!("{} is not valid JSON: {e}", path.display())))?,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => json!({}),
        Err(e) => return Err(e.into()),
    };
    let Some(obj) = root.as_object_mut() else {
        return Err(AgentError::Other(format!(
            "{} is not a JSON object",
            path.display()
        )));
    };
    let key = std::fs::canonicalize(workdir)?
        .to_string_lossy()
        .into_owned();
    let projects = obj.entry("projects").or_insert_with(|| json!({}));
    let Some(projects) = projects.as_object_mut() else {
        return Err(AgentError::Other(format!(
            "`projects` in {} is not an object",
            path.display()
        )));
    };
    projects.insert(key, Value::Bool(trusted));
    std::fs::create_dir_all(home)?;
    write_json_atomic(&path, &root)?;
    Ok(())
}

/// How the trust prompt ended.
enum Trust {
    /// Go on. A line that was not an answer is handed back as the first input.
    Go(Option<String>),
    /// `Ctrl-C`: go on untrusted, but send nothing the user has not typed since.
    Interrupted,
    /// `SIGTERM` arrived: exit `143`.
    Terminate,
}

/// Asks once whether to trust the working directory. Only `y`/`yes` and `n`/`no` are
/// recorded. Anything else (an empty line, EOF, `Ctrl-C`, or a message piped in) leaves the
/// folder untrusted for this run without a record, and a non-empty line is not lost.
async fn ensure_trust(
    home: &Path,
    cfg: &Config,
    lines: &mut UnboundedReceiver<String>,
    signals: &mut Signals,
) -> Trust {
    if trust_decision(&cfg.projects, &cfg.workdir).is_some() {
        return Trust::Go(None);
    }
    eprint!(
        "barehand: trust {}? AGENTS.md, CLAUDE.md, and skills in it will be loaded into the prompt. [y/N] ",
        cfg.workdir.display()
    );
    let _ = std::io::stderr().flush();
    let answer = tokio::select! {
        a = lines.recv() => a,
        _ = signals.int.recv() => {
            eprintln!();
            return Trust::Interrupted;
        }
        _ = signals.term.recv() => return Trust::Terminate,
    };
    let Some(answer) = answer else {
        eprintln!();
        return Trust::Go(None);
    };
    let trusted = match answer.trim().to_ascii_lowercase().as_str() {
        "y" | "yes" => true,
        "n" | "no" => false,
        "" => return Trust::Go(None),
        _ => {
            eprintln!(
                "\nbarehand: not trusting {} this time",
                cfg.workdir.display()
            );
            return Trust::Go(Some(answer));
        }
    };
    match record_trust(home, &cfg.workdir, trusted) {
        Ok(()) => eprintln!(
            "barehand: {} {}",
            if trusted { "trusted" } else { "not trusting" },
            cfg.workdir.display()
        ),
        Err(e) => eprintln!("barehand: cannot save the trust decision: {e}"),
    }
    Trust::Go(None)
}

// ----- session lookup -----

#[derive(Debug, Clone)]
pub struct SessionEntry {
    pub dir: PathBuf,
    pub id: String,
    pub status: String,
    pub turn: u64,
    pub modified: std::time::SystemTime,
    pub workdir: Option<PathBuf>,
}

/// Every session directory under `root`, newest first.
pub fn list_sessions(root: &Path) -> Vec<SessionEntry> {
    let Ok(read) = std::fs::read_dir(root) else {
        return Vec::new();
    };
    let mut out: Vec<SessionEntry> = read
        .flatten()
        .filter_map(|e| {
            let dir = e.path();
            let meta_path = dir.join(".state").join("meta.json");
            let modified = std::fs::metadata(&meta_path).ok()?.modified().ok()?;
            let meta: Value =
                serde_json::from_str(&std::fs::read_to_string(&meta_path).ok()?).ok()?;
            let workdir = std::fs::read_to_string(dir.join("config.json"))
                .ok()
                .and_then(|raw| serde_json::from_str::<Value>(&raw).ok())
                .and_then(|c| c.get("workdir").and_then(Value::as_str).map(PathBuf::from));
            Some(SessionEntry {
                id: dir.file_name()?.to_string_lossy().into_owned(),
                status: meta
                    .get("status")
                    .and_then(Value::as_str)
                    .unwrap_or("?")
                    .to_string(),
                turn: meta.get("turn").and_then(Value::as_u64).unwrap_or(0),
                dir,
                modified,
                workdir,
            })
        })
        .collect();
    out.sort_by(|a, b| b.modified.cmp(&a.modified).then_with(|| b.id.cmp(&a.id)));
    out
}

/// The one session whose id starts with `prefix`.
pub fn find_by_prefix(root: &Path, prefix: &str) -> Result<SessionEntry, String> {
    // Every id starts with "", so an unset shell variable would select the only session.
    if prefix.trim().is_empty() {
        return Err("the session id prefix is empty".into());
    }
    let mut found: Vec<SessionEntry> = list_sessions(root)
        .into_iter()
        .filter(|s| s.id.starts_with(prefix))
        .collect();
    match found.len() {
        0 => Err(format!("no session starts with {prefix:?}")),
        1 => Ok(found.remove(0)),
        n => Err(format!(
            "{n} sessions start with {prefix:?}; type more of the id"
        )),
    }
}

/// The most recent session that ran in `cwd`.
pub fn latest_in(root: &Path, cwd: &Path) -> Option<SessionEntry> {
    let cwd = std::fs::canonicalize(cwd).unwrap_or_else(|_| cwd.to_path_buf());
    list_sessions(root).into_iter().find(|s| {
        s.workdir
            .as_ref()
            .is_some_and(|w| std::fs::canonicalize(w).unwrap_or_else(|_| w.clone()) == cwd)
    })
}

/// A session to open.
#[derive(Debug)]
pub enum Target {
    New,
    Dir(PathBuf),
    /// A copy of the session in this directory.
    Fork(PathBuf),
}

/// Finds the session `start` names under `root`. `cwd` is only called for
/// [`Start::Continue`].
pub fn resolve_start(
    start: &Start,
    root: &Path,
    cwd: impl FnOnce() -> Result<PathBuf, String>,
) -> Result<Target, String> {
    match start {
        Start::New => Ok(Target::New),
        Start::Continue => {
            let cwd = cwd()?;
            latest_in(root, &cwd)
                .map(|s| Target::Dir(s.dir))
                .ok_or_else(|| format!("no session to continue in {}", cwd.display()))
        }
        Start::Resume { prefix, fork } => {
            let dir = find_by_prefix(root, prefix)?.dir;
            Ok(if *fork {
                Target::Fork(dir)
            } else {
                Target::Dir(dir)
            })
        }
    }
}

// ----- the loop -----

/// Where sessions live and how they are configured.
pub(crate) struct Sessions {
    pub home: PathBuf,
    pub root: PathBuf,
    pub load_config: ConfigLoader,
    pub prompt_override: Option<PromptOverride>,
}

impl Sessions {
    /// The configuration `target` will run with.
    pub fn config(&self, target: &Target) -> Result<Config, String> {
        (self.load_config)(match target {
            Target::New => None,
            Target::Dir(d) | Target::Fork(d) => Some(d),
        })
    }

    /// The session `start` names.
    pub fn resolve(&self, start: &Start) -> Result<Target, String> {
        resolve_start(start, &self.root, || {
            (self.load_config)(None).map(|c| c.workdir)
        })
    }

    /// Opens `target`, with observers added by `observe`. Reads the configuration again, so a
    /// trust decision just recorded is in it. An existing session gets the command line's
    /// system prompt only with `override_prompt`.
    pub fn open(
        &self,
        target: Target,
        override_prompt: bool,
        observe: impl FnOnce(AgentBuilder) -> AgentBuilder,
    ) -> Result<Agent, String> {
        let cfg = self.config(&target)?;
        let (mut builder, override_prompt) = match target {
            Target::New => (Agent::create(&self.root, cfg), true),
            Target::Dir(dir) => (Agent::open(dir).config(cfg), override_prompt),
            Target::Fork(parent) => {
                let child =
                    Session::fork(&parent, &self.root).map_err(|e| format!("cannot fork: {e}"))?;
                (Agent::open(child.dir).config(cfg), override_prompt)
            }
        };
        if let Some(change) = self.prompt_override.as_ref().filter(|_| override_prompt) {
            builder = builder.prompt_override(change.clone());
        }
        observe(builder.barehand_home(&self.home).interactive(true))
            .build()
            .map_err(|e| e.to_string())
    }
}

struct Ui {
    sessions: Sessions,
    printer: Arc<StreamPrinter>,
}

fn banner(agent: &Agent) {
    eprintln!(
        "barehand: session {} ({}, {})",
        agent.session().dir.display(),
        agent.config().effective_model(),
        agent.meta().session_id
    );
}

/// Runs the interactive loop and returns the process exit code.
pub fn run(opts: Options) -> i32 {
    let rt = match tokio::runtime::Builder::new_multi_thread()
        .enable_all()
        .build()
    {
        Ok(rt) => rt,
        Err(e) => {
            eprintln!("barehand: runtime error: {e}");
            return 1;
        }
    };
    rt.block_on(run_async(opts))
}

#[cfg(unix)]
pub(crate) struct Signals {
    int: tokio::signal::unix::Signal,
    term: tokio::signal::unix::Signal,
}

#[cfg(unix)]
impl Signals {
    pub fn new() -> std::io::Result<Self> {
        use tokio::signal::unix::{SignalKind, signal};
        Ok(Self {
            int: signal(SignalKind::interrupt())?,
            term: signal(SignalKind::terminate())?,
        })
    }

    /// Cancel-safe.
    pub async fn next(&mut self) -> Sig {
        tokio::select! {
            _ = self.int.recv() => Sig::Int,
            _ = self.term.recv() => Sig::Term,
        }
    }
}

/// Which signal arrived, or which one a command stands for.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum Sig {
    Int,
    Term,
}

async fn run_async(opts: Options) -> i32 {
    let Options {
        home,
        load_config,
        start,
        prompt_override,
        initial_prompt: mut initial,
    } = opts;
    let mut signals = match Signals::new() {
        Ok(s) => s,
        Err(e) => {
            eprintln!("barehand: cannot install signal handlers: {e}");
            return 1;
        }
    };
    let mut lines = spawn_stdin_reader(|line| String::from_utf8(line).ok());
    let tty = std::io::stdout().is_terminal();
    let printer = Arc::new(StreamPrinter::new(tty));

    let ui = Ui {
        sessions: Sessions {
            root: home.join("sessions"),
            home,
            load_config,
            prompt_override,
        },
        printer,
    };

    // The session to start in, found first so trust is asked about the folder it will
    // really work in, which for a resumed session is its recorded workdir.
    let target = match ui.sessions.resolve(&start) {
        Ok(t) => t,
        Err(e) => {
            eprintln!("barehand: {e}");
            return 1;
        }
    };
    let (mut agent, mut pending) = match switch(&ui, target, true, &mut lines, &mut signals).await {
        Switch::Opened(a, line, interrupted) => {
            if interrupted {
                initial = None;
            }
            (*a, line)
        }
        Switch::Failed => return 1,
        Switch::Terminate => return 143,
    };
    loop {
        eprint!("> ");
        let _ = std::io::stderr().flush();
        let is_initial = initial.is_some();
        let line = tokio::select! {
            l = async {
                match initial.take().or_else(|| pending.take()) {
                    Some(line) => Some(line),
                    None => lines.recv().await,
                }
            } => l,
            _ = signals.int.recv() => {
                // Ctrl-C at an idle prompt only abandons the line being typed, or a first
                // message not sent yet.
                initial = None;
                eprintln!();
                continue;
            }
            _ = signals.term.recv() => return terminate(&mut agent),
        };
        let Some(line) = line else {
            let _ = agent.set_idle();
            return 0;
        };
        // The first message goes out verbatim: its indentation may matter.
        let line = if is_initial {
            eprintln!("{line}");
            line.as_str()
        } else {
            line.trim()
        };
        if line.trim().is_empty() {
            continue;
        }
        if let Some(cmd) = line.strip_prefix('/').filter(|_| !is_initial) {
            match command(&ui, &mut agent, cmd) {
                Command::Continue => {}
                Command::Exit => {
                    let _ = agent.set_idle();
                    return 0;
                }
                Command::Switch(target) => {
                    match switch(&ui, target, false, &mut lines, &mut signals).await {
                        Switch::Opened(next, line, _) => {
                            pending = line.or(pending);
                            let _ = agent.set_idle();
                            agent = *next;
                        }
                        Switch::Failed => {}
                        Switch::Terminate => return terminate(&mut agent),
                    }
                }
            }
            continue;
        }
        match agent.sync_with_disk() {
            Ok(true) => eprintln!("barehand: reloaded changes made by another process"),
            Ok(false) => {}
            Err(e) => eprintln!("barehand: cannot sync with disk: {e}"),
        }
        if let Err(e) = agent.submit_user_message(line) {
            eprintln!("barehand: {e}");
            continue;
        }
        match run_one_turn(&ui, &mut agent, &mut signals).await {
            TurnEnd::Finished => {}
            TurnEnd::Terminated => return 143,
        }
    }
}

enum Switch {
    /// The agent, a line typed at the trust prompt that was not an answer, and whether
    /// `Ctrl-C` ended that prompt.
    Opened(Box<Agent>, Option<String>, bool),
    /// The reason was printed.
    Failed,
    /// `SIGTERM` arrived at the trust prompt.
    Terminate,
}

/// [`Sessions::open`] after the trust question for the target's working directory has been
/// settled.
async fn switch(
    ui: &Ui,
    target: Target,
    override_prompt: bool,
    lines: &mut UnboundedReceiver<String>,
    signals: &mut Signals,
) -> Switch {
    let cfg = match ui.sessions.config(&target) {
        Ok(c) => c,
        Err(e) => {
            eprintln!("barehand: {e}");
            return Switch::Failed;
        }
    };
    let (line, interrupted) = match ensure_trust(&ui.sessions.home, &cfg, lines, signals).await {
        Trust::Go(line) => (line, false),
        Trust::Interrupted => (None, true),
        Trust::Terminate => return Switch::Terminate,
    };
    let printer = ui.printer.clone();
    let opened = ui.sessions.open(target, override_prompt, |b| {
        b.on_stream(move |ev| printer.event(ev))
    });
    match opened {
        Ok(agent) => {
            banner(&agent);
            Switch::Opened(Box::new(agent), line, interrupted)
        }
        Err(e) => {
            eprintln!("barehand: {e}");
            Switch::Failed
        }
    }
}

enum TurnEnd {
    Finished,
    /// `SIGTERM`: state is saved, exit `143`.
    Terminated,
}

/// How a turn driven by [`drive_turn`] ended.
pub(crate) struct Driven {
    pub result: Result<TurnOutcome, AgentError>,
    /// What was asked for while it ran, whether or not it still had an effect.
    pub stopped: Option<Sig>,
}

/// Runs one turn while watching signals and `commands`, whose future must be cancel-safe and
/// resolves when a command asks for the same as a signal. `Int` cancels the turn, and the
/// agent can run another; `Term` cancels it and saves the final record, and the caller ends
/// the process with `143`. A second signal while the first is still being handled ends the
/// process at once with `128 + signal`.
pub(crate) async fn drive_turn(
    agent: &mut Agent,
    signals: &mut Signals,
    mut commands: impl AsyncFnMut() -> Sig,
) -> Driven {
    let cancel = agent.cancel_token();
    let mut signalled = false;
    let mut stopped: Option<Sig> = None;
    let result = {
        let turn = agent.run_turn(true);
        tokio::pin!(turn);
        loop {
            let sig = tokio::select! {
                r = &mut turn => break r,
                sig = signals.next() => {
                    if signalled {
                        std::process::exit(128 + match sig {
                            Sig::Int => libc::SIGINT,
                            Sig::Term => libc::SIGTERM,
                        });
                    }
                    signalled = true;
                    sig
                }
                sig = commands() => sig,
            };
            if stopped != Some(Sig::Term) {
                stopped = Some(sig);
            }
            cancel.cancel();
        }
    };
    match &result {
        // A signal that lands as the turn ends on its own changes nothing: only a turn that
        // ran `interrupted()` is rewritten.
        Ok(outcome) if outcome.status == SessionStatus::Interrupted => match stopped {
            Some(Sig::Term) => {
                let _ = agent.write_final(outcome);
            }
            Some(Sig::Int) => {
                let _ = agent.set_idle();
            }
            None => {}
        },
        // The turn failed instead of reporting the cancellation; the exit is still an
        // interrupt, so record it as one.
        Err(_) if stopped == Some(Sig::Term) => {
            if let Ok(outcome) = agent.interrupted() {
                let _ = agent.write_final(&outcome);
            }
        }
        _ => {}
    }
    if stopped == Some(Sig::Int) {
        // A cancelled token stays cancelled.
        agent.rearm();
    }
    Driven { result, stopped }
}

/// Runs one turn and prints how it ended.
async fn run_one_turn(ui: &Ui, agent: &mut Agent, signals: &mut Signals) -> TurnEnd {
    ui.printer.begin_turn();
    let Driven { result, stopped } = drive_turn(agent, signals, std::future::pending).await;
    ui.printer.end_line();
    match result {
        Ok(outcome) => {
            report(ui, &outcome);
            if outcome.status == SessionStatus::Interrupted && stopped == Some(Sig::Int) {
                eprintln!("barehand: interrupted; the session can be resumed");
            }
        }
        Err(e) => eprintln!("barehand: {e}"),
    }
    if stopped == Some(Sig::Term) {
        TurnEnd::Terminated
    } else {
        TurnEnd::Finished
    }
}

/// Shows the end of a turn. A streamed reply is already on the screen.
fn report(ui: &Ui, outcome: &TurnOutcome) {
    match outcome.status {
        SessionStatus::Replied | SessionStatus::Done => {
            if !ui.printer.streamed() && !outcome.text.is_empty() {
                println!("{}", outcome.text);
            }
        }
        SessionStatus::Interrupted => {}
        other => eprintln!("barehand: {}: {}", status_name(other), outcome.text),
    }
}

/// `SIGTERM` at the prompt: `interrupted()`, final record, exit `143`.
pub(crate) fn terminate(agent: &mut Agent) -> i32 {
    match agent.interrupted() {
        Ok(outcome) => {
            let _ = agent.write_final(&outcome);
        }
        // Not `eprintln!`: it panics when whoever read stderr is gone.
        Err(e) => {
            let _ = writeln!(std::io::stderr(), "barehand: {e}");
        }
    }
    143
}

// ----- slash commands -----

enum Command {
    Continue,
    Exit,
    Switch(Target),
}

fn command(ui: &Ui, agent: &mut Agent, cmd: &str) -> Command {
    let mut parts = cmd.split_whitespace();
    let name = parts.next().unwrap_or("");
    let args: Vec<&str> = parts.collect();
    match name {
        "exit" | "quit" => Command::Exit,
        "help" | "?" => {
            println!("{HELP}");
            Command::Continue
        }
        "model" => {
            model_command(agent, &args);
            Command::Continue
        }
        "context" => {
            println!("{}", context_report(agent));
            Command::Continue
        }
        "cost" => {
            println!("{}", cost_report(agent));
            Command::Continue
        }
        "new" => Command::Switch(Target::New),
        "fork" => Command::Switch(Target::Fork(agent.session().dir.clone())),
        "resume" => match args.first() {
            None => {
                let sessions = list_sessions(&ui.sessions.root);
                if sessions.is_empty() {
                    println!("no sessions yet");
                }
                for s in sessions.iter().take(10) {
                    println!("{}  {}  turn {}", s.id, s.status, s.turn);
                }
                Command::Continue
            }
            Some(prefix) => match find_by_prefix(&ui.sessions.root, prefix) {
                Ok(s) if s.dir == agent.session().dir => {
                    println!("already in session {}", s.id);
                    Command::Continue
                }
                // The current session stays open until the new one is built, so a failure
                // leaves it running.
                Ok(s) => Command::Switch(Target::Dir(s.dir)),
                Err(e) => {
                    eprintln!("barehand: {e}");
                    Command::Continue
                }
            },
        },
        other => {
            eprintln!("barehand: unknown command /{other}; /help lists them");
            Command::Continue
        }
    }
}

fn model_command(agent: &mut Agent, args: &[&str]) {
    let (provider, model) = match args {
        [] => {
            println!(
                "{} ({})",
                agent.config().effective_model(),
                serde_json::to_value(agent.config().provider)
                    .ok()
                    .and_then(|v| v.as_str().map(str::to_string))
                    .unwrap_or_default()
            );
            return;
        }
        [model] => (None, (*model).to_string()),
        [provider, model] => {
            match serde_json::from_value::<ProviderKind>(Value::String((*provider).to_string())) {
                Ok(p) => (Some(p), (*model).to_string()),
                Err(_) => {
                    eprintln!(
                        "barehand: unknown provider {provider}; use openai-responses, anthropic, or openai-chat"
                    );
                    return;
                }
            }
        }
        _ => {
            eprintln!("barehand: usage: /model [provider] <name>");
            return;
        }
    };
    match agent.switch_model(provider, Some(model.clone())) {
        Ok(()) => println!(
            "model is now {model} for this run; pass --model or set it in config.json to keep it"
        ),
        Err(e) => eprintln!("barehand: {e}"),
    }
}

fn context_report(agent: &Agent) -> String {
    let m = agent.meta();
    format!(
        "turn {}  items {}  context {} tokens  cached {}  cache writes {}",
        m.turn,
        agent.items().len(),
        m.last_context_tokens,
        m.last_cached_tokens,
        m.last_cache_write_tokens
    )
}

fn cost_report(agent: &Agent) -> String {
    let m = agent.meta();
    let cost = if m.cost_known {
        format!("${:.4}", m.cost_usd)
    } else {
        "unknown (no price for this model)".to_string()
    };
    format!(
        "cost {cost}  calls {}  input {}  cached {}  output {}",
        m.model_calls, m.input_tokens, m.cached_tokens, m.output_tokens
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cursor_counts_wrapped_rows() {
        let mut c = Cursor::default();
        c.advance("abcde", 5);
        assert_eq!(c.rows, 0, "exactly full: the wrap is deferred");
        c.advance("f", 5);
        assert_eq!(c.rows, 1);
        c.advance(&"x".repeat(10), 5);
        assert_eq!(c.rows, 3);
        c.advance("\nab", 5);
        assert_eq!(c.rows, 4);
        // Text arriving in pieces lands on the same row as the whole.
        let mut a = Cursor::default();
        let mut b = Cursor::default();
        let text = "hello wrapped\nworld of text";
        a.advance(text, 7);
        for ch in text.chars() {
            b.advance(&ch.to_string(), 7);
        }
        assert_eq!(a, b);
    }

    #[test]
    fn reset_sequence_moves_up_and_clears() {
        assert_eq!(reset_sequence(0), "\r\x1b[J");
        assert_eq!(reset_sequence(3), "\r\x1b[3A\x1b[J");
    }

    #[test]
    fn trust_decision_uses_deepest_registered_folder() {
        let dir = tempfile::tempdir().unwrap();
        let outer = dir.path().join("outer");
        let inner = outer.join("inner");
        std::fs::create_dir_all(&inner).unwrap();
        let mut projects = std::collections::BTreeMap::new();
        assert_eq!(trust_decision(&projects, &inner), None);
        projects.insert(outer.to_string_lossy().into_owned(), json!(true));
        assert_eq!(trust_decision(&projects, &inner), Some(true));
        projects.insert(inner.to_string_lossy().into_owned(), json!(false));
        assert_eq!(trust_decision(&projects, &inner), Some(false));
    }
}
