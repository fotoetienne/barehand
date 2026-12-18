//! Interactive terminal loop: streaming output, slash commands, signal handling, and the
//! folder trust prompt. Compiled only with the `cli` feature.
//!
//! Input is read line by line from stdin, so the loop works on a terminal (the terminal does
//! the line editing) and from a pipe alike.

use std::io::{IsTerminal, Write};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};

use serde_json::{Value, json};
use tokio::sync::mpsc::UnboundedReceiver;

use crate::StreamEvent;
use crate::agent::{Agent, AgentError, TurnOutcome, trust_decision};
use crate::config::{Config, ProviderKind, SessionStatus};
use crate::journal::status_name;
use crate::session::{Session, write_json_atomic};

/// Loads the effective configuration for a new session (`None`) or for the session in a
/// directory, with command-line overrides applied. Warnings are the loader's business.
pub type ConfigLoader = Box<dyn Fn(Option<&Path>) -> Result<Config, String>>;

/// Which session the loop starts in.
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

// ----- streaming output -----

/// Writes streamed text to stdout and takes it back on `StreamEvent::Reset`.
pub struct StreamPrinter {
    tty: bool,
    state: Mutex<PrinterState>,
}

#[derive(Default)]
struct PrinterState {
    /// Newlines printed since the response began.
    lines: usize,
    /// Text is on the current line or screen (cleared by `Completed` and `Reset`).
    printed: bool,
    /// Some text of this turn was shown and kept.
    streamed: bool,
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
            st.lines = 0;
        }
    }

    pub fn event(&self, ev: StreamEvent) {
        let mut st = self.lock();
        match ev {
            StreamEvent::TextDelta(t) => {
                st.lines += t.matches('\n').count();
                st.printed = true;
                st.streamed = true;
                let mut out = std::io::stdout().lock();
                let _ = out.write_all(t.as_bytes());
                let _ = out.flush();
            }
            StreamEvent::Reset => {
                if self.tty {
                    let mut out = std::io::stdout().lock();
                    let _ = out.write_all(reset_sequence(st.lines).as_bytes());
                    let _ = out.flush();
                } else if st.printed {
                    eprintln!("\n[retrying]");
                }
                st.lines = 0;
                st.printed = false;
                st.streamed = false;
            }
            StreamEvent::Completed => {
                if st.printed {
                    println!();
                    st.printed = false;
                    st.lines = 0;
                }
            }
            StreamEvent::ReasoningDelta(_) | StreamEvent::ReasoningPartDone => {}
        }
    }
}

// ----- stdin -----

/// Lines from stdin, read on a thread so the loop can keep watching signals.
fn spawn_stdin_reader() -> UnboundedReceiver<String> {
    let (tx, rx) = tokio::sync::mpsc::unbounded_channel();
    std::thread::spawn(move || {
        let stdin = std::io::stdin();
        loop {
            let mut line = String::new();
            match stdin.read_line(&mut line) {
                Ok(0) | Err(_) => break,
                Ok(_) => {
                    let trimmed = line.trim_end_matches(['\n', '\r']).to_string();
                    if tx.send(trimmed).is_err() {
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
            return Trust::Go(None);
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

// ----- the loop -----

struct Ui {
    home: PathBuf,
    root: PathBuf,
    load_config: ConfigLoader,
    printer: Arc<StreamPrinter>,
}

impl Ui {
    fn observer(&self) -> impl Fn(StreamEvent) + Send + Sync + 'static + use<> {
        let printer = self.printer.clone();
        move |ev| printer.event(ev)
    }

    fn create(&self) -> Result<Agent, String> {
        let cfg = (self.load_config)(None)?;
        Agent::create(&self.root, cfg)
            .barehand_home(&self.home)
            .interactive(true)
            .on_stream(self.observer())
            .build()
            .map_err(|e| e.to_string())
    }

    fn open(&self, dir: &Path) -> Result<Agent, String> {
        let cfg = (self.load_config)(Some(dir))?;
        Agent::open(dir)
            .barehand_home(&self.home)
            .config(cfg)
            .interactive(true)
            .on_stream(self.observer())
            .build()
            .map_err(|e| e.to_string())
    }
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
struct Signals {
    int: tokio::signal::unix::Signal,
    term: tokio::signal::unix::Signal,
}

#[cfg(unix)]
impl Signals {
    fn new() -> std::io::Result<Self> {
        use tokio::signal::unix::{SignalKind, signal};
        Ok(Self {
            int: signal(SignalKind::interrupt())?,
            term: signal(SignalKind::terminate())?,
        })
    }
}

/// Which signal arrived.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Sig {
    Int,
    Term,
}

async fn run_async(opts: Options) -> i32 {
    let Options {
        home,
        load_config,
        start,
    } = opts;
    let mut signals = match Signals::new() {
        Ok(s) => s,
        Err(e) => {
            eprintln!("barehand: cannot install signal handlers: {e}");
            return 1;
        }
    };
    let mut lines = spawn_stdin_reader();
    let tty = std::io::stdout().is_terminal();
    let printer = Arc::new(StreamPrinter::new(tty));

    // Trust is decided before the first session exists, so the context block of its first
    // message already knows about it.
    let first_cfg = match (load_config)(None) {
        Ok(c) => c,
        Err(e) => {
            eprintln!("barehand: {e}");
            return 1;
        }
    };
    let mut pending = match ensure_trust(&home, &first_cfg, &mut lines, &mut signals).await {
        Trust::Go(line) => line,
        Trust::Terminate => return 143,
    };
    let root = home.join("sessions");
    let ui = Ui {
        home: home.clone(),
        root: root.clone(),
        load_config,
        printer,
    };

    let opened = match start {
        Start::New => ui.create(),
        Start::Continue => match latest_in(&root, &first_cfg.workdir) {
            Some(s) => ui.open(&s.dir),
            None => Err(format!(
                "no session to continue in {}",
                first_cfg.workdir.display()
            )),
        },
        Start::Resume { prefix, fork } => find_by_prefix(&root, &prefix).and_then(|s| {
            if fork {
                let child = Session::fork(&s.dir, &root).map_err(|e| e.to_string())?;
                ui.open(&child.dir)
            } else {
                ui.open(&s.dir)
            }
        }),
    };
    let mut agent = match opened {
        Ok(a) => a,
        Err(e) => {
            eprintln!("barehand: {e}");
            return 1;
        }
    };
    banner(&agent);

    loop {
        eprint!("> ");
        let _ = std::io::stderr().flush();
        let line = tokio::select! {
            l = async {
                match pending.take() {
                    Some(line) => Some(line),
                    None => lines.recv().await,
                }
            } => l,
            _ = signals.int.recv() => {
                // Ctrl-C at an idle prompt only abandons the line being typed.
                eprintln!();
                continue;
            }
            _ = signals.term.recv() => return terminate(&mut agent),
        };
        let Some(line) = line else {
            let _ = agent.set_idle();
            return 0;
        };
        let line = line.trim();
        if line.is_empty() {
            continue;
        }
        if let Some(cmd) = line.strip_prefix('/') {
            match command(&ui, &mut agent, cmd) {
                Command::Continue => {}
                Command::Exit => {
                    let _ = agent.set_idle();
                    return 0;
                }
                Command::Replace(next) => {
                    let _ = agent.set_idle();
                    agent = *next;
                    banner(&agent);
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

enum TurnEnd {
    Finished,
    /// `SIGTERM`: state is saved, exit `143`.
    Terminated,
}

/// Runs one turn while watching signals. `SIGINT` cancels the turn and returns to the prompt;
/// `SIGTERM` cancels it and ends the process; a second signal while the first is still being
/// handled ends the process at once with `128 + signal`.
async fn run_one_turn(ui: &Ui, agent: &mut Agent, signals: &mut Signals) -> TurnEnd {
    ui.printer.begin_turn();
    let cancel = agent.cancel_token();
    let mut caught: Option<Sig> = None;
    let result = {
        let turn = agent.run_turn(true);
        tokio::pin!(turn);
        loop {
            tokio::select! {
                r = &mut turn => break r,
                _ = signals.int.recv() => {
                    if caught.is_some() {
                        std::process::exit(128 + libc::SIGINT);
                    }
                    caught = Some(Sig::Int);
                    cancel.cancel();
                }
                _ = signals.term.recv() => {
                    if caught.is_some() {
                        std::process::exit(128 + libc::SIGTERM);
                    }
                    caught = Some(Sig::Term);
                    cancel.cancel();
                }
            }
        }
    };
    ui.printer.end_line();
    match result {
        Ok(outcome) => {
            report(ui, &outcome);
            // A signal that lands as the turn ends on its own changes nothing: only a turn
            // that ran `interrupted()` is rewritten.
            if outcome.status == SessionStatus::Interrupted {
                match caught {
                    Some(Sig::Term) => {
                        let _ = agent.write_final(&outcome);
                    }
                    Some(Sig::Int) => {
                        let _ = agent.set_idle();
                        eprintln!("barehand: interrupted; the session can be resumed");
                    }
                    None => {}
                }
            }
            if caught == Some(Sig::Term) {
                return TurnEnd::Terminated;
            }
        }
        Err(e) => {
            eprintln!("barehand: {e}");
            if caught == Some(Sig::Term) {
                return TurnEnd::Terminated;
            }
        }
    }
    if caught.is_some() {
        // A cancelled token stays cancelled.
        agent.rearm();
    }
    TurnEnd::Finished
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
fn terminate(agent: &mut Agent) -> i32 {
    match agent.interrupted() {
        Ok(outcome) => {
            let _ = agent.write_final(&outcome);
        }
        Err(e) => eprintln!("barehand: {e}"),
    }
    143
}

// ----- slash commands -----

enum Command {
    Continue,
    Exit,
    Replace(Box<Agent>),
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
        "new" => replace(ui.create()),
        "fork" => {
            let parent = agent.session().dir.clone();
            match Session::fork(&parent, &ui.root) {
                Ok(child) => replace(ui.open(&child.dir)),
                Err(e) => {
                    eprintln!("barehand: cannot fork: {e}");
                    Command::Continue
                }
            }
        }
        "resume" => match args.first() {
            None => {
                let sessions = list_sessions(&ui.root);
                if sessions.is_empty() {
                    println!("no sessions yet");
                }
                for s in sessions.iter().take(10) {
                    println!("{}  {}  turn {}", s.id, s.status, s.turn);
                }
                Command::Continue
            }
            Some(prefix) => match find_by_prefix(&ui.root, prefix) {
                Ok(s) if s.dir == agent.session().dir => {
                    println!("already in session {}", s.id);
                    Command::Continue
                }
                Ok(s) => {
                    // The lock of the current session is released only when it is dropped,
                    // so a failure to open the target keeps the current one running.
                    replace(ui.open(&s.dir))
                }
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

fn replace(next: Result<Agent, String>) -> Command {
    match next {
        Ok(a) => Command::Replace(Box::new(a)),
        Err(e) => {
            eprintln!("barehand: {e}");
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
        Ok(()) => println!("model is now {model}"),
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
