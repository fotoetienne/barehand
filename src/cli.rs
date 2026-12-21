//! Interactive terminal loop: slash commands, signal handling, and the folder trust
//! prompt. Compiled only with the `cli` feature.
//!
//! Input comes from `input.rs`: a multiline editor on a terminal, plain lines from a pipe.

use std::path::{Path, PathBuf};
use std::sync::Arc;

use serde_json::{Value, json};

use crate::agent::{Agent, AgentBuilder, AgentError, ModelSwitch, TurnOutcome, trust_decision};
use crate::config::{Config, PromptOverride, ProviderKind, SessionStatus, redact_url};
use crate::events::print_diagnostic;
use crate::input::{Input, Read};
use crate::journal::status_name;
use crate::markdown::sanitize;
use crate::output::{Printer, SessionPrinter, Shown};
use crate::session::{Session, write_json_atomic};

/// Loads the effective configuration for a new session (`None`) or for the session in a
/// directory, with command-line overrides applied. Warnings are the loader's business. After
/// the first session was opened it is given its provider: another one does not get the
/// overrides that belong to that provider. For a fork of the running session it is also given
/// the provider that one uses, which the files may not name.
pub type ConfigLoader = Box<
    dyn Fn(Option<&Path>, Option<ProviderKind>, Option<ProviderKind>) -> Result<Config, String>,
>;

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
/model [provider] <name>  switch model (and provider, which converts the history)
      --api-base <url>    with a provider: where it is, if not at its usual address
      --api-key-env <var> with a provider: the variable with its key
      --send-headers      with a provider: also send it your custom headers
/new                      start a new session
/resume [prefix]          list sessions, or switch to the one starting with prefix
/fork                     continue in a copy of this session
/session                  show this session's id, directory, and cache key
/context                  show context size and cache state
/cost                     show tokens and cost so far
/output [n]               show the full output of tool call n, or of the last one
/exit                     leave (Ctrl-D also works)
Ctrl-J or Shift-Enter starts a new line; Up and Ctrl-R bring back earlier prompts.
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
    input: &mut Input,
    signals: &mut Signals,
) -> Trust {
    if trust_decision(&cfg.projects, &cfg.workdir).is_some() {
        return Trust::Go(None);
    }
    let question = format!(
        "barehand: trust {}? AGENTS.md, CLAUDE.md, and skills in it will be loaded into the prompt. [y/N] ",
        cfg.workdir.display()
    );
    let answer = match input.answer(&question, signals).await {
        Read::Text(a) => a,
        Read::Eof => return Trust::Go(None),
        Read::Interrupted => return Trust::Interrupted,
        Read::Terminate => return Trust::Terminate,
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
    /// A copy of the session in this directory. `running` is the provider it uses, if it is
    /// the open one.
    Fork {
        dir: PathBuf,
        running: Option<ProviderKind>,
    },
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
                Target::Fork { dir, running: None }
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
    /// The provider of the first session, which the command line was written for. Unset until
    /// it is open.
    pub first_provider: std::sync::OnceLock<ProviderKind>,
}

impl Sessions {
    /// The configuration `target` will run with.
    pub fn config(&self, target: &Target) -> Result<Config, String> {
        match target {
            Target::New => self.load(None, None),
            Target::Dir(dir) => self.load(Some(dir), None),
            Target::Fork { dir, running } => self.load(Some(dir), *running),
        }
    }

    fn load(&self, dir: Option<&Path>, running: Option<ProviderKind>) -> Result<Config, String> {
        (self.load_config)(dir, self.first_provider.get().copied(), running)
    }

    /// The session `start` names.
    pub fn resolve(&self, start: &Start) -> Result<Target, String> {
        resolve_start(start, &self.root, || {
            self.load(None, None).map(|c| c.workdir)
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
        let mut forked = None;
        let (mut builder, override_prompt) = match target {
            Target::New => (Agent::create(&self.root, self.load(None, None)?), true),
            Target::Dir(dir) => {
                let cfg = self.load(Some(&dir), None)?;
                (Agent::open(dir).config(cfg), override_prompt)
            }
            Target::Fork {
                dir: parent,
                running,
            } => {
                let (child, cfg) = Session::fork_and_load(&parent, &self.root, |dir| {
                    self.load(Some(dir), running)
                })?;
                forked = Some(child.dir.clone());
                (Agent::open(child.dir).config(cfg), override_prompt)
            }
        };
        if let Some(change) = self.prompt_override.as_ref().filter(|_| override_prompt) {
            builder = builder.prompt_override(change.clone());
        }
        let agent = observe(builder.barehand_home(&self.home).interactive(true))
            .build()
            .map_err(|e| {
                if let Some(dir) = forked {
                    Session::discard_fork(&dir);
                }
                e.to_string()
            })?;
        self.first_provider.get_or_init(|| agent.config().provider);
        Ok(agent)
    }
}

struct Ui {
    sessions: Sessions,
    printer: Arc<Printer>,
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
    pub(crate) int: tokio::signal::unix::Signal,
    pub(crate) term: tokio::signal::unix::Signal,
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
    let mut input = Input::new(&home);

    let ui = Ui {
        sessions: Sessions {
            root: home.join("sessions"),
            home,
            load_config,
            prompt_override,
            first_provider: std::sync::OnceLock::new(),
        },
        printer: Arc::new(Printer::stdout()),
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
    let (mut agent, mut pending) = match switch(&ui, target, true, &mut input, &mut signals).await {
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
        let is_initial = initial.is_some();
        let line = match initial.take().or_else(|| pending.take()) {
            Some(line) => {
                eprint!("> ");
                input.remember(&line).await;
                line
            }
            None => match input.message(&mut signals).await {
                Read::Text(line) => line,
                // Ctrl-C at an idle prompt only abandons what was being typed.
                Read::Interrupted => continue,
                Read::Terminate => return terminate(&mut agent),
                Read::Eof => {
                    let _ = agent.set_idle();
                    return 0;
                }
            },
        };
        // The first message goes out verbatim: its indentation may matter.
        let line = if is_initial {
            eprintln!("{line}");
            line.as_str()
        } else if line.trim().contains('\n') {
            // So may that of a pasted first line.
            line.trim_start_matches('\n').trim_end()
        } else {
            line.trim()
        };
        if line.trim().is_empty() {
            continue;
        }
        // Commands take one line, so pasted text that starts with a path is a message. A line
        // end after the only line does not count: it comes with a copied command, and with one
        // typed before the editor was open.
        let is_message = is_initial || line.contains('\n');
        if let Some(cmd) = line.strip_prefix('/').filter(|_| !is_message) {
            match command(&ui, &mut agent, cmd, &mut signals).await {
                Command::Continue => {}
                Command::Terminate => return terminate(&mut agent),
                Command::Exit => {
                    let _ = agent.set_idle();
                    return 0;
                }
                Command::Switch(target) => {
                    match switch(&ui, target, false, &mut input, &mut signals).await {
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
    input: &mut Input,
    signals: &mut Signals,
) -> Switch {
    let cfg = match ui.sessions.config(&target) {
        Ok(c) => c,
        Err(e) => {
            eprintln!("barehand: {e}");
            return Switch::Failed;
        }
    };
    let (line, interrupted) = match ensure_trust(&ui.sessions.home, &cfg, input, signals).await {
        Trust::Go(line) => (line, false),
        Trust::Interrupted => (None, true),
        Trust::Terminate => return Switch::Terminate,
    };
    let printer = Arc::new(SessionPrinter::new(ui.printer.clone()));
    let reported = printer.clone();
    let opened = ui.sessions.open(target, override_prompt, |b| {
        b.on_event(move |ev| printer.event(ev))
            .confirm_events(move || reported.delivered())
    });
    match opened {
        Ok(mut agent) => {
            banner(&agent);
            // Opening it may have undone a switch. The user may leave without sending a message.
            agent.report_edits_set_aside();
            input.set_history(agent.config().prompt_history);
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
    let Driven { result, stopped } = drive_turn(agent, signals, std::future::pending).await;
    ui.printer.end_turn();
    match result {
        Ok(outcome) => {
            report(&outcome);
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

/// Shows why a turn ended early. The printer has shown a reply already.
fn report(outcome: &TurnOutcome) {
    match outcome.status {
        SessionStatus::Replied | SessionStatus::Done | SessionStatus::Interrupted => {}
        other => eprintln!(
            "barehand: {}: {}",
            status_name(other),
            sanitize(&outcome.text)
        ),
    }
}

/// `SIGTERM` at the prompt: `interrupted()`, final record, exit `143`.
pub(crate) fn terminate(agent: &mut Agent) -> i32 {
    match agent.interrupted() {
        Ok(outcome) => {
            let _ = agent.write_final(&outcome);
        }
        Err(e) => print_diagnostic(&e.to_string()),
    }
    143
}

// ----- slash commands -----

enum Command {
    Continue,
    Exit,
    /// `SIGTERM` arrived.
    Terminate,
    Switch(Target),
}

/// Whether `entry` is the session `agent` has open. Compares directory names: the listed path
/// is relative when `BAREHAND_HOME` is, and a copied directory keeps the original's
/// `session_id`.
fn is_open(agent: &Agent, entry: &SessionEntry) -> bool {
    agent.session().dir.file_name() == entry.dir.file_name()
}

async fn command(ui: &Ui, agent: &mut Agent, cmd: &str, signals: &mut Signals) -> Command {
    let mut parts = cmd.split_whitespace();
    let name = parts.next().unwrap_or("");
    let args: Vec<&str> = parts.collect();
    match name {
        "exit" | "quit" => Command::Exit,
        "help" | "?" => {
            ui.printer.line(HELP);
            Command::Continue
        }
        "model" => {
            model_command(&ui.printer, agent, &args);
            Command::Continue
        }
        "session" => {
            ui.printer.line(&session_report(agent));
            Command::Continue
        }
        "context" => {
            ui.printer.line(&context_report(agent));
            Command::Continue
        }
        "cost" => {
            ui.printer.line(&cost_report(agent));
            Command::Continue
        }
        "output" => {
            if args.len() > 1 {
                eprintln!("barehand: usage: /output [number of a tool call]");
                return Command::Continue;
            }
            match ui.printer.show(args.first().copied(), signals).await {
                Shown::Done => Command::Continue,
                Shown::Terminate => Command::Terminate,
            }
        }
        "new" => Command::Switch(Target::New),
        "fork" => Command::Switch(Target::Fork {
            dir: agent.session().dir.clone(),
            running: Some(agent.config().provider),
        }),
        "resume" => match args.first() {
            None => {
                let sessions = list_sessions(&ui.sessions.root);
                if sessions.is_empty() {
                    ui.printer.line("no sessions yet");
                }
                // Opening a session does not make it recent, so the open one may be further down.
                for (i, s) in sessions.iter().enumerate() {
                    let current = is_open(agent, s);
                    if i < 10 || current {
                        let mark = if current { '*' } else { ' ' };
                        ui.printer
                            .line(&format!("{mark} {}  {}  turn {}", s.id, s.status, s.turn));
                    }
                }
                Command::Continue
            }
            Some(prefix) => match find_by_prefix(&ui.sessions.root, prefix) {
                Ok(s) if is_open(agent, &s) => {
                    ui.printer.line(&format!("already in session {}", s.id));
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

const MODEL_USAGE: &str = "usage: /model [provider] <name> [--api-base <url>] \
                           [--api-key-env <var>] [--send-headers]";

/// The arguments of `/model`.
fn parse_model_args(args: &[&str]) -> Result<ModelSwitch, String> {
    let mut to = ModelSwitch::default();
    let mut names = Vec::new();
    let mut args = args.iter();
    while let Some(arg) = args.next() {
        let mut value = || {
            let value = args.next().filter(|v| !v.starts_with("--"));
            value.map(|v| Some((*v).to_string())).ok_or(MODEL_USAGE)
        };
        match *arg {
            "--api-base" => to.api_base = value()?,
            "--api-key-env" => to.api_key_env = value()?,
            "--send-headers" => to.send_headers = true,
            flag if flag.starts_with("--") => return Err(MODEL_USAGE.to_string()),
            name => names.push(name),
        }
    }
    let provider =
        |name: &str| serde_json::from_value::<ProviderKind>(Value::String(name.to_string())).ok();
    let model = match names[..] {
        // A provider without a model.
        [name] if provider(name).is_some() => return Err(MODEL_USAGE.to_string()),
        [model] => model,
        [name, model] => {
            let kind = provider(name).ok_or_else(|| {
                format!("unknown provider {name}; use openai-responses, anthropic, or openai-chat")
            })?;
            to.provider = Some(kind);
            model
        }
        _ => return Err(MODEL_USAGE.to_string()),
    };
    to.model = Some(model.to_string());
    Ok(to)
}

fn model_command(printer: &Printer, agent: &mut Agent, args: &[&str]) {
    if args.is_empty() {
        let cfg = agent.config();
        printer.line(&format!(
            "{} ({})",
            cfg.effective_model(),
            cfg.provider.name()
        ));
        return;
    }
    let to = match parse_model_args(args) {
        Ok(to) => to,
        Err(e) => {
            eprintln!("barehand: {e}");
            return;
        }
    };
    let old = agent.config().clone();
    let known: Vec<_> = agent.meta().provider_settings.keys().copied().collect();
    match agent.switch(to) {
        Ok(()) => printer.line(&switched_report(&old, agent.config(), &known)),
        Err(e @ AgentError::HeadersNotConfirmed { .. }) => {
            eprintln!("barehand: {e}. Add --send-headers to the command to allow it");
        }
        Err(e) => eprintln!("barehand: {e}"),
    }
}

/// What `/model` changed. Nothing was sent to a new provider yet, so the user can still go back.
/// `known` are the providers the session had settings of before.
fn switched_report(old: &Config, new: &Config, known: &[ProviderKind]) -> String {
    let model = new.effective_model();
    if old.provider == new.provider {
        // The settings recorded for a switched session go before those in `config.json`.
        let keep = if known.is_empty() {
            "pass --model or set it in config.json to keep it".to_string()
        } else {
            let provider = new.provider.name();
            format!("pass --provider {provider} --model {model} to keep it")
        };
        return format!("model is now {model} for this run; {keep}");
    }
    let key = if new.auth == "none" {
        "without a key".to_string()
    } else {
        format!("with the key {}", new.effective_api_key_env())
    };
    let mut report = format!(
        "model is now {model} ({}); requests go to {} {key}",
        new.provider.name(),
        redact_url(new.effective_api_base()),
    );
    let mut unused = Vec::new();
    if !old.request_extra.is_empty() {
        unused.push("request_extra");
    }
    if old.service_tier.is_some() {
        unused.push("service_tier");
    }
    if old.max_output_tokens.is_some() {
        unused.push("max_output_tokens");
    }
    if old.context_window.is_some() {
        unused.push("context_window");
    }
    if !unused.is_empty() {
        report.push_str(&format!(
            "\nnot used here, as set for {}: {}",
            old.provider.name(),
            unused.join(", ")
        ));
    }
    if known.contains(&new.provider) {
        report.push_str(
            "\nif config.json names this provider, a resumed session or a fork uses the model, \
             address, and key set there",
        );
    }
    report
}

fn session_report(agent: &Agent) -> String {
    let m = agent.meta();
    format!(
        "session  {}\ndir      {}\ncache    {}",
        m.session_id,
        agent.session().dir.display(),
        m.cache_key
    )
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
