//! Interactive terminal loop: slash commands, signal handling, and the folder trust
//! prompt. Compiled only with the `cli` feature.
//!
//! Input comes from `input.rs`: a multiline editor on a terminal, plain lines from a pipe.

use std::borrow::Cow;
use std::cell::{Cell, RefCell};
use std::collections::BTreeSet;
use std::ffi::{OsStr, OsString};
use std::path::{Component, Path, PathBuf};
#[cfg(unix)]
use std::sync::atomic::{AtomicBool, AtomicI32, AtomicU64, Ordering};
#[cfg(not(unix))]
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};
use std::time::{Duration, Instant};

use barehand_core::cache_state::CacheClock;
use serde_json::{Value, json};
use tokio_util::sync::CancellationToken;

use crate::activity::{Activity, Label};
use crate::agent::{
    Agent, AgentBuilder, AgentError, EditSeen, MessageQueue, ModelSwitch, TurnOutcome,
    default_user_home, trust_decision, trust_root, trust_root_by, trusted_root,
};
#[cfg(unix)]
use crate::agent::{HANGUP_WINDOW, HangupWindow};
use crate::attach;
use crate::cache_entries::{accepted_calls, live_entries};
use crate::calltrace::{CallTraceError, TraceReader, default_trace_dir};
use crate::config::{
    CacheState, Config, GOOGLE_ADC, Meta, Notify, PromptOverride, ProviderKind, SessionStatus,
    min_cache_tokens, redact_url,
};
use crate::digest::{digest, read_first_prompt};
use crate::events::{print_diagnostic, try_eprintln};
use crate::extensions::compaction::CompactionOutcome;
use crate::extensions::snapshots::UndoOutcome;
use crate::input::{Control, Ended, Input, Picked, Read, Typed, exit_now};
use crate::journal::{now_ts, status_name};
use crate::markdown::sanitize;
use crate::message::{ImageAttachment, ImageError, ImageReader, UserMessage};
use crate::output::{Printer, SessionPrinter, Shown};
use crate::picker::{Row, one_line};
use crate::providers::wire_indices;
use crate::resume::{
    ColdPolicy, ResumeDecision, continued_in, end_of_chain, format_age, format_tokens,
    latest_savepoint, title_of,
};
use crate::savepoint::{SavepointAttempt, SavepointOutcome};
use crate::session::{Session, SkillPlaces, write_json_atomic};
use crate::shell::{Attached, Ran, UserCommand};
use crate::transcript::{estimate_items_tokens, parse_items};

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
        /// Open this very session, also if another one continues it.
        exact: bool,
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
    /// What to do with a prompt to a session whose prompt cache has expired.
    /// [`ColdPolicy::Fresh`] is for the first prompt to the session started in.
    pub cold: ColdPolicy,
}

/// The commands that are built in. [`builtin`] reads their names, [`help`] prints them, and `Tab`
/// completes them.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Builtin {
    Help,
    Model,
    New,
    Resume,
    Fork,
    Edit,
    Compact,
    Undo,
    Reopen,
    Session,
    Context,
    Cost,
    Output,
    Paste,
    Exit,
}

struct BuiltinHelp {
    command: Builtin,
    /// What the user can call it.
    names: &'static [&'static str],
    help: &'static str,
}

const BUILTINS: &[BuiltinHelp] = &[
    BuiltinHelp {
        command: Builtin::Help,
        names: &["help", "?"],
        help: "/help                     show this list",
    },
    BuiltinHelp {
        command: Builtin::Model,
        names: &["model"],
        help: "\
/model [provider] <name>  switch model (and provider, which converts the history); <name> can
                          be a preset from config.json
      --api-base <url>    with a provider: where it is, if not at its usual address
      --api-key-env <var> with a provider: the variable with its key
      --send-headers      with a provider: also send it your custom headers
      --no-key            with a provider: send it no key",
    },
    BuiltinHelp {
        command: Builtin::New,
        names: &["new"],
        help: "/new                      start a new session",
    },
    BuiltinHelp {
        command: Builtin::Resume,
        names: &["resume"],
        help: "/resume [prefix]          choose a session, or switch to the one starting with prefix",
    },
    BuiltinHelp {
        command: Builtin::Fork,
        names: &["fork"],
        help: "/fork                     continue in a copy of this session",
    },
    BuiltinHelp {
        command: Builtin::Edit,
        names: &["edit"],
        help: "/edit                     open transcript.json in $VISUAL or $EDITOR",
    },
    BuiltinHelp {
        command: Builtin::Compact,
        names: &["compact"],
        help: "/compact                  replace the older part of the conversation with a summary",
    },
    BuiltinHelp {
        command: Builtin::Undo,
        names: &["undo"],
        help: "\
/undo                     put the files back to how they were before the last turn
      --force             also those that have changed since; they are saved first",
    },
    BuiltinHelp {
        command: Builtin::Reopen,
        names: &["reopen"],
        help: "/reopen                   go back to the session that a fresh one was started for",
    },
    BuiltinHelp {
        command: Builtin::Session,
        names: &["session"],
        help: "/session                  show this session's id, directory, and cache key",
    },
    BuiltinHelp {
        command: Builtin::Context,
        names: &["context"],
        help: "/context                  show context size and cache state",
    },
    BuiltinHelp {
        command: Builtin::Cost,
        names: &["cost"],
        help: "/cost                     show tokens and cost so far",
    },
    BuiltinHelp {
        command: Builtin::Output,
        names: &["output"],
        help: "/output [n]               show the full output of tool call n, or of the last one;
                          while a turn runs, at most its last 200 lines",
    },
    BuiltinHelp {
        command: Builtin::Paste,
        names: &["paste"],
        help: "/paste [message]          attach the image on the clipboard to message, or to the prompt",
    },
    BuiltinHelp {
        command: Builtin::Exit,
        names: &["exit", "quit"],
        help: "/exit                     leave (Ctrl-D also works)",
    },
];

const MORE_HELP: &str = "\
/<skill> [arguments]      have the model use one of your skills, or of this project if trusted
!<command>                run a shell command here; the model does not see it
!!<command>               also add it and its output to your next message; !! alone drops them
Tab completes commands, skills, and the path after an @.
Ctrl-J or Shift-Enter starts a new line; Up and Ctrl-R bring back earlier prompts.
@path/to/image.png in a message, or a dropped file, attaches an image; Ctrl-V attaches the one
on the clipboard, also while a turn runs.
Ctrl-C interrupts the running turn; the session stays resumable.
What you send while a turn runs is queued: the model gets it with its next call.
Of the commands, /help, /session, /context, /cost, and /output work then; ! commands do not.";

fn help() -> String {
    let mut lines: Vec<&str> = BUILTINS.iter().map(|b| b.help).collect();
    lines.push(MORE_HELP);
    lines.join("\n")
}

fn builtin(name: &str) -> Option<Builtin> {
    let found = BUILTINS.iter().find(|b| b.names.contains(&name));
    found.map(|b| b.command)
}

/// Whether `name` is a built-in command, also by one of its other names.
pub(crate) fn is_builtin(name: &str) -> bool {
    builtin(name).is_some()
}

/// The name of each built-in command, without its other names.
pub(crate) fn builtin_names() -> impl Iterator<Item = &'static str> {
    BUILTINS.iter().map(|b| b.names[0])
}

// ----- signals at the end -----

/// Makes `SIGINT`, `SIGTERM`, and `SIGHUP` end the process at once with `128 + signal`.
/// Called when the run is over and saved: there is nothing left to cancel, and writing the
/// result may block on a reader that stopped draining stdout. An ignored `SIGHUP` (`nohup`)
/// stays ignored.
#[cfg(unix)]
pub fn exit_on_signals() {
    exit_on(&[libc::SIGINT, libc::SIGTERM, libc::SIGHUP]);
}

/// [`exit_on_signals`] for `signals` only.
#[cfg(unix)]
pub(crate) fn exit_on(signals: &[libc::c_int]) {
    extern "C" fn exit_now(sig: libc::c_int) {
        // SAFETY: `_exit` is async-signal-safe.
        unsafe { libc::_exit(128 + sig) }
    }
    for &sig in signals {
        if sig == libc::SIGHUP && crate::agent::signal_ignored(sig) {
            continue;
        }
        // SAFETY: the handler only calls `_exit`.
        unsafe { libc::signal(sig, exit_now as *const () as libc::sighandler_t) };
    }
}

#[cfg(not(unix))]
pub fn exit_on_signals() {}

/// Takes the place of [`exit_on_signals`] when a `SIGHUP` ended the run. A `SIGINT` or `SIGTERM`
/// that was sent together with it must not cut off the last output, but a later one ends the
/// process as soon as everything is saved. The signal handler itself notes when a signal arrives,
/// so none gets lost between the handlers of the run and those for the last output, however busy
/// the machine is.
pub struct LateSignals(#[cfg(unix)] Arc<Late>);

#[cfg(unix)]
struct Late {
    start: Instant,
    /// When the last `SIGHUP` arrived, in nanoseconds since `start`; 0 before the first. A
    /// repeated one restarts the window on purpose, as [`HangupWindow::open`] does: a signal can
    /// have been sent together with that one too.
    hangup: AtomicU64,
    /// The first `SIGINT` or `SIGTERM` more than [`HANGUP_WINDOW`] after it, or 0.
    late: AtomicI32,
    saved: AtomicBool,
}

/// Whether a `SIGINT` or `SIGTERM` that arrives at `now` was sent after the `SIGHUP` that arrived
/// at `hangup` (0: none has), and not together with it. Both as in [`Late::hangup`].
#[cfg(unix)]
fn is_late(hangup: u64, now: u64) -> bool {
    hangup != 0 && now.saturating_sub(hangup) > HANGUP_WINDOW.as_nanos() as u64
}

#[cfg(unix)]
impl Late {
    /// Never 0. Async-signal-safe, as `clock_gettime` is.
    fn now(&self) -> u64 {
        self.start.elapsed().as_nanos() as u64 + 1
    }

    /// Runs in the signal handler: it may only use atomics, the clock, and `_exit`.
    fn arrived(&self, sig: libc::c_int) {
        if sig == libc::SIGHUP {
            self.hangup.store(self.now(), Ordering::SeqCst);
            return;
        }
        // `hangup` first, so that `now` is not the earlier one.
        let hangup = self.hangup.load(Ordering::SeqCst);
        if !is_late(hangup, self.now()) {
            return;
        }
        let _ = self
            .late
            .compare_exchange(0, sig, Ordering::SeqCst, Ordering::SeqCst);
        // `saved` is set before `late` is read there, so one of the two sees the signal.
        if self.saved.load(Ordering::SeqCst) {
            self.exit_if_late();
        }
    }

    fn exit_if_late(&self) {
        let sig = self.late.load(Ordering::SeqCst);
        if sig != 0 {
            // SAFETY: `_exit` is async-signal-safe.
            unsafe { libc::_exit(128 + sig) }
        }
    }
}

#[cfg(unix)]
impl LateSignals {
    /// Runs `install`, which installs the handlers of the run, and watches for the rest of the
    /// process. A `SIGHUP` is noted before those handlers see it, so the run cannot act on one
    /// that is not noted yet. One that arrives during this call kills the process, as before it.
    /// Watches nothing if `SIGHUP` is ignored (`nohup`).
    pub fn watch<T, E: From<std::io::Error>>(
        install: impl FnOnce() -> Result<T, E>,
    ) -> Result<(T, Self), E> {
        let late = Arc::new(Late {
            start: Instant::now(),
            hangup: AtomicU64::new(0),
            late: AtomicI32::new(0),
            saved: AtomicBool::new(false),
        });
        let note = |sig| {
            let late = late.clone();
            // SAFETY: `arrived` is async-signal-safe.
            unsafe { signal_hook_registry::register(sig, move || late.arrived(sig)) }
        };
        let watches = !crate::agent::signal_ignored(libc::SIGHUP);
        if watches {
            // Actions run in the order in which they were registered.
            note(libc::SIGHUP)?;
        }
        let installed = install()?;
        if watches {
            note(libc::SIGINT)?;
            note(libc::SIGTERM)?;
            if late.hangup.load(Ordering::SeqCst) != 0 {
                // The handlers of the run may have missed it.
                // SAFETY: plain calls; the default action ends the process.
                unsafe {
                    libc::signal(libc::SIGHUP, libc::SIG_DFL);
                    libc::raise(libc::SIGHUP);
                }
            }
        }
        Ok((installed, Self(late)))
    }

    /// Call it when a `SIGHUP` ended the run and everything is saved. Ends the process with
    /// `128 + signal` if a late `SIGINT` or `SIGTERM` has arrived, and from now on at once when
    /// one does. A repeated `SIGHUP` has no effect.
    pub(crate) fn exit_on_late(&self) {
        self.0.saved.store(true, Ordering::SeqCst);
        self.0.exit_if_late();
    }

    /// Like that, but a `SIGHUP` ends the process too after a moment. Until then it can be the
    /// second one of a closed terminal, which must not cut off the last output.
    pub fn exit_on_signals_after_hangup(&self) {
        self.exit_on_late();
        let later = std::thread::Builder::new().spawn(|| {
            std::thread::sleep(HANGUP_WINDOW);
            exit_on(&[libc::SIGHUP]);
        });
        if later.is_err() {
            exit_on(&[libc::SIGHUP]);
        }
    }
}

#[cfg(not(unix))]
impl LateSignals {
    pub fn watch<T, E: From<std::io::Error>>(
        install: impl FnOnce() -> Result<T, E>,
    ) -> Result<(T, Self), E> {
        Ok((install()?, Self()))
    }

    pub fn exit_on_signals_after_hangup(&self) {}
}

// ----- folder trust -----

/// Records a trust decision for `workdir` in `$BAREHAND_HOME/config.json`, keeping every
/// other key.
pub fn record_trust(home: &Path, workdir: &Path, trusted: bool) -> Result<(), AgentError> {
    set_trust(home, workdir, trusted).map(drop)
}

/// [`record_trust`], which also returns the folders below `workdir` whose own entry decides
/// otherwise.
fn set_trust(home: &Path, workdir: &Path, trusted: bool) -> Result<BTreeSet<PathBuf>, AgentError> {
    let mut exceptions = BTreeSet::new();
    edit_projects(home, |projects| {
        let folder = std::fs::canonicalize(workdir)?;
        let key = folder.to_string_lossy().into_owned();
        // An entry that reaches the folder through a link could win over the new one.
        projects.retain(|path, _| *path == key || !names_folder(path, &folder));
        projects.insert(key, Value::Bool(trusted));
        let all = projects.clone().into_iter().collect();
        exceptions = projects
            .keys()
            .filter_map(|path| std::fs::canonicalize(path).ok())
            .filter(|path| {
                path.starts_with(&folder)
                    && trust_root(&all, path) == Some((path.clone(), !trusted))
            })
            .collect();
        Ok(true)
    })?;
    Ok(exceptions)
}

/// Whether the `projects` key `path` stands for `folder`, a path from [`resolve_folder`].
/// A relative one stands for no folder, see [`trust_root_by`].
fn names_folder(path: &str, folder: &Path) -> bool {
    let path = Path::new(path);
    path.is_absolute() && resolve_folder(path).is_ok_and(|p| p == folder)
}

/// The absolute path of `dir`, which may no longer exist, without `..`, and without links in the
/// part that exists.
fn resolve_folder(dir: &Path) -> std::io::Result<PathBuf> {
    if let Ok(real) = std::fs::canonicalize(dir) {
        return Ok(real);
    }
    let mut resolved = PathBuf::new();
    for component in std::path::absolute(dir)?.components() {
        match component {
            // `resolved` has no links that this could be relative to.
            Component::ParentDir => {
                resolved.pop();
            }
            Component::Normal(name) => {
                resolved.push(name);
                if let Ok(real) = std::fs::canonicalize(&resolved) {
                    resolved = real;
                }
            }
            other => resolved.push(other),
        }
    }
    Ok(resolved)
}

/// Runs `edit` on `projects` in `$BAREHAND_HOME/config.json`, and saves the file if it returns
/// `true`.
fn edit_projects(
    home: &Path,
    edit: impl FnOnce(&mut serde_json::Map<String, Value>) -> Result<bool, AgentError>,
) -> Result<(), AgentError> {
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
    let projects = obj.entry("projects").or_insert_with(|| json!({}));
    let Some(projects) = projects.as_object_mut() else {
        return Err(AgentError::Other(format!(
            "`projects` in {} is not an object",
            path.display()
        )));
    };
    if edit(projects)? {
        write_json_atomic(&path, &root)?;
    }
    Ok(())
}

/// What `barehand trust` does with the decision for a folder.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TrustChange {
    Trust,
    Decline,
    Remove,
}

/// `barehand trust`: changes the trust decision for `dir` and prints the result. Returns the
/// exit code.
pub fn change_trust(home: &Path, dir: &Path, change: TrustChange) -> i32 {
    // Keeps a model from trusting a folder in passing. Its shell can unset the variable or edit
    // `config.json`, so this is no security boundary.
    if std::env::var_os("BAREHAND_SESSION").is_some() {
        try_eprintln!(
            "barehand: `barehand trust` does not run inside a barehand session (BAREHAND_SESSION \
             is set): whether to trust a folder is for the user to decide, in a shell of their own"
        );
        return 1;
    }
    let report = match change {
        TrustChange::Trust => decide_trust(home, dir, true),
        TrustChange::Decline => decide_trust(home, dir, false),
        TrustChange::Remove => remove_trust(home, dir),
    };
    print_result(report.map(String::into_bytes))
}

fn decide_trust(home: &Path, dir: &Path, trusted: bool) -> Result<String, String> {
    let folder =
        std::fs::canonicalize(dir).map_err(|e| format!("cannot find the folder {dir:?}: {e}"))?;
    if !folder.is_dir() {
        return Err(format!("{folder:?} is not a folder"));
    }
    if folder.to_str().is_none() {
        return Err(format!(
            "cannot record {folder:?}: its path is not valid UTF-8"
        ));
    }
    let exceptions = set_trust(home, &folder, trusted)
        .map_err(|e| format!("cannot save the trust decision: {e}"))?;
    let done = if trusted { "trusted" } else { "not trusting" };
    let mut report = format!("{done} {folder:?} and the folders below it");
    if !exceptions.is_empty() {
        let exceptions: Vec<_> = exceptions.iter().map(|p| format!("{p:?}")).collect();
        report.push_str(", except those with their own decision: ");
        report.push_str(&exceptions.join(", "));
    }
    report.push('\n');
    Ok(report)
}

/// Removes the decision recorded for `dir` itself, which may no longer exist.
fn remove_trust(home: &Path, dir: &Path) -> Result<String, String> {
    let folder = resolve_folder(dir).map_err(|e| format!("cannot resolve {dir:?}: {e}"))?;
    // Taking the lock would create `home`.
    if !home.join("config.json").exists() {
        return Ok(format!("no trust decision is recorded for {folder:?}\n"));
    }
    let mut removed = false;
    let mut left = None;
    edit_projects(home, |projects| {
        let before = projects.len();
        projects.retain(|path, _| !names_folder(path, &folder));
        removed = projects.len() < before;
        // Also counts missing folders, whose decisions apply once they exist again.
        let rest = projects.clone().into_iter().collect();
        left = trust_root_by(&rest, &folder, resolve_folder);
        Ok(removed)
    })
    .map_err(|e| format!("cannot remove the trust decision: {e}"))?;
    let mut report = if removed {
        format!("removed the trust decision for {folder:?}\n")
    } else {
        format!("no trust decision is recorded for {folder:?}\n")
    };
    if let Some((above, trusted)) = left {
        let decision = if trusted { "trusted" } else { "declined" };
        report.push_str(&format!(
            "it is still {decision}, because of the decision for {above:?}\n"
        ));
    }
    Ok(report)
}

/// How the trust prompt ended.
enum Trust {
    /// Go on. A line that was not an answer is handed back as the first input.
    Go(Option<String>),
    /// `Ctrl-C`: go on untrusted, but send nothing the user has not typed since.
    Interrupted,
    /// `SIGTERM` or `SIGHUP` arrived: exit with its code.
    Terminate(Sig),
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
        Read::Terminate(sig) => return Trust::Terminate(sig),
    };
    let trusted = match answer.trim().to_ascii_lowercase().as_str() {
        "y" | "yes" => true,
        "n" | "no" => false,
        "" => return Trust::Go(None),
        _ => {
            try_eprintln!(
                "\nbarehand: not trusting {} this time",
                cfg.workdir.display()
            );
            return Trust::Go(Some(answer));
        }
    };
    match record_trust(home, &cfg.workdir, trusted) {
        Ok(()) => try_eprintln!(
            "barehand: {} {}",
            if trusted { "trusted" } else { "not trusting" },
            cfg.workdir.display()
        ),
        Err(e) => try_eprintln!("barehand: cannot save the trust decision: {e}"),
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
    /// The session that continues this one, if its cache had expired.
    pub continued_in: Option<String>,
    /// The title in `session.json`, as it is there: it can have control characters.
    pub title: Option<String>,
    /// What the session has cost, or `None` if that is not known.
    pub cost_usd: Option<f64>,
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
                continued_in: continued_in(&dir),
                title: title_of(&dir),
                cost_usd: meta.get("cost_usd").and_then(Value::as_f64).filter(|_| {
                    meta["cost_known"] != false
                        && meta["usage_complete"] != false
                        && meta["usage_pending"] != true
                }),
                dir,
                modified,
                workdir,
            })
        })
        .collect();
    out.sort_by(|a, b| b.modified.cmp(&a.modified).then_with(|| b.id.cmp(&a.id)));
    out
}

/// The first prompt in the session in `dir`, as far as its transcript can be read. Not from the
/// journal, which keeps a prompt that was edited since.
fn first_message(dir: &Path) -> Option<String> {
    let path = dir.join("transcript.json");
    // Opening something else, such as a pipe, could block.
    let file = path.is_file().then(|| std::fs::File::open(&path).ok())??;
    read_first_prompt(file)
}

/// Characters of a title in the list. More does not fit on most terminals, but can be searched for.
const MAX_TITLE: usize = 200;

/// What the list shows for the session in `dir`: its `title`, or else its first message. One that
/// has nothing to show does not count.
fn shown_title(title: Option<&str>, dir: &Path) -> Option<String> {
    let line = |text: &str| Some(one_line(text, MAX_TITLE)).filter(|line| !line.is_empty());
    title
        .and_then(line)
        .or_else(|| first_message(dir).as_deref().and_then(line))
}

/// The sessions as `/resume` shows them on a terminal.
fn picker_rows(sessions: &[SessionEntry], agent: &Agent) -> Vec<Row> {
    const MAX_PATH: usize = 1_000;
    let user_home = default_user_home();
    let now = std::time::SystemTime::now();
    let row = |s: &SessionEntry| {
        let dir = s.workdir.as_ref().map_or("?".to_string(), |dir| {
            match user_home.as_ref().and_then(|h| dir.strip_prefix(h).ok()) {
                Some(rest) => Path::new("~").join(rest).display().to_string(),
                None => dir.display().to_string(),
            }
        });
        let age = now.duration_since(s.modified).unwrap_or_default();
        let next = match &s.continued_in {
            Some(id) => format!(", continued in {id}"),
            None => String::new(),
        };
        Row {
            current: is_open(agent, &s.dir),
            title: shown_title(s.title.as_deref(), &s.dir)
                .unwrap_or_else(|| "(no message)".to_string()),
            dir: one_line(&dir, MAX_PATH),
            age: format_age(age.as_secs_f64()),
            cost: s
                .cost_usd
                .map_or("?".to_string(), |usd| format!("${usd:.2}")),
            id: one_line(&s.id, MAX_TITLE),
            details: one_line(&format!("{}, turn {}{next}", s.status, s.turn), MAX_TITLE),
        }
    };
    sessions.iter().map(row).collect()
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

/// The session to open for the one in `dir`, which the user named: the last one that continues
/// it. Says so if that is another one.
fn follow_chain(dir: PathBuf) -> PathBuf {
    let last = end_of_chain(dir.clone());
    if last != dir {
        let name = |d: &Path| d.file_name().unwrap_or_default().display().to_string();
        let (old, new) = (name(&dir), name(&last));
        print_diagnostic(&format!(
            "session {old} was continued in {new}, which is opened instead; to open the old one, \
             use: barehand --resume {old} --full"
        ));
    }
    last
}

/// Finds the session `start` names under `root`. [`Start::Continue`] goes on to the last of the
/// sessions that continue the most recent one, and so does [`Start::Resume`] without `exact`.
/// `cwd` is only called for [`Start::Continue`].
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
                .map(|s| Target::Dir(end_of_chain(s.dir)))
                .ok_or_else(|| format!("no session to continue in {}", cwd.display()))
        }
        Start::Resume {
            prefix,
            fork,
            exact,
        } => {
            let dir = find_by_prefix(root, prefix)?.dir;
            Ok(match (fork, exact) {
                (true, _) => Target::Fork { dir, running: None },
                (false, true) => Target::Dir(dir),
                (false, false) => Target::Dir(follow_chain(dir)),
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
        let agent = observe(
            builder
                .barehand_home(&self.home)
                .user_home(default_user_home())
                .interactive(true),
        )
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

/// Decides for each prompt whether it goes to the open session.
pub(crate) struct Resuming {
    policy: ColdPolicy,
    /// What applies after the one prompt that `--fresh` is about.
    default: ColdPolicy,
    /// The user wants the whole history of the open session, so it is resent until the API has
    /// accepted a request after this one (`last_call_ts`).
    whole_since: Option<f64>,
}

impl Resuming {
    /// For the session started in, which is a fork if `forked`.
    pub fn new(policy: ColdPolicy, default: ColdPolicy, agent: &Agent, forked: bool) -> Self {
        let mut this = Self {
            policy,
            default,
            whole_since: None,
        };
        // A fresh session would not have an edit that waits for its first request. `--fresh` asks
        // for that.
        let edited = policy == ColdPolicy::Auto && agent.meta().transcript_edit_pending;
        if forked || edited {
            this.keep_whole(agent);
        }
        this
    }

    fn keep_whole(&mut self, agent: &Agent) {
        self.whole_since = Some(agent.meta().last_call_ts);
    }

    /// The user switched to another session.
    fn opened(&mut self, agent: &Agent, forked: bool) {
        *self = Self::new(self.policy_after_first(), self.default, agent, forked);
    }

    /// Whether a session the user names is opened itself, also if another one continues it.
    fn exact(&self) -> bool {
        self.policy == ColdPolicy::Reopen
    }

    fn policy_after_first(&self) -> ColdPolicy {
        match self.policy {
            ColdPolicy::Fresh => self.default,
            other => other,
        }
    }

    /// Whether the next prompt to `agent` could go to a fresh session if the cache were cold.
    fn may_resume_fresh(&self, agent: &Agent) -> bool {
        self.policy != ColdPolicy::Reopen && self.whole_since != Some(agent.meta().last_call_ts)
    }

    /// Whether the cache of `agent` can expire during a wait for the certificates of the system, and
    /// then change what [`Resuming::route`] decides. If so, the wait comes first.
    pub fn waits_first(&self, agent: &Agent) -> bool {
        self.may_resume_fresh(agent)
            && !agent.is_ready()
            && matches!(agent.cache_state(now_ts()), CacheState::Warm { .. })
    }

    /// Called before a prompt is given to `agent`. Returns the fresh session it belongs in
    /// instead, if any.
    pub fn route(
        &mut self,
        agent: &mut Agent,
        customize: impl FnOnce(AgentBuilder) -> AgentBuilder,
    ) -> Result<Option<(Agent, ResumeDecision)>, AgentError> {
        if self.policy == ColdPolicy::Fresh && agent.config().no_tools {
            // Refused below, but only once.
            self.policy = self.policy_after_first();
            return agent.continue_if_cold(ColdPolicy::Fresh, customize);
        }
        let policy = if self.whole_since == Some(agent.meta().last_call_ts) {
            ColdPolicy::Reopen
        } else {
            self.policy
        };
        let routed = agent.continue_if_cold(policy, customize)?;
        self.policy = self.policy_after_first();
        Ok(routed)
    }
}

/// What `/reopen` needs to go back.
struct Undo {
    old: PathBuf,
    decision: ResumeDecision,
    /// What the user sent to the fresh session.
    prompts: Vec<UserMessage>,
}

struct Ui {
    sessions: Sessions,
    printer: Arc<Printer>,
    activity: Arc<Activity>,
    /// Of the running turn, which borrows its agent.
    reports: Arc<Mutex<Reports>>,
}

fn banner(agent: &Agent) {
    try_eprintln!(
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
            try_eprintln!("barehand: runtime error: {e}");
            return 1;
        }
    };
    rt.block_on(run_async(opts))
}

/// Two `SIGINT`s or two `SIGTERM`s closer together than this are one request. `timeout`, for
/// example, sends its signal to the process and then to its group. Nobody presses `Ctrl-C` twice
/// that fast.
#[cfg(unix)]
const SAME_REQUEST: Duration = Duration::from_millis(50);

/// Whether a signal that arrived at `now` is a new request, and not a copy of the one at `last`,
/// which it replaces. Both are in nanoseconds; 0 is for none. Async-signal-safe.
#[cfg(unix)]
fn is_new_request(last: &AtomicU64, now: u64) -> bool {
    let last = last.swap(now, Ordering::SeqCst);
    last == 0 || u128::from(now.saturating_sub(last)) >= SAME_REQUEST.as_nanos()
}

/// The monotonic clock in nanoseconds. Async-signal-safe.
#[cfg(unix)]
fn monotonic_ns() -> u64 {
    // SAFETY: clock_gettime fills a zeroed timespec.
    let now = unsafe {
        let mut now: libc::timespec = std::mem::zeroed();
        libc::clock_gettime(libc::CLOCK_MONOTONIC, &mut now);
        now
    };
    now.tv_sec as u64 * 1_000_000_000 + now.tv_nsec as u64
}

/// Whether this is the process `pid`, and not a child that it has just forked. Async-signal-safe.
#[cfg(unix)]
fn is_process(pid: libc::pid_t) -> bool {
    // SAFETY: no preconditions.
    let (own, parent) = unsafe { (libc::getpid(), libc::getppid()) };
    has_ids_of(pid, own, parent)
}

/// Whether a process for which `getpid` gives `own` and `getppid` gives `parent` is `pid`.
///
/// `getpid` alone does not tell on macOS. It returns a cached value there, which the child only drops
/// after the system call that forked it, and a signal to the process group can arrive before that.
/// `getppid` is never cached.
#[cfg(unix)]
fn has_ids_of(pid: libc::pid_t, own: libc::pid_t, parent: libc::pid_t) -> bool {
    own == pid && parent != pid
}

/// Every `SIGINT` and `SIGTERM` in the order they arrived. Tokio only tells that at least one came
/// since it was last asked, so a second `Ctrl-C` would be lost while the main loop is blocked, for
/// example by a slow disk at the end of a turn. Those within [`HANGUP_WINDOW`] after a `SIGHUP` are
/// left out: such a loop would otherwise get them before the `SIGHUP`.
#[cfg(unix)]
struct Requests {
    /// The signal handlers write one byte for each signal.
    arrived: tokio::net::UnixStream,
    handlers: Vec<signal_hook_registry::SigId>,
}

#[cfg(unix)]
impl Requests {
    /// `hangup`: `SIGHUP` is handled, and not ignored.
    fn new(hangup: bool) -> std::io::Result<Self> {
        use std::io::Write as _;
        let (arrived, handler_end) = std::os::unix::net::UnixStream::pair()?;
        arrived.set_nonblocking(true)?;
        handler_end.set_nonblocking(true)?;
        let mut requests = Self {
            arrived: tokio::net::UnixStream::from_std(arrived)?,
            handlers: Vec::new(),
        };
        // SAFETY: no preconditions.
        let pid = unsafe { libc::getpid() };
        let last_hangup = Arc::new(AtomicU64::new(0));
        if hangup {
            let last_hangup = last_hangup.clone();
            // SAFETY: the action only makes async-signal-safe calls.
            let id = unsafe {
                signal_hook_registry::register(libc::SIGHUP, move || {
                    last_hangup.store(monotonic_ns(), Ordering::SeqCst);
                })
            }?;
            requests.handlers.push(id);
        }
        for (sig, byte) in [(libc::SIGINT, b'I'), (libc::SIGTERM, b'T')] {
            let out = handler_end.try_clone()?;
            let last = AtomicU64::new(0);
            let last_hangup = last_hangup.clone();
            // SAFETY: the action only makes async-signal-safe calls, and none of them waits. The
            // registry puts `errno` back.
            let id = unsafe {
                signal_hook_registry::register(sig, move || {
                    // A forked child has this handler and the socket until it calls exec.
                    if !is_process(pid) {
                        return;
                    }
                    let now = monotonic_ns();
                    let hangup = last_hangup.load(Ordering::SeqCst);
                    if is_new_request(&last, now) && (hangup == 0 || is_late(hangup, now)) {
                        let _ = (&out).write(&[byte]);
                    }
                })
            }?;
            requests.handlers.push(id);
        }
        Ok(requests)
    }

    /// Cancel-safe.
    async fn next(&mut self) -> Sig {
        use tokio::io::AsyncReadExt as _;
        let mut byte = [0];
        match self.arrived.read(&mut byte).await {
            Ok(1) if byte == *b"I" => Sig::Int,
            Ok(1) => Sig::Term,
            // Not possible: the handlers keep the other end open.
            _ => std::future::pending().await,
        }
    }
}

#[cfg(unix)]
impl Drop for Requests {
    fn drop(&mut self) {
        for id in self.handlers.drain(..) {
            signal_hook_registry::unregister(id);
        }
    }
}

#[cfg(unix)]
pub(crate) struct Signals {
    requests: Requests,
    /// `None` when `SIGHUP` was ignored at the start (`nohup`), and stays so.
    hup: Option<tokio::signal::unix::Signal>,
    /// The first one [`Signals::next`] returned that ends the session.
    ended: Option<Sig>,
    window: HangupWindow,
}

#[cfg(unix)]
impl Signals {
    pub fn new() -> std::io::Result<Self> {
        use tokio::signal::unix::{SignalKind, signal};
        // Checked before Tokio's handler replaces `SIG_IGN`.
        let hup = if crate::agent::signal_ignored(libc::SIGHUP) {
            None
        } else {
            Some(signal(SignalKind::hangup())?)
        };
        Ok(Self {
            requests: Requests::new(hup.is_some())?,
            hup,
            ended: None,
            window: HangupWindow::default(),
        })
    }

    /// `false` when `SIGHUP` was ignored at the start (`nohup`).
    pub fn handles_hangup(&self) -> bool {
        self.hup.is_some()
    }

    /// The signal that ended the session.
    pub fn ended(&self) -> Option<Sig> {
        self.ended
    }

    /// Cancel-safe. Returns each `SIGINT` and `SIGTERM`, also if several came since the last call,
    /// except for copies ([`SAME_REQUEST`]). Several waiting `SIGHUP`s are one, and it comes after
    /// the others: it never cuts short the handling of an earlier one, but the others do. That
    /// order is not enough when only the `SIGHUP` has arrived, so the others are dropped for a
    /// short time after it ([`HANGUP_WINDOW`]).
    pub async fn next(&mut self) -> Sig {
        let sig = loop {
            let sig = tokio::select! {
                biased;
                sig = self.requests.next() => sig,
                _ = async {
                    match &mut self.hup {
                        Some(hup) => hup.recv().await,
                        None => std::future::pending().await,
                    }
                } => Sig::Hup,
                () = self.window.close() => continue,
            };
            if sig == Sig::Hup {
                self.window.open();
            } else if self.window.is_open() {
                continue;
            }
            break sig;
        };
        if sig.ends_session() {
            self.ended.get_or_insert(sig);
        }
        sig
    }
}

#[cfg(test)]
impl Signals {
    /// With a `SIGHUP` that [`Signals::next`] has not returned yet. The caller holds
    /// `SIGNAL_TESTS`.
    pub async fn with_pending_hangup() -> Self {
        use tokio::signal::unix::{SignalKind, signal};
        let mut signals = Self::new().unwrap();
        // The test runner may have inherited it as ignored (`nohup`).
        signals.hup = Some(signal(SignalKind::hangup()).unwrap());
        signals.requests = Requests::new(true).unwrap();
        let mut delivered = signal(SignalKind::hangup()).unwrap();
        // SAFETY: the handler is installed.
        unsafe { libc::raise(libc::SIGHUP) };
        delivered.recv().await;
        signals
    }
}

#[cfg(all(test, unix))]
mod signal_tests {
    use super::*;

    #[test]
    fn a_signal_is_late_only_after_the_window_of_the_last_hangup() {
        let window = HANGUP_WINDOW.as_nanos() as u64;
        assert!(!is_late(0, 1), "no hangup yet");
        assert!(!is_late(0, 10 * window), "no hangup yet");
        let first = 5;
        assert!(!is_late(first, first));
        assert!(!is_late(first, first + window));
        assert!(is_late(first, first + window + 1));
        assert!(!is_late(first, first - 1), "the hangup came meanwhile");
    }

    /// Runs in a process of its own, which the `SIGHUP` ends.
    #[test]
    fn a_hangup_while_the_handlers_are_installed_is_not_lost() {
        use std::os::unix::process::ExitStatusExt;
        const CHILD: &str = "BH_TEST_HANGUP_DURING_INSTALL";
        if std::env::var_os(CHILD).is_some() {
            // SAFETY: plain calls. The test runner may have inherited it as ignored (`nohup`).
            unsafe { libc::signal(libc::SIGHUP, libc::SIG_DFL) };
            let watched = LateSignals::watch(|| {
                // SAFETY: as above; the handler that notes it is installed.
                unsafe { libc::raise(libc::SIGHUP) };
                println!("noted");
                Ok::<_, std::io::Error>(())
            });
            panic!("the process goes on: {}", watched.is_ok());
        }
        let name = "cli::signal_tests::a_hangup_while_the_handlers_are_installed_is_not_lost";
        let out = std::process::Command::new(std::env::current_exe().unwrap())
            .args(["--exact", name, "--nocapture"])
            .env(CHILD, "1")
            .output()
            .unwrap();
        assert_eq!(out.status.signal(), Some(libc::SIGHUP), "{out:?}");
        // Not killed before that, by the default action.
        assert!(String::from_utf8_lossy(&out.stdout).contains("noted"));
    }

    /// Without `saved`, so that nothing ends the test process.
    #[test]
    fn a_repeated_hangup_restarts_the_window() {
        let window = HANGUP_WINDOW.as_nanos() as u64;
        let late = Late {
            // Long enough ago for a first `SIGHUP` whose window is over.
            start: Instant::now() - HANGUP_WINDOW * 100,
            hangup: AtomicU64::new(1),
            late: AtomicI32::new(0),
            saved: AtomicBool::new(false),
        };
        assert!(is_late(late.hangup.load(Ordering::SeqCst), late.now()));
        late.arrived(libc::SIGHUP);
        let second = late.hangup.load(Ordering::SeqCst);
        assert!(second > window, "it replaces the first one");
        assert!(!is_late(second, second + window));
        assert!(is_late(second, second + window + 1));
        assert_eq!(late.late.load(Ordering::SeqCst), 0);
        // The window of the second one is over as well.
        late.hangup.store(1, Ordering::SeqCst);
        late.arrived(libc::SIGTERM);
        late.arrived(libc::SIGINT);
        assert_eq!(late.late.load(Ordering::SeqCst), libc::SIGTERM, "the first");
    }

    /// As when the main loop is blocked while the user presses `Ctrl-C` twice.
    #[tokio::test]
    async fn signals_that_arrive_before_the_first_is_handled_all_count() {
        let _serial = crate::agent::SIGNAL_TESTS.lock().await;
        let mut signals = Signals::new().unwrap();
        for raw in [libc::SIGINT, libc::SIGINT, libc::SIGTERM, libc::SIGINT] {
            // SAFETY: the handler is installed.
            unsafe { libc::raise(raw) };
            std::thread::sleep(SAME_REQUEST);
        }
        for sig in [Sig::Int, Sig::Int, Sig::Term, Sig::Int] {
            let next = tokio::time::timeout(Duration::from_secs(10), signals.next()).await;
            assert_eq!(next, Ok(sig));
        }
        let next = tokio::time::timeout(Duration::from_millis(50), signals.next()).await;
        assert!(next.is_err(), "{next:?}");
    }

    /// On macOS, `getpid` can still give the pid of the parent in a child that was just forked.
    #[test]
    fn a_forked_child_is_not_taken_for_its_parent() {
        let (shell, pid, child) = (10, 20, 30);
        assert!(has_ids_of(pid, pid, shell));
        assert!(has_ids_of(1, 1, 0), "the first process of a container");
        assert!(!has_ids_of(pid, child, pid));
        assert!(!has_ids_of(pid, pid, pid), "a cached pid");
    }

    /// `Ctrl-C` goes to the whole process group, so also to a command that is just being started. If
    /// that counted too, a single one would end the process without saving. Runs in a process of its
    /// own, for a group of its own.
    #[test]
    fn a_signal_that_a_forked_child_gets_too_counts_once() {
        use std::os::unix::process::CommandExt as _;
        const CHILD: &str = "BH_TEST_SIGNAL_DURING_FORK";
        const ROUNDS: usize = 50;
        if std::env::var_os(CHILD).is_none() {
            let name = "cli::signal_tests::a_signal_that_a_forked_child_gets_too_counts_once";
            let out = std::process::Command::new(std::env::current_exe().unwrap())
                .args(["--exact", name, "--nocapture"])
                .env(CHILD, "1")
                .process_group(0)
                .output()
                .unwrap();
            assert!(out.status.success(), "{out:?}");
            return;
        }
        let rt = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .unwrap();
        rt.block_on(async {
            let mut signals = Signals::new().unwrap();
            let done = Arc::new(AtomicBool::new(false));
            let stop = done.clone();
            let forks = std::thread::spawn(move || {
                while !stop.load(Ordering::SeqCst) {
                    // SAFETY: the child only calls `_exit`, and the parent waits for it.
                    unsafe {
                        match libc::fork() {
                            0 => libc::_exit(0),
                            -1 => panic!("{}", std::io::Error::last_os_error()),
                            child => {
                                while libc::waitpid(child, std::ptr::null_mut(), 0) < 0 {
                                    let e = std::io::Error::last_os_error();
                                    assert_eq!(e.kind(), std::io::ErrorKind::Interrupted, "{e}");
                                }
                            }
                        }
                    }
                }
            });
            for round in 0..ROUNDS {
                for raw in [libc::SIGINT, libc::SIGTERM] {
                    // SAFETY: the handlers are installed, and the group has only this process and
                    // its children.
                    unsafe { libc::kill(0, raw) };
                }
                let limit = Duration::from_secs(10);
                let mut got = Vec::new();
                for _ in 0..2 {
                    got.push(tokio::time::timeout(limit, signals.next()).await);
                }
                // The next ones must not count as copies of these, which have been handled.
                let more = tokio::time::timeout(SAME_REQUEST * 6 / 5, signals.next()).await;
                let once = got.contains(&Ok(Sig::Int)) && got.contains(&Ok(Sig::Term));
                assert!(once && more.is_err(), "round {round}: {got:?}, {more:?}");
            }
            done.store(true, Ordering::SeqCst);
            forks.join().unwrap();
        });
    }

    #[test]
    fn a_copy_of_a_signal_is_no_new_request() {
        let limit = SAME_REQUEST.as_nanos() as u64;
        let last = AtomicU64::new(0);
        assert!(is_new_request(&last, 5));
        assert!(!is_new_request(&last, 5 + limit - 1));
        assert!(is_new_request(&last, 5 + 2 * limit));
        // Two threads can take signals at the same time, and store the times in the other order.
        assert!(!is_new_request(&last, 5 + 2 * limit - 1));
    }

    /// The main loop is blocked until all have arrived. Two `SIGINT`s before the `SIGHUP` would end
    /// the process without saving.
    #[tokio::test]
    async fn signals_right_after_a_hangup_do_not_come_before_it() {
        let _serial = crate::agent::SIGNAL_TESTS.lock().await;
        loop {
            let start = Instant::now();
            let mut signals = Signals::with_pending_hangup().await;
            // SAFETY: the handler is installed.
            unsafe { libc::raise(libc::SIGINT) };
            std::thread::sleep(SAME_REQUEST);
            // SAFETY: as above.
            unsafe { libc::raise(libc::SIGINT) };
            if start.elapsed() >= HANGUP_WINDOW {
                // The machine was too slow for this to say anything.
                continue;
            }
            // Has Tokio notice all of them, as its other threads do during such a block.
            tokio::time::sleep(Duration::from_millis(10)).await;
            assert_eq!(signals.next().await, Sig::Hup);
            let next = tokio::time::timeout(HANGUP_WINDOW * 2, signals.next()).await;
            assert!(next.is_err(), "{next:?}");
            break;
        }
    }

    /// The order that cut the cleanup short: the `SIGHUP` is taken before the other arrives.
    #[tokio::test]
    async fn only_a_signal_well_after_a_hangup_counts() {
        let _serial = crate::agent::SIGNAL_TESTS.lock().await;
        for (raw, sig) in [(libc::SIGINT, Sig::Int), (libc::SIGTERM, Sig::Term)] {
            let mut signals = Signals::with_pending_hangup().await;
            assert_eq!(signals.next().await, Sig::Hup);
            // SAFETY: the handler is installed.
            unsafe { libc::raise(raw) };
            let next = tokio::time::timeout(HANGUP_WINDOW * 3, signals.next()).await;
            assert!(next.is_err(), "{sig:?} right after it: {next:?}");
            // SAFETY: as above.
            unsafe { libc::raise(raw) };
            assert_eq!(signals.next().await, sig);
            assert_eq!(signals.ended(), Some(Sig::Hup));
        }
    }

    /// A blocked task must not turn a signal that came with the hangup into a later one.
    #[tokio::test]
    async fn a_signal_with_a_hangup_is_dropped_also_when_polled_late() {
        let _serial = crate::agent::SIGNAL_TESTS.lock().await;
        let mut signals = Signals::with_pending_hangup().await;
        assert_eq!(signals.next().await, Sig::Hup);
        // SAFETY: the handler is installed.
        unsafe { libc::raise(libc::SIGINT) };
        std::thread::sleep(HANGUP_WINDOW * 2);
        let next = tokio::time::timeout(HANGUP_WINDOW, signals.next()).await;
        assert!(next.is_err(), "{next:?}");
        // SAFETY: as above.
        unsafe { libc::raise(libc::SIGINT) };
        assert_eq!(signals.next().await, Sig::Int);
    }
}

/// Which signal arrived, or which one a command stands for.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Sig {
    Int,
    Term,
    Hup,
}

impl Sig {
    /// Whether it ends the session, and not only the running turn.
    pub fn ends_session(self) -> bool {
        self != Sig::Int
    }

    /// `128 + signal`.
    pub fn exit_code(self) -> i32 {
        128 + match self {
            Sig::Int => libc::SIGINT,
            Sig::Term => libc::SIGTERM,
            Sig::Hup => libc::SIGHUP,
        }
    }
}

/// Returns a flag that is set once a signal ends the session, also while the main loop is blocked.
fn watch_for_the_end() -> std::io::Result<Arc<AtomicBool>> {
    let mut signals = Signals::new()?;
    let ending = Arc::new(AtomicBool::new(false));
    let flag = ending.clone();
    tokio::spawn(async move {
        while !signals.next().await.ends_session() {}
        flag.store(true, Ordering::SeqCst);
    });
    Ok(ending)
}

async fn run_async(opts: Options) -> i32 {
    let Options {
        home,
        load_config,
        start,
        prompt_override,
        initial_prompt: mut initial,
        cold,
    } = opts;
    let mut signals = match Signals::new() {
        Ok(s) => s,
        Err(e) => {
            try_eprintln!("barehand: cannot install signal handlers: {e}");
            return 1;
        }
    };
    let ending = match watch_for_the_end() {
        Ok(e) => e,
        Err(e) => {
            try_eprintln!("barehand: cannot install signal handlers: {e}");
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
        printer: Arc::new(Printer::stdout(ending)),
        activity: Arc::new(Activity::new()),
        reports: Arc::default(),
    };

    // The session to start in, found first so trust is asked about the folder it will
    // really work in, which for a resumed session is its recorded workdir.
    let target = match ui.sessions.resolve(&start) {
        Ok(t) => t,
        Err(e) => {
            try_eprintln!("barehand: {e}");
            return 1;
        }
    };
    let forked = matches!(target, Target::Fork { .. });
    let (mut agent, mut pending) = match switch(&ui, target, true, &mut input, &mut signals).await {
        Switch::Opened(a, line, interrupted) => {
            if interrupted {
                initial = None;
            }
            (*a, line)
        }
        Switch::Failed => return 1,
        Switch::Terminate(sig) => return sig.exit_code(),
    };
    let mut resuming = Resuming::new(cold, ColdPolicy::Auto, &agent, forked);
    let mut undo: Option<Undo> = None;
    let mut watch = ExpiryWatch::default();
    // What `!!` ran since the last message.
    let mut outputs: Vec<Attached> = Vec::new();
    // The first message, until it is sent. If it is given back and entered again as it was, it is
    // still a message, also if it looks like a command.
    let mut unsent_initial: Option<String> = None;
    loop {
        let mut is_initial = initial.is_some();
        let line = match initial.take().or_else(|| pending.take()) {
            Some(line) => {
                input.remember(&line).await;
                input.echo(&line, is_initial);
                unsent_initial = is_initial.then(|| line.clone());
                line
            }
            None => match watch
                .message(&mut input, &mut agent, &resuming, &mut signals)
                .await
            {
                Read::Text(line) => {
                    unsent_initial = unsent_initial.filter(|i| i.trim_end() == line.trim_end());
                    is_initial = unsent_initial.is_some();
                    unsent_initial.clone().unwrap_or(line)
                }
                // Ctrl-C at an idle prompt only abandons what was being typed.
                Read::Interrupted => {
                    unsent_initial = None;
                    continue;
                }
                Read::Terminate(sig) => {
                    save_left_over(&mut agent);
                    return terminate(&mut agent, sig);
                }
                Read::Eof => return leave(&mut agent),
            },
        };
        // The first message goes out verbatim: its indentation may matter.
        let line = if is_initial {
            line.as_str()
        } else {
            entered(&line)
        };
        if line.trim().is_empty() {
            continue;
        }
        if let Some(user) = UserCommand::parse(line).filter(|_| !is_initial) {
            if line.contains('\n') {
                // Pasted text that only happens to start like a command must not run.
                try_eprintln!("barehand: not run: a ! command has to be on one line");
                input.give_back(line);
                continue;
            }
            input.release_keys();
            if let Some(sig) = shell_command(
                &ui,
                &mut agent,
                &user,
                &mut outputs,
                &mut input,
                &mut signals,
            )
            .await
            {
                save_left_over(&mut agent);
                return terminate(&mut agent, sig);
            }
            continue;
        }
        let reader = agent.image_reader();
        let mut skill = None;
        if let Some(cmd) = as_command(line, &reader).filter(|_| !is_initial) {
            let exact = resuming.exact();
            let can_go_back = undo.is_some() && can_reopen(&agent);
            let command = command(
                &ui,
                &mut agent,
                cmd,
                exact,
                can_go_back,
                &mut input,
                &mut signals,
            );
            match command.await {
                Command::Continue => {}
                Command::GiveBack => input.give_back(line),
                Command::Terminate(sig) => {
                    save_left_over(&mut agent);
                    return terminate(&mut agent, sig);
                }
                Command::Exit => return leave(&mut agent),
                Command::Skill(prompt) => skill = Some(prompt),
                // A fresh session would not have the edit.
                Command::Edited => resuming.keep_whole(&agent),
                Command::Paste(text) => match attach::paste() {
                    Ok(image) if !text.is_empty() => pending = Some(format!("{image} {text}")),
                    Ok(image) => {
                        if !input.draft(&format!("{image} ")) {
                            try_eprintln!("barehand: usage without the editor: /paste <message>");
                        }
                    }
                    Err(e) => {
                        try_eprintln!("barehand: {}", sanitize(&e));
                        if !text.is_empty() {
                            input.give_back(line);
                        }
                    }
                },
                Command::Reopen => {
                    let old = match reopen(&ui, &mut agent, undo.as_ref()) {
                        Ok(old) => old,
                        Err(e) => {
                            try_eprintln!("barehand: {e}");
                            continue;
                        }
                    };
                    agent = old;
                    resuming.keep_whole(&agent);
                    let prompts = undo.take().map(|u| u.prompts).unwrap_or_default();
                    let mut submitted = false;
                    for prompt in prompts {
                        match agent.submit_message(prompt) {
                            Ok(()) => submitted = true,
                            Err(e) => try_eprintln!("barehand: {e}"),
                        }
                    }
                    // They must outlast a turn that stops before it reaches them.
                    if let Err(e) = agent.save_queued_messages() {
                        try_eprintln!("barehand: {e}");
                    }
                    if submitted {
                        match run_turns(&ui, &mut agent, &mut input, &mut signals, None).await {
                            TurnEnd::Finished => watch.turn_ended(&agent),
                            TurnEnd::Terminated(sig) => return sig.exit_code(),
                        }
                    }
                }
                Command::Switch(target) => {
                    let forked = matches!(target, Target::Fork { .. });
                    // Before the switch, so that a fork has them.
                    save_left_over(&mut agent);
                    match switch(&ui, target, false, &mut input, &mut signals).await {
                        Switch::Opened(next, line, _) => {
                            pending = line.or(pending);
                            let _ = agent.set_idle();
                            agent = *next;
                            resuming.opened(&agent, forked);
                            undo = None;
                        }
                        Switch::Failed => {}
                        Switch::Terminate(sig) => return terminate(&mut agent, sig),
                    }
                }
            }
            if skill.is_none() {
                continue;
            }
        }
        // Before a fresh session is made for it.
        let mut message = match attach::message(skill.as_deref().unwrap_or(line), &reader) {
            Ok(message) => message,
            Err(e) => {
                try_eprintln!("{}", not_attached(&e));
                input.give_back(line);
                continue;
            }
        };
        // After the text, which is what the list of sessions shows, and not searched for images.
        for output in &outputs {
            message.text.push_str("\n\n");
            message.text.push_str(&output.text);
        }
        if let Some(note) = attached(&message) {
            try_eprintln!("{note}");
        }
        if resuming.waits_first(&agent) {
            let cancel = agent.cancel_token();
            try_eprintln!("barehand: loading the certificates of the system; Ctrl-C stops it");
            let wait = agent.wait_until_ready();
            let ((), stopped) = stoppable(wait, &cancel, &input, &mut signals).await;
            if let Some(sig) = stopped {
                if sig.ends_session() {
                    save_left_over(&mut agent);
                    return terminate(&mut agent, sig);
                }
                // A cancelled token stays cancelled.
                agent.rearm();
                try_eprintln!("barehand: stopped; the message was not sent");
                input.give_back(line);
                continue;
            }
        }
        // After the wait, which can be stopped: nothing is sent then.
        if let Err(e) = save_new_session(&mut agent) {
            try_eprintln!("barehand: {}", sanitize(&e.to_string()));
            input.give_back(line);
            continue;
        }
        match agent.sync_with_disk() {
            Ok(true) => try_eprintln!("barehand: {RELOADED}"),
            Ok(false) => {}
            Err(e) => try_eprintln!("barehand: cannot sync with disk: {e}"),
        }
        match resuming.route(&mut agent, |b| ui.observe(b)) {
            Ok(None) => {}
            Ok(Some((fresh, decision))) => {
                try_eprintln!("{}", decision.report());
                try_eprintln!("barehand: /reopen goes back, until a command has run here");
                save_left_over(&mut agent);
                let _ = agent.set_idle();
                undo = Some(Undo {
                    old: agent.session().dir.clone(),
                    decision,
                    prompts: Vec::new(),
                });
                agent = fresh;
                banner(&agent);
            }
            Err(e) => {
                try_eprintln!("barehand: {}", sanitize(&e.to_string()));
                input.give_back(line);
                continue;
            }
        }
        if let Err(e) = agent.submit_message(message.clone()) {
            try_eprintln!("barehand: {}", sanitize(&e.to_string()));
            input.give_back(line);
            continue;
        }
        unsent_initial = None;
        outputs.drain(..).for_each(Attached::sent);
        // They hold their images, so they are only kept while `/reopen` is possible.
        let mut sent = undo
            .as_mut()
            .filter(|_| can_reopen(&agent))
            .map(|u| &mut u.prompts);
        if let Some(sent) = &mut sent {
            sent.push(message);
        }
        match run_turns(&ui, &mut agent, &mut input, &mut signals, sent).await {
            TurnEnd::Finished => watch.turn_ended(&agent),
            TurnEnd::Terminated(sig) => return sig.exit_code(),
        }
    }
}

/// Writes a new session to disk if it is not there yet. Shows its line again if it had to take
/// another directory than the one shown.
fn save_new_session(agent: &mut Agent) -> Result<(), AgentError> {
    let shown = agent.session().dir.clone();
    agent.save_new_session()?;
    show_if_moved(agent, &shown);
    Ok(())
}

/// Shows the line about the session again if it is no longer in the directory `shown`.
fn show_if_moved(agent: &Agent, shown: &Path) {
    if agent.session().dir != shown {
        try_eprintln!("barehand: {} was taken meanwhile", shown.display());
        banner(agent);
    }
}

/// Tries again to save what could not be saved after a turn, before `agent` is given up. Returns
/// whether nothing is lost.
fn save_left_over(agent: &mut Agent) -> bool {
    let saved = agent.save_queued_messages();
    if let Err(e) = &saved {
        try_eprintln!("barehand: messages could not be saved: {e}");
    }
    saved.is_ok()
}

/// Ends the session at the prompt. Returns the exit code.
fn leave(agent: &mut Agent) -> i32 {
    let saved = save_left_over(agent);
    let _ = agent.set_idle();
    i32::from(!saved)
}

/// What counts of a line or a pasted text.
fn entered(text: &str) -> &str {
    if text.trim().contains('\n') {
        // The indentation of a pasted first line may matter.
        text.trim_start_matches('\n').trim_end()
    } else {
        text.trim()
    }
}

/// The slash command in what [`entered`] returned, if it is one. Commands take one line, so pasted
/// text that starts with a path is a message. A line end after the only line does not count: it
/// comes with a copied command, and with one typed before the editor was open.
///
/// Neither is a line that starts with the path of an image: the file was dropped on the prompt.
fn as_command<'a>(entered: &'a str, reader: &ImageReader) -> Option<&'a str> {
    entered
        .strip_prefix('/')
        .filter(|c| !c.contains('\n') && !attach::starts_with_image(entered, &reader.workdir))
}

/// Runs a command of the user, and adds it to `outputs` if the next message is to have it. Returns
/// the signal that ends the session, if one came.
async fn shell_command(
    ui: &Ui,
    agent: &mut Agent,
    user: &UserCommand<'_>,
    outputs: &mut Vec<Attached>,
    input: &mut Input,
    signals: &mut Signals,
) -> Option<Sig> {
    if user.command.is_empty() && user.attach && !outputs.is_empty() {
        outputs.clear();
        try_eprintln!("barehand: your next message goes out without command output");
        return None;
    }
    if agent.config().no_tools {
        try_eprintln!("barehand: not run: this session has no tools (--no-tools)");
        return None;
    }
    if user.command.is_empty() {
        try_eprintln!("barehand: usage: !<command>, or !!<command> to show the model too");
        return None;
    }
    // It gets the path of the session.
    if let Err(e) = save_new_session(agent) {
        try_eprintln!("barehand: {}", sanitize(&e.to_string()));
        input.give_back(user.entered);
        return None;
    }
    match crate::shell::run(user, agent, &ui.printer, signals).await {
        Ok(Ran::Finished(None)) => {}
        Ok(Ran::Finished(Some(output))) => {
            outputs.push(output);
            try_eprintln!("barehand: your next message will have this command and its output");
        }
        Ok(Ran::Stopped(sig)) if sig.ends_session() => return Some(sig),
        Ok(Ran::Stopped(_)) if user.attach => {
            try_eprintln!("barehand: stopped; your next message will not have it");
        }
        Ok(Ran::Stopped(_)) => try_eprintln!("barehand: stopped"),
        Ok(Ran::Unread) => try_eprintln!("barehand: stopped, because stdout is closed"),
        Err(e) => try_eprintln!("barehand: cannot run the command: {e}"),
    }
    None
}

/// What to print when an image in a message cannot be attached.
fn not_attached(e: &ImageError) -> String {
    format!(
        "barehand: the message was not sent: {}; to send the name as text, put it in backquotes",
        sanitize(&e.to_string())
    )
}

/// Names the images of `message`, if it has any.
fn attached(message: &UserMessage) -> Option<String> {
    let paths: Vec<&str> = message.images.iter().map(ImageAttachment::path).collect();
    (!paths.is_empty()).then(|| format!("barehand: attached {}", sanitize(&paths.join(", "))))
}

impl Ui {
    /// Shows the events of the agent being built, and lets `/undo` take back its turns.
    fn observe(&self, builder: AgentBuilder) -> AgentBuilder {
        let printer = Arc::new(SessionPrinter::new(self.printer.clone()));
        let reported = printer.clone();
        let (events, calls) = (self.activity.clone(), self.activity.clone());
        let (activity, reports) = (self.activity.clone(), self.reports.clone());
        builder
            .on_event(move |ev| {
                events.event(&ev);
                printer.event(ev);
            })
            .on_model_call(move |starts| calls.model_call(starts))
            .on_counted(move |agent| take_report(agent, &reports, &activity))
            .confirm_events(move || reported.delivered())
            .undo_snapshots()
    }
}

const RELOADED: &str = "reloaded changes made by another process";

/// How often the prompt cache is looked at while the user is away.
const IDLE_TICK: Duration = Duration::from_secs(1);

/// Follows the prompt cache of the open session while it waits for the user: shows when it
/// expires, and has the session ask for a savepoint before that. Also has it ask for a title after
/// a turn.
#[derive(Default)]
struct ExpiryWatch {
    /// The session and its `last_call_ts` whose expiry was handled, so that this happens once.
    /// A fork has the `last_call_ts` of its parent.
    checked: Option<(PathBuf, f64)>,
    /// The session that may want a title: one that had a reply since the last look.
    replied: Option<PathBuf>,
}

impl ExpiryWatch {
    /// Called after the turns of `agent`. A session that was only opened gets no title.
    fn turn_ended(&mut self, agent: &Agent) {
        if agent.meta().status == SessionStatus::Replied {
            self.replied = Some(agent.session().dir.clone());
        }
    }

    /// Reads the next message. If a savepoint or a title is being written when it arrives, waits for that.
    async fn message(
        &mut self,
        input: &mut Input,
        agent: &mut Agent,
        resuming: &Resuming,
        signals: &mut Signals,
    ) -> Read {
        input.set_completion(agent);
        let control = input.control();
        let may_resume_fresh = resuming.may_resume_fresh(agent);
        // Before the prompt is drawn for the first time.
        let size = ContextSize::new(agent);
        set_label(control.as_deref(), idle_label(agent, &size));
        let cancel = agent.cancel_token();
        let idle = Idle::default();
        let mut reports = Vec::new();
        agent.hold_edit_reports(true);
        let read = {
            let away = self.while_away(
                agent,
                control.as_deref(),
                size,
                may_resume_fresh,
                &idle,
                &mut reports,
            );
            tokio::pin!(away);
            let mut read = {
                let message = input.message(signals);
                tokio::select! {
                    biased;
                    read = message => read,
                    () = &mut away => unreachable!("it goes on until the message is there"),
                }
            };
            idle.over.set(true);
            if let Some(what) = idle.asking.get() {
                if matches!(read, Read::Text(_)) {
                    input.printed();
                    try_eprintln!(
                        "barehand: a {what} is being written, and your message goes out after \
                         it; Ctrl-C skips the {what}"
                    );
                } else {
                    cancel.cancel();
                }
                loop {
                    tokio::select! {
                        biased;
                        () = &mut away => break,
                        sig = signals.next() => {
                            cancel.cancel();
                            input.drop_keys();
                            if sig.ends_session() && !matches!(read, Read::Terminate(_)) {
                                read = Read::Terminate(sig);
                            }
                        }
                    }
                }
            }
            read
        };
        if cancel.is_cancelled() {
            // A cancelled token stays cancelled.
            agent.rearm();
        }
        if agent.hold_edit_reports(false) || !reports.is_empty() {
            input.printed();
        }
        for report in reports {
            try_eprintln!("barehand: {report}");
        }
        read
    }

    /// Runs until `idle.over` is set while a savepoint or a title is asked for. Otherwise the caller drops
    /// it. What the user should know goes to `reports`, because the editor owns the terminal.
    async fn while_away(
        &mut self,
        agent: &mut Agent,
        control: Option<&Control>,
        mut size: ContextSize,
        may_resume_fresh: bool,
        idle: &Idle,
        reports: &mut Vec<String>,
    ) {
        let mut was_warm = false;
        let mut was_waiting = false;
        // Wall-clock time, checked often: timers stand still while the computer sleeps.
        let mut tick = tokio::time::interval(IDLE_TICK);
        tick.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Delay);
        loop {
            tick.tick().await;
            set_label(control, idle_label(agent, &size));
            // What was typed before the prompt was there goes first. The editor needs a moment to
            // read it, so nothing is sent until the prompt was idle at two looks in a row.
            let waiting = control.is_none_or(Control::is_waiting);
            let settled = std::mem::replace(&mut was_waiting, waiting) && waiting;
            if settled && let Some(dir) = self.replied.take() {
                if dir == agent.session().dir && agent.wants_title() {
                    match agent.sync_with_disk() {
                        Ok(true) => reports.push(RELOADED.to_string()),
                        Ok(false) => {}
                        // The next prompt reports it. Saving now would hide it.
                        Err(_) => continue,
                    }
                    let ask = agent.write_title();
                    idle.ask("title", ask, || {
                        set_label(control, Label::new(["writing a title".to_string()]));
                    })
                    .await;
                    if idle.over.get() {
                        return;
                    }
                    idle.asking.set(None);
                    size = ContextSize::new(agent);
                }
                continue;
            }
            let cfg = agent.config();
            let last_call = agent.meta().last_call_ts;
            let checked = (agent.session().dir.clone(), last_call);
            if !cfg.auto_savepoint || self.checked.as_ref() == Some(&checked) {
                continue;
            }
            let due = match agent.cache_state(now_ts()) {
                CacheState::Warm { secs_left } => {
                    was_warm = true;
                    secs_left <= cfg.savepoint_lead as f64
                }
                // It expired while the computer slept.
                CacheState::Cold { .. } | CacheState::Unknown => was_warm,
            };
            if !due || !settled {
                continue;
            }
            // An error comes up again in the check, which reports it.
            if matches!(agent.sync_with_disk(), Ok(true)) {
                reports.push(RELOADED.to_string());
                size = ContextSize::new(agent);
                if agent.meta().last_call_ts != last_call {
                    // The other process has used the cache, so it expires later.
                    continue;
                }
            }
            self.checked = Some(checked);
            let context = format_tokens(agent.context_tokens());
            let result = {
                let check = agent.check_savepoint(may_resume_fresh);
                idle.ask("savepoint", check, || {
                    let context = format!("context {context}");
                    set_label(
                        control,
                        Label::new(["writing a savepoint".to_string(), context]),
                    );
                })
                .await
            };
            match result {
                Ok(Some(attempt)) => reports.push(savepoint_report(&attempt)),
                Ok(None) => {}
                Err(e) => {
                    let e = sanitize(&e.to_string());
                    reports.push(format!("the savepoint check failed: {e}"));
                }
            }
            if idle.over.get() {
                return;
            }
            idle.asking.set(None);
            size = ContextSize::new(agent);
            set_label(control, idle_label(agent, &size));
        }
    }
}

/// What [`ExpiryWatch::message`] and [`ExpiryWatch::while_away`], which run in turns, tell each
/// other.
#[derive(Default)]
struct Idle {
    /// What the model is writing.
    asking: Cell<Option<&'static str>>,
    /// The message is there.
    over: Cell<bool>,
}

impl Idle {
    /// Runs `request`, which is only pending while it waits for the model to write `what`. Then
    /// this is noted in `asking`, and `started` is called.
    async fn ask<T>(
        &self,
        what: &'static str,
        request: impl Future<Output = T>,
        started: impl Fn(),
    ) -> T {
        tokio::pin!(request);
        std::future::poll_fn(|cx| {
            let polled = request.as_mut().poll(cx);
            if polled.is_pending() && self.asking.replace(Some(what)).is_none() {
                started();
            }
            polled
        })
        .await
    }
}

fn savepoint_report(attempt: &SavepointAttempt) -> String {
    let cost = attempt
        .cost_usd
        .map_or("unknown cost".to_string(), |c| format!("${c:.4}"));
    let unusable = |why: &str| {
        format!("asked for a savepoint before the cache expired, but the reply {why} ({cost})")
    };
    match &attempt.outcome {
        SavepointOutcome::Written => {
            format!("the model wrote a savepoint before the cache expired ({cost})")
        }
        SavepointOutcome::Declined => {
            format!("asked for a savepoint before the cache expired; the model wrote none ({cost})")
        }
        SavepointOutcome::Empty => unusable("was empty"),
        SavepointOutcome::CutOff => unusable("was cut off"),
        SavepointOutcome::ToolCall => unusable("was a tool call, which was not run"),
        SavepointOutcome::Refused => unusable("was a refusal"),
        SavepointOutcome::Cancelled => "the savepoint was skipped".to_string(),
        SavepointOutcome::NotSaved(e) => format!(
            "asked for a savepoint before the cache expired, but the session could not be saved \
             after the reply: {} ({cost})",
            sanitize(e)
        ),
        SavepointOutcome::Failed(e) => format!("asking for a savepoint failed: {}", sanitize(e)),
    }
}

fn set_label(control: Option<&Control>, label: Label) {
    if let Some(control) = control {
        control.set_label(label);
    }
}

/// The context size above which `agent` would be continued in a fresh session.
fn resume_limit(agent: &Agent) -> u64 {
    let cfg = agent.config();
    let mut items = Cow::Borrowed(agent.items());
    if items.is_empty() {
        // A session that was opened loads them with its first prompt.
        items = read_transcript(&agent.session().dir)
            .unwrap_or_default()
            .into();
    }
    if latest_savepoint(&items).is_some() {
        cfg.resume_fresh_tokens_with_savepoint
    } else {
        cfg.resume_fresh_tokens
    }
}

/// What [`idle_label`] says about the size of the context. Looking it up can read the transcript, so
/// that is not done on every tick.
struct ContextSize {
    /// `None` before the first model call.
    tokens: Option<u64>,
    /// See [`resume_limit`].
    limit: u64,
}

impl ContextSize {
    fn new(agent: &Agent) -> Self {
        Self {
            tokens: (agent.meta().last_call_ts > 0.0).then(|| shown_context_tokens(agent)),
            limit: resume_limit(agent),
        }
    }
}

/// What the prompt says between turns: the size of the context and the cost of the session, and
/// first the state of the cache if a context of this size would be continued in a fresh session.
/// Empty before the first model call.
fn idle_label(agent: &Agent, size: &ContextSize) -> Label {
    let Some(tokens) = size.tokens else {
        return Label::default();
    };
    let m = agent.meta();
    idle_parts(
        (tokens > size.limit).then(|| agent.cache_state(now_ts())),
        tokens,
        agent.config().context_window,
        m.cost_known.then_some(m.cost_usd),
    )
}

fn idle_parts(
    cache: Option<CacheState>,
    tokens: u64,
    window: Option<u64>,
    cost: Option<f64>,
) -> Label {
    let context = match window_percent(tokens, window) {
        Some(percent) => format!("{} ({percent}%)", format_tokens(tokens)),
        None => format_tokens(tokens),
    };
    let cache = cache.and_then(cache_part);
    Label::new(
        cache
            .into_iter()
            .chain([context])
            .chain(cost.map(format_usd)),
    )
}

/// `None` if the state is not known.
fn cache_part(cache: CacheState) -> Option<String> {
    match cache {
        // Not in seconds, which would draw the prompt anew all the time.
        CacheState::Warm { secs_left } if secs_left < 60.0 => Some("cache warm <1 min".into()),
        CacheState::Warm { secs_left } => Some(format!("cache warm {}", format_age(secs_left))),
        CacheState::Cold { .. } => Some("cache cold".into()),
        CacheState::Unknown => None,
    }
}

/// The items of the session in `dir`, without a lock or a repair.
fn read_transcript(dir: &Path) -> Result<Vec<Value>, String> {
    let path = dir.join("transcript.json");
    let raw = std::fs::read(&path).map_err(|e| format!("cannot read {}: {e}", path.display()))?;
    parse_items(&raw).map_err(|e| format!("{} is not a transcript: {e}", path.display()))
}

// ----- transcript digest -----

/// Prints the digest of the transcript of `session`, which is a directory or the start of an id
/// under `home`, from item `from` on. Only reads, so the session may be in use. Returns the exit
/// code.
pub fn print_digest(home: &Path, session: &str, from: usize) -> i32 {
    print_result(session_dir(home, session).and_then(|dir| {
        let text = sanitize(&digest(&read_transcript(&dir)?, from));
        Ok(text.into_bytes())
    }))
}

/// The session `session` names: a session directory, or the start of an id under `home`.
fn session_dir(home: &Path, session: &str) -> Result<PathBuf, String> {
    let path = Path::new(session);
    if path.join("transcript.json").is_file() {
        return Ok(path.to_path_buf());
    }
    Ok(find_by_prefix(&home.join("sessions"), session)?.dir)
}

/// Writes the output of a command that only reads to stdout, or its error to stderr. Returns the
/// exit code.
pub(crate) fn print_result(result: Result<Vec<u8>, String>) -> i32 {
    use std::io::Write;
    let bytes = match result {
        Ok(bytes) => bytes,
        Err(e) => {
            try_eprintln!("barehand: {e}");
            return 1;
        }
    };
    let mut out = std::io::stdout().lock();
    match out.write_all(&bytes).and_then(|()| out.flush()) {
        Ok(()) => 0,
        // The reader, such as `head`, has seen enough.
        Err(e) if e.kind() == std::io::ErrorKind::BrokenPipe => 0,
        Err(e) => {
            try_eprintln!("barehand: cannot write to stdout: {e}");
            1
        }
    }
}

/// Prints the skills the model may start, with their paths and whole descriptions: those called
/// `names`, or all if there are none. They are those of a new session, so of the configured
/// `workdir` (the current directory by default). In a command of a session (`BAREHAND_SESSION`) they
/// are those of its working directory, wherever the command runs, if the session has the absolute
/// path. Only reads. Returns the exit code.
pub fn print_skills(home: &Path, names: &[String]) -> i32 {
    let session = std::env::var_os("BAREHAND_SESSION").map(PathBuf::from);
    let list = Config::load(home, session.as_deref(), true)
        .map_err(|e| e.to_string())
        .and_then(|loaded| {
            let mut cfg = loaded.config;
            // A session saves a relative one as it is, but its commands already start in it.
            if session.is_some() && cfg.workdir.is_relative() {
                cfg.workdir = std::env::current_dir()
                    .map_err(|e| format!("cannot find the current directory: {e}"))?;
            }
            let places = SkillPlaces {
                trust_root: trusted_root(&cfg),
                workdir: cfg.workdir,
                user_home: default_user_home(),
                barehand_home: home.to_path_buf(),
            };
            places.describe(names)
        });
    if list.as_ref().is_ok_and(String::is_empty) {
        try_eprintln!("barehand: no skills");
    }
    print_result(list.map(|list| sanitize(&list).into_bytes()))
}

/// Whether no command has run in the `fresh` session yet, after which [`reopen`] fails.
fn can_reopen(fresh: &Agent) -> bool {
    fresh.meta().tool_calls == 0
}

// ----- call trace -----

/// Prints request `n` of `session` (see [`print_digest`]) byte for byte as it was sent. Only
/// reads. Returns the exit code.
pub fn print_trace_body(home: &Path, session: &str, n: usize) -> i32 {
    print_result(session_dir(home, session).and_then(|dir| {
        let (path, trace) = open_trace(home, &read_meta(&dir)?)?;
        trace.checked_body(n).map_err(|e| trace_error(&path, &e))
    }))
}

/// Prints the live cache entries that the history of `session` (see [`print_digest`]) starts with,
/// or of the one a command runs in (`BAREHAND_SESSION`). Only reads. Returns the exit code.
pub fn print_cache_points(home: &Path, session: Option<&str>) -> i32 {
    let session = match session {
        Some(session) => Ok(session.to_string()),
        None => std::env::var("BAREHAND_SESSION")
            .map_err(|_| "name a session: BAREHAND_SESSION is not set".to_string()),
    };
    print_result(
        session
            .and_then(|session| session_dir(home, &session))
            .and_then(|dir| cache_points(home, &dir))
            .map(String::into_bytes),
    )
}

fn cache_points(home: &Path, dir: &Path) -> Result<String, String> {
    let cfg = Config::load(home, Some(dir), true)
        .map_err(|e| e.to_string())?
        .config;
    let meta = read_meta(dir)?;
    // Before the trace, which has every request that the journal names by then.
    let path = dir.join("log").join("journal.jsonl");
    let journal =
        std::fs::read(&path).map_err(|e| format!("cannot read {}: {e}", path.display()))?;
    let accepted = accepted_calls(&journal, |model| min_cache_tokens(&cfg, model));
    let Some(last) = accepted.last() else {
        try_eprintln!(
            "barehand: no live cache entries known: the API has not accepted a request of this \
             session yet (those of the session it was forked from are not listed)"
        );
        return Ok(String::new());
    };
    if meta
        .last_request
        .as_ref()
        .is_some_and(|sent| sent.provider != cfg.provider)
    {
        try_eprintln!(
            "barehand: no live cache entries: the provider was switched since the last request"
        );
        return Ok(String::new());
    }
    let (path, trace) = open_trace(home, &meta)?;
    // Damaged content would only show in the sizes.
    trace
        .check(last.request)
        .map_err(|e| trace_error(&path, &e))?;
    let sent = trace
        .record(last.request)
        .map_err(|e| trace_error(&path, &e))?;
    if sent.cache_points.is_empty() {
        try_eprintln!(
            "barehand: the last request set no cache breakpoints, so its provider does not say \
             which prefixes it caches"
        );
        return Ok(String::new());
    }
    let entries = live_entries(&trace, &accepted, now_ts()).map_err(|e| trace_error(&path, &e))?;
    // The history that was accepted last. An edit made since is only in `transcript.json`.
    let state = dir.join(".state");
    let items = std::fs::read(state.join("transcript.last_good.json"))
        .ok()
        .and_then(|raw| parse_items(&raw).ok())
        .map_or_else(|| read_transcript(dir), Ok)?;
    let indices = wire_indices(&cfg, &meta, &items, &state.join("images"));
    let first = indices.iter().flatten().next();
    let mut out = String::new();
    for entry in entries.iter().filter(|e| e.in_history) {
        let item = match entry.message {
            // The system prompt, which Chat sends as a message.
            None => "-".to_string(),
            Some(message) if first.is_some_and(|&first| message < first) => "-".to_string(),
            Some(message) => match indices.iter().position(|&i| i == Some(message)) {
                Some(item) => item.to_string(),
                // It ends with a message that was not kept, such as a request for a savepoint.
                None => continue,
            },
        };
        out.push_str(&format!(
            "{item:>6}  {:>13}  {:>9}\n",
            entry.prefix_tokens, entry.secs_left as u64
        ));
    }
    if out.is_empty() {
        try_eprintln!("barehand: no live cache entries");
        return Ok(out);
    }
    Ok(format!("  item  prefix_tokens  secs_left\n{out}"))
}

fn read_meta(dir: &Path) -> Result<Meta, String> {
    let path = dir.join(".state").join("meta.json");
    let raw = std::fs::read(&path).map_err(|e| format!("cannot read {}: {e}", path.display()))?;
    serde_json::from_slice(&raw).map_err(|e| format!("{} is damaged: {e}", path.display()))
}

/// The call trace of the session with `meta`, and its directory.
fn open_trace(home: &Path, meta: &Meta) -> Result<(PathBuf, TraceReader), String> {
    let id = &meta.session_id;
    // It becomes a path.
    let mut parts = Path::new(id).components();
    if !matches!(
        (parts.next(), parts.next()),
        (Some(std::path::Component::Normal(_)), None)
    ) {
        return Err(format!("invalid session_id {id:?} in meta.json"));
    }
    let path = default_trace_dir(home, id);
    if !path.join("requests.jsonl").is_file() {
        return Err(format!("no call trace at {}", path.display()));
    }
    let trace = TraceReader::open(&path).map_err(|e| trace_error(&path, &e))?;
    Ok((path, trace))
}

fn trace_error(path: &Path, e: &CallTraceError) -> String {
    format!("cannot use the call trace at {}: {e}", path.display())
}

/// Opens the session that `fresh` was started for, and moves the cost of `fresh` to it.
/// Fails once a command has run in `fresh`: the old history does not have it, so the model could
/// run it again.
fn reopen(ui: &Ui, fresh: &mut Agent, undo: Option<&Undo>) -> Result<Agent, String> {
    let Some(undo) = undo else {
        return Err(
            "nothing to go back to: this session was not started for an expired cache in this run"
                .to_string(),
        );
    };
    let id = undo.old.file_name().unwrap_or_default().to_string_lossy();
    if !can_reopen(fresh) {
        return Err(format!(
            "cannot go back: this session has run a tool call, which the old one knows nothing \
             about; to open that one anyway, use: barehand --resume {id} --full"
        ));
    }
    // With the settings of this run, such as a model chosen with /model.
    let builder = Agent::open(&undo.old)
        .config(fresh.config().clone())
        .barehand_home(&ui.sessions.home)
        .user_home(default_user_home())
        .interactive(true);
    let mut old = ui.observe(builder).build().map_err(|e| e.to_string())?;
    // Before the old session is saved, so that that is the latest one.
    let _ = fresh.set_idle();
    old.take_back(fresh, &undo.decision)
        .map_err(|e| e.to_string())?;
    banner(&old);
    old.report_edits_set_aside();
    Ok(old)
}

enum Switch {
    /// The agent, a line typed at the trust prompt that was not an answer, and whether
    /// `Ctrl-C` ended that prompt.
    Opened(Box<Agent>, Option<String>, bool),
    /// The reason was printed.
    Failed,
    /// `SIGTERM` or `SIGHUP` arrived at the trust prompt.
    Terminate(Sig),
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
            try_eprintln!("barehand: {e}");
            return Switch::Failed;
        }
    };
    let (line, interrupted) = match ensure_trust(&ui.sessions.home, &cfg, input, signals).await {
        Trust::Go(line) => (line, false),
        Trust::Interrupted => (None, true),
        Trust::Terminate(sig) => return Switch::Terminate(sig),
    };
    match ui.sessions.open(target, override_prompt, |b| {
        ui.observe(b).save_when_needed()
    }) {
        Ok(mut agent) => {
            banner(&agent);
            // Opening it may have undone a switch. The user may leave without sending a message.
            agent.report_edits_set_aside();
            input.set_history(agent.config().prompt_history);
            Switch::Opened(Box::new(agent), line, interrupted)
        }
        Err(e) => {
            try_eprintln!("barehand: {e}");
            Switch::Failed
        }
    }
}

enum TurnEnd {
    Finished,
    /// `SIGTERM` or `SIGHUP`: state is saved, exit with its code.
    Terminated(Sig),
}

/// How a turn driven by [`drive_turn`] ended.
pub(crate) struct Driven {
    pub result: Result<TurnOutcome, AgentError>,
    /// What was asked for while it ran, whether or not it still had an effect.
    pub stopped: Option<Sig>,
}

/// Runs one turn while watching signals and `commands`, whose future must be cancel-safe and
/// resolves when a command asks for the same as a signal. `Int` cancels the turn, and the
/// agent can run another; `Term` and `Hup` cancel it and save the final record, and the caller
/// ends the process with [`Sig::exit_code`]. A `SIGINT` or `SIGTERM` while an earlier signal is
/// still being handled ends the process at once with `128 + signal`. A `SIGHUP` does not: a
/// closed terminal often sends it twice (from the shell and from the kernel). [`Signals::next`]
/// drops those that come right after a `SIGHUP`.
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
                    if signalled && sig != Sig::Hup {
                        exit_now(sig.exit_code());
                    }
                    signalled = true;
                    sig
                }
                sig = commands() => sig,
            };
            // The first one that ends the session decides the exit code. It also counts after a
            // `SIGINT`, which only cancels the turn.
            if !stopped.is_some_and(Sig::ends_session) {
                stopped = Some(sig);
            }
            cancel.cancel();
        }
    };
    match &result {
        // A signal that lands as the turn ends on its own changes nothing: only a turn that
        // ran `interrupted()` is rewritten.
        Ok(outcome) if outcome.status == SessionStatus::Interrupted => match stopped {
            Some(Sig::Term | Sig::Hup) => {
                let _ = agent.write_final(outcome);
            }
            Some(Sig::Int) => {
                let _ = agent.set_idle();
            }
            None => {}
        },
        // The turn failed instead of reporting the cancellation; the exit is still an
        // interrupt, so record it as one.
        Err(_) if stopped.is_some_and(Sig::ends_session) => {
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

/// Whether messages that are still queued when a turn is over get a turn of their own. One sent
/// after a cancellation is meant to be answered. One that was already waiting is part of what was
/// cancelled, also when the turn ended just before.
pub(crate) fn answers_queued(
    status: SessionStatus,
    stopped: Option<Sig>,
    sent_after_cancel: bool,
) -> bool {
    match stopped {
        None => status == SessionStatus::Replied,
        Some(sig) => {
            !sig.ends_session()
                && sent_after_cancel
                && matches!(status, SessionStatus::Replied | SessionStatus::Interrupted)
        }
    }
}

/// How often the number of queued messages next to the prompt is brought up to date.
const QUEUE_TICK: Duration = Duration::from_millis(200);

/// Runs a turn and prints how it ended, and more while queued messages wait for an answer. On a
/// terminal, the user can type meanwhile. Messages queued that way are added to `sent`.
async fn run_turns(
    ui: &Ui,
    agent: &mut Agent,
    input: &mut Input,
    signals: &mut Signals,
    sent: Option<&mut Vec<UserMessage>>,
) -> TurnEnd {
    let sent = RefCell::new(sent);
    let queue = agent.message_queue();
    let reader = agent.image_reader();
    let look = input.look();
    input.set_completion(agent);
    // Since when the user waits.
    let mut since = Instant::now();
    // The queue can also have the message the turn is for, which is the first one then.
    let typed = Cell::new(0);
    let waiting = || queue.len().min(typed.get());
    // Returns whether a message was queued that was sent after the turn was cancelled. The error is
    // what to print about one that was not sent, and its text.
    let typed_ahead = |entered: Typed, late: bool| {
        let after = matches!(&entered, Typed::Text { after_cancel, .. } if *after_cancel);
        let message = ui.typed_ahead(entered, late, &queue, &reader, &look)?;
        let queued = message.is_some();
        typed.set(typed.get() + usize::from(queued));
        if let (Some(sent), Some(message)) = (&mut *sent.borrow_mut(), message) {
            sent.push(message);
        }
        Ok::<_, (String, String)>(queued && after)
    };
    loop {
        // Before the prompt is drawn for the first time.
        ui.activity.set_queued(waiting());
        ui.activity.start_turn(agent.config().spinner);
        take_report(agent, &ui.reports, &ui.activity);
        let mut ahead = input.type_ahead(&ui.printer, ui.activity.clone());
        let has_editor = ahead.is_some();
        if has_editor {
            // They go to stderr, where the prompt is.
            agent.hold_edit_reports(true);
        }
        let (mut stopped, status, mut after_cancel) = loop {
            ui.activity.start_turn(agent.config().spinner);
            if let Some(ahead) = &ahead {
                ahead.start_turn(agent.cancel_token());
            }
            let mut after_cancel = false;
            take_report(agent, &ui.reports, &ui.activity);
            let Driven { result, stopped } = drive_turn(agent, signals, async || {
                let Some(ahead) = &mut ahead else {
                    return std::future::pending().await;
                };
                loop {
                    ui.activity.set_queued(waiting());
                    let typed = tokio::select! {
                        typed = ahead.next() => typed,
                        () = tokio::time::sleep(QUEUE_TICK) => continue,
                    };
                    let Some(typed) = typed else {
                        // The editor failed. The turn goes on without it.
                        ahead.give_up(&ui.printer);
                        return std::future::pending().await;
                    };
                    match typed_ahead(typed, false) {
                        Ok(after) => after_cancel |= after,
                        Err((note, text)) => {
                            // In this order: the note wakes the editor.
                            ahead.give_back(text);
                            ui.printer.note(&note);
                        }
                    }
                }
            })
            .await;
            ui.printer.end_turn();
            if !can_reopen(agent)
                && let Some(sent) = sent.take()
            {
                *sent = Vec::new();
            }
            let status = match &result {
                Ok(outcome) => {
                    ui.report(outcome);
                    if outcome.status == SessionStatus::Interrupted && stopped == Some(Sig::Int) {
                        ui.printer
                            .note("barehand: interrupted; the session can be resumed");
                    }
                    outcome.status
                }
                Err(e) => {
                    ui.printer.note(&format!("barehand: {e}"));
                    SessionStatus::Error
                }
            };
            if !has_editor || queue.is_empty() || !answers_queued(status, stopped, after_cancel) {
                break (stopped, status, after_cancel);
            }
            if stopped.is_some() {
                since = Instant::now();
            }
        };
        if let Some(ahead) = ahead {
            let in_turn = stopped;
            let rest;
            (rest, stopped) = input
                .end_type_ahead(ahead, &ui.printer, signals, stopped)
                .await;
            for typed in rest {
                match typed_ahead(typed, true) {
                    Ok(after) => after_cancel |= after,
                    Err((note, text)) => {
                        ui.printer.note(&note);
                        input.give_back(&text);
                    }
                }
            }
            let ending = stopped.is_some_and(Sig::ends_session);
            if !queue.is_empty() {
                if answers_queued(status, stopped, after_cancel) {
                    agent.hold_edit_reports(false);
                    if stopped.is_some() {
                        since = Instant::now();
                    }
                    continue;
                }
                // A terminal that takes no more output must not keep the session from ending.
                ui.keep_queued(agent, if ending { 0 } else { waiting() });
            }
            if let Some(sig) = stopped.filter(|sig| sig.ends_session())
                && !in_turn.is_some_and(Sig::ends_session)
            {
                // It came after the turn, as at the prompt.
                terminate(agent, sig);
            }
            agent.hold_edit_reports(false);
        }
        return match stopped {
            Some(sig) if sig.ends_session() => TurnEnd::Terminated(sig),
            // The user is there.
            Some(_) => TurnEnd::Finished,
            None => {
                notify(agent.config(), since.elapsed());
                TurnEnd::Finished
            }
        };
    }
}

/// Tells the user, who may look at something else, that a turn is over which took this long. Does
/// nothing unless that is configured.
fn notify(cfg: &Config, took: Duration) {
    use std::io::{IsTerminal, Write};
    let sequence: &[u8] = match cfg.notify {
        Notify::Off => return,
        Notify::Bell => b"\x07",
        Notify::Osc9 => b"\x1b]9;barehand: the turn is over\x07",
    };
    let mut out = std::io::stdout();
    if took >= Duration::from_secs(cfg.notify_min_s) && out.is_terminal() {
        // A terminal that is gone is noticed elsewhere.
        let _ = out.write_all(sequence).and_then(|()| out.flush());
    }
}

impl Ui {
    /// Handles what the user entered during a turn, or `late`, before the editor noticed that the
    /// turn was over. Returns the message if it was one, which is queued then. The error is what
    /// to print about one whose image cannot be attached, and its text.
    fn typed_ahead(
        &self,
        typed: Typed,
        late: bool,
        queue: &MessageQueue,
        reader: &ImageReader,
        look: impl Fn(&str) -> String,
    ) -> Result<Option<UserMessage>, (String, String)> {
        let text = match typed {
            Typed::Text { text, .. } => text,
            Typed::Eof => {
                self.printer.note(if late {
                    "barehand: Ctrl-D came just as the turn ended; press it again to leave"
                } else {
                    "barehand: a turn is running; Ctrl-C stops it, and Ctrl-D leaves then"
                });
                return Ok(None);
            }
        };
        let text = entered(&text);
        if text.is_empty() {
            return Ok(None);
        }
        if UserCommand::parse(text).is_some() {
            self.printer.note(&format!(
                "barehand: the ! command was not run: {}",
                if late {
                    "it came just as the turn ended; enter it again"
                } else {
                    "a turn is running; wait for its end, or stop it with Ctrl-C"
                }
            ));
            return Ok(None);
        }
        if let Some(cmd) = as_command(text, reader) {
            let mut parts = cmd.split_whitespace();
            let name = parts.next().unwrap_or("");
            let args: Vec<&str> = parts.collect();
            match builtin(name) {
                Some(Builtin::Help) => self.printer.line(&help()),
                Some(command) if !late && self.command_in_turn(command, &args) => {}
                _ => {
                    let why = if late {
                        "it came just as the turn ended; enter it again"
                    } else {
                        "it does not work during a turn; wait for its end, or stop it with Ctrl-C"
                    };
                    self.printer
                        .note(&format!("barehand: /{} was not run: {why}", sanitize(name)));
                }
            }
            return Ok(None);
        }
        let message = attach::message(text, reader)
            .and_then(|message| reader.store(&message).map(|()| message))
            .map_err(|e| (not_attached(&e), text.to_string()))?;
        self.printer.queued(&look(text));
        if let Some(note) = attached(&message) {
            self.printer.note(&note);
        }
        queue.push(message.clone());
        Ok(Some(message))
    }

    /// Runs a command that only reads, while a turn runs. Returns `false` if it is another one.
    fn command_in_turn(&self, command: Builtin, args: &[&str]) -> bool {
        match command {
            Builtin::Session => self.printer.line(&lock(&self.reports).session),
            Builtin::Context => {
                let report = lock(&self.reports).context_in_turn(now_ts());
                self.printer.line(&report);
            }
            Builtin::Cost => {
                let report = lock(&self.reports).cost_in_turn();
                self.printer.line(&report);
            }
            Builtin::Output if args.len() > 1 => self.printer.note(OUTPUT_USAGE),
            Builtin::Output => self.printer.show_end(args.first().copied()),
            _ => return false,
        }
        true
    }

    /// Saves the messages a turn did not get to, of which the user typed `count` meanwhile. The
    /// next turn sends them.
    fn keep_queued(&self, agent: &mut Agent, count: usize) {
        self.printer.note(&match agent.save_queued_messages() {
            Ok(()) if count == 0 => return,
            Ok(()) => {
                let messages = match count {
                    1 => "1 queued message was".to_string(),
                    n => format!("{n} queued messages were"),
                };
                format!("barehand: {messages} not answered; the model gets them with your next one")
            }
            Err(e) => format!("barehand: messages could not be saved: {e}"),
        });
    }

    /// Shows why a turn ended early. The printer has shown a reply already.
    fn report(&self, outcome: &TurnOutcome) {
        match outcome.status {
            SessionStatus::Replied | SessionStatus::Done | SessionStatus::Interrupted => {}
            other => self.printer.note(&format!(
                "barehand: {}: {}",
                status_name(other),
                sanitize(&outcome.text)
            )),
        }
    }
}

/// `SIGTERM` or `SIGHUP` at the prompt: `interrupted()`, final record, and the exit code.
pub(crate) fn terminate(agent: &mut Agent, sig: Sig) -> i32 {
    if agent.unsaved_config().is_some() {
        // Nothing has happened in it.
        return sig.exit_code();
    }
    match agent.interrupted() {
        Ok(outcome) => {
            let _ = agent.write_final(&outcome);
        }
        Err(e) => print_diagnostic(&e.to_string()),
    }
    sig.exit_code()
}

// ----- slash commands -----

enum Command {
    Continue,
    /// The session it needs could not be created. The user may want to try it again.
    GiveBack,
    Exit,
    /// `SIGTERM` or `SIGHUP` arrived.
    Terminate(Sig),
    Switch(Target),
    Reopen,
    /// Attach the image on the clipboard to this message, or to the next one if it is empty.
    Paste(String),
    /// The user has edited the transcript for the next request.
    Edited,
    /// Send this, which tells the model to use a skill.
    Skill(String),
}

/// Whether the session in `dir` is the one `agent` has open. Compares directory names: the listed path
/// is relative when `BAREHAND_HOME` is, and a copied directory keeps the original's
/// `session_id`. A session that is not on disk yet is none of those there.
fn is_open(agent: &Agent, dir: &Path) -> bool {
    agent.unsaved_config().is_none() && agent.session().dir.file_name() == dir.file_name()
}

/// Switches to the session in `dir`, which the user chose. `exact` is [`Start::Resume`]'s.
fn open_listed(ui: &Ui, agent: &Agent, dir: PathBuf, exact: bool) -> Command {
    let dir = if exact || is_open(agent, &dir) {
        dir
    } else {
        follow_chain(dir)
    };
    if is_open(agent, &dir) {
        let id = dir.file_name().unwrap_or_default().display();
        ui.printer.line(&format!("already in session {id}"));
        return Command::Continue;
    }
    // The current session stays open until the new one is built, so a failure leaves it running.
    Command::Switch(Target::Dir(dir))
}

/// `exact` is [`Start::Resume`]'s, for `/resume`. `can_go_back` is whether `/reopen` would work.
async fn command(
    ui: &Ui,
    agent: &mut Agent,
    cmd: &str,
    exact: bool,
    can_go_back: bool,
    input: &mut Input,
    signals: &mut Signals,
) -> Command {
    let mut parts = cmd.split_whitespace();
    let name = parts.next().unwrap_or("");
    let args: Vec<&str> = parts.collect();
    let Some(builtin) = builtin(name) else {
        // Looked up last, so that a skill cannot take the place of a command.
        return match agent.find_skill(name) {
            Some(path) => {
                let args = cmd.trim_start()[name.len()..].trim();
                Command::Skill(skill_prompt(name, &path, args))
            }
            None => {
                try_eprintln!("barehand: unknown command /{name}; /help lists them");
                Command::Continue
            }
        };
    };
    match builtin {
        Builtin::Exit => Command::Exit,
        Builtin::Help => {
            ui.printer.line(&help());
            Command::Continue
        }
        Builtin::Model => model_command(&ui.printer, &ui.sessions.home, agent, &args),
        Builtin::Session => {
            ui.printer.line(&session_report(agent));
            Command::Continue
        }
        Builtin::Context => {
            ui.printer.line(&context_report(agent));
            Command::Continue
        }
        Builtin::Cost => {
            ui.printer.line(&cost_report(agent));
            Command::Continue
        }
        Builtin::Output => {
            if args.len() > 1 {
                try_eprintln!("{OUTPUT_USAGE}");
                return Command::Continue;
            }
            // It can be long.
            input.release_keys();
            match ui.printer.show(args.first().copied(), signals).await {
                Shown::Done => Command::Continue,
                Shown::Terminate(sig) => Command::Terminate(sig),
            }
        }
        Builtin::Edit if args.is_empty() => edit_command(agent, input, signals).await,
        Builtin::Edit => {
            try_eprintln!("barehand: usage: /edit");
            Command::Continue
        }
        Builtin::Compact if args.is_empty() => compact_command(ui, agent, input, signals).await,
        Builtin::Compact => {
            try_eprintln!("barehand: usage: /compact");
            Command::Continue
        }
        Builtin::Undo => match args[..] {
            [] => undo_command(ui, agent, false, can_go_back, input, signals).await,
            ["--force"] => undo_command(ui, agent, true, can_go_back, input, signals).await,
            _ => {
                try_eprintln!("barehand: usage: /undo [--force]");
                Command::Continue
            }
        },
        Builtin::New => Command::Switch(Target::New),
        Builtin::Fork => {
            // The copy is made from its files.
            if let Err(e) = save_new_session(agent) {
                try_eprintln!("barehand: cannot fork: {}", sanitize(&e.to_string()));
                return Command::GiveBack;
            }
            Command::Switch(Target::Fork {
                dir: agent.session().dir.clone(),
                running: Some(agent.config().provider),
            })
        }
        Builtin::Reopen => Command::Reopen,
        Builtin::Paste => Command::Paste(cmd.trim_start()[name.len()..].trim().to_string()),
        Builtin::Resume => match args.first() {
            None => {
                let sessions = list_sessions(&ui.sessions.root);
                if sessions.is_empty() {
                    ui.printer.line("no sessions yet");
                } else if input.can_pick() {
                    let rows = picker_rows(&sessions, agent);
                    match input.pick(rows, signals).await {
                        Picked::Row(row) => {
                            let dir = sessions[row].dir.clone();
                            return open_listed(ui, agent, dir, exact);
                        }
                        Picked::Nothing => return Command::Continue,
                        Picked::Terminate(sig) => return Command::Terminate(sig),
                        // The printed list is still there.
                        Picked::Failed => {}
                    }
                }
                // Opening a session does not make it recent, so the open one may be further down.
                for (i, s) in sessions.iter().enumerate() {
                    let current = is_open(agent, &s.dir);
                    if i < 10 || current {
                        let mark = if current { '*' } else { ' ' };
                        let next = s
                            .continued_in
                            .as_ref()
                            .map(|id| format!("  continued in {id}"))
                            .unwrap_or_default();
                        ui.printer.line(&format!(
                            "{mark} {}  {}  turn {}{next}",
                            s.id, s.status, s.turn
                        ));
                    }
                }
                Command::Continue
            }
            Some(prefix) => match find_by_prefix(&ui.sessions.root, prefix) {
                Ok(s) => open_listed(ui, agent, s.dir, exact),
                Err(e) => {
                    try_eprintln!("barehand: {e}");
                    Command::Continue
                }
            },
        },
    }
}

const OUTPUT_USAGE: &str = "barehand: usage: /output [number of a tool call]";

/// Tells the model to use the skill `name`, whose `SKILL.md` is at `path`.
fn skill_prompt(name: &str, path: &Path, args: &str) -> String {
    // The model works in another directory if `BAREHAND_HOME` is relative.
    let path = std::path::absolute(path).unwrap_or_else(|_| path.to_path_buf());
    let prompt = format!(
        "Use the skill `{name}`: read {} and follow it.",
        path.display()
    );
    if args.is_empty() {
        prompt
    } else {
        format!("{prompt}\n\nArguments: {args}")
    }
}

/// The shell script that opens its arguments in `editor`, which can have arguments of its own, such as
/// `code --wait`. The editor replaces the shell, so that a signal reaches it and not only the
/// shell, unless `editor` is more than one command.
fn editor_script(editor: &OsStr) -> OsString {
    let text = editor.to_string_lossy();
    let compound = text
        .trim()
        .contains([';', '&', '|', '<', '>', '(', ')', '\n']);
    let first = text.split_whitespace().next().unwrap_or("");
    let mut script = OsString::from(match first.contains('=') {
        _ if compound => "",
        // `exec` takes no variables in front of the command.
        true => "exec env ",
        false => "exec ",
    });
    script.push(editor);
    script.push(" \"$@\"");
    script
}

/// `/edit`: has the user edit `transcript.json`, and loads what changed. A file that cannot be
/// used stays as the user left it.
async fn edit_command(agent: &mut Agent, input: &mut Input, signals: &mut Signals) -> Command {
    let editor = ["VISUAL", "EDITOR"]
        .into_iter()
        .filter_map(std::env::var_os)
        .find(|editor| !editor.to_string_lossy().trim().is_empty());
    let Some(editor) = editor else {
        try_eprintln!("barehand: no editor is set; put one in $VISUAL or $EDITOR");
        return Command::Continue;
    };
    match agent.sync_with_disk() {
        Ok(true) => try_eprintln!("barehand: {RELOADED}"),
        Ok(false) => {}
        Err(e) => {
            try_eprintln!("barehand: cannot sync with disk: {e}");
            return Command::Continue;
        }
    }
    if agent.items().is_empty() {
        try_eprintln!("barehand: nothing to edit: this session has no messages yet");
        return Command::Continue;
    }
    let path = agent.session().dir.join("transcript.json");
    let path = std::path::absolute(&path).unwrap_or(path);
    let script = editor_script(&editor);
    let mut program = tokio::process::Command::new("sh");
    program.arg("-c").arg(script).arg(&editor).arg(&path);
    match input.run_program(program, signals).await {
        Ok(Ended::Exited(status)) if status.success() => {}
        Ok(Ended::Exited(status)) => {
            let editor = sanitize(&editor.to_string_lossy());
            try_eprintln!("barehand: the editor {editor} failed ({status})");
        }
        Ok(Ended::Terminate(sig)) => return Command::Terminate(sig),
        Err(e) => try_eprintln!("barehand: cannot start the editor: {e}"),
    }
    // Also after a failure: it may have saved something before.
    match agent.adopt_user_edit() {
        Ok(EditSeen::Unchanged) => try_eprintln!("barehand: the transcript is unchanged"),
        Ok(EditSeen::Adopted {
            items_before,
            items_after,
        }) => {
            try_eprintln!(
                "barehand: the transcript was edited ({items_before} items before, {items_after} \
                 after); your next message goes out with it"
            );
            return Command::Edited;
        }
        Ok(EditSeen::Unusable(why)) => try_eprintln!(
            "barehand: the edited transcript cannot be used: {}. {} stays as you left it; repair \
             it with /edit. Until then the model gets the previous history, but nothing new in \
             the conversation is saved and the model cannot run commands",
            sanitize(&why),
            path.display()
        ),
        Ok(EditSeen::Repaired) => try_eprintln!(
            "barehand: the transcript was repaired, and what was said meanwhile is saved"
        ),
        Ok(EditSeen::Restored) => {
            try_eprintln!(
                "barehand: transcript.json was gone; the history was written to it again"
            );
        }
        // Reported as an event.
        Ok(EditSeen::SetAside) => {}
        Err(e) => try_eprintln!("barehand: cannot load the edited transcript: {e}"),
    }
    Command::Continue
}

/// Runs `work` to its end. A signal cancels `cancel`, which stops it, and a second one ends the
/// process. Also returns the signal, one that ends the session if there was one.
async fn stoppable<T>(
    work: impl Future<Output = T>,
    cancel: &CancellationToken,
    input: &Input,
    signals: &mut Signals,
) -> (T, Option<Sig>) {
    let mut stopped: Option<Sig> = None;
    tokio::pin!(work);
    loop {
        tokio::select! {
            result = &mut work => return (result, stopped),
            sig = signals.next() => {
                if stopped.is_some() && sig != Sig::Hup {
                    exit_now(sig.exit_code());
                }
                if !stopped.is_some_and(Sig::ends_session) {
                    stopped = Some(sig);
                }
                cancel.cancel();
                input.drop_keys();
            }
        }
    }
}

/// `/undo`: restores the files of the working directory. `Ctrl-C` stops it until it starts to
/// change them.
async fn undo_command(
    ui: &Ui,
    agent: &mut Agent,
    force: bool,
    can_go_back: bool,
    input: &Input,
    signals: &mut Signals,
) -> Command {
    let cancel = agent.cancel_token();
    let (result, stopped) = stoppable(agent.undo(force), &cancel, input, signals).await;
    match result {
        Ok(outcome @ UndoOutcome::Undone(_)) => ui.printer.line(&sanitize(&outcome.report())),
        Ok(outcome) => {
            try_eprintln!("barehand: {}", sanitize(&outcome.report()));
            if can_go_back && matches!(outcome, UndoOutcome::InEarlierSession(_)) {
                try_eprintln!(
                    "barehand: /reopen goes back to the session before this one, but sends your \
                     messages there again"
                );
            }
        }
        Err(e) => try_eprintln!("barehand: /undo: {}", sanitize(&e.to_string())),
    }
    if let Some(sig) = stopped.filter(|sig| sig.ends_session()) {
        return Command::Terminate(sig);
    }
    if stopped.is_some() {
        // A cancelled token stays cancelled.
        agent.rearm();
    }
    Command::Continue
}

/// `/compact`: replaces the older part of the history with a summary. `Ctrl-C` stops it.
async fn compact_command(
    ui: &Ui,
    agent: &mut Agent,
    input: &Input,
    signals: &mut Signals,
) -> Command {
    let cancel = agent.cancel_token();
    try_eprintln!("barehand: writing a summary; Ctrl-C stops it");
    let (result, stopped) = stoppable(agent.compact(), &cancel, input, signals).await;
    if let Some(sig) = stopped.filter(|sig| sig.ends_session()) {
        return Command::Terminate(sig);
    }
    if stopped.is_some() {
        // A cancelled token stays cancelled.
        agent.rearm();
    }
    match result {
        Ok(CompactionOutcome::Compacted(done)) => {
            ui.printer.line(&done.report());
            return Command::Edited;
        }
        Ok(CompactionOutcome::EditWon) => {
            try_eprintln!(
                "barehand: transcript.json was edited meanwhile; your next message goes out with \
                 the edit, and the summary was thrown away"
            );
            return Command::Edited;
        }
        Ok(CompactionOutcome::NothingToCompact) => try_eprintln!(
            "barehand: nothing to compact: the conversation is no longer than the part that is \
             kept (compaction.keep_recent_tokens)"
        ),
        Ok(CompactionOutcome::Cancelled) => {
            try_eprintln!("barehand: stopped; the conversation is unchanged");
        }
        Ok(CompactionOutcome::CostLimit(why) | CompactionOutcome::Failed(why)) => {
            try_eprintln!("barehand: not compacted: {}", sanitize(&why));
        }
        Err(e) => try_eprintln!("barehand: cannot compact the conversation: {e}"),
    }
    Command::Continue
}

const MODEL_USAGE: &str = "usage: /model [provider] <name> [--api-base <url>] \
                           [--api-key-env <var> | --no-key] [--send-headers]";

/// The arguments of `/model`, with a preset of `cfg` expanded, and the name of that preset.
fn parse_model_args(args: &[&str], cfg: &Config) -> Result<(ModelSwitch, Option<String>), String> {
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
            "--no-key" => to.no_key = true,
            flag if flag.starts_with("--") => return Err(MODEL_USAGE.to_string()),
            name => names.push(name),
        }
    }
    let provider =
        |name: &str| serde_json::from_value::<ProviderKind>(Value::String(name.to_string())).ok();
    let model = match names[..] {
        // A provider without a model.
        [name] if provider(name).is_some() && !cfg.presets.contains_key(name) => {
            return Err(MODEL_USAGE.to_string());
        }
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
    to.expand_preset(cfg).map_err(|e| e.to_string())?;
    let preset = cfg.presets.contains_key(model).then(|| model.to_string());
    Ok((to, preset))
}

fn model_command(printer: &Printer, home: &Path, agent: &mut Agent, args: &[&str]) -> Command {
    if args.is_empty() {
        let cfg = agent.config();
        printer.line(&format!(
            "{} ({})",
            cfg.effective_model(),
            cfg.provider.name()
        ));
        return Command::Continue;
    }
    let (to, preset) = match parse_model_args(args, agent.config()) {
        Ok(parsed) => parsed,
        Err(e) => {
            try_eprintln!("barehand: {e}");
            return Command::Continue;
        }
    };
    let old = agent.config().clone();
    let known: Vec<_> = agent.meta().provider_settings.keys().copied().collect();
    // Only a preset names one.
    let effort = to.effort.clone();
    let shown = agent.session().dir.clone();
    let switched = agent.switch(to);
    // Another provider is recorded in the session, which saves a new one.
    show_if_moved(agent, &shown);
    match switched {
        Ok(()) => {
            // What the session has when it is opened again without flags.
            let saved = match agent.unsaved_config() {
                Some(config) => config["reasoning_effort"].as_str().map(str::to_string),
                None => Config::load(home, Some(&agent.session().dir), true)
                    .map(|loaded| loaded.config.reasoning_effort)
                    .ok(),
            };
            printer.line(&switched_report(
                &old,
                agent.config(),
                &known,
                preset.as_deref().map(|name| (name, effort.as_deref())),
                saved.as_deref(),
            ));
            if let Some(w) = agent.config().effort_warning() {
                try_eprintln!("barehand: warning: {w}");
            }
        }
        Err(e @ AgentError::HeadersNotConfirmed { .. }) => {
            try_eprintln!("barehand: {e}. Add --send-headers to the command to allow it");
        }
        Err(e) => {
            try_eprintln!("barehand: {e}");
            // Not after an error in the command itself, which is found before the session is saved.
            if matches!(e, AgentError::Session(_)) && agent.unsaved_config().is_some() {
                return Command::GiveBack;
            }
        }
    }
    Command::Continue
}

/// What `/model` changed. Nothing was sent to a new provider yet, so the user can still go back.
/// `known` are the providers the session had settings of before, `preset` is the name of the
/// preset that was used and the effort it sets, and `saved_effort` is the one the session has when
/// it is opened again.
fn switched_report(
    old: &Config,
    new: &Config,
    known: &[ProviderKind],
    preset: Option<(&str, Option<&str>)>,
    saved_effort: Option<&str>,
) -> String {
    let model = new.effective_model();
    let effort = preset.and_then(|(_, effort)| effort);
    let with_effort = effort.map_or(String::new(), |e| format!(" with effort {e}"));
    if old.provider == new.provider {
        // The preset's name, as its model can be the name of another preset.
        let name = preset.map_or(model, |(name, _)| name);
        let in_use = new.reasoning_effort.as_str();
        // One that neither the preset nor the session brings back.
        let flag = if effort.is_none() && saved_effort != Some(in_use) {
            format!(" --effort {in_use}")
        } else {
            String::new()
        };
        // The settings recorded for a switched session go before those in `config.json`.
        let keep = if known.is_empty() && preset.is_some() {
            format!("pass --model {name}{flag} to keep it")
        } else if known.is_empty() {
            format!("pass --model {name}{flag} or set it in config.json to keep it")
        } else {
            let provider = new.provider.name();
            format!("pass --provider {provider} --model {name}{flag} to keep it")
        };
        return format!("model is now {model}{with_effort} for this run; {keep}");
    }
    let key = if new.auth == "none" {
        "without a key".to_string()
    } else if new.auth == GOOGLE_ADC {
        "with the Google credentials".to_string()
    } else {
        format!("with the key {}", new.effective_api_key_env())
    };
    let mut report = format!(
        "model is now {model} ({}){with_effort}; requests go to {} {key}",
        new.provider.name(),
        redact_url(&new.effective_api_base()),
    );
    // Those the new provider has too, from the time the session last used it, are kept.
    let mut unused = Vec::new();
    if !old.request_extra.is_empty() && old.request_extra != new.request_extra {
        unused.push("request_extra");
    }
    if old.service_tier.is_some() && old.service_tier != new.service_tier {
        unused.push("service_tier");
    }
    if old.max_output_tokens.is_some() && old.max_output_tokens != new.max_output_tokens {
        unused.push("max_output_tokens");
    }
    if old.context_window.is_some() && old.context_window != new.context_window {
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
             effort, address, and key set there",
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
    ContextReport::new(agent).map_or_else(|| NO_CALLS.to_string(), |report| report.line(now_ts()))
}

/// What `/session`, `/context`, and `/cost` say during a turn: the values after its last model call,
/// or from before the turn. After a compaction or a rollback, the size of the context can be an
/// estimate.
#[derive(Default)]
struct Reports {
    session: String,
    /// `None` before the first model call.
    context: Option<ContextReport>,
    cost: String,
    /// `cost` is about at least one model call.
    has_calls: bool,
}

impl Reports {
    fn new(agent: &Agent) -> Self {
        Self {
            session: session_report(agent),
            context: ContextReport::new(agent),
            cost: cost_report(agent),
            has_calls: agent.meta().model_calls > 0,
        }
    }

    fn context_in_turn(&self, now: f64) -> String {
        match &self.context {
            Some(report) => format!("{}\n{AS_OF_LAST_CALL}", report.line(now)),
            None => NO_CALLS.to_string(),
        }
    }

    fn cost_in_turn(&self) -> String {
        match self.has_calls {
            true => format!("{}\n{AS_OF_LAST_CALL}", self.cost),
            false => self.cost.clone(),
        }
    }
}

const AS_OF_LAST_CALL: &str = "(as of the last model call; a turn is running)";

fn lock(reports: &Mutex<Reports>) -> MutexGuard<'_, Reports> {
    reports.lock().unwrap_or_else(PoisonError::into_inner)
}

/// Keeps what a turn of `agent` cannot be asked for while it runs.
fn take_report(agent: &Agent, reports: &Mutex<Reports>, activity: &Activity) {
    let new = Reports::new(agent);
    let context = new.context.as_ref();
    activity.set_context(context.and_then(|c| window_percent(c.tokens, c.window)));
    *lock(reports) = new;
}

/// The values of `/context`.
struct ContextReport {
    tokens: u64,
    window: Option<u64>,
    /// Of the last call.
    cached_percent: u64,
    /// Not the state, which changes with the time.
    cache: CacheClock,
    turn: u64,
}

impl ContextReport {
    /// `None` before the first model call.
    fn new(agent: &Agent) -> Option<Self> {
        let m = agent.meta();
        (m.last_call_ts > 0.0).then(|| Self {
            tokens: shown_context_tokens(agent),
            window: agent.config().context_window,
            cached_percent: percent(m.last_cached_tokens, m.last_context_tokens),
            cache: agent.cache_clock(),
            turn: m.turn,
        })
    }

    fn line(&self, now: f64) -> String {
        let cache = self.cache.state(now);
        context_line(
            self.tokens,
            self.window,
            self.cached_percent,
            cache,
            self.turn,
        )
    }
}

fn shown_context_tokens(agent: &Agent) -> u64 {
    let m = agent.meta();
    if m.transcript_edit_pending && agent.items().is_empty() {
        // An earlier process took over the edit. The history itself is only loaded with the first
        // prompt.
        read_transcript(&agent.session().dir)
            .map_or(m.last_context_tokens, |items| estimate_items_tokens(&items))
    } else {
        agent.context_tokens()
    }
}

/// How full the context is. `None` if its limit is not known.
fn window_percent(tokens: u64, window: Option<u64>) -> Option<u64> {
    let window = window.filter(|&window| window > 0)?;
    Some(percent(tokens, window))
}

/// `cached_percent` is about the last call.
fn context_line(
    tokens: u64,
    window: Option<u64>,
    cached_percent: u64,
    cache: CacheState,
    turn: u64,
) -> String {
    let size = match window.filter(|&window| window > 0) {
        Some(window) => format!(
            "{} of {} tokens ({}%)",
            format_tokens(tokens),
            format_tokens(window),
            percent(tokens, window)
        ),
        None => format!("{} tokens", format_tokens(tokens)),
    };
    let cache = match cache {
        CacheState::Warm { secs_left } if secs_left < 60.0 => {
            format!("{cached_percent}% cached, warm for <1 min")
        }
        CacheState::Warm { secs_left } => {
            format!(
                "{cached_percent}% cached, warm for {}",
                format_age(secs_left)
            )
        }
        CacheState::Cold { .. } => "cache cold".to_string(),
        CacheState::Unknown => format!("{cached_percent}% cached"),
    };
    format!("{size} | {cache} | turn {turn}")
}

fn cost_report(agent: &Agent) -> String {
    let m = agent.meta();
    cost_line(
        m.cost_known.then_some(m.cost_usd),
        m.prior_cost_known.then_some(m.prior_cost_usd),
        m.model_calls,
        [m.input_tokens, m.cached_tokens, m.output_tokens],
    )
}

/// `cost` is that of this session and `earlier` that of the ones it continues, `None` if unknown.
fn cost_line(
    cost: Option<f64>,
    earlier: Option<f64>,
    calls: u64,
    [input, cached, output]: [u64; 3],
) -> String {
    let cost = cost.map_or_else(
        || "cost unknown (no price for this model)".to_string(),
        format_usd,
    );
    let earlier = match earlier {
        Some(0.0) => String::new(),
        Some(usd) => format!(" (+ {} earlier)", format_usd(usd)),
        None => " (+ unknown earlier)".to_string(),
    };
    let usage = match calls {
        0 => NO_CALLS.to_string(),
        _ => format!(
            "{calls} {} | {} tokens in ({}% cached), {} out",
            if calls == 1 { "call" } else { "calls" },
            format_tokens(input),
            percent(cached, input),
            format_tokens(output)
        ),
    };
    format!("{cost}{earlier} | {usage}")
}

const NO_CALLS: &str = "no model calls yet";

fn format_usd(usd: f64) -> String {
    if usd > 0.0 && usd < 0.01 {
        "<$0.01".to_string()
    } else {
        format!("${usd:.2}")
    }
}

/// `part` of `whole` in percent, rounded, but 100 only if they are equal. 0 if `whole` is 0.
fn percent(part: u64, whole: u64) -> u64 {
    if whole == 0 {
        return 0;
    }
    let (part, whole) = (u128::from(part), u128::from(whole));
    let percent = match (part * 100 + whole / 2) / whole {
        100 if part < whole => 99,
        100 if part > whole => 101,
        rounded => rounded,
    };
    u64::try_from(percent).unwrap_or(u64::MAX)
}

#[cfg(test)]
mod tests {

    #[test]
    fn the_label_between_turns_has_what_is_known() {
        let known = (Some(200_000), Some(1.1));
        let warm = Some(CacheState::Warm { secs_left: 2_530.0 });
        for (cache, tokens, (window, cost), expected) in [
            (
                None,
                61_000,
                (Some(200_000), Some(0.43)),
                "61k (31%) | $0.43",
            ),
            (
                warm,
                120_000,
                known,
                "cache warm 42 min | 120k (60%) | $1.10",
            ),
            (warm, 120_000, (None, None), "cache warm 42 min | 120k"),
            (
                Some(CacheState::Unknown),
                120_000,
                known,
                "120k (60%) | $1.10",
            ),
            (None, 61_000, (None, Some(0.001)), "61k | <$0.01"),
            (None, 61_000, (Some(200_000), None), "61k (31%)"),
            (None, 61_000, (Some(0), None), "61k"),
        ] {
            let label = idle_parts(cache, tokens, window, cost).fit(usize::MAX);
            assert_eq!(label, expected);
        }
    }

    #[test]
    fn the_switch_report_names_only_settings_the_new_provider_lacks() {
        let mut old = Config::defaults(true);
        old.service_tier = Some("flex".into());
        old.max_output_tokens = Some(1_000);
        let mut new = old.clone();
        new.provider = ProviderKind::Anthropic;
        new.service_tier = None;
        // Restored from the time the session last used it.
        let report = switched_report(&old, &new, &[ProviderKind::Anthropic], None, None);
        assert!(
            report.contains("not used here, as set for openai-responses: service_tier\n"),
            "{report}"
        );
        assert!(!report.contains("max_output_tokens"), "{report}");
        new.max_output_tokens = Some(2_000);
        let report = switched_report(&old, &new, &[], None, None);
        assert!(
            report.contains("service_tier, max_output_tokens"),
            "{report}"
        );

        new.auth = GOOGLE_ADC.into();
        new.vertex.project = Some("my-project".into());
        let report = switched_report(&old, &new, &[], None, None);
        let to = "requests go to https://aiplatform.googleapis.com with the Google credentials";
        assert!(report.contains(to), "{report}");
    }
    use super::*;

    #[test]
    fn the_context_line_has_the_size_then_the_cache_then_the_turn() {
        let window = Some(200_000);
        let warm = |secs_left| CacheState::Warm { secs_left };
        let cold = CacheState::Cold { secs_since: 5.0 };
        for (window, cache, expected) in [
            (
                window,
                warm(2_550.0),
                "30k of 200k tokens (15%) | 99% cached, warm for 42 min | turn 11",
            ),
            (
                None,
                warm(2_550.0),
                "30k tokens | 99% cached, warm for 42 min | turn 11",
            ),
            (
                Some(0),
                warm(60.0),
                "30k tokens | 99% cached, warm for 1 min | turn 11",
            ),
            (
                window,
                warm(59.9),
                "30k of 200k tokens (15%) | 99% cached, warm for <1 min | turn 11",
            ),
            (
                window,
                cold,
                "30k of 200k tokens (15%) | cache cold | turn 11",
            ),
            (
                window,
                CacheState::Unknown,
                "30k of 200k tokens (15%) | 99% cached | turn 11",
            ),
        ] {
            assert_eq!(context_line(30_115, window, 99, cache, 11), expected);
        }
    }

    #[test]
    fn the_cost_line_has_the_cost_then_the_calls_then_the_tokens() {
        let tokens = [310_000, 285_200, 8_000];
        let usage = "14 calls | 310k tokens in (92% cached), 8k out";
        for (cost, earlier, expected) in [
            (Some(0.42), Some(0.0), "$0.42"),
            (Some(0.42), Some(1.2), "$0.42 (+ $1.20 earlier)"),
            (Some(0.42), Some(0.001), "$0.42 (+ <$0.01 earlier)"),
            (Some(0.42), None, "$0.42 (+ unknown earlier)"),
            (None, Some(0.0), "cost unknown (no price for this model)"),
            (
                None,
                Some(1.2),
                "cost unknown (no price for this model) (+ $1.20 earlier)",
            ),
        ] {
            let line = cost_line(cost, earlier, 14, tokens);
            assert_eq!(line, format!("{expected} | {usage}"));
        }
        assert_eq!(
            cost_line(Some(0.42), Some(0.0), 1, [0, 0, 0]),
            "$0.42 | 1 call | 0 tokens in (0% cached), 0 out"
        );
        assert_eq!(
            cost_line(Some(0.0), Some(0.0), 0, [0, 0, 0]),
            "$0.00 | no model calls yet"
        );
        assert_eq!(
            cost_line(Some(0.0), Some(1.2), 0, [0, 0, 0]),
            "$0.00 (+ $1.20 earlier) | no model calls yet"
        );
        assert_eq!(
            cost_line(Some(0.0), None, 0, [0, 0, 0]),
            "$0.00 (+ unknown earlier) | no model calls yet"
        );
    }

    #[test]
    fn costs_have_cents_and_less_is_not_nothing() {
        for (usd, text) in [
            (0.0, "$0.00"),
            (0.000_1, "<$0.01"),
            (0.009_9, "<$0.01"),
            (0.01, "$0.01"),
            (0.999, "$1.00"),
            (1_000.0, "$1000.00"),
        ] {
            assert_eq!(format_usd(usd), text);
        }
    }

    #[test]
    fn a_hundred_percent_is_exact() {
        for (part, whole, expected) in [
            (0, 0, 0),
            (5, 0, 0),
            (0, 1_000, 0),
            (4, 1_000, 0),
            (5, 1_000, 1),
            (985, 1_000, 99),
            (997, 1_000, 99),
            (1_000, 1_000, 100),
            (1_001, 1_000, 101),
            (1_500, 1_000, 150),
            (u64::MAX, u64::MAX, 100),
        ] {
            assert_eq!(percent(part, whole), expected, "{part} of {whole}");
        }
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

    #[test]
    fn a_relative_folder_is_not_a_trust_decision() {
        // Both name the working directory of the test.
        let cwd = std::env::current_dir().unwrap();
        let mut projects = std::collections::BTreeMap::from([(".".to_string(), json!(true))]);
        assert_eq!(trust_decision(&projects, &cwd), None);
        projects.insert(cwd.to_string_lossy().into_owned(), json!(false));
        assert_eq!(trust_decision(&projects, &cwd), Some(false));
    }

    #[test]
    fn an_editor_replaces_its_shell_if_it_is_one_command() {
        for (editor, script) in [
            ("vim", r#"exec vim "$@""#),
            ("code --wait", r#"exec code --wait "$@""#),
            ("LANG=C vim -n", r#"exec env LANG=C vim -n "$@""#),
            ("stty sane; vim", r#"stty sane; vim "$@""#),
        ] {
            assert_eq!(editor_script(OsStr::new(editor)), script);
        }
    }

    /// A session directory with this `transcript.json`.
    fn session_with(transcript: &str) -> tempfile::TempDir {
        let dir = tempfile::tempdir().unwrap();
        std::fs::write(dir.path().join("transcript.json"), transcript).unwrap();
        dir
    }

    #[test]
    fn the_first_message_is_the_one_in_the_transcript() {
        let user = r#"{"role": "user", "content": "first"}"#;
        let harness = r#"{"role": "user", "content": "[harness] note"}"#;
        let context = r#"{"role": "user", "content": [
            {"type": "text", "text": "<context>\nx\n</context>"}, {"type": "text", "text": "first"}]}"#;
        for (transcript, first) in [
            (
                format!(r#"{{"v": [1], "items": [{user}, {harness}]}}"#),
                Some("first"),
            ),
            (
                format!(r#"{{"items": [{harness}, {user}]}}"#),
                Some("first"),
            ),
            (format!(r#"{{"items": [{context}]}}"#), Some("first")),
            (format!("[{user}]"), Some("first")),
            // Nothing after it is read.
            (format!(r#"{{"items": [{user}, oops"#), Some("first")),
            (r#"{"items": []}"#.to_string(), None),
            (r#"{"items": {"items": []}}"#.to_string(), None),
            ("7".to_string(), None),
            (String::new(), None),
        ] {
            let dir = session_with(&transcript);
            // The journal still has what the user sent before an edit.
            std::fs::create_dir(dir.path().join("log")).unwrap();
            let old = json!({"turn": 0, "kind": "user", "text": "old"}).to_string();
            std::fs::write(dir.path().join("log/journal.jsonl"), old).unwrap();
            assert_eq!(first_message(dir.path()).as_deref(), first, "{transcript}");
        }
    }

    #[test]
    fn a_cost_that_misses_something_is_not_shown() {
        let root = tempfile::tempdir().unwrap();
        let state = root.path().join("s").join(".state");
        std::fs::create_dir_all(&state).unwrap();
        for (extra, cost) in [
            ("", Some(1.5)),
            (
                r#", "cost_known": true, "usage_complete": true, "usage_pending": false"#,
                Some(1.5),
            ),
            (r#", "cost_known": false"#, None),
            (r#", "usage_complete": false"#, None),
            (r#", "usage_pending": true"#, None),
        ] {
            let meta = format!(r#"{{"cost_usd": 1.5{extra}}}"#);
            std::fs::write(state.join("meta.json"), meta).unwrap();
            assert_eq!(list_sessions(root.path())[0].cost_usd, cost, "{extra}");
        }
    }

    #[test]
    fn a_title_with_nothing_to_show_gives_way_to_the_first_message() {
        let dir = session_with(r#"[{"role": "user", "content": "fix the parser"}]"#);
        for (title, shown) in [
            (Some("A title"), "A title"),
            (Some("\x1b[0m"), "fix the parser"),
            (None, "fix the parser"),
        ] {
            assert_eq!(shown_title(title, dir.path()).as_deref(), Some(shown));
        }
        let empty = session_with(r#"[{"role": "user", "content": "\u001b[0m"}]"#);
        assert_eq!(shown_title(None, empty.path()), None);
    }
}
