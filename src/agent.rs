//! The agent loop: `Agent::start`, `Agent::run_turn`, and the headless runner.
//!
//! `run_turn` follows the eleven steps of `docs/design-spec.md` §6, minus the
//! `unexpected_cache_miss` wire diff (step 5 only snapshots the `prev_*` counters it needs).
//! A `ModelError` that survives the retry loop goes through the 8-step recovery cascade:
//! [`cascade_step`] picks the step and [`Agent::recover_model_error`] runs it. Step 2 does not
//! compact yet (there is no compaction), so an overflow other than a growth-edit rollback
//! ends the turn as `context_full`.
//!
//! Functions here anchored to `verification/tla/RecoveryCascade.tla`:
//! `run_turn` (the turn loop and its budget), the inner empty-reply retry (`EmptyReplyBound`),
//! the incomplete-continuation counter (`IncompleteContinuationsBound`), the refusal stop
//! (`RefusalIsTerminalAndPure`), and `cascade_step` and `recover_model_error` (the cascade). And to
//! `TranscriptLifecycle.tla`: `start` (`StartResume`) and the inflight write in step 9
//! (`WriteInflightAndStartBash`).

use std::collections::{BTreeMap, HashSet, VecDeque};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicI32, Ordering};
use std::time::{Duration, Instant};

use serde_json::{Value, json};
use thiserror::Error;
use tokio_util::sync::CancellationToken;

use crate::auth::{AuthError, resolve_api_key};
use crate::bash::{BashError, BashExecutor, bash_tool_schema};
use crate::calltrace::{CallTrace, default_trace_dir};
use crate::config::{
    Config, ConfigError, InterruptSignal, Meta, ProviderKind, SessionStatus, render_session_prompt,
    rerender_for_tool_mode,
};
use crate::events::{AgentEvent, UsageTotals, summarize_output};
use crate::headers::custom_headers;
use crate::hooks::HookRunner;
use crate::journal::{Journal, now_ts, status_name, write_result};
use crate::meter;
use crate::providers::client::build_client;
use crate::providers::{
    AnthropicProvider, AnyProvider, ModelError, NormalizedResponse, ResponseStatus,
    ResponsesProvider, SendContext, StreamEvent, first_tool_item,
};
use crate::session::{
    Session, SessionError, SessionLock, build_context_block_in, generate_cache_key,
    generate_session_id, record_no_tools, sha256_hex, without_tool_hints, write_bytes_atomic,
    write_json_atomic,
};
use crate::transcript::{EditOutcome, StartRecovery, TranscriptStore};
use barehand_core::types::{CacheKey, SessionId};

/// Recovery retries allowed per turn, so contradictory server errors cannot spin forever.
const MAX_INNER_ITERATIONS: u32 = 6;
/// The 3rd consecutive empty reply fails the turn.
const MAX_EMPTY_REPLIES: u32 = 3;
/// The 5th consecutive cutoff without a tool call stops the loop.
const MAX_INCOMPLETE_CONTINUATIONS: u32 = 5;
const EMPTY_RETRY_DELAY: Duration = Duration::from_millis(200);
const DEFAULT_IMAGE_MAX_BYTES: usize = 20 * 1024 * 1024;
const INTERRUPTED_OUTPUT: &str = "[interrupted by the user before this finished]";

#[derive(Debug, Error)]
pub enum AgentError {
    #[error(transparent)]
    Session(#[from] SessionError),
    #[error(transparent)]
    Config(#[from] ConfigError),
    #[error(transparent)]
    Auth(#[from] AuthError),
    #[error("cannot build the HTTP client: {0}")]
    Client(#[from] reqwest::Error),
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),
    /// A problem with what the caller supplied (an empty or unreadable task), not a crash.
    #[error("{0}")]
    Usage(String),
    #[error("{0}")]
    Other(String),
}

/// How one `run_turn` ended.
#[derive(Debug, Clone, PartialEq)]
pub struct TurnOutcome {
    pub status: SessionStatus,
    /// The reply for `done` / `replied`, otherwise the reason for stopping.
    pub text: String,
}

/// How a headless run ended.
#[derive(Debug, Clone, PartialEq)]
pub struct HeadlessOutcome {
    pub status: SessionStatus,
    pub summary: String,
    pub exit_code: i32,
    /// Set when `log/result.md` could not be written (the status itself is in `meta.json`).
    pub result_error: Option<String>,
}

/// What [`Agent::recover_model_error`] decided.
#[derive(Debug, Clone, PartialEq)]
pub enum Recovery {
    /// End the turn with this status.
    Stop(SessionStatus, String),
    /// History was repaired; call the model again inside the same turn.
    Retry,
}

/// The step of the 8-step recovery cascade (`docs/design-spec.md` §6) that handles an error.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CascadeStep {
    /// Step 1: a non-history configuration error; fail without touching history.
    ConfigError = 1,
    /// Step 2: context overflow; compact, or stop with `context_full`.
    ContextOverflow = 2,
    /// Step 3: roll back the rejected transcript edit.
    RollbackEdit = 3,
    /// Step 4: close unpaired tool calls.
    RepairToolPairs = 4,
    /// Step 5: strip rejected image data.
    StripImages = 5,
    /// Step 6: strip rejected reasoning items.
    StripReasoning = 6,
    /// Step 7: quota or usage limit.
    Quota = 7,
    /// Step 8: any other error.
    Other = 8,
}

impl CascadeStep {
    /// The snake_case name used in events.
    fn name(self) -> &'static str {
        match self {
            Self::ConfigError => "config_error",
            Self::ContextOverflow => "context_overflow",
            Self::RollbackEdit => "rollback_edit",
            Self::RepairToolPairs => "repair_tool_pairs",
            Self::StripImages => "strip_images",
            Self::StripReasoning => "strip_reasoning",
            Self::Quota => "quota",
            Self::Other => "other",
        }
    }
}

/// What the cascade needs to know about the session besides the error.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct CascadeFacts {
    /// `meta.transcript_edit_pending`.
    pub edit_pending: bool,
    /// `meta.edit_grew_context`.
    pub edit_grew_context: bool,
    /// `transcript.last_good.json` exists.
    pub last_good_exists: bool,
    /// A tool call has no result.
    pub has_open_calls: bool,
    /// The transcript holds an image part.
    pub has_images: bool,
    /// The transcript holds a reasoning item.
    pub has_reasoning: bool,
}

/// Which cascade step handles `err`: the pure decision behind
/// [`Agent::recover_model_error`] (`RecoveryPrecedence` in `RecoveryCascade.tla`). Whether a
/// retry then makes progress (a strip that removes something) is in `facts`, so a step whose
/// repair has nothing to do is skipped, as in the design.
pub fn cascade_step(err: &ModelError, facts: &CascadeFacts) -> CascadeStep {
    if err.is_non_history_config_error() {
        return CascadeStep::ConfigError;
    }
    let overflow = err.is_context_overflow();
    // An edit that grew the context is reverted rather than compacted around.
    let growth_rollback =
        overflow && facts.edit_pending && facts.edit_grew_context && facts.last_good_exists;
    if overflow && !growth_rollback {
        return CascadeStep::ContextOverflow;
    }
    if facts.edit_pending
        && facts.last_good_exists
        && err.rejects_transcript_edit(facts.edit_grew_context)
    {
        return CascadeStep::RollbackEdit;
    }
    // A spent quota says nothing about the history, so it goes before the repairs below
    // (whose markers, such as "image", a billing message may happen to contain).
    if err.is_quota_exhausted() {
        return CascadeStep::Quota;
    }
    // Steps 4 to 6 rewrite the saved prefix, which the store's pending-tail accounting only
    // tolerates right after a save, so they never run while an edit is pending (step 3 takes
    // such errors when it can). Tracked in #47.
    if !facts.edit_pending {
        if facts.has_open_calls && err.reports_unpaired_tool_calls() {
            return CascadeStep::RepairToolPairs;
        }
        if facts.has_images && err.rejects_image() {
            return CascadeStep::StripImages;
        }
        if facts.has_reasoning && err.rejects_reasoning() {
            return CascadeStep::StripReasoning;
        }
    }
    CascadeStep::Other
}

type EventSink = Arc<dyn Fn(AgentEvent) + Send + Sync>;

enum Source {
    Create { root: PathBuf, cfg: Box<Config> },
    Open { dir: PathBuf },
}

/// Builds an [`Agent`]. Get one from [`Agent::create`] or [`Agent::open`].
pub struct AgentBuilder {
    source: Source,
    home: Option<PathBuf>,
    interactive: bool,
    task: Option<String>,
    config: Option<Config>,
    observer: Option<Arc<dyn Fn(StreamEvent) + Send + Sync>>,
    events: Option<EventSink>,
    provider: Option<AnyProvider>,
}

impl AgentBuilder {
    fn new(source: Source) -> Self {
        Self {
            source,
            home: None,
            interactive: false,
            task: None,
            config: None,
            observer: None,
            events: None,
            provider: None,
        }
    }

    /// `$BAREHAND_HOME` (defaults to the environment variable, then `~/.barehand`).
    pub fn barehand_home(mut self, home: impl Into<PathBuf>) -> Self {
        self.home = Some(home.into());
        self
    }

    pub fn interactive(mut self, interactive: bool) -> Self {
        self.interactive = interactive;
        self
    }

    /// The first user message of a headless run. Without it `task.md` is read, but only when
    /// the transcript is empty: a container session that already has history just resumes
    /// (crash recovery) and takes no new input. With a task and an existing transcript, the
    /// task is appended as a new user message.
    pub fn task(mut self, task: impl Into<String>) -> Self {
        self.task = Some(task.into());
        self
    }

    /// Use this configuration instead of loading `config.json` (for [`Agent::open`]).
    pub fn config(mut self, cfg: Config) -> Self {
        self.config = Some(cfg);
        self
    }

    /// Receive streamed text and reasoning while a response arrives.
    pub fn on_stream(mut self, f: impl Fn(StreamEvent) + Send + Sync + 'static) -> Self {
        self.observer = Some(Arc::new(f));
        self
    }

    /// Receive structured events while turns run: streamed output, tool calls and results,
    /// usage, errors, and recoveries. `SessionStart` and `SessionEnd` are left to the
    /// caller, which also knows about failures outside the agent.
    pub fn on_event(mut self, f: impl Fn(AgentEvent) + Send + Sync + 'static) -> Self {
        self.events = Some(Arc::new(f));
        self
    }

    /// Use this provider instead of building one from the configuration.
    pub fn provider(mut self, provider: AnyProvider) -> Self {
        self.provider = Some(provider);
        self
    }

    /// Creates or opens the session directory and takes `SessionLock`.
    pub fn build(self) -> Result<Agent, AgentError> {
        let home = self.home.unwrap_or_else(default_home);
        let mut notes: Vec<String> = Vec::new();
        // Validate the configuration and resolve the provider (API key included) before
        // touching the disk, so a bad setup leaves no empty session behind.
        let (mut cfg, open_dir) = match self.source {
            Source::Create { root, cfg } => (*cfg, Err(std::path::absolute(&root)?)),
            Source::Open { dir } => {
                let dir = std::path::absolute(&dir)?;
                if !dir.is_dir() {
                    return Err(AgentError::Other(format!(
                        "session directory {} does not exist",
                        dir.display()
                    )));
                }
                let cfg = match self.config {
                    Some(cfg) => cfg,
                    None => {
                        let loaded = Config::load(&home, Some(&dir), self.interactive)?;
                        notes.extend(loaded.warnings.iter().map(|w| format!("[harness] {w}")));
                        loaded.config
                    }
                };
                (cfg, Ok(dir))
            }
        };
        // Callers may hand over a `Config` that never went through the JSON loader.
        cfg.validate()?;
        // Also covers `ANTHROPIC_CUSTOM_HEADERS`, which `validate` does not read.
        custom_headers(&cfg, cfg.provider)?;
        let provider = match self.provider {
            Some(p) => p,
            None => build_provider(&cfg, &home)?,
        };
        let (session, lock) = match open_dir {
            Err(root) => Session::create_locked(&root, &cfg, self.interactive)?,
            Ok(dir) => {
                let lock = SessionLock::acquire(&dir)?;
                let session = open_session(&dir, &cfg, self.interactive)?;
                if cfg.no_tools {
                    record_no_tools(&dir)?;
                }
                (session, lock)
            }
        };
        // After the session saved its configuration, which keeps what the user wrote.
        cfg.enforce_no_tools();
        // `meta.json` is data on disk: its id becomes a path under `$BAREHAND_HOME/trace`.
        let id = session.session_id.as_str();
        let mut parts = Path::new(id).components();
        if !matches!(parts.next(), Some(std::path::Component::Normal(_))) || parts.next().is_some()
        {
            return Err(AgentError::Other(format!(
                "invalid session_id {id:?} in meta.json: it must be a single path component"
            )));
        }
        let prompt_path = session.dir.join("prompt.md");
        let mut system_prompt = std::fs::read_to_string(&prompt_path)?;
        // A session resumed with the other `no_tools` setting needs the other prompt.
        // Sessions older than `prompt_transcript_path` do not say which spelling of the path
        // the prompt holds, so a directory opened through a symlink tries the real one too.
        let transcript_paths = match &session.meta.prompt_transcript_path {
            Some(path) => vec![path.clone()],
            None => std::iter::once(session.dir.clone())
                .chain(std::fs::canonicalize(&session.dir).ok())
                .map(|d| d.join("transcript.json").to_string_lossy().into_owned())
                .collect(),
        };
        if let Some(rendered) = transcript_paths
            .iter()
            .find_map(|path| rerender_for_tool_mode(&system_prompt, &cfg, path, self.interactive))
        {
            write_bytes_atomic(&prompt_path, rendered.as_bytes())?;
            system_prompt = rendered;
        }
        let tools = if cfg.no_tools {
            Vec::new()
        } else {
            let user = std::env::var("USER").unwrap_or_else(|_| "root".to_string());
            vec![bash_tool_schema(&user, self.interactive)]
        };
        let trace = CallTrace::open(default_trace_dir(&home, session.session_id.as_str())).ok();
        let journal = Journal::open(&session.dir);
        let store = TranscriptStore::new(&session.dir);
        Ok(Agent {
            session,
            cfg,
            home,
            provider,
            store,
            system_prompt,
            tools,
            trace,
            journal,
            cancel: CancellationToken::new(),
            notes,
            queued: VecDeque::new(),
            observer: self.observer,
            events: self.events,
            partial_stream: Arc::new(AtomicBool::new(false)),
            interactive: self.interactive,
            task: self.task,
            started: false,
            failure_recorded: false,
            unreadable_sha: None,
            result_error: None,
            turn_had_recovery: false,
            signal: Arc::new(AtomicI32::new(0)),
            signal_task: std::sync::Mutex::new(None),
            _lock: lock,
        })
    }
}

/// `$BAREHAND_HOME`, else `~/.barehand`.
pub fn default_home() -> PathBuf {
    if let Some(h) = std::env::var_os("BAREHAND_HOME") {
        return PathBuf::from(h);
    }
    std::env::var_os("HOME")
        .map(|h| PathBuf::from(h).join(".barehand"))
        .unwrap_or_else(|| PathBuf::from(".barehand"))
}

fn build_provider(cfg: &Config, home: &Path) -> Result<AnyProvider, AgentError> {
    match cfg.provider {
        ProviderKind::OpenaiResponses => {
            let key = resolve_api_key(cfg, home)?;
            let client = build_client(cfg.effective_api_base())?;
            Ok(AnyProvider::Responses(ResponsesProvider::new(client, key)))
        }
        ProviderKind::Anthropic => {
            let key = resolve_api_key(cfg, home)?;
            let client = build_client(cfg.effective_api_base())?;
            Ok(AnyProvider::Anthropic(AnthropicProvider::new(client, key)))
        }
        other => Err(AgentError::Other(format!(
            "provider {other:?} is not implemented yet"
        ))),
    }
}

/// Loads `.state/meta.json`, or initializes the state of a directory that holds only
/// `task.md`, `config.json`, and `prompt.md` (container mode).
fn open_session(dir: &Path, cfg: &Config, interactive: bool) -> Result<Session, AgentError> {
    std::fs::create_dir_all(dir.join("log").join("outputs"))?;
    std::fs::create_dir_all(dir.join(".state").join("images"))?;
    let meta_path = dir.join(".state").join("meta.json");
    let transcript = dir.join("transcript.json");
    let last_good = dir.join(".state").join("transcript.last_good.json");
    // The exact spelling baked into a prompt rendered here, recorded in the metadata so a
    // fork can retarget it.
    let mut rendered_path: Option<String> = None;
    if !dir.join("prompt.md").exists() {
        let path_str = transcript.to_string_lossy().into_owned();
        let rendered = render_session_prompt(cfg, cfg.provider, &path_str, interactive);
        write_bytes_atomic(&dir.join("prompt.md"), rendered.as_bytes())?;
        rendered_path = Some(path_str);
    }
    let meta = if meta_path.exists() {
        let mut meta = serde_json::from_str::<Meta>(&std::fs::read_to_string(&meta_path)?)
            .map_err(SessionError::from)?;
        if rendered_path.is_some() && meta.prompt_transcript_path != rendered_path {
            meta.prompt_transcript_path = rendered_path;
            write_json_atomic(&meta_path, &meta)?;
        }
        meta
    } else {
        // Never the directory name: `/jobs/a/session` and `/jobs/b/session` would share an
        // id, and with it a call-trace directory.
        let id = generate_session_id();
        let mut meta = Meta::new(
            id.as_str().to_string(),
            generate_cache_key().as_str().to_string(),
            now_ts(),
            Some(cfg.auth.clone()),
        );
        let initial = b"{\n \"items\": []\n}\n";
        if !transcript.exists() && !last_good.exists() {
            write_bytes_atomic(&transcript, initial)?;
            write_bytes_atomic(&last_good, initial)?;
        }
        meta.prompt_transcript_path = rendered_path;
        meta.transcript_sha = match std::fs::read(&transcript) {
            Ok(raw) => sha256_hex(&raw),
            Err(_) => String::new(),
        };
        write_json_atomic(&meta_path, &meta)?;
        meta
    };
    Ok(Session {
        dir: dir.to_path_buf(),
        session_id: SessionId(meta.session_id.clone()),
        cache_key: CacheKey(meta.cache_key.clone()),
        meta,
    })
}

/// One session driven by the agent loop. Holds `SessionLock` for its lifetime.
pub struct Agent {
    session: Session,
    cfg: Config,
    #[allow(dead_code)]
    home: PathBuf,
    provider: AnyProvider,
    store: TranscriptStore,
    system_prompt: String,
    tools: Vec<Value>,
    trace: Option<CallTrace>,
    journal: Journal,
    cancel: CancellationToken,
    /// Harness notes waiting to join the transcript as a user message.
    notes: Vec<String>,
    /// User messages submitted while a turn runs.
    queued: VecDeque<String>,
    observer: Option<Arc<dyn Fn(StreamEvent) + Send + Sync>>,
    events: Option<EventSink>,
    /// Deltas went out for a response that has not completed or been reset.
    partial_stream: Arc<AtomicBool>,
    interactive: bool,
    task: Option<String>,
    started: bool,
    failure_recorded: bool,
    /// Hash of a `transcript.json` found edited but unusable. While the file still has these
    /// bytes, saves leave it alone and write only `meta.json`.
    unreadable_sha: Option<String>,
    result_error: Option<String>,
    /// A recovery step changed the history during this turn (`turn_had_recovery`).
    turn_had_recovery: bool,
    /// The signal [`Agent::handle_signals`] caught (`0` for none).
    signal: Arc<AtomicI32>,
    /// The task [`Agent::handle_signals`] started; it ends with the agent.
    signal_task: std::sync::Mutex<Option<tokio::task::JoinHandle<()>>>,
    _lock: SessionLock,
}

impl Drop for Agent {
    fn drop(&mut self) {
        self.stop_signal_task();
    }
}

impl Agent {
    /// A builder for a new session under `sessions_root`.
    pub fn create(sessions_root: impl Into<PathBuf>, cfg: Config) -> AgentBuilder {
        AgentBuilder::new(Source::Create {
            root: sessions_root.into(),
            cfg: Box::new(cfg),
        })
    }

    /// A builder for the session in `dir`. A directory without `.state/` is initialized.
    pub fn open(dir: impl Into<PathBuf>) -> AgentBuilder {
        AgentBuilder::new(Source::Open { dir: dir.into() })
    }

    pub fn session(&self) -> &Session {
        &self.session
    }

    pub fn meta(&self) -> &Meta {
        &self.session.meta
    }

    pub fn config(&self) -> &Config {
        &self.cfg
    }

    /// The transcript items as the next request would send them.
    pub fn items(&self) -> &[Value] {
        &self.store.items
    }

    /// Cancelling this token interrupts the current turn (model call, `bash`, hooks). The
    /// token stays cancelled, so an `Agent` that was interrupted should be dropped and
    /// reopened.
    pub fn cancel_token(&self) -> CancellationToken {
        self.cancel.clone()
    }

    /// Switches to another API mid-session: converts the transcript to `dst`'s schema, saves
    /// it over `last_good` at once, installs `provider`, and queues a note for the model.
    pub fn switch_api(
        &mut self,
        dst: ProviderKind,
        provider: AnyProvider,
    ) -> Result<(), AgentError> {
        let src = self.cfg.provider;
        if src != dst {
            // Everything fallible runs before any in-memory state moves. `prompt.md` goes
            // first (restored if the store then fails), the store rolls itself back.
            let path_str = self
                .session
                .meta
                .prompt_transcript_path
                .clone()
                .unwrap_or_else(|| {
                    self.session
                        .transcript_path()
                        .to_string_lossy()
                        .into_owned()
                });
            let rendered = render_session_prompt(&self.cfg, dst, &path_str, self.interactive);
            let prompt_path = self.session.dir.join("prompt.md");
            write_bytes_atomic(&prompt_path, rendered.as_bytes())?;
            let meta_path = self.session.meta_path();
            if let Err(e) = self
                .store
                .switch_api(src, dst, &mut self.session.meta, &meta_path)
            {
                let _ = write_bytes_atomic(&prompt_path, self.system_prompt.as_bytes());
                return Err(e.into());
            }
            self.cfg.provider = dst;
            self.system_prompt = rendered;
            self.notes.push(
                "[harness] the API changed, so the transcript was converted to the new format \
                 (reasoning was dropped and tool call ids may have been renamed)."
                    .to_string(),
            );
            self.turn_had_recovery = true;
        }
        self.provider = provider;
        Ok(())
    }

    /// Queues a user message; the next iteration of the loop appends it.
    pub fn queue_user_message(&mut self, text: impl Into<String>) {
        self.queued.push_back(text.into());
    }

    /// Replaces the cancelled token so the next turn can run after an interrupt. Interactive
    /// frontends call this once `SIGINT` has returned them to the prompt; fetch
    /// [`Agent::cancel_token`] again afterwards.
    pub fn rearm(&mut self) {
        self.cancel = CancellationToken::new();
        self.signal.store(0, Ordering::SeqCst);
    }

    /// Adds a user message for the next [`Agent::run_turn`]. The first message of a session
    /// carries the `<context>` block; later ones are queued like any message sent mid-turn.
    pub fn submit_user_message(&mut self, text: &str) -> Result<(), AgentError> {
        if text.trim().is_empty() {
            return Err(AgentError::Usage("the message is empty".to_string()));
        }
        self.start()?;
        self.sync_transcript("between turns")?;
        if self.store.items.is_empty() {
            let context = build_context_block_in(
                &self.cfg.workdir,
                &self.home,
                trusted_root(&self.cfg).as_deref(),
                &self.cfg,
            );
            let turn = self.session.meta.turn;
            self.journal.emit(
                turn,
                "user",
                json!({"text": text, "images": 0, "queued": false, "context_only": false}),
            );
            let item = self.provider.user_message(&[&context, text]);
            self.push_item(item);
            self.commit(false)?;
        } else {
            self.queue_user_message(text);
        }
        Ok(())
    }

    /// Adopts a turn another process committed to this session directory. Holds
    /// `SessionLock` (this agent owns it) while `Session::sync` reads `meta.json` and
    /// `transcript.json`, then reloads the transcript, so the other process's turn is
    /// never logged as a manual edit. Returns whether anything was reloaded.
    pub fn sync_with_disk(&mut self) -> Result<bool, AgentError> {
        self.start()?;
        if !self.session.sync(&self._lock)? {
            return Ok(false);
        }
        self.store.adopt_disk_transcript()?;
        Ok(true)
    }

    /// Records `outcome` as the final state (`meta.json`, journal, `log/result.md`).
    pub fn write_final(&mut self, outcome: &TurnOutcome) -> Result<(), AgentError> {
        self.finish(outcome)
    }

    /// Saves `meta.json` with `status = "idle"`: the session waits at the prompt and can be
    /// resumed.
    /// Only a session that ran and was left `running`, `interrupted`, `replied`, or `done` is
    /// changed: an agent that never started has not recovered its state, and an `error` or
    /// `stopped_*` status is the truth about the last turn.
    pub fn set_idle(&mut self) -> Result<(), AgentError> {
        let changes = matches!(
            self.session.meta.status,
            SessionStatus::Running
                | SessionStatus::Interrupted
                | SessionStatus::Replied
                | SessionStatus::Done
        );
        if !self.started || !changes {
            return Ok(());
        }
        let meta_path = self.session.meta_path();
        self.session.meta.status = SessionStatus::Idle;
        self.session.meta.elapsed_s = (now_ts() - self.session.meta.t0).max(0.0);
        self.store.persist_meta(&self.session.meta, &meta_path)?;
        Ok(())
    }

    /// Switches model, and provider when the conversion layer supports it, for the next
    /// turn. The history stays as it is; nothing changes when the new provider cannot be
    /// built.
    pub fn switch_model(
        &mut self,
        provider: Option<ProviderKind>,
        model: Option<String>,
    ) -> Result<(), AgentError> {
        let mut cfg = self.cfg.clone();
        let switching_provider = provider.is_some_and(|p| p != cfg.provider);
        if let Some(p) = provider {
            cfg.provider = p;
        }
        if let Some(m) = model {
            cfg.model = Some(m);
        }
        cfg.validate()?;
        // Also covers `ANTHROPIC_CUSTOM_HEADERS`, which `validate` does not read.
        custom_headers(&cfg, cfg.provider)?;
        if switching_provider {
            return Err(AgentError::Other(format!(
                "cannot switch to provider {:?} yet: cross-provider conversion is not available",
                cfg.provider
            )));
        }
        self.provider = build_provider(&cfg, &self.home)?;
        self.cfg = cfg;
        // A switch changes the request prefix on purpose, like a recovery step does.
        self.turn_had_recovery = true;
        Ok(())
    }

    // ----- start -----

    /// Crash recovery (`StartResume`). Idempotent.
    ///
    /// `TranscriptStore::recover_on_start` classifies and saves the files (falling back to
    /// `last_good` and clearing a pending rollback state). The items of `inflight.json`, the
    /// tool calls of a batch the previous process started, are merged into the transcript
    /// (and the pending tail when an edit is pending) so `repair_tool_pairs` can answer them,
    /// then one `commit(false)` saves the repairs and the harness note and removes
    /// `inflight.json`.
    pub fn start(&mut self) -> Result<(), AgentError> {
        if self.started {
            return Ok(());
        }
        let meta_path = self.session.meta_path();
        let max_image_bytes = self.max_image_bytes();
        // `recover_on_start` saves a transcript whose hash matches `meta.json`, so a crash
        // before the warning is committed would make the next start look `Consistent` and
        // drop the warning. A marker written first keeps the obligation: it exists while
        // `inflight.json` waits on a transcript that is not exactly the last save.
        let state = self.session.state_dir();
        let marker = state.join("inflight.report_all");
        if state.join("inflight.json").exists() {
            let live = std::fs::read(self.session.dir.join("transcript.json"))
                .map(|raw| sha256_hex(&raw))
                .unwrap_or_else(|_| sha256_hex(b""));
            if live != self.session.meta.transcript_sha {
                write_bytes_atomic(&marker, b"1")?;
            }
        }
        let report_all = marker.exists();
        // The previous process died during a model call.
        self.session.meta.settle_usage(false);
        let recovered = self.store.recover_on_start(
            &mut self.session.meta,
            &meta_path,
            &self.cfg.workdir,
            max_image_bytes,
        )?;
        let turn = self.session.meta.turn;
        self.journal.emit(
            turn,
            "recovery",
            json!({"branch": format!("{:?}", recovered.branch)}),
        );
        let found = match recovered.branch {
            StartRecovery::Consistent => None,
            StartRecovery::CommittedLastGood => Some("an unfinished save was completed"),
            StartRecovery::PendingEdit => Some("an edit of transcript.json was adopted"),
            StartRecovery::RestoredLastGood => {
                Some("transcript.json was unusable; the last accepted transcript was restored")
            }
        };
        if let Some(message) = found {
            self.event(AgentEvent::Recovery {
                turn,
                action: "resume",
                message: message.to_string(),
            });
        }

        let mut changed = false;
        let mut note = None;
        if !recovered.interrupted.is_empty() {
            let known_calls: HashSet<String> = self
                .store
                .items
                .iter()
                .flat_map(calls_of)
                .map(|(id, _)| id.to_string())
                .collect();
            let known_ids: HashSet<String> = self
                .store
                .items
                .iter()
                .filter_map(|i| i.get("id").and_then(Value::as_str).map(str::to_string))
                .collect();
            let unanswered: HashSet<String> = self
                .provider
                .open_calls(&self.store.items)
                .into_iter()
                .collect();
            let batch_calls = |keep: &dyn Fn(&str) -> bool| -> Vec<String> {
                recovered
                    .interrupted
                    .iter()
                    .flat_map(calls_of)
                    .filter(|(id, _)| keep(id))
                    .map(|(_, described)| described)
                    .collect()
            };
            // Calls the transcript lacks, and calls it retains without a result (an edit
            // saved the call, then the process died): both may have run.
            let mut commands = batch_calls(&|id| !known_calls.contains(id));
            let missing_calls = !commands.is_empty();
            commands.extend(batch_calls(&|id| unanswered.contains(id)));
            // Unless `transcript.json` is exactly what the last save wrote, a result in it
            // may come from an edit made while the command ran, which proves nothing about
            // whether it finished: report every call of the batch.
            if recovered.branch != StartRecovery::Consistent || report_all {
                let reported: HashSet<String> = commands.iter().cloned().collect();
                let rest = batch_calls(&|id| known_calls.contains(id) && !unanswered.contains(id));
                commands.extend(rest.into_iter().filter(|c| !reported.contains(c)));
            }
            if !commands.is_empty() {
                self.session.meta.crashes += 1;
                if missing_calls {
                    // Restore the batch in its original order (reasoning and messages
                    // included), skipping what the transcript already holds.
                    // Items with neither a call id nor an `id` (a plain assistant message)
                    // match by content and occurrence: the nth identical item of the batch
                    // is saved when the transcript holds at least n of them.
                    let mut held: BTreeMap<String, usize> = BTreeMap::new();
                    for item in &self.store.items {
                        *held.entry(item.to_string()).or_insert(0) += 1;
                    }
                    let mut seen: BTreeMap<String, usize> = BTreeMap::new();
                    for item in &recovered.interrupted {
                        let item_calls = calls_of(item);
                        let saved_call = !item_calls.is_empty()
                            && item_calls.iter().all(|(id, _)| known_calls.contains(*id));
                        let has_id = item.get("id").and_then(Value::as_str);
                        let saved_id = has_id.is_some_and(|id| known_ids.contains(id));
                        let saved_plain = if item_calls.is_empty() && has_id.is_none() {
                            let key = item.to_string();
                            let nth = seen.entry(key.clone()).or_insert(0);
                            *nth += 1;
                            held.get(&key).copied().unwrap_or(0) >= *nth
                        } else {
                            false
                        };
                        if !saved_call
                            && !saved_id
                            && !saved_plain
                            && let Some(restored) =
                                strip_known_tool_uses(item, &item_calls, &known_calls)
                        {
                            self.push_item(restored);
                        }
                    }
                }
                note = Some(format!(
                    "[harness] the agent process stopped while these tool calls were running; they may have run, and their results are lost: {}",
                    commands.join("; ")
                ));
                changed = true;
            }
        }
        if self.repair_tool_pairs() {
            changed = true;
        }
        if let Some(note) = note {
            self.event(AgentEvent::Recovery {
                turn,
                action: "interrupted_tool_calls",
                message: note.clone(),
            });
            let item = self.provider.user_message(&[&note]);
            self.push_item(item);
            changed = true;
        }
        if changed || !recovered.interrupted.is_empty() {
            self.commit(false)?;
        }
        let _ = std::fs::remove_file(&marker);
        self.started = true;
        Ok(())
    }

    /// Repairs open calls and saves at once. A repair inserts items into the saved prefix,
    /// so the store's saved boundary and pending tail are only right after a save.
    fn repair_and_save(&mut self) -> Result<(), AgentError> {
        if self.repair_tool_pairs() {
            self.commit(false)?;
        }
        Ok(())
    }

    /// Inserts a synthetic result for every tool call left open. Returns whether it changed
    /// the transcript.
    fn repair_tool_pairs(&mut self) -> bool {
        let added = self.provider.open_calls(&self.store.items).len();
        if added == 0 {
            return false;
        }
        self.store.items = self.provider.pair_calls(&self.store.items);
        let turn = self.session.meta.turn;
        self.journal
            .emit(turn, "tool_result_repair", json!({"inserted": added}));
        true
    }

    // ----- headless -----

    /// Cancels the running turn on `SIGINT` or `SIGTERM`, so `run_headless` ends as
    /// `interrupted` with exit code 130 or 143. Opt-in: installing process-wide handlers is
    /// the host's decision, so `run_headless` does not do it. Tokio keeps its handlers for
    /// the life of the process; the watcher of this agent ends when the agent is dropped, so
    /// a signal is never ignored while a run is being wrapped up. Call it again after
    /// [`Agent::rearm`] or on a reopened agent. A second signal after the first ends the
    /// process with `128 + signal`. Call inside the Tokio runtime.
    pub fn handle_signals(&self) -> Result<(), AgentError> {
        let task = watch_signals(self.cancel.clone(), self.signal.clone())?;
        if let Some(old) = self
            .signal_task
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .replace(task)
        {
            old.abort();
        }
        Ok(())
    }

    fn stop_signal_task(&self) {
        if let Some(task) = self
            .signal_task
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .take()
        {
            task.abort();
        }
    }

    /// Runs the whole session to a final status, as `barehand -p` does: resume, run the
    /// task, write `log/result.md`, and map the status to an exit code. After
    /// [`Agent::handle_signals`], `SIGINT` and `SIGTERM` cancel the turn, close open tool
    /// calls, and end the run as `interrupted`.
    pub async fn run_headless(&mut self) -> Result<HeadlessOutcome, AgentError> {
        let signal = self.signal.clone();
        self.failure_recorded = false;
        self.result_error = None;
        let result = self.run_headless_inner().await;
        let outcome = match result {
            Ok(o) => o,
            Err(e) => self.record_crash(&e),
        };
        let sig = match signal.load(Ordering::SeqCst) {
            libc::SIGTERM => Some(InterruptSignal::Term),
            libc::SIGINT => Some(InterruptSignal::Int),
            _ => None,
        };
        let exit_code = outcome.status.headless_exit_code(sig);
        Ok(HeadlessOutcome {
            status: outcome.status,
            summary: outcome.text,
            exit_code,
            result_error: self.result_error.take(),
        })
    }

    async fn run_headless_inner(&mut self) -> Result<TurnOutcome, AgentError> {
        self.start()?;
        // `start` is a no-op on an agent that already started; an edit made since must be
        // adopted before anything is appended or saved on top of stale history.
        self.sync_transcript("before the call")?;
        if self.store.items.is_empty() {
            let first = self.first_message()?;
            let turn = self.session.meta.turn;
            self.journal.emit(
                turn,
                "user",
                json!({"text": first.1, "images": 0, "queued": false, "context_only": false}),
            );
            let item = self.provider.user_message(&[&first.0, &first.1]);
            self.push_item(item);
            self.commit(false)?;
        } else if let Some(task) = self.task.clone() {
            if task.trim().is_empty() {
                return Err(AgentError::Usage("the task is empty".to_string()));
            }
            // Resuming with a new task: it follows the existing history.
            let turn = self.session.meta.turn;
            self.journal.emit(
                turn,
                "user",
                json!({"text": task, "images": 0, "queued": false, "context_only": false}),
            );
            let item = self.provider.user_message(&[&task]);
            self.push_item(item);
            self.commit(false)?;
        }
        let outcome = self.run_turn_recording(false).await?;
        // The run's status is already saved in `meta.json`; a failed `result.md` must not
        // turn `done` or `interrupted` into an error, but the caller is told.
        if let Err(e) = self.finish(&outcome) {
            let state = self.session.state_dir();
            let _ = write_bytes_atomic(&state.join("last_error.txt"), e.to_string().as_bytes());
            self.result_error = Some(e.to_string());
        }
        Ok(outcome)
    }

    /// `(context block, task)` for the first user message.
    fn first_message(&self) -> Result<(String, String), AgentError> {
        let (task, context) = match &self.task {
            Some(task) => (
                task.clone(),
                build_context_block_in(
                    &self.cfg.workdir,
                    &self.home,
                    trusted_root(&self.cfg).as_deref(),
                    &self.cfg,
                ),
            ),
            None => {
                let path = self.session.dir.join("task.md");
                let task = std::fs::read_to_string(&path).map_err(|e| {
                    AgentError::Usage(format!("cannot read {}: {e}", path.display()))
                })?;
                let user = std::env::var("USER").unwrap_or_else(|_| "root".to_string());
                let context = format!(
                    "<environment>\ncwd: {}\nuser: {user}\nos: {} ({})\n</environment>",
                    self.cfg.workdir.display(),
                    std::env::consts::OS,
                    std::env::consts::ARCH
                );
                (task, context)
            }
        };
        if task.trim().is_empty() {
            return Err(AgentError::Usage("the task is empty".to_string()));
        }
        Ok((context, task))
    }

    /// Records the final status in `meta.json`, the journal, and `log/result.md`.
    fn finish(&mut self, outcome: &TurnOutcome) -> Result<(), AgentError> {
        let meta_path = self.session.meta_path();
        let meta = &mut self.session.meta;
        meta.status = outcome.status;
        meta.finish_summary = Some(outcome.text.clone());
        meta.elapsed_s = (now_ts() - meta.t0).max(0.0);
        self.store.persist_meta(&self.session.meta, &meta_path)?;
        let turn = self.session.meta.turn;
        self.journal.emit(
            turn,
            "finish",
            json!({"status": status_name(outcome.status), "summary": outcome.text}),
        );
        write_result(&self.session.dir, outcome.status, &outcome.text)?;
        Ok(())
    }

    /// Records an unexpected failure once: diagnostics to `.state/last_error.txt`,
    /// `crashes += 1`, the transcript (never `last_good`) and `meta.json` saved with
    /// `status = "error"`. Never fails. A usage error is a bad request, not a crash: it
    /// only sets the status.
    fn note_failure(&mut self, err: &AgentError) -> TurnOutcome {
        let text = err.to_string();
        if !self.failure_recorded {
            self.failure_recorded = true;
            self.event(AgentEvent::Error {
                turn: self.session.meta.turn,
                message: text.clone(),
            });
            if !matches!(err, AgentError::Usage(_)) {
                let state = self.session.state_dir();
                let _ = write_bytes_atomic(&state.join("last_error.txt"), text.as_bytes());
                self.session.meta.crashes += 1;
                // Before `start` loaded the transcript, `items` is empty: saving it would
                // overwrite the real history.
                if self.started {
                    // Adopt an external edit first. If that fails, `transcript.json` may hold
                    // an edit we cannot read, so it is left alone; `finish` still writes the
                    // error status to `meta.json`.
                    if self.sync_transcript("mid-turn").is_ok() {
                        let _ = self.commit(false);
                    }
                }
            }
            let outcome = TurnOutcome {
                status: SessionStatus::Error,
                text,
            };
            let _ = self.finish(&outcome);
            return outcome;
        }
        TurnOutcome {
            status: SessionStatus::Error,
            text,
        }
    }

    fn record_crash(&mut self, err: &AgentError) -> TurnOutcome {
        self.note_failure(err)
    }

    // ----- the loop -----

    /// Runs the loop until the model replies without a tool call or a stop condition hits.
    ///
    /// An `Err` (a failed save, an I/O error) is recorded before it is returned: `meta.json`
    /// says `error`, `crashes` is incremented, and `.state/last_error.txt` holds the cause.
    pub async fn run_turn(&mut self, interactive: bool) -> Result<TurnOutcome, AgentError> {
        self.failure_recorded = false;
        self.run_turn_recording(interactive).await
    }

    /// `run_turn` without resetting the failure flag, so `run_headless` does not record a
    /// failure twice.
    async fn run_turn_recording(&mut self, interactive: bool) -> Result<TurnOutcome, AgentError> {
        match self.run_turn_inner(interactive).await {
            Ok(outcome) => Ok(outcome),
            Err(err) => {
                self.note_failure(&err);
                Err(err)
            }
        }
    }

    async fn run_turn_inner(&mut self, interactive: bool) -> Result<TurnOutcome, AgentError> {
        self.start()?;
        self.interactive = interactive;
        let start_turn = self.session.meta.turn;
        let mut incomplete_continuations = 0u32;
        self.session.meta.status = SessionStatus::Running;
        self.session.meta.finish_summary = None;
        let meta_path = self.session.meta_path();
        self.store.persist_meta(&self.session.meta, &meta_path)?;

        loop {
            // Step 1: budget and cancellation.
            if let Some((status, text)) = self.budget_stop(start_turn) {
                return self.stop_reporting(status, text);
            }
            if self.cancel.is_cancelled() {
                return self.interrupted();
            }

            // Step 2: pre-call transcript sync, queued input, notes.
            self.sync_transcript("before the call")?;
            self.flush_notes();
            self.drain_queue();
            self.repair_and_save()?;

            // Step 3: one increment per outer turn, never on a retry.
            self.session.meta.turn += 1;
            self.turn_had_recovery = false;

            // Steps 4 to 8: the bounded inner loop around the model call.
            let mut empty_replies = 0u32;
            let mut recoveries = 0u32;
            let (resp, new_items, tool_calls, reply_text) = loop {
                debug_assert!(
                    self.provider.open_calls(&self.store.items).is_empty(),
                    "every tool call must have a result before an API call"
                );
                let sent_item_count = self.store.items.len();
                let trace_before = self.trace.as_ref().map_or(0, CallTrace::len);
                let started = Instant::now();
                let retried = self.call_model().await?;
                let latency_s = started.elapsed().as_secs_f64();
                let resp = match retried.result {
                    Ok(resp) => resp,
                    Err(err) => {
                        if err.is_cancelled() || self.cancel.is_cancelled() {
                            return self.interrupted();
                        }
                        match self.recover_model_error(&err)? {
                            Recovery::Stop(status, text) => return self.stop(status, text),
                            Recovery::Retry => {
                                recoveries += 1;
                                if recoveries > MAX_INNER_ITERATIONS {
                                    return self.fail_turn(format!(
                                        "gave up after {MAX_INNER_ITERATIONS} recovery retries in one turn"
                                    ));
                                }
                                // The provider resets only the retries it makes itself.
                                if self.partial_stream.load(Ordering::SeqCst)
                                    && let Some(observe) = self.stream_observer()
                                {
                                    observe(StreamEvent::Reset);
                                }
                                continue;
                            }
                        }
                    }
                };

                // Step 5: accept and account.
                // TODO(unexpected_cache_miss follow-up, blocked on the cache-timing decisions
                // in PR #20): `prev_*` feed that diagnostic and must be read before `account`
                // overwrites them. Unused until the wire diff lands.
                // `was_mutated_turn` gates that diagnostic too: an edit, rollback or strip
                // changes the prefix on purpose.
                let _was_mutated_turn =
                    self.session.meta.transcript_edit_pending || self.turn_had_recovery;
                let _prev = (
                    self.session.meta.last_call_ts,
                    self.session.meta.last_context_tokens,
                    self.session.meta.last_cached_tokens,
                    self.session.meta.last_cache_write_tokens,
                );
                let meta_path = self.session.meta_path();
                let model = resp
                    .model
                    .clone()
                    .unwrap_or_else(|| self.cfg.request_model().to_string());
                let account = meter::account(
                    &mut self.session.meta,
                    &self.cfg,
                    &model,
                    &resp.usage,
                    latency_s,
                    retried.retry_sleep.as_secs_f64(),
                    now_ts(),
                );
                let request = self
                    .trace
                    .as_ref()
                    .filter(|t| t.len() > trace_before)
                    .map(|t| t.len() - 1);
                self.journal_model_call(&resp, &model, request, &account);
                self.store.context_est = Some(resp.usage.input_tokens);
                // The call is paid for once the response arrived: persist its counters
                // before the fallible acceptance writes and before any tool side effect, so
                // neither a failed save nor a crash can lose them.
                self.store.persist_meta(&self.session.meta, &meta_path)?;
                self.event(AgentEvent::Usage {
                    turn: self.session.meta.turn,
                    model: model.clone(),
                    reported: resp.usage.reported,
                    input_tokens: resp.usage.input_tokens,
                    cached_tokens: resp.usage.cached_tokens,
                    cache_write_tokens: resp.usage.cache_write_tokens,
                    output_tokens: resp.usage.output_tokens,
                    reasoning_tokens: resp.usage.reasoning_tokens,
                    cost_usd: account.cost_usd,
                    latency_s: account.latency_s,
                    total: UsageTotals::from(&self.session.meta),
                });
                // Acceptance rewrites `transcript.json` and `last_good`; an unreadable edit
                // must not be replaced by that.
                if !self.holding_unreadable_edit() {
                    self.store
                        .confirm_accepted(&mut self.session.meta, &meta_path)?;
                }
                if self.cfg.provider == ProviderKind::Anthropic {
                    self.session.meta.cache_anchors.push(sent_item_count);
                    self.store.persist_meta(&self.session.meta, &meta_path)?;
                }

                // Step 6: a refusal discards the response and ends the turn.
                if resp.refusal.is_some()
                    || matches!(
                        resp.stop_reason.as_deref(),
                        Some("refusal" | "content_filter")
                    )
                {
                    let turn = self.session.meta.turn;
                    self.journal
                        .emit(turn, "refusal", json!({"refusal": resp.refusal}));
                    self.sync_transcript("mid-turn")?;
                    self.commit(false)?;
                    return self.stop(
                        SessionStatus::StoppedRefusal,
                        "the model refused the request".to_string(),
                    );
                }

                // No tool was offered, so any call is unexpected, hosted ones included: reject
                // the whole response before anything is retried, appended or run. Every
                // `BashExecutor` use is below this check.
                if self.cfg.no_tools
                    && let Some(name) = first_tool_item(&resp.output)
                {
                    return self.fail_turn(format!(
                        "the model returned a tool call ({name:?}), but tools are disabled (no_tools); no command was run"
                    ));
                }

                // Step 7: digest.
                let digest = self.provider.digest(&resp, self.cfg.keep_reasoning_items);

                // Step 8: empty replies retry without touching history or `meta.turn`.
                if digest.tool_calls.is_empty()
                    && digest.reply_text.trim().is_empty()
                    && resp.status != ResponseStatus::Incomplete
                {
                    empty_replies += 1;
                    self.sync_transcript("mid-turn")?;
                    self.repair_tool_pairs();
                    self.commit(false)?;
                    // Each empty reply was billed; the cap applies to the retries too.
                    if let Some((status, text)) = self.cost_stop() {
                        return self.stop_reporting(status, text);
                    }
                    if empty_replies >= MAX_EMPTY_REPLIES {
                        return self.fail_turn(format!(
                            "the model returned an empty reply {MAX_EMPTY_REPLIES} times in a row"
                        ));
                    }
                    self.event(AgentEvent::Recovery {
                        turn: self.session.meta.turn,
                        action: "retry_empty_reply",
                        message: "the model returned an empty reply; asking again".to_string(),
                    });
                    tokio::select! {
                        biased;
                        () = self.cancel.cancelled() => return self.interrupted(),
                        () = tokio::time::sleep(EMPTY_RETRY_DELAY) => {}
                    }
                    continue;
                }
                // An unpriced run under a cost cap cannot be enforced: stop before any tool
                // call runs, not after.
                if !digest.tool_calls.is_empty()
                    && self.cfg.max_cost_usd.is_some()
                    && !self.session.meta.cost_known
                    && let Some((status, text)) = self.cost_stop()
                {
                    self.sync_transcript("mid-turn")?;
                    self.commit(false)?;
                    return self.stop_reporting(status, text);
                }
                break (resp, digest.items, digest.tool_calls, digest.reply_text);
            };

            // A call without an id cannot be answered or recovered: reject the response
            // before anything is appended or run.
            if tool_calls.iter().any(|tc| tc.call_id.trim().is_empty()) {
                return self
                    .fail_turn("the model returned a tool call without a call_id".to_string());
            }

            // A command left `transcript.json` unusable, so the history cannot be saved and
            // `inflight.json` is the only checkpoint: another batch would overwrite it.
            if tool_calls.iter().any(|tc| tc.invalid_reason.is_none())
                && self.holding_unreadable_edit()
            {
                self.commit(false)?;
                return self.stop_reporting(
                    SessionStatus::Error,
                    "transcript.json is unreadable, so the history cannot be saved; repair it before running more tool calls".to_string(),
                );
            }

            // Step 9: append the output, checkpoint, run the tool calls.
            let turn = self.session.meta.turn;
            if !reply_text.trim().is_empty() {
                self.journal
                    .emit(turn, "assistant", json!({"text": reply_text}));
                self.event(AgentEvent::AssistantMessage {
                    turn,
                    text: reply_text.clone(),
                });
            }
            self.store.items.extend(new_items.iter().cloned());
            if resp.status == ResponseStatus::Incomplete {
                let details = resp
                    .incomplete_details
                    .as_ref()
                    .map_or_else(|| "no details".to_string(), Value::to_string);
                self.notes.push(format!(
                    "[harness] the model response was cut off: {details}"
                ));
            }
            let mut inflight_written = false;
            for (idx, tc) in tool_calls.iter().enumerate() {
                self.session.meta.tool_calls += 1;
                self.journal.emit(
                    turn,
                    "tool_call",
                    json!({"tool": tc.name, "args": tc.arguments_json}),
                );
                let command = command_of(&tc.arguments_json);
                self.event(AgentEvent::ToolCall {
                    turn,
                    call_id: tc.call_id.clone(),
                    tool: tc.name.clone(),
                    command: command.clone(),
                    arguments: tc.arguments_json.clone(),
                });
                let started = Instant::now();
                let failed = |error: &str| AgentEvent::ToolResult {
                    turn,
                    call_id: tc.call_id.clone(),
                    tool: tc.name.clone(),
                    command: command.clone(),
                    exit_code: None,
                    killed: false,
                    duration_s: started.elapsed().as_secs_f64(),
                    output: summarize_output(error),
                    output_path: None,
                    error: Some(summarize_output(error)),
                };
                let output = if let Some(reason) = &tc.invalid_reason {
                    self.event(failed(reason));
                    self.tool_error(turn, &tc.name, reason)
                } else if tc.name != "bash" {
                    let error = format!("unknown tool `{}`", tc.name);
                    self.event(failed(&error));
                    self.tool_error(turn, &tc.name, &error)
                } else {
                    match serde_json::from_str::<Value>(&tc.arguments_json) {
                        Err(e) => {
                            let error = format!("bash: invalid arguments: {e}");
                            self.event(failed(&error));
                            self.tool_error(turn, &tc.name, &error)
                        }
                        Ok(args) => {
                            if !inflight_written {
                                if let Err(e) = self.store.write_inflight(&new_items) {
                                    self.event(failed(&e.to_string()));
                                    return Err(e.into());
                                }
                                inflight_written = true;
                            }
                            self.session.meta.bash_calls += 1;
                            let dir = self.session.dir.clone();
                            let run = BashExecutor::new(&dir, &self.cfg)
                                .run(&args, turn, idx + 1, &self.cancel)
                                .await;
                            match run {
                                Ok(out) => {
                                    self.journal.emit(
                                        turn,
                                        "tool_result",
                                        json!({
                                            "tool": tc.name,
                                            "exit_code": out.exit_code,
                                            "killed": out.killed,
                                            "duration_s": out.duration_s,
                                            "chars": out.text.chars().count(),
                                            "output": out.output_path,
                                        }),
                                    );
                                    let event = if out.ran {
                                        AgentEvent::ToolResult {
                                            turn,
                                            call_id: tc.call_id.clone(),
                                            tool: tc.name.clone(),
                                            command: command.clone(),
                                            exit_code: out.exit_code,
                                            killed: out.killed,
                                            duration_s: out.duration_s,
                                            output: summarize_output(&out.text),
                                            output_path: Some(
                                                out.output_path.to_string_lossy().into_owned(),
                                            ),
                                            error: None,
                                        }
                                    } else {
                                        failed(&out.text)
                                    };
                                    self.event(event);
                                    out.text
                                }
                                Err(BashError::Cancelled) => {
                                    self.event(failed(INTERRUPTED_OUTPUT));
                                    return self.interrupted();
                                }
                                Err(e) => {
                                    let error = e.to_string();
                                    self.event(failed(&error));
                                    self.tool_error(turn, &tc.name, &error)
                                }
                            }
                        }
                    }
                };
                let result = self.provider.tool_result(&tc.call_id, &output);
                self.insert_tool_result(&tc.call_id, result);
                // Cancelled in a `post_bash` hook: the result above is kept.
                if self.cancel.is_cancelled() {
                    return self.interrupted();
                }
            }

            // Step 10: mid-turn edit check, meter, save.
            self.sync_transcript("mid-turn")?;
            self.flush_notes();
            self.session.meta.elapsed_s = (now_ts() - self.session.meta.t0).max(0.0);
            if self.cfg.status_line {
                let line = meter::status_line(&self.session.meta, &self.cfg);
                let item = self.provider.user_message(&[&line]);
                self.push_item(item);
            }
            self.commit(true)?;

            // Step 11: termination. Only runnable calls keep the turn going: a cut-off call
            // was answered with an error above but must still count as an incomplete cutoff.
            let any_runnable = tool_calls.iter().any(|tc| tc.invalid_reason.is_none());
            if !any_runnable {
                if resp.status != ResponseStatus::Incomplete {
                    if self.cfg.max_cost_usd.is_some()
                        && !self.session.meta.cost_known
                        && let Some((status, text)) = self.cost_stop()
                    {
                        return self.stop_reporting(status, text);
                    }
                    let status = if interactive {
                        SessionStatus::Replied
                    } else {
                        SessionStatus::Done
                    };
                    self.run_post_turn(status, &reply_text).await;
                    // Deliberate: a signal that lands while the hook runs ends the run as
                    // `interrupted` (130/143), even though the reply was complete.
                    if self.cancel.is_cancelled() {
                        return self.interrupted();
                    }
                    return self.stop(status, reply_text);
                }
                incomplete_continuations += 1;
                if incomplete_continuations >= MAX_INCOMPLETE_CONTINUATIONS {
                    return self.stop(
                        SessionStatus::StoppedIncomplete,
                        format!(
                            "the model response was cut off {MAX_INCOMPLETE_CONTINUATIONS} times in a row"
                        ),
                    );
                }
            } else {
                incomplete_continuations = 0;
            }
            // Only when the next iteration will really call the model.
            if resp.status == ResponseStatus::Incomplete
                && self.budget_stop(start_turn).is_none()
                && !self.cancel.is_cancelled()
            {
                self.event(AgentEvent::Recovery {
                    turn,
                    action: "continue_incomplete",
                    message: "the model response was cut off; asking it to go on".to_string(),
                });
            }
        }
    }

    /// The single call site for the 8-step recovery cascade (`RecoveryCascade.tla`,
    /// `ErrStep1Config400` to `ErrStep8OtherOrRecoveryCap`). [`cascade_step`] picks the step;
    /// this runs it. A retry mutates history and saves before returning
    /// [`Recovery::Retry`], and the inner loop in `run_turn_inner` caps the retries.
    ///
    /// Not yet covered (tracked in #47): the 422 and stream-failure forms of step 3, and
    /// steps 4 to 6 while an edit is pending.
    ///
    /// Step 2 has no compaction to run yet, so an overflow that is not a growth-edit
    /// rollback ends the turn as `context_full`.
    pub fn recover_model_error(&mut self, err: &ModelError) -> Result<Recovery, AgentError> {
        self.start()?;
        let turn = self.session.meta.turn;
        self.journal
            .emit(turn, "model_error", json!({"error": err.to_string()}));
        self.event(AgentEvent::Error {
            turn,
            message: err.to_string(),
        });
        self.sync_transcript("mid-turn")?;

        let facts = self.cascade_facts();
        let step = cascade_step(err, &facts);
        let text = err.to_string();
        match step {
            CascadeStep::ConfigError | CascadeStep::Other => {
                self.commit(false)?;
                Ok(Recovery::Stop(SessionStatus::Error, text))
            }
            CascadeStep::ContextOverflow => {
                self.commit(false)?;
                Ok(Recovery::Stop(SessionStatus::ContextFull, text))
            }
            CascadeStep::Quota => {
                self.commit(false)?;
                Ok(Recovery::Stop(SessionStatus::StoppedUsageLimit, text))
            }
            CascadeStep::RollbackEdit => {
                let kept_tail = match self.store.rollback_pending(&mut self.session.meta) {
                    Ok(kept) => kept,
                    Err(_) => {
                        // `last_good` is unreadable: nothing to roll back to.
                        self.commit(false)?;
                        return Ok(Recovery::Stop(SessionStatus::Error, text));
                    }
                };
                let note = if kept_tail {
                    format!(
                        "[harness] the API rejected your transcript edit ({text}). The edit was reverted; the tool calls and results from this turn were kept."
                    )
                } else {
                    format!(
                        "[harness] the API rejected your transcript edit ({text}). The transcript was restored to its last accepted state."
                    )
                };
                self.finish_recovery(step, &note)
            }
            CascadeStep::RepairToolPairs => {
                if !self.repair_tool_pairs() {
                    return self.give_up(text);
                }
                self.finish_recovery(
                    step,
                    &format!(
                        "[harness] the API reported unpaired tool calls ({text}); results were filled in for them."
                    ),
                )
            }
            CascadeStep::StripImages => {
                if self.provider.strip_images(&mut self.store.items) == 0 {
                    return self.give_up(text);
                }
                self.finish_recovery(
                    step,
                    &format!(
                        "[harness] the API rejected image data ({text}); images were replaced with text placeholders."
                    ),
                )
            }
            CascadeStep::StripReasoning => {
                if self.provider.strip_reasoning(&mut self.store.items) == 0 {
                    return self.give_up(text);
                }
                self.finish_recovery(
                    step,
                    &format!(
                        "[harness] the API rejected reasoning items ({text}); they were removed (common after switching models)."
                    ),
                )
            }
        }
    }

    /// A repair that [`cascade_step`] predicted changed nothing: end the turn as step 8 would.
    fn give_up(&mut self, text: String) -> Result<Recovery, AgentError> {
        self.commit(false)?;
        Ok(Recovery::Stop(SessionStatus::Error, text))
    }

    /// The session facts [`cascade_step`] decides on.
    fn cascade_facts(&self) -> CascadeFacts {
        let mut images = self.store.items.clone();
        let mut reasoning = self.store.items.clone();
        CascadeFacts {
            edit_pending: self.session.meta.transcript_edit_pending,
            edit_grew_context: self.session.meta.edit_grew_context,
            last_good_exists: self.store.last_good_path.exists(),
            // Step 4 only counts when the repair would insert something.
            has_open_calls: !self.provider.open_calls(&self.store.items).is_empty(),
            has_images: self.provider.strip_images(&mut images) > 0,
            has_reasoning: self.provider.strip_reasoning(&mut reasoning) > 0,
        }
    }

    /// Ends a retrying cascade step: saves the repaired history, then adds the `role: "user"`
    /// note and saves again (a repair rewrites the saved prefix, which the store's pending
    /// tail accounting only tolerates right after a save).
    fn finish_recovery(&mut self, step: CascadeStep, note: &str) -> Result<Recovery, AgentError> {
        self.turn_had_recovery = true;
        let turn = self.session.meta.turn;
        self.journal
            .emit(turn, "recovery", json!({"step": step as u8}));
        self.event(AgentEvent::Recovery {
            turn,
            action: step.name(),
            message: note.to_string(),
        });
        self.commit(false)?;
        let item = self.provider.user_message(&[note]);
        self.push_item(item);
        self.commit(false)?;
        Ok(Recovery::Retry)
    }

    /// [`Agent::stop`] for a reason no event has reported yet.
    fn stop_reporting(
        &mut self,
        status: SessionStatus,
        text: String,
    ) -> Result<TurnOutcome, AgentError> {
        if status == SessionStatus::Error {
            self.event(AgentEvent::Error {
                turn: self.session.meta.turn,
                message: text.clone(),
            });
        }
        self.stop(status, text)
    }

    /// Saves state and ends the turn with `status = "error"`.
    fn fail_turn(&mut self, text: String) -> Result<TurnOutcome, AgentError> {
        self.event(AgentEvent::Error {
            turn: self.session.meta.turn,
            message: text.clone(),
        });
        self.sync_transcript("mid-turn")?;
        self.commit(false)?;
        self.stop(SessionStatus::Error, text)
    }

    /// Persists `meta.json` with the status and returns the outcome. The transcript was
    /// saved by the step that led here.
    fn stop(&mut self, status: SessionStatus, text: String) -> Result<TurnOutcome, AgentError> {
        let meta_path = self.session.meta_path();
        self.session.meta.status = status;
        self.session.meta.finish_summary = Some(text.clone());
        self.session.meta.elapsed_s = (now_ts() - self.session.meta.t0).max(0.0);
        self.store.persist_meta(&self.session.meta, &meta_path)?;
        Ok(TurnOutcome { status, text })
    }

    /// Closes unanswered tool calls, queues the interrupt note, and saves
    /// `transcript.json` and `meta.json` with `status = "interrupted"`.
    pub fn interrupted(&mut self) -> Result<TurnOutcome, AgentError> {
        // Recover first: saving before `start` could overwrite a corrupt live transcript
        // that `last_good` should replace, and would drop `inflight.json` unreported.
        self.start()?;
        // A detached job may have edited transcript.json since the last check; adopt it
        // before saving so the save cannot overwrite the edit.
        self.sync_transcript("mid-turn")?;
        for id in self.provider.open_calls(&self.store.items) {
            let result = self.provider.tool_result(&id, INTERRUPTED_OUTPUT);
            self.insert_tool_result(&id, result);
        }
        self.repair_tool_pairs();
        self.notes
            .push("[harness] the user interrupted your previous turn.".to_string());
        self.flush_notes();
        let turn = self.session.meta.turn;
        self.journal.emit(turn, "interrupt", json!({}));
        self.commit(false)?;
        self.stop(
            SessionStatus::Interrupted,
            "interrupted before the task finished".to_string(),
        )
    }

    // ----- helpers -----

    fn event(&self, event: AgentEvent) {
        if let Some(sink) = &self.events {
            sink(event);
        }
    }

    /// Passes stream events of the current turn to both observers, or `None` without any.
    fn stream_observer(&self) -> Option<impl Fn(StreamEvent) + Send + Sync + use<>> {
        let turn = self.session.meta.turn;
        let (events, stream) = (self.events.clone(), self.observer.clone());
        let partial = self.partial_stream.clone();
        (events.is_some() || stream.is_some()).then_some(move |ev: StreamEvent| {
            match ev {
                StreamEvent::TextDelta(_)
                | StreamEvent::ReasoningDelta(_)
                | StreamEvent::ReasoningPartDone => partial.store(true, Ordering::SeqCst),
                StreamEvent::Reset | StreamEvent::Completed => {
                    partial.store(false, Ordering::SeqCst);
                }
                StreamEvent::Retrying { .. } => {}
            }
            if let Some(sink) = &events {
                sink(AgentEvent::from_stream(turn, &ev));
            }
            if let Some(f) = &stream {
                f(ev);
            }
        })
    }

    /// Sends the request. `meta.json` says that a call is pending before anything goes out, so
    /// whatever happens to this process or future, its usage is never silently missing; the
    /// caller saves the settled state.
    async fn call_model(
        &mut self,
    ) -> Result<crate::providers::retry::Retried<NormalizedResponse>, AgentError> {
        // Still pending: the previous call was dropped before it returned.
        self.session.meta.settle_usage(false);
        self.session.meta.usage_pending = true;
        self.store
            .persist_meta(&self.session.meta, &self.session.meta_path())?;
        // The saved history keeps its hints; only this request loses them.
        let without_hints = if self.cfg.no_tools {
            without_tool_hints(&self.store.items)
        } else {
            None
        };
        self.partial_stream.store(false, Ordering::SeqCst);
        let observer = self.stream_observer();
        let abandoned = AtomicBool::new(false);
        let on_abandoned = || abandoned.store(true, Ordering::SeqCst);
        let mut ctx = SendContext {
            cfg: &self.cfg,
            meta: &self.session.meta,
            system_prompt: &self.system_prompt,
            tools: &self.tools,
            items: without_hints.as_deref().unwrap_or(&self.store.items),
            workdir: &self.cfg.workdir,
            images_dir: &self.store.images_dir,
            trace: self.trace.as_mut(),
            observer: observer.as_ref().map(|f| f as _),
            on_abandoned: Some(&on_abandoned),
            cancel: self.cancel.clone(),
        };
        let retried = self.provider.send(&mut ctx).await;
        // A cancelled request may be billed even if no response had begun.
        let cancelled = matches!(&retried.result, Err(e) if e.is_cancelled());
        self.session
            .meta
            .settle_usage(!cancelled && !abandoned.load(Ordering::SeqCst));
        Ok(retried)
    }

    /// The stop the turn or cost cap demands before another turn, if any.
    fn budget_stop(&self, start_turn: u64) -> Option<(SessionStatus, String)> {
        if let Some(max) = self.cfg.max_turns
            && self.session.meta.turn - start_turn >= max
        {
            return Some((
                SessionStatus::StoppedMaxTurns,
                format!("reached max_turns ({max})"),
            ));
        }
        self.cost_stop()
    }

    /// The stop the cost cap demands, if any. A cap on an unpriced model cannot be enforced,
    /// so that is an error rather than a silent no-op.
    fn cost_stop(&self) -> Option<(SessionStatus, String)> {
        let cap = self.cfg.max_cost_usd?;
        let meta = &self.session.meta;
        if !meta.cost_known {
            return Some((
                SessionStatus::Error,
                "max_cost_usd is set but the model has no known price, so the cost cannot be enforced; add a pricing_per_token entry or drop the cap".to_string(),
            ));
        }
        (meta.cost_usd >= cap).then(|| {
            (
                SessionStatus::StoppedMaxCost,
                format!("reached max_cost_usd ({cap}): spent {}", meta.cost_usd),
            )
        })
    }

    /// Inserts the result of `call_id` at the end of the contiguous group of call and
    /// result items holding that call, so it stays paired when other items separate
    /// call groups. Falls back to appending.
    fn insert_tool_result(&mut self, call_id: &str, result: Value) {
        self.provider
            .insert_tool_result(&mut self.store.items, call_id, result);
    }

    fn max_image_bytes(&self) -> usize {
        self.cfg.image_max_bytes.unwrap_or(DEFAULT_IMAGE_MAX_BYTES)
    }

    /// Whether `transcript.json` still holds the unusable edit found earlier. Clears the
    /// record once the file has changed.
    fn holding_unreadable_edit(&mut self) -> bool {
        let Some(bad) = &self.unreadable_sha else {
            return false;
        };
        let live = std::fs::read(self.session.dir.join("transcript.json"))
            .ok()
            .map(|raw| sha256_hex(&raw));
        if live.as_ref() == Some(bad) {
            return true;
        }
        self.unreadable_sha = None;
        false
    }

    /// Saves `self.items` and `meta` through `TranscriptStore::commit`, which owns the write
    /// order (`meta.json` before `transcript.json` while an edit is pending).
    fn commit(&mut self, good: bool) -> Result<(), AgentError> {
        let meta_path = self.session.meta_path();
        self.session.meta.elapsed_s = (now_ts() - self.session.meta.t0).max(0.0);
        if self.holding_unreadable_edit() {
            // The user's unreadable edit stays on disk until they repair it; only the
            // counters and status are saved.
            self.store.persist_meta(&self.session.meta, &meta_path)?;
            return Ok(());
        }
        self.store
            .commit(good, &mut self.session.meta, &meta_path)?;
        Ok(())
    }

    /// Appends `item`, also to the pending tail while an edit is pending.
    fn push_item(&mut self, item: Value) {
        if self.session.meta.transcript_edit_pending {
            self.store.append_pending_tail(&item);
        } else {
            self.store.items.push(item);
        }
    }

    fn flush_notes(&mut self) {
        if self.notes.is_empty() {
            return;
        }
        let notes = std::mem::take(&mut self.notes);
        for note in notes {
            let item = self.provider.user_message(&[&note]);
            self.push_item(item);
        }
    }

    fn drain_queue(&mut self) {
        while let Some(text) = self.queued.pop_front() {
            let turn = self.session.meta.turn;
            self.journal.emit(
                turn,
                "user",
                json!({"text": text, "images": 0, "queued": true, "context_only": false}),
            );
            let item = self.provider.user_message(&[&text]);
            self.push_item(item);
        }
    }

    fn tool_error(&mut self, turn: u64, tool: &str, error: &str) -> String {
        self.journal
            .emit(turn, "tool_error", json!({"tool": tool, "error": error}));
        error.to_string()
    }

    /// `load_transcript_if_edited`: adopts an edit and journals it, or queues a note when the
    /// file is unusable.
    fn sync_transcript(&mut self, when: &str) -> Result<(), AgentError> {
        let max = self.max_image_bytes();
        let outcome =
            self.store
                .load_if_edited(&mut self.session.meta, &self.cfg.workdir, max, when)?;
        let turn = self.session.meta.turn;
        match outcome {
            EditOutcome::Unchanged | EditOutcome::NoOpReformat => {}
            EditOutcome::Invalid { error } => {
                self.unreadable_sha = std::fs::read(self.session.dir.join("transcript.json"))
                    .ok()
                    .map(|raw| sha256_hex(&raw));
                self.notes.push(format!(
                    "[harness] transcript.json was edited but cannot be used ({error}); the previous transcript stays in effect."
                ));
            }
            EditOutcome::Adopted {
                old_items,
                new_items,
                tail_kept,
                tokens_before,
                tokens_after_est,
                images_before,
                images_after,
                viewed,
                ..
            } => {
                let size = |items: &[Value]| {
                    TranscriptStore::serialize_items(items).map_or(0, |b| b.len())
                };
                let viewed = viewed.map(|v| {
                    v.into_iter()
                        .map(|i| {
                            json!({
                                "path": i.path,
                                "mime": i.mime,
                                "width": i.width,
                                "height": i.height,
                                "bytes": i.bytes,
                                "error": i.error,
                            })
                        })
                        .collect::<Vec<_>>()
                });
                self.notes.push(format!(
                    "[harness] transcript.json was edited: {} items before, {} after; {tail_kept} newer items kept after the edit.",
                    old_items.len(),
                    new_items.len(),
                ));
                self.journal.emit(
                    turn,
                    "transcript_edit",
                    json!({
                        "when": when,
                        "items_before": old_items.len(),
                        "items_after": new_items.len(),
                        "tail": tail_kept,
                        "bytes_before": size(&old_items),
                        "bytes_after": size(&new_items),
                        "tokens_before": tokens_before,
                        "tokens_after_est": tokens_after_est,
                        "images_before": images_before,
                        "images_after": images_after,
                        "viewed": viewed,
                    }),
                );
            }
        }
        Ok(())
    }

    fn journal_model_call(
        &mut self,
        resp: &NormalizedResponse,
        model: &str,
        request: Option<usize>,
        account: &meter::CallAccount,
    ) {
        let turn = self.session.meta.turn;
        let u = &resp.usage;
        self.journal.emit(
            turn,
            "model_call",
            json!({
                "request": request,
                "model": model,
                "request_model": self.cfg.request_model(),
                "status": match resp.status {
                    ResponseStatus::Completed => "completed",
                    ResponseStatus::Incomplete => "incomplete",
                },
                "input_tokens": u.input_tokens,
                "cached_tokens": u.cached_tokens,
                "cache_write_tokens": u.cache_write_tokens,
                "cache_write_5m_tokens": u.cache_write_5m_tokens,
                "cache_write_1h_tokens": u.cache_write_1h_tokens,
                "output_tokens": u.output_tokens,
                "reasoning_tokens": u.reasoning_tokens,
                "cost_usd": account.cost_usd,
                "latency_s": account.latency_s,
                "incomplete": resp.status == ResponseStatus::Incomplete,
            }),
        );
    }

    /// Step 11's observational `post_turn` hook: its failure never fails the turn.
    async fn run_post_turn(&mut self, status: SessionStatus, reply: &str) {
        if self.cfg.hooks.post_turn.is_empty() {
            return;
        }
        let event = json!({
            "event": "post_turn",
            "session": self.session.dir.to_string_lossy(),
            "cwd": self.cfg.workdir.to_string_lossy(),
            "turn": self.session.meta.turn,
            "status": status_name(status),
            "reply": reply,
            "reply_chars": reply.chars().count(),
            "tool_calls": self.session.meta.tool_calls,
            "cost_usd": self.session.meta.cost_known.then_some(self.session.meta.cost_usd),
        });
        HookRunner::run_observational(
            &self.cfg.hooks.post_turn,
            &event,
            &self.cfg.workdir,
            &self.cancel,
        )
        .await;
    }
}

/// The `command` in the JSON arguments of a tool call.
fn command_of(arguments: &str) -> Option<String> {
    serde_json::from_str::<Value>(arguments)
        .ok()?
        .get("command")?
        .as_str()
        .map(str::to_string)
}

/// The tool calls one transcript item holds, as `(call id, "bash: <command>")` for the
/// recovery note: a Responses `function_call` item, or the `tool_use` blocks of an
/// Anthropic `assistant` message.
fn calls_of(item: &Value) -> Vec<(&str, String)> {
    let describe = |name: &str, command: Option<String>, raw: &str| match command {
        Some(c) => format!("{name}: {c}"),
        None => format!("{name}: {raw}"),
    };
    let name_of = |v: &Value| {
        v.get("name")
            .and_then(Value::as_str)
            .unwrap_or("?")
            .to_string()
    };
    if item.get("type").and_then(Value::as_str) == Some("function_call") {
        let Some(id) = item.get("call_id").and_then(Value::as_str) else {
            return Vec::new();
        };
        let args = item.get("arguments").and_then(Value::as_str).unwrap_or("");
        return vec![(id, describe(&name_of(item), command_of(args), args))];
    }
    if item.get("role").and_then(Value::as_str) != Some("assistant") {
        return Vec::new();
    }
    item.get("content")
        .and_then(Value::as_array)
        .into_iter()
        .flatten()
        .filter(|b| b.get("type").and_then(Value::as_str) == Some("tool_use"))
        .filter_map(|b| {
            let id = b.get("id").and_then(Value::as_str)?;
            let input = b.get("input").unwrap_or(&Value::Null);
            let command = input
                .get("command")
                .and_then(Value::as_str)
                .map(str::to_string);
            Some((id, describe(&name_of(b), command, &input.to_string())))
        })
        .collect()
}

/// For an interrupted Anthropic `assistant` message that holds multiple `tool_use` blocks
/// where an edited transcript already retains some of them, returns a clone carrying only
/// the missing `tool_use` blocks (plus any `thinking`/`redacted_thinking` blocks so legacy
/// extended-thinking validation stays satisfied) so retained calls and their results are not
/// duplicated. Every other item is returned unchanged.
fn strip_known_tool_uses(
    item: &Value,
    item_calls: &[(&str, String)],
    known_calls: &HashSet<String>,
) -> Option<Value> {
    let any_known = item_calls.iter().any(|(id, _)| known_calls.contains(*id));
    if !any_known || item.get("role").and_then(Value::as_str) != Some("assistant") {
        return Some(item.clone());
    }
    let Some(blocks) = item.get("content").and_then(Value::as_array) else {
        return Some(item.clone());
    };
    let mut has_missing_call = false;
    let kept: Vec<Value> = blocks
        .iter()
        .filter(|b| match b.get("type").and_then(Value::as_str) {
            Some("thinking" | "redacted_thinking") => true,
            Some("tool_use") => {
                let missing = b
                    .get("id")
                    .and_then(Value::as_str)
                    .is_some_and(|id| !known_calls.contains(id));
                if missing {
                    has_missing_call = true;
                }
                missing
            }
            _ => false,
        })
        .cloned()
        .collect();
    if !has_missing_call {
        return None;
    }
    let mut restored = item.clone();
    if let Some(obj) = restored.as_object_mut() {
        obj.insert("content".into(), Value::Array(kept));
    }
    Some(restored)
}

/// Cancels `cancel` on `SIGINT` or `SIGTERM` and records which one in `signal`. The handlers
/// are installed before this returns, so a signal sent right after cannot kill the process.
/// Tokio's handlers are never reset (it installs each only once per process); a second
/// signal while the run is being cancelled ends the process.
#[cfg(unix)]
fn watch_signals(
    cancel: CancellationToken,
    signal: Arc<AtomicI32>,
) -> Result<tokio::task::JoinHandle<()>, AgentError> {
    use tokio::signal::unix::{SignalKind, signal as unix_signal};
    let mut sigint = unix_signal(SignalKind::interrupt())?;
    let mut sigterm = unix_signal(SignalKind::terminate())?;
    Ok(tokio::spawn(async move {
        loop {
            let got = tokio::select! {
                _ = sigint.recv() => libc::SIGINT,
                _ = sigterm.recv() => libc::SIGTERM,
            };
            // Only an earlier signal counts: the host may have cancelled the token itself.
            if signal.swap(got, Ordering::SeqCst) != 0 {
                // A second signal: the cancellation path is taking too long.
                std::process::exit(128 + got);
            }
            cancel.cancel();
        }
    }))
}

/// Signals are only handled on Unix; elsewhere the host cancels through `cancel_token`.
#[cfg(not(unix))]
fn watch_signals(
    _cancel: CancellationToken,
    _signal: Arc<AtomicI32>,
) -> Result<tokio::task::JoinHandle<()>, AgentError> {
    Ok(tokio::spawn(async {}))
}

/// What the `projects` registry says about `workdir`: `Some(true)` trusted, `Some(false)`
/// declined, `None` no decision. The deepest registered folder containing `workdir` decides.
/// A folder maps to `true` or `{"trusted": true}` (`false` for a declined one).
pub fn trust_decision(projects: &BTreeMap<String, Value>, workdir: &Path) -> Option<bool> {
    trust_root(projects, workdir).map(|(_, decision)| decision)
}

fn trust_root(projects: &BTreeMap<String, Value>, workdir: &Path) -> Option<(PathBuf, bool)> {
    let work = std::fs::canonicalize(workdir).ok()?;
    projects
        .iter()
        .filter_map(|(path, v)| {
            let decision = v
                .as_bool()
                .or_else(|| v.get("trusted").and_then(Value::as_bool))?;
            let root = std::fs::canonicalize(path).ok()?;
            work.starts_with(&root).then_some((root, decision))
        })
        .max_by_key(|(root, _)| root.components().count())
}

/// The trusted folder that contains `cfg.workdir`: the deepest registered one, unless that
/// one is a declined folder. Project instructions and skills are read only from this folder
/// and below.
fn trusted_root(cfg: &Config) -> Option<PathBuf> {
    trust_root(&cfg.projects, &cfg.workdir).and_then(|(root, trusted)| trusted.then_some(root))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::providers::ModelErrorKind;

    /// Held by tests that raise a signal. `cargo test` runs tests as threads of one process,
    /// so every live watcher sees the signal, and a second one ends the process. Take it
    /// before creating the agent, so that the agent is dropped first.
    #[cfg(unix)]
    static SIGNAL_TESTS: tokio::sync::Mutex<()> = tokio::sync::Mutex::const_new(());

    /// The loop closes open calls before every request, so this cascade step is only a
    /// safety net and cannot be reached through a session.
    #[test]
    fn repairing_tool_pairs_is_reported_after_the_error() {
        let root = tempfile::TempDir::new().unwrap();
        let mut cfg = Config::defaults(false);
        cfg.auth = "none".into();
        cfg.api_base = Some("http://127.0.0.1:9/v1".into());
        cfg.workdir = root.path().to_path_buf();
        let events = Arc::new(std::sync::Mutex::new(Vec::new()));
        let sink = events.clone();
        let mut agent = Agent::create(root.path().join("sessions"), cfg)
            .barehand_home(root.path())
            .on_event(move |e| sink.lock().unwrap().push(e))
            .build()
            .unwrap();
        agent.start().unwrap();
        agent
            .store
            .items
            .push(json!({"type": "function_call", "call_id": "c1",
            "name": "bash", "arguments": "{}"}));
        let err = ModelError::new(ModelErrorKind::HttpStatus {
            status: 400,
            body: "No tool output found for function call c1.".into(),
            retry_after: None,
        });
        assert_eq!(agent.recover_model_error(&err).unwrap(), Recovery::Retry);
        let events = events.lock().unwrap();
        assert!(
            matches!(
                events.as_slice(),
                [
                    AgentEvent::Error { message, .. },
                    AgentEvent::Recovery { action: "repair_tool_pairs", message: note, .. },
                ] if message.contains("No tool output") && note.contains("unpaired tool calls")
            ),
            "{events:?}"
        );
    }

    /// A failed start ends in bookkeeping that may block; signals must work until the host
    /// takes over.
    #[cfg(unix)]
    #[tokio::test]
    async fn the_signal_watcher_outlives_a_failed_run() {
        let _serial = SIGNAL_TESTS.lock().await;
        let root = tempfile::TempDir::new().unwrap();
        let mut cfg = Config::defaults(false);
        cfg.auth = "none".into();
        cfg.workdir = root.path().to_path_buf();
        let mut agent = Agent::create(root.path().join("sessions"), cfg)
            .barehand_home(root.path())
            .task(" ")
            .build()
            .unwrap();
        agent.handle_signals().unwrap();
        let out = agent.run_headless().await.unwrap();
        assert_eq!(out.status, SessionStatus::Error);
        assert!(!agent.cancel.is_cancelled());
        // SAFETY: the handler is installed, so this only wakes the watcher.
        unsafe { libc::raise(libc::SIGTERM) };
        tokio::time::timeout(Duration::from_secs(30), agent.cancel.cancelled())
            .await
            .expect("the watcher still acts on signals");
    }

    /// A signal after the host cancelled the run itself is the first one, not the second.
    #[cfg(unix)]
    #[tokio::test]
    async fn a_signal_after_a_programmatic_cancel_does_not_end_the_process() {
        let _serial = SIGNAL_TESTS.lock().await;
        let root = tempfile::TempDir::new().unwrap();
        let mut cfg = Config::defaults(false);
        cfg.auth = "none".into();
        cfg.workdir = root.path().to_path_buf();
        let mut agent = Agent::create(root.path().join("sessions"), cfg)
            .barehand_home(root.path())
            .task("task")
            .build()
            .unwrap();
        agent.handle_signals().unwrap();
        agent.cancel_token().cancel();
        let out = agent.run_headless().await.unwrap();
        assert_eq!(out.status, SessionStatus::Interrupted);
        // SAFETY: the handler is installed, so this only wakes the watcher.
        unsafe { libc::raise(libc::SIGTERM) };
        tokio::time::timeout(Duration::from_secs(30), async {
            while agent.signal.load(Ordering::SeqCst) != libc::SIGTERM {
                tokio::time::sleep(Duration::from_millis(5)).await;
            }
        })
        .await
        .expect("the signal is recorded and the process lives on");
    }

    /// Crash right after the save that marks a model call as pending, with a clean
    /// transcript and with an edit waiting: the transcript recovers as it would without that
    /// save, and the totals are known to be incomplete.
    #[tokio::test]
    async fn a_crash_after_the_pending_call_save_keeps_the_transcript_and_the_doubt() {
        let note = |text: &str| json!({"type": "message", "role": "user", "content": text});
        for edited in [false, true] {
            let root = tempfile::TempDir::new().unwrap();
            let mut cfg = Config::defaults(false);
            cfg.auth = "none".into();
            cfg.workdir = root.path().to_path_buf();
            // Nothing listens here, and no request may get this far.
            cfg.api_base = Some("http://127.0.0.1:9/v1".into());
            let mut agent = Agent::create(root.path().join("sessions"), cfg.clone())
                .barehand_home(root.path())
                .build()
                .unwrap();
            let dir = agent.session.dir.clone();
            let meta_path = agent.session.meta_path();
            agent.start().unwrap();
            agent.push_item(note("original"));
            agent.commit(true).unwrap();
            let last_good = std::fs::read(&agent.store.last_good_path).unwrap();
            let expected = if edited {
                let bytes = TranscriptStore::serialize_items(&[note("edited")]).unwrap();
                std::fs::write(dir.join("transcript.json"), bytes).unwrap();
                "edited"
            } else {
                "original"
            };

            let at = meta_path.clone();
            agent.store.set_crash_hook(move |_| {
                let raw = std::fs::read_to_string(&at).unwrap();
                serde_json::from_str::<Meta>(&raw).unwrap().usage_pending
            });
            let err = agent.run_turn_inner(false).await.unwrap_err();
            assert!(err.to_string().contains("injected crash"), "{err}");
            drop(agent);

            let mut agent = Agent::open(&dir)
                .barehand_home(root.path())
                .config(cfg)
                .build()
                .unwrap();
            assert!(!UsageTotals::from(agent.meta()).complete);
            agent.start().unwrap();
            assert!(!agent.meta().usage_pending);
            assert!(!agent.meta().usage_complete);
            assert_eq!(agent.items()[0], note(expected));
            assert_eq!(agent.meta().transcript_edit_pending, edited);
            assert_eq!(
                std::fs::read(&agent.store.last_good_path).unwrap(),
                last_good
            );
        }
    }
}
