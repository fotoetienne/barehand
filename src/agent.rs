//! The agent loop: `Agent::start`, `Agent::run_turn`, and the headless runner.
//!
//! `run_turn` follows the eleven steps of `docs/design-spec.md` §6.
//! A `ModelError` that survives the retry loop goes through the 8-step recovery cascade:
//! [`cascade_step`] picks the step and [`Agent::recover_model_error`] runs it. Step 2 asks the
//! loop to compact the history (`src/extensions/compaction.rs`) if that is enabled; otherwise an
//! overflow other than a growth-edit rollback ends the turn as `context_full`.
//!
//! Functions here anchored to `verification/tla/RecoveryCascade.tla`:
//! `run_turn` (the turn loop and its budget), the inner empty-reply retry (`EmptyReplyBound`),
//! the incomplete-continuation counter (`IncompleteContinuationsBound`), the refusal stop
//! (`RefusalIsTerminalAndPure`), and `cascade_step` and `recover_model_error` (the cascade). And to
//! `TranscriptLifecycle.tla`: `start` (`StartResume`) and the inflight write in step 9
//! (`WriteInflightAndStartBash`).

use std::borrow::Borrow;
use std::collections::{BTreeMap, HashSet, VecDeque};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicI32, AtomicU32, Ordering};
use std::time::{Duration, Instant};

use serde_json::{Value, json};
use thiserror::Error;
use tokio_util::sync::CancellationToken;

use crate::auth::{AuthError, resolve_api_key};
use crate::bash::{BashError, BashExecutor, bash_tool_schema};
use crate::cache_entries::{self, MissCause, explain_edit_miss};
use crate::calltrace::{CallTrace, TraceReader, default_trace_dir};
use crate::config::{
    CachedRequest, Config, ConfigError, GOOGLE_ADC, InterruptSignal, Meta, PendingPrompt,
    PromptOverride, ProviderKind, ProviderSettings, SessionStatus, append_to_prompt,
    is_generated_prompt, min_cache_tokens, read_optional_file, redact_url,
    render_overridden_prompt, rerender_for_tool_mode, strip_appended,
};
use crate::events::{
    AgentEvent, IMAGE_NOT_STORED, REPLACED_EDIT, SHELL_SNAPSHOT_FAILED, STALE_EDIT,
    SetAsidePrinter, UNDO_SWITCH, UsageTotals, print_diagnostic, summarize_output,
};
use crate::extensions::compaction::{CompactionOutcome, Trigger, is_summary, result_ids};
use crate::extensions::progress::{REMINDER, Silence};
use crate::extensions::snapshots::Snapshots;
use crate::headers::custom_headers;
use crate::hooks::HookRunner;
use crate::images::{attachment_block, max_side};
use crate::journal::{Journal, now_ts, status_name, write_result};
use crate::login_shell::LoginShell;
use crate::message::{ImageReader, UserMessage};
use crate::meter;
use crate::providers::client::LazyClient;
use crate::providers::retry::Retried;
use crate::providers::{
    AnthropicProvider, AnyProvider, ChatProvider, ModelError, NormalizedResponse, ResponseStatus,
    ResponsesProvider, SendContext, StreamEvent, Usage, first_tool_item, vertex,
};
use crate::resume::{PriorSession, latest_savepoint};
use crate::savepoint::{SavepointAttempt, SavepointOutcome};
use crate::session::{
    NewFiles, Session, SessionError, SessionLock, SkippedContext, build_context_block_in,
    generate_cache_key, generate_session_id, record_no_tools, sha256_hex, skipped_context,
    without_tool_hints, write_bytes_atomic, write_meta,
};
use crate::switch_undo::{EditKind, mark_edits_reported, recorded_format, unreported_edits};
use crate::transcript::{CHARS_PER_TOKEN, EditOutcome, StartRecovery, TranscriptStore, fixed_part};
#[cfg(feature = "cli")]
use barehand_core::cache_state::CacheClock;
use barehand_core::cache_state::CacheState;
use barehand_core::types::{CacheKey, SessionId};

/// Recovery retries allowed per turn, so contradictory server errors cannot spin forever.
const MAX_INNER_ITERATIONS: u32 = 6;
/// The 3rd consecutive empty reply fails the turn.
const MAX_EMPTY_REPLIES: u32 = 3;
/// The 5th consecutive cutoff without a tool call stops the loop.
const MAX_INCOMPLETE_CONTINUATIONS: u32 = 5;
const EMPTY_RETRY_DELAY: Duration = Duration::from_millis(200);
const UNREADABLE_EDIT: &str = "transcript.json was edited and cannot be read; repair it first";
const INTERRUPTED_OUTPUT: &str = "[interrupted by the user before this finished]";

#[derive(Debug, Error)]
pub enum AgentError {
    #[error(transparent)]
    Session(#[from] SessionError),
    #[error(transparent)]
    Config(#[from] ConfigError),
    #[error(transparent)]
    Auth(#[from] AuthError),
    /// For callers that use [`crate::providers::client::build_client`]. [`Agent`] does not return
    /// it: its client is built for the first request, and an error is one of that turn.
    #[error("cannot build the HTTP client: {0}")]
    Client(#[from] reqwest::Error),
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),
    /// A problem with what the caller supplied (an empty or unreadable task), not a crash.
    #[error("{0}")]
    Usage(String),
    /// [`Agent::switch`] would have sent custom headers to another provider without
    /// [`ModelSwitch::send_headers`]. Nothing was changed.
    #[error(
        "the provider was not changed: {to} would also get the custom headers now in use, \
         and they may hold a key: {names}"
    )]
    HeadersNotConfirmed {
        /// Without the values.
        names: String,
        to: &'static str,
    },
    #[error("{0}")]
    Other(String),
}

/// What [`Agent::switch`] changes. `None` keeps a setting. `model` is not looked up in
/// [`Config::presets`]; see [`ModelSwitch::expand_preset`].
#[derive(Clone, Default)]
pub struct ModelSwitch {
    pub provider: Option<ProviderKind>,
    pub model: Option<String>,
    /// The reasoning effort.
    pub effort: Option<String>,
    /// Where the new provider is, if not at its usual address. Only with another provider.
    pub api_base: Option<String>,
    /// The environment variable with the key for the new provider. Only with another provider.
    pub api_key_env: Option<String>,
    /// The custom headers (`extra_headers`) may go to the new provider.
    pub send_headers: bool,
    /// The new provider needs no key. Only with another provider. An `api_base` at another
    /// address than the provider's usual one needs this or `api_key_env`.
    pub no_key: bool,
}

impl ModelSwitch {
    /// If `model` names a preset in `cfg`, replaces it with the preset's provider, model, and
    /// effort. An `effort` already set stays. Fails for an invalid preset, and if `provider`
    /// is another one than the preset's.
    pub fn expand_preset(&mut self, cfg: &Config) -> Result<(), ConfigError> {
        let Some(name) = &self.model else {
            return Ok(());
        };
        if let Some(preset) = cfg.preset(name, self.provider)? {
            self.provider = Some(preset.provider);
            self.model = Some(preset.model);
            self.effort = self.effort.take().or(preset.reasoning_effort);
        }
        Ok(())
    }
}

/// What [`Agent::account_response`] needs to know about the call besides the response.
struct CallTimes {
    /// Length of the call trace before the call.
    trace_before: usize,
    /// Wall time of the whole call, and the backoff sleep in it.
    latency_s: f64,
    retry_sleep: Duration,
    /// How long after the start of the call the answered attempt was sent.
    last_attempt_after: Duration,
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
    /// The context overflowed. Compact the history and call the model again inside the same turn,
    /// or end it as `context_full` with this text.
    Compact(String),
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
    /// Whether the step repairs the history and calls the model again.
    fn retries(self) -> bool {
        matches!(
            self,
            Self::RollbackEdit | Self::RepairToolPairs | Self::StripImages | Self::StripReasoning
        )
    }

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
    /// `transcript.last_good.json` exists (and has not turned out to be unreadable).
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
    // The history is fine without its thinking. Step 6 strips all of it, not just from the block
    // the error names: the API counts consecutive messages of one role (harness notes make
    // these) as one, so the position it names may not match ours. This goes before the steps that
    // would revert the edit or, if the message names an image, drop the images.
    if facts.has_reasoning && err.thinking_lost_its_prefix() {
        return CascadeStep::StripReasoning;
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
    // An error that blames the tool schemas or another parameter may mention "image" too.
    if err.names_request_parameter() {
        return CascadeStep::Other;
    }
    // Step 3 takes most of these errors while an edit is pending. What reaches steps 4 to 6
    // then (no `last_good` to roll back to, or an error that is not about the edit) is
    // repaired in place, and the edit stays pending.
    if facts.has_open_calls && err.reports_unpaired_tool_calls() {
        return CascadeStep::RepairToolPairs;
    }
    if facts.has_images && err.rejects_image() {
        return CascadeStep::StripImages;
    }
    if facts.has_reasoning && err.rejects_reasoning() {
        return CascadeStep::StripReasoning;
    }
    CascadeStep::Other
}

type EventSink = Arc<dyn Fn(AgentEvent) + Send + Sync>;
type ConfirmEvents = Arc<dyn Fn() -> bool + Send + Sync>;
type ContextSkipped = Arc<dyn Fn(&SkippedContext) + Send + Sync>;
/// See [`AgentBuilder::on_model_call`].
type ModelCalls = Arc<dyn Fn(bool) + Send + Sync>;
/// See [`AgentBuilder::on_counted`].
type Counted = Arc<dyn Fn(&Agent) + Send + Sync>;

/// Says where the edits of `transcript.json` went that were set aside, except those in `told`.
/// See [`Agent::report_edits_set_aside`]. The caller holds the lock of the session.
fn report_edits(
    state: &Path,
    turn: u64,
    events: &EventSink,
    confirm: Option<&ConfirmEvents>,
    told: &mut Vec<PathBuf>,
) {
    let mut edits = unreported_edits(state).unwrap_or_default();
    edits.retain(|path| !told.contains(path));
    if edits.is_empty() {
        return;
    }
    for path in &edits {
        let (action, what) = match EditKind::of(path) {
            EditKind::Undone => (
                UNDO_SWITCH,
                "an unfinished provider switch was undone; transcript.json had been edited \
                 meanwhile, and that edit was saved as",
            ),
            EditKind::Stale => (
                STALE_EDIT,
                "transcript.json was saved in the format of another provider than the session \
                 was switched to, so its own history was put back; that edit was saved as",
            ),
            EditKind::Replaced => (
                REPLACED_EDIT,
                "transcript.json was edited just before the session saved its history there, which \
                 may have replaced that edit; a copy of the edit was saved as",
            ),
        };
        events(AgentEvent::Recovery {
            turn,
            action,
            message: format!("{what} {}", path.display()),
        });
    }
    told.append(&mut edits);
    // Events are delivered in order, so this covers those of earlier calls.
    let delivered = confirm.is_none_or(|f| f());
    if delivered && mark_edits_reported(state).is_ok() {
        told.clear();
    }
}

/// Reports the edits that opening a session set aside if that then fails, as no [`Agent`] is
/// there to do it. Dropped before the lock is released.
struct ReportOnFailure {
    state: PathBuf,
    /// `None` when there is nothing to do.
    events: Option<EventSink>,
    confirm: Option<ConfirmEvents>,
}

impl Drop for ReportOnFailure {
    fn drop(&mut self) {
        if let Some(events) = &self.events {
            let confirm = self.confirm.as_ref();
            report_edits(&self.state, 0, events, confirm, &mut Vec::new());
        }
    }
}

enum Source {
    Create { root: PathBuf, cfg: Box<Config> },
    Open { dir: PathBuf },
}

/// Builds an [`Agent`]. Get one from [`Agent::create`] or [`Agent::open`].
pub struct AgentBuilder {
    source: Source,
    home: Option<PathBuf>,
    user_home: Option<PathBuf>,
    interactive: bool,
    task: Option<String>,
    config: Option<Config>,
    prompt_override: Option<PromptOverride>,
    observer: Option<Arc<dyn Fn(StreamEvent) + Send + Sync>>,
    events: Option<EventSink>,
    confirm_events: Option<ConfirmEvents>,
    context_skipped: Option<ContextSkipped>,
    model_calls: Option<ModelCalls>,
    counted: Option<Counted>,
    provider: Option<AnyProvider>,
    prior: Option<PriorSession>,
    undo_snapshots: bool,
    save_when_needed: bool,
}

impl AgentBuilder {
    fn new(source: Source) -> Self {
        Self {
            source,
            home: None,
            user_home: None,
            interactive: false,
            task: None,
            config: None,
            prompt_override: None,
            observer: None,
            events: None,
            confirm_events: None,
            context_skipped: None,
            model_calls: None,
            counted: None,
            provider: None,
            prior: None,
            undo_snapshots: false,
            save_when_needed: false,
        }
    }

    /// `$BAREHAND_HOME` (defaults to the environment variable, then `~/.barehand`).
    pub fn barehand_home(mut self, home: impl Into<PathBuf>) -> Self {
        self.home = Some(home.into());
        self
    }

    /// `~`: skills in its `.agents/skills` are the user's own. `None` stands for the default:
    /// `$HOME`, but nothing if [`AgentBuilder::barehand_home`] is set, so that a program that keeps
    /// barehand's files elsewhere does not depend on who runs it.
    pub fn user_home(mut self, home: Option<PathBuf>) -> Self {
        self.user_home = home;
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
    ///
    /// After [`Agent::switch_api`] the session records its provider, and [`Self::build`] fails
    /// if `cfg` names another one. [`Config::load`] returns the recorded one.
    pub fn config(mut self, cfg: Config) -> Self {
        self.config = Some(cfg);
        self
    }

    /// Changes the system prompt and records the change in the session, so later opens keep it
    /// without asking again. On an existing session a change that differs from the recorded
    /// one rewrites `prompt.md`; text is appended to the `prompt.md` already there, which may
    /// be a container's own.
    pub fn prompt_override(mut self, change: PromptOverride) -> Self {
        self.prompt_override = Some(change);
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
    ///
    /// Without a listener, an edit of `transcript.json` that was set aside goes unreported
    /// until a later process opens the session with one. A caller that wants no other event can use
    /// [`Self::print_edits_set_aside`].
    pub fn on_event(mut self, f: impl Fn(AgentEvent) + Send + Sync + 'static) -> Self {
        self.events = Some(Arc::new(f));
        self
    }

    /// Says whether every event given to [`Self::on_event`] so far was delivered. For a listener
    /// that only queues them: the agent asks before it forgets a report that must not get lost,
    /// and makes that report again in the next process after a `false`. It waits for the answer,
    /// so `f` should not block for long. Without this, an event counts as delivered once the
    /// listener returns.
    pub fn confirm_events(mut self, f: impl Fn() -> bool + Send + Sync + 'static) -> Self {
        self.confirm_events = Some(Arc::new(f));
        self
    }

    /// Prints a warning on stderr when an edit of `transcript.json` was set aside, or when commands
    /// do not run with a snapshot of the login shell, and no other event. If the first one cannot be
    /// printed, the next process reports the edit again. Replaces
    /// [`Self::on_event`] and [`Self::confirm_events`].
    pub fn print_edits_set_aside(self) -> Self {
        let printer = Arc::new(SetAsidePrinter::stderr());
        let events = printer.clone();
        self.on_event(move |e| {
            events.event(&e);
            if let AgentEvent::Recovery {
                action: SHELL_SNAPSHOT_FAILED,
                message,
                ..
            } = &e
            {
                print_diagnostic(message);
            }
        })
        .confirm_events(move || printer.delivered())
    }

    /// Called by [`Agent::run_headless`] when it writes the first message of a session without
    /// the project instructions and skills of a folder that has no trust decision. Not called
    /// for a declined folder, or when there is nothing to load.
    pub fn on_context_skipped(
        mut self,
        f: impl Fn(&SkippedContext) + Send + Sync + 'static,
    ) -> Self {
        self.context_skipped = Some(Arc::new(f));
        self
    }

    /// Called with `true` when a turn starts a model call, retries included, and with `false` when
    /// that is over. Not an event, because the events are what `--json` and `--rpc` print.
    #[cfg(feature = "cli")]
    pub(crate) fn on_model_call(mut self, f: impl Fn(bool) + Send + Sync + 'static) -> Self {
        self.model_calls = Some(Arc::new(f));
        self
    }

    /// Called when a model call has been added to the counters, and when a compaction or a
    /// rollback has changed the size of the context. For who wants to know them while
    /// [`Agent::run_turn`] borrows the agent.
    #[cfg(feature = "cli")]
    pub(crate) fn on_counted(mut self, f: impl Fn(&Agent) + Send + Sync + 'static) -> Self {
        self.counted = Some(Arc::new(f));
        self
    }

    /// Use this provider instead of building one from the configuration.
    pub fn provider(mut self, provider: AnyProvider) -> Self {
        self.provider = Some(provider);
        self
    }

    /// Takes a snapshot of the working directory before and after each turn, which
    /// [`Agent::undo`] needs. Not if `undo_snapshots` is off in the configuration.
    pub fn undo_snapshots(mut self) -> Self {
        self.undo_snapshots = true;
        self
    }

    /// Has a new session that continues no other written to disk when something first needs it
    /// there, and not by [`Self::build`]: see [`Agent::save_new_session`].
    #[cfg(feature = "cli")]
    pub(crate) fn save_when_needed(mut self) -> Self {
        self.save_when_needed = true;
        self
    }

    /// Makes a new session continue `prior`.
    pub(crate) fn continues(mut self, prior: PriorSession) -> Self {
        self.prior = Some(prior);
        self
    }

    /// Creates or opens the session directory and takes `SessionLock`.
    pub fn build(self) -> Result<Agent, AgentError> {
        let user_home = match &self.home {
            Some(_) => self.user_home,
            None => self.user_home.or_else(default_user_home),
        };
        let home = self.home.unwrap_or_else(default_home);
        let mut notes: Vec<String> = Vec::new();
        let mut warnings: Vec<String> = Vec::new();
        let prompt_override = match self.prompt_override {
            Some(PromptOverride::Replace(t)) if t.trim().is_empty() => {
                return Err(AgentError::Usage("the system prompt is empty".to_string()));
            }
            // Nothing to append.
            Some(PromptOverride::Append(t)) if t.trim().is_empty() => None,
            // `a` and `a\n` give the same prompt, so they are not a change.
            Some(PromptOverride::Append(t)) => {
                Some(PromptOverride::Append(match t.strip_suffix('\n') {
                    Some(line) if !line.ends_with('\n') => line.to_string(),
                    _ => t,
                }))
            }
            other => other,
        };
        // Validate the configuration and resolve the provider (API key included) before
        // touching the disk, so a bad setup leaves no empty session behind.
        let (mut cfg, open_dir) = match self.source {
            Source::Create { root, mut cfg } => {
                // Not only in the file: a fresh session that continues this one gets `cfg`.
                cfg.record_default_model();
                (*cfg, Err(std::path::absolute(&root)?))
            }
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
                        warnings = loaded.warnings;
                        loaded.config
                    }
                };
                // Checked again under the lock. Here it comes before the provider is built, which
                // would ask for the API key of a provider that cannot open the session.
                check_format(recorded_format(&dir)?, cfg.provider)?;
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
        let mut unsaved = None;
        let (mut session, lock, mut on_failure) = match open_dir {
            Err(root) if self.save_when_needed && self.prior.is_none() => {
                let (session, files) = Session::draft(&root, &cfg, self.interactive)?;
                unsaved = Some(Box::new(files));
                (session, None, None)
            }
            Err(root) => {
                let (session, lock) = Session::create_locked_continuing(
                    &root,
                    &cfg,
                    self.interactive,
                    self.prior.as_ref(),
                )?;
                (session, Some(lock), None)
            }
            Ok(dir) => {
                let lock = SessionLock::acquire(&dir)?;
                // Before anything reads the prompt or the metadata.
                let undone = crate::switch_undo::recover(&dir)?;
                // Not for edits that were set aside before: they may be in a fork that the caller
                // discards after a failure, and stay listed in its parent.
                let on_failure = undone.map(|_| ReportOnFailure {
                    state: dir.join(".state"),
                    events: self.events.clone(),
                    confirm: self.confirm_events.clone(),
                });
                let format = recorded_format(&dir)?;
                check_format(format, cfg.provider)?;
                check_format(format, provider.kind())?;
                let session = open_session(&dir, &cfg, self.interactive)?;
                if cfg.no_tools {
                    record_no_tools(&dir)?;
                }
                (session, Some(lock), on_failure)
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
        let system_prompt = match &mut unsaved {
            Some(files) => {
                if let Some(change) = prompt_override {
                    override_new_prompt(&mut session, files, &cfg, self.interactive, change);
                }
                files.prompt.clone()
            }
            None => settle_prompt_file(&mut session, &cfg, self.interactive, prompt_override)?,
        };
        let tools = if cfg.no_tools {
            Vec::new()
        } else {
            let user = std::env::var("USER").unwrap_or_else(|_| "root".to_string());
            vec![bash_tool_schema(&user, self.interactive)]
        };
        let (trace, journal) = match unsaved {
            Some(_) => (None, Journal::off(&session.dir)),
            None => open_logs(&home, &session),
        };
        let store = TranscriptStore::new(&session.dir);
        let snapshots = match self.undo_snapshots {
            true => Some(Snapshots::new(&home)?),
            false => None,
        };
        // The agent reports them from here on.
        if let Some(report) = &mut on_failure {
            report.events = None;
        }
        Ok(Agent {
            session,
            cfg,
            home,
            user_home,
            #[cfg(feature = "cli")]
            git_root: std::sync::OnceLock::new(),
            provider,
            store,
            system_prompt,
            tools,
            trace,
            journal,
            cancel: CancellationToken::new(),
            notes,
            warnings,
            queued: MessageQueue::default(),
            unsaved_messages: false,
            observer: self.observer,
            events: self.events,
            confirm_events: self.confirm_events,
            context_skipped: self.context_skipped,
            model_calls: self.model_calls,
            counted: self.counted,
            edits_told: Vec::new(),
            hold_edit_reports: false,
            partial_stream: Arc::new(AtomicBool::new(false)),
            interactive: self.interactive,
            task: self.task,
            started: false,
            failure_recorded: false,
            unreadable_sha: None,
            result_error: None,
            recoveries: 0,
            compacted_this_turn: false,
            compact_above: 0,
            stripped_images: false,
            stripped_reasoning: false,
            snapshots,
            login_shell: LoginShell::new(),
            signal: Arc::new(AtomicI32::new(0)),
            signal_task: std::sync::Mutex::new(None),
            unsaved,
            _lock: lock,
        })
    }
}

/// `$BAREHAND_HOME`, else `~/.barehand`.
pub fn default_home() -> PathBuf {
    crate::shellenv::home_in(|name| std::env::var_os(name))
}

/// `~` as `$HOME` has it. `None` if that is unset or empty.
pub fn default_user_home() -> Option<PathBuf> {
    std::env::var_os("HOME")
        .filter(|home| !home.is_empty())
        .map(PathBuf::from)
}

/// Refuses to open a session whose transcript is recorded to be in the format `format` with
/// another provider, which would misread it. Converting it is left to an explicit switch, since
/// that drops the reasoning.
fn check_format(format: Option<ProviderKind>, other: ProviderKind) -> Result<(), AgentError> {
    let Some(format) = format.filter(|format| *format != other) else {
        return Ok(());
    };
    let (format, other) = (format.name(), other.name());
    Err(AgentError::Usage(format!(
        "the session's history is in the format of the provider {format}, so it cannot be \
         opened with {other}; open it with {format}, or without naming a provider (only a switch in the \
         session, such as `/model`, converts the history to another one)"
    )))
}

fn build_provider(cfg: &Config, home: &Path) -> Result<AnyProvider, AgentError> {
    let client = LazyClient::new(cfg.effective_api_base());
    if cfg.auth == GOOGLE_ADC {
        // Fails for the other providers.
        vertex::check(cfg)?;
        return Ok(AnyProvider::Anthropic(AnthropicProvider::vertex(client)?));
    }
    let key = resolve_api_key(cfg, home)?;
    Ok(match cfg.provider {
        ProviderKind::OpenaiResponses => {
            AnyProvider::Responses(ResponsesProvider::new(client, key))
        }
        ProviderKind::Anthropic => AnyProvider::Anthropic(AnthropicProvider::new(client, key)),
        ProviderKind::OpenaiChat => AnyProvider::Chat(ChatProvider::new(client, key)),
    })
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
    let mut saved_meta = if meta_path.exists() {
        Some(
            serde_json::from_str::<Meta>(&std::fs::read_to_string(&meta_path)?)
                .map_err(SessionError::from)?,
        )
    } else {
        None
    };
    let prompt_path = dir.join("prompt.md");
    // Any other error says nothing about which prompt is there, so nothing is settled on it.
    let prompt = match std::fs::read(&prompt_path) {
        Ok(raw) => Some(raw),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => None,
        Err(e) => return Err(e.into()),
    };
    if let Some(meta) = &mut saved_meta
        && meta.settle_prompt(prompt.as_deref().unwrap_or_default())
    {
        write_meta(&meta_path, meta)?;
    }
    if prompt.is_none() {
        let path_str = transcript.to_string_lossy().into_owned();
        let rendered = render_overridden_prompt(
            cfg,
            cfg.provider,
            saved_meta.as_ref().and_then(|m| m.prompt_override.as_ref()),
            &path_str,
            interactive,
        );
        match &mut saved_meta {
            Some(meta) => {
                let pending = PendingPrompt {
                    change: meta.prompt_override.clone(),
                    sha: sha256_hex(rendered.as_bytes()),
                    no_tools: cfg.no_tools,
                    transcript_path: Some(path_str),
                    cache_key: meta.cache_key.clone(),
                };
                write_prompt(&prompt_path, &rendered, meta, &meta_path, pending)?;
                write_meta(&meta_path, meta)?;
            }
            None => {
                write_bytes_atomic(&prompt_path, rendered.as_bytes())?;
                rendered_path = Some(path_str);
            }
        }
    }
    let meta = if let Some(meta) = saved_meta {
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
        write_meta(&meta_path, &meta)?;
        meta
    };
    Ok(Session {
        dir: dir.to_path_buf(),
        session_id: SessionId(meta.session_id.clone()),
        cache_key: CacheKey(meta.cache_key.clone()),
        meta,
    })
}

/// Brings the `prompt.md` of a session in line with how it is opened, and returns it.
fn settle_prompt_file(
    session: &mut Session,
    cfg: &Config,
    interactive: bool,
    change: Option<PromptOverride>,
) -> Result<String, AgentError> {
    let prompt_path = session.dir.join("prompt.md");
    let current = std::fs::read_to_string(&prompt_path)?;
    // A session resumed with the other `no_tools` setting needs the other prompt.
    if let Some(rendered) = prompt_transcript_paths(session)
        .iter()
        .find_map(|path| rerender_for_tool_mode(&current, cfg, &session.meta, path, interactive))
    {
        let meta_path = session.meta_path();
        let meta = &mut session.meta;
        let pending = PendingPrompt {
            change: meta.prompt_override.clone(),
            sha: sha256_hex(rendered.as_bytes()),
            no_tools: cfg.no_tools,
            transcript_path: meta.prompt_transcript_path.clone(),
            cache_key: meta.cache_key.clone(),
        };
        write_prompt(&prompt_path, &rendered, meta, &meta_path, pending)?;
        write_meta(&meta_path, meta)?;
    }
    // After the switch, so the text lands on the prompt for this mode.
    if let Some(change) = change {
        apply_prompt_override(session, cfg, interactive, change)?;
    }
    Ok(std::fs::read_to_string(&prompt_path)?)
}

/// The call trace and the journal of a session on disk.
fn open_logs(home: &Path, session: &Session) -> (Option<CallTrace>, Journal) {
    let trace = CallTrace::open(default_trace_dir(home, session.session_id.as_str())).ok();
    (trace, Journal::open(&session.dir))
}

/// The paths of `transcript.json` that a generated `prompt.md` may hold. Sessions older than
/// `prompt_transcript_path` do not say which spelling it is, so a directory opened through a
/// symlink has the real one too.
fn prompt_transcript_paths(session: &Session) -> Vec<String> {
    match &session.meta.prompt_transcript_path {
        Some(path) => vec![path.clone()],
        None => std::iter::once(session.dir.clone())
            .chain(std::fs::canonicalize(&session.dir).ok())
            .map(|d| d.join("transcript.json").to_string_lossy().into_owned())
            .collect(),
    }
}

/// Replaces `prompt.md` after announcing it in `meta.json`, so a crash in between is resolved
/// by [`Meta::settle_prompt`] on the next open. On success `meta` describes the new file and
/// is still to be saved by the caller.
fn write_prompt(
    prompt_path: &Path,
    prompt: &str,
    meta: &mut Meta,
    meta_path: &Path,
    pending: PendingPrompt,
) -> Result<(), AgentError> {
    meta.prompt_pending = Some(pending);
    write_meta(meta_path, meta)?;
    write_bytes_atomic(prompt_path, prompt.as_bytes())?;
    meta.settle_prompt(prompt.as_bytes());
    Ok(())
}

/// What [`plan_prompt_override`] found to do.
enum PromptPlan {
    /// The prompt says it already, and only the metadata has to.
    Record(PromptOverride),
    /// This is the new prompt.
    Replace(String, PendingPrompt),
}

/// Applies `change` to `prompt.md` and records it in `meta.json`. Does nothing when the file
/// already has it, so passing the same flags on every resume keeps the cached prefix.
fn apply_prompt_override(
    session: &mut Session,
    cfg: &Config,
    interactive: bool,
    change: PromptOverride,
) -> Result<(), AgentError> {
    let prompt_path = session.dir.join("prompt.md");
    let meta_path = session.meta_path();
    let current = std::fs::read_to_string(&prompt_path)?;
    let plan = plan_prompt_override(session, current, cfg, interactive, change);
    let meta = &mut session.meta;
    match plan {
        None => return Ok(()),
        Some(PromptPlan::Record(change)) => record_override(meta, change),
        Some(PromptPlan::Replace(prompt, pending)) => {
            write_prompt(&prompt_path, &prompt, meta, &meta_path, pending)?;
        }
    }
    write_meta(&meta_path, meta)?;
    session.cache_key = CacheKey(session.meta.cache_key.clone());
    Ok(())
}

/// [`apply_prompt_override`] for a session that is not on disk yet. `files` and the metadata get
/// what the files would have.
fn override_new_prompt(
    session: &mut Session,
    files: &mut NewFiles,
    cfg: &Config,
    interactive: bool,
    change: PromptOverride,
) {
    let plan = plan_prompt_override(session, files.prompt.clone(), cfg, interactive, change);
    let meta = &mut session.meta;
    match plan {
        None => {}
        Some(PromptPlan::Record(change)) => record_override(meta, change),
        Some(PromptPlan::Replace(prompt, pending)) => {
            meta.prompt_pending = Some(pending);
            meta.settle_prompt(prompt.as_bytes());
            files.prompt = prompt;
        }
    }
    session.cache_key = CacheKey(session.meta.cache_key.clone());
}

/// Records `change` for a prompt of the caller that says it already. Without a hash it stays the
/// caller's.
fn record_override(meta: &mut Meta, change: PromptOverride) {
    meta.prompt_override = Some(change);
    meta.prompt_sha = None;
}

/// How to apply `change` to the prompt `current` of `session`. `None` if there is nothing to do.
///
/// `prompt_sha` tells a prompt written here from one the caller wrote (a container's own, or a
/// new one put there since). Text is appended to the caller's prompt as it is; only text
/// appended here is ever taken out again.
fn plan_prompt_override(
    session: &Session,
    current: String,
    cfg: &Config,
    interactive: bool,
    change: PromptOverride,
) -> Option<PromptPlan> {
    let meta = &session.meta;
    // Not a comparison with a fresh render: the notes in it depend on how the session is
    // opened, and a plain resume must not renew the cache key.
    let ours = meta.prompt_sha.as_deref() == Some(sha256_hex(current.as_bytes()).as_str());
    let recorded = meta.prompt_override.as_ref();
    if ours && recorded == Some(&change) {
        return None;
    }
    let mut transcript_path = meta.prompt_transcript_path.clone();
    let prompt = match (&change, recorded) {
        (PromptOverride::Append(text), _) if !ours && strip_appended(&current, text).is_some() => {
            return (recorded != Some(&change)).then_some(PromptPlan::Record(change));
        }
        (PromptOverride::Append(text), Some(PromptOverride::Append(old))) if ours => {
            let kept = strip_appended(&current, old).unwrap_or(&current);
            append_to_prompt(kept.to_string(), text)
        }
        (PromptOverride::Append(text), recorded)
            if !ours || !matches!(recorded, Some(PromptOverride::Replace(_))) =>
        {
            append_to_prompt(current, text)
        }
        _ => {
            let path_str = session
                .dir
                .join("transcript.json")
                .to_string_lossy()
                .into_owned();
            let rendered =
                render_overridden_prompt(cfg, cfg.provider, Some(&change), &path_str, interactive);
            transcript_path = Some(path_str);
            rendered
        }
    };
    let pending = PendingPrompt {
        change: Some(change),
        sha: sha256_hex(prompt.as_bytes()),
        no_tools: cfg.no_tools,
        transcript_path,
        // A new prompt shares no prefix with what the old key (perhaps a fork's parent)
        // routes to.
        cache_key: generate_cache_key().as_str().to_string(),
    };
    Some(PromptPlan::Replace(prompt, pending))
}

/// User messages waiting for the loop, shared with whoever adds them while
/// [`Agent::run_turn`] borrows the agent. Clones refer to the same queue.
#[derive(Clone, Default)]
pub struct MessageQueue(Arc<std::sync::Mutex<VecDeque<UserMessage>>>);

impl MessageQueue {
    fn lock(&self) -> std::sync::MutexGuard<'_, VecDeque<UserMessage>> {
        self.0
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
    }

    /// Adds a message. The running turn sends it with its next model call. If the turn ends
    /// without another call, the message stays here for the next one.
    ///
    /// Images should have been through [`ImageReader::store`] first.
    pub fn push(&self, message: impl Into<UserMessage>) {
        self.lock().push_back(message.into());
    }

    pub fn is_empty(&self) -> bool {
        self.lock().is_empty()
    }

    /// How many messages wait.
    pub fn len(&self) -> usize {
        self.lock().len()
    }

    fn pop(&self) -> Option<UserMessage> {
        self.lock().pop_front()
    }
}

/// The end of the note about an edit of `transcript.json` that is still in the file.
const PREVIOUS_STAYS: &str = "; the previous transcript stays in effect.";

/// What [`Agent::load_edit`] found in `transcript.json`.
#[derive(Debug, PartialEq, Eq)]
pub(crate) enum EditSeen {
    /// Also if only the formatting changed.
    Unchanged,
    Adopted {
        items_before: usize,
        items_after: usize,
    },
    /// This is why. The file stays as it is, and the previous history stays in effect.
    Unusable(String),
    /// An unusable edit was undone, and [`Agent::adopt_user_edit`] saved what came after it.
    #[cfg(feature = "cli")]
    Repaired,
    /// The file was gone, and [`Agent::adopt_user_edit`] wrote it again.
    #[cfg(feature = "cli")]
    Restored,
    /// It was in the format of an earlier provider and is in a file of its own now, which an event
    /// reports.
    SetAside,
}

/// The answer to [`Agent::request_aside`].
pub(crate) struct Aside {
    pub model: String,
    pub usage: Usage,
    pub latency_s: f64,
    pub text: String,
    pub cut_off: bool,
    pub refused: bool,
    /// `None` if it is unknown.
    pub cost_usd: Option<f64>,
}

/// One session driven by the agent loop. Holds `SessionLock` for its lifetime.
pub struct Agent {
    session: Session,
    cfg: Config,
    home: PathBuf,
    /// See [`AgentBuilder::user_home`].
    user_home: Option<PathBuf>,
    /// See [`Agent::git_root`].
    #[cfg(feature = "cli")]
    git_root: std::sync::OnceLock<crate::session::GitRoot>,
    provider: AnyProvider,
    store: TranscriptStore,
    system_prompt: String,
    tools: Vec<Value>,
    trace: Option<CallTrace>,
    journal: Journal,
    cancel: CancellationToken,
    /// Harness notes waiting to join the transcript as a user message.
    notes: Vec<String>,
    warnings: Vec<String>,
    /// User messages submitted while a turn runs.
    queued: MessageQueue,
    /// [`Agent::save_queued_messages`] moved messages into the transcript but could not save it.
    unsaved_messages: bool,
    observer: Option<Arc<dyn Fn(StreamEvent) + Send + Sync>>,
    events: Option<EventSink>,
    confirm_events: Option<ConfirmEvents>,
    context_skipped: Option<ContextSkipped>,
    model_calls: Option<ModelCalls>,
    counted: Option<Counted>,
    /// Set-aside edits that were reported, but not confirmed to be delivered.
    edits_told: Vec<PathBuf>,
    /// See [`Agent::hold_edit_reports`].
    hold_edit_reports: bool,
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
    /// Recovery retries in this turn, at most [`MAX_INNER_ITERATIONS`].
    recoveries: u32,
    /// Automatic compaction ran in this turn, whatever came of it.
    compacted_this_turn: bool,
    /// The context size over which the limit may start another automatic compaction.
    compact_above: u64,
    /// What steps 5 and 6 stripped since the API last accepted a request. A rollback restores
    /// `last_good`, which still has it, so it is stripped again.
    stripped_images: bool,
    stripped_reasoning: bool,
    /// See [`AgentBuilder::undo_snapshots`].
    pub(crate) snapshots: Option<Snapshots>,
    login_shell: LoginShell,
    /// The signal [`Agent::handle_signals`] caught (`0` for none).
    signal: Arc<AtomicI32>,
    /// The task [`Agent::handle_signals`] started; it ends with the agent at the latest.
    signal_task: std::sync::Mutex<Option<SignalWatcher>>,
    /// What to write for a new session that is not on disk yet.
    unsaved: Option<Box<NewFiles>>,
    /// `None` only while `unsaved` is set.
    ///
    /// Last, because fields are dropped in order: whoever gets this lock next must find the lock
    /// of `trace` free, or it runs without a trace.
    _lock: Option<SessionLock>,
}

impl Drop for Agent {
    fn drop(&mut self) {
        #[cfg(feature = "cli")]
        if let Some(root) = self.git_root.get() {
            root.stop();
        }
        self.stop_handling_signals();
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

    /// The session. In the interactive CLI, a new one may not be on disk yet.
    pub fn session(&self) -> &Session {
        &self.session
    }

    /// Writes a new session to disk that is not there yet. Whatever stores something in the
    /// session, or gives its path to a program, needs this first; [`Agent::start`] does it.
    /// Everything is there and synced when this returns.
    ///
    /// The session gets another id and directory if something else has taken the directory. After an
    /// error it is still not on disk, and this can be called again.
    pub(crate) fn save_new_session(&mut self) -> Result<(), AgentError> {
        let Some(files) = &mut self.unsaved else {
            return Ok(());
        };
        self._lock = Some(self.session.save_draft(files)?);
        self.system_prompt.clone_from(&files.prompt);
        self.unsaved = None;
        self.store = TranscriptStore::new(&self.session.dir);
        (self.trace, self.journal) = open_logs(&self.home, &self.session);
        Ok(())
    }

    /// Starts to take the snapshot of the login shell that commands run with, in the background.
    /// Otherwise the first command does that, and waits for it.
    pub fn preload_shell(&self) {
        if !self.cfg.no_tools {
            self.login_shell.start(&self.cfg, &self.session.dir);
        }
    }

    #[cfg(feature = "cli")]
    pub(crate) fn login_shell(&self) -> &LoginShell {
        &self.login_shell
    }

    /// Logs why commands do not run with a snapshot of the login shell, and returns it, once.
    pub(crate) fn report_shell_problem(&mut self) -> Option<String> {
        let problem = self.login_shell.take_problem()?;
        self.journal("shell_snapshot_failed", json!({"error": problem}));
        Some(problem)
    }

    /// The `config.json` that a session not yet on disk will have, or `None` if it is there.
    pub(crate) fn unsaved_config(&self) -> Option<&Value> {
        self.unsaved.as_ref().map(|files| &files.config)
    }

    pub fn meta(&self) -> &Meta {
        &self.session.meta
    }

    pub fn config(&self) -> &Config {
        &self.cfg
    }

    /// What [`Self::cache_state`] goes by.
    #[cfg(feature = "cli")]
    pub(crate) fn cache_clock(&self) -> CacheClock {
        self.session
            .meta
            .cache_clock(&self.cfg, &self.system_prompt)
    }

    /// Calls what [`AgentBuilder::on_counted`] set.
    pub(crate) fn report_counted(&self) {
        if let Some(f) = &self.counted {
            f(self);
        }
    }

    /// The state of the prompt cache for a request sent at `now` (Unix seconds).
    pub fn cache_state(&self, now: f64) -> CacheState {
        self.session
            .meta
            .cache_state(&self.cfg, &self.system_prompt, now)
    }

    /// The warnings of [`Config::load`], if [`AgentBuilder::build`] loaded the configuration. Worth
    /// a look before the first turn, which is when the first request is sent: after a provider
    /// switch, an API key could go to an address that was configured for the old provider.
    pub fn warnings(&self) -> &[String] {
        &self.warnings
    }

    pub(crate) fn home(&self) -> &Path {
        &self.home
    }

    pub(crate) fn user_home(&self) -> Option<&Path> {
        self.user_home.as_deref()
    }

    pub(crate) fn is_interactive(&self) -> bool {
        self.interactive
    }

    /// The estimated size of the history, in tokens.
    pub(crate) fn context_tokens(&self) -> u64 {
        let meta = &self.session.meta;
        // After an edit made while the session was closed, the last call says nothing.
        match self.store.context_est {
            Some(tokens) => tokens,
            None if meta.transcript_edit_pending => self.store.estimate_tokens(),
            None => meta.last_context_tokens,
        }
    }

    /// The estimated size of the next request, in tokens. Unlike [`Self::context_tokens`], with
    /// what was added since the last one.
    pub(crate) fn projected_tokens(&self) -> u64 {
        let now = self.store.estimate_tokens();
        let meta = &self.session.meta;
        let measured = (meta.last_context_estimate > 0)
            .then_some((meta.last_context_tokens, meta.last_context_estimate));
        match measured {
            // What the estimate leaves out, such as the prompt, does not grow with the history.
            Some((tokens, then)) if now >= then => tokens + (now - then),
            Some((tokens, then)) => {
                let fixed = fixed_part(self.fixed_tokens(), tokens);
                fixed + (u128::from(tokens - fixed) * u128::from(now) / u128::from(then)) as u64
            }
            None => self.context_tokens().max(now + self.fixed_tokens()),
        }
    }

    /// The estimated size of the prompt and the tools.
    pub(crate) fn fixed_tokens(&self) -> u64 {
        let tools: usize = self.tools.iter().map(|t| t.to_string().len()).sum();
        (self.system_prompt.len() + tools) as u64 / CHARS_PER_TOKEN
    }

    /// The estimated size of the history alone.
    pub(crate) fn store_tokens(&self) -> u64 {
        self.store.estimate_tokens()
    }

    pub(crate) fn system_prompt(&self) -> &str {
        &self.system_prompt
    }

    /// The estimated size of the first request of a new session with this configuration, in
    /// tokens. `section` is added to its context block.
    pub(crate) fn startup_tokens(&self, section: &str) -> u64 {
        let context = self.generated_context();
        let tools: usize = self.tools.iter().map(|t| t.to_string().len()).sum();
        (self.system_prompt.len() + tools + context.len() + section.len()) as u64 / CHARS_PER_TOKEN
    }

    pub(crate) fn journal(&mut self, kind: &str, fields: Value) {
        self.journal.emit(self.session.meta.turn, kind, fields);
    }

    /// Where the journal is, if anything is written to it.
    pub(crate) fn journal_path(&self) -> Option<&Path> {
        self.journal.is_on().then(|| self.journal.path())
    }

    /// Takes over what a chain has cost from `last`, the end of the chain this session is part
    /// of, and saves that. `last` already counts this session, whose own cost did not change
    /// since it was continued, so doing it twice changes nothing.
    pub(crate) fn take_chain_cost(&mut self, last: &Meta) -> Result<(), AgentError> {
        let meta = &mut self.session.meta;
        meta.prior_cost_usd = meta
            .prior_cost_usd
            .max(last.chain_cost_usd() - meta.cost_usd);
        meta.prior_cost_known &= last.chain_cost_known();
        self.store
            .persist_meta(&self.session.meta, &self.session.meta_path())?;
        Ok(())
    }

    /// Forgets the reported edits that were set aside, if the events that report them have been
    /// delivered by now. For a listener that held events back.
    pub fn confirm_edits_set_aside(&mut self) {
        if !self.edits_told.is_empty()
            && self.confirm_events.as_ref().is_none_or(|f| f())
            && mark_edits_reported(&self.session.state_dir()).is_ok()
        {
            self.edits_told.clear();
        }
    }

    fn generated_context(&self) -> String {
        build_context_block_in(
            &self.cfg.workdir,
            self.user_home(),
            &self.home,
            trusted_root(&self.cfg).as_deref(),
            &self.cfg,
        )
    }

    fn report_skipped_context(&self) {
        if let Some(report) = &self.context_skipped
            && trust_decision(&self.cfg.projects, &self.cfg.workdir).is_none()
            && let Some(skipped) =
                skipped_context(&self.cfg.workdir, self.user_home(), &self.home, &self.cfg)
        {
            report(&skipped);
        }
    }

    /// The `<context>` block of the first message, with the `<prior_session>` section
    /// of a session that continues another.
    fn context_block(&self) -> Result<String, AgentError> {
        let context = self.generated_context();
        // Not at the end, where `without_tool_hints` looks for the sections it removes.
        const ENVIRONMENT_END: &str = "\n</environment>";
        Ok(
            match read_optional_file(&self.session.prior_session_path())? {
                Some(section) => context.replacen(
                    ENVIRONMENT_END,
                    &format!("{ENVIRONMENT_END}\n\n{section}"),
                    1,
                ),
                None => context,
            },
        )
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
    /// it over `last_good` at once, installs `provider`, and queues a note for the model. Runs
    /// [`Agent::start`] first if the API changes: before it, the history is only on disk.
    ///
    /// An edit of `transcript.json` that no API has accepted yet, made before or after `start`,
    /// is converted too and becomes `last_good`. It cannot be rolled back if the new API
    /// rejects it.
    ///
    /// The new provider is recorded in the session, and later opens use it. The configuration
    /// is not ([`Agent::switch`] does that): a model, an API base or a key variable that only
    /// fits the new provider has to be passed again. Otherwise the new provider's key goes to
    /// the configured `api_base`, and configured `request_extra` and `extra_headers` go to the
    /// new provider. See
    /// [`Agent::warnings`].
    ///
    /// Fails if the file was edited after `start` and cannot be parsed: the edit stays on disk,
    /// and the session keeps its history and provider. The model is told about the edit in the
    /// next turn. Fix the file and call this again. A missing file is written anew.
    ///
    /// Also fails if another program edits the file during the switch, before the converted
    /// history replaces it. The edit then stays, or is saved as `.state/switch_edit.<hash>.json`
    /// and reported as an [`AgentEvent::Recovery`].
    pub fn switch_api(
        &mut self,
        dst: ProviderKind,
        provider: AnyProvider,
    ) -> Result<(), AgentError> {
        if provider.kind() != dst {
            return Err(AgentError::Usage(format!(
                "cannot switch to {} with a provider object for {}",
                dst.name(),
                provider.kind().name()
            )));
        }
        if self.cfg.provider == dst {
            self.provider = provider;
            return Ok(());
        }
        let mut cfg = self.cfg.clone();
        cfg.provider = dst;
        let mut settings = self.session.meta.provider_settings.clone();
        // Of an earlier switch to `dst`: they are not in use now.
        settings.remove(&dst);
        self.change_api(cfg, provider, settings)
    }

    /// The part of [`Agent::switch_api`] that changes the session: converts the history for
    /// `cfg.provider`, another provider than the current one, records `settings`, and installs
    /// `cfg` and `provider`.
    fn change_api(
        &mut self,
        cfg: Config,
        provider: AnyProvider,
        settings: BTreeMap<ProviderKind, ProviderSettings>,
    ) -> Result<(), AgentError> {
        let (src, dst) = (self.cfg.provider, cfg.provider);
        // Recovery reads the history, and repairs it in the format of the old provider.
        self.start()?;
        // `start` does nothing on an agent that already started. A missing file has no edit
        // to adopt, and the note that it cannot be used would be wrong: the switch writes it.
        if self.session.transcript_path().try_exists()? {
            self.sync_transcript("between turns")?;
        }
        // Asks the file, since only the first sync that finds a malformed edit reports it.
        if let Some(error) = self.store.parse_error_on_disk(&self.session.meta)? {
            return Err(AgentError::Usage(format!(
                "cannot switch the API: {} was edited but cannot be used ({error}); fix it \
                 and try again",
                self.session.transcript_path().display()
            )));
        }
        // Everything fallible runs before any in-memory state moves. The store changes the
        // files as one step: it undoes all of them, `prompt.md` included, if it fails.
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
        // A prompt the user wrote or changed stays. The generated ones differ by provider.
        let kept = match std::fs::read_to_string(self.session.dir.join("prompt.md")) {
            Ok(prompt) => {
                let paths = prompt_transcript_paths(&self.session);
                (!is_generated_prompt(&prompt, &self.cfg, &self.session.meta, &paths))
                    .then_some(prompt)
            }
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => None,
            Err(e) => return Err(e.into()),
        };
        let is_kept = kept.is_some();
        let prompt = kept.unwrap_or_else(|| {
            render_overridden_prompt(
                &cfg,
                dst,
                self.session.meta.prompt_override.as_ref(),
                &path_str,
                self.interactive,
            )
        });
        let meta_path = self.session.meta_path();
        let meta = &mut self.session.meta;
        let pending = PendingPrompt {
            change: meta.prompt_override.clone(),
            sha: sha256_hex(prompt.as_bytes()),
            no_tools: cfg.no_tools,
            transcript_path: Some(path_str),
            cache_key: meta.cache_key.clone(),
        };
        let switched = self.store.switch_api_and_prompt(
            src,
            dst,
            (!is_kept).then_some((prompt.as_str(), pending)),
            settings,
            meta,
            &meta_path,
        );
        // Undoing this switch, or an earlier one first, may have moved an edit out of
        // `transcript.json`.
        self.report_edits_set_aside();
        switched?;
        self.cfg = cfg;
        self.system_prompt = prompt;
        let mut note = "[harness] the API changed, so the transcript was converted to the new \
                        format (reasoning was dropped and tool call ids may have been renamed)."
            .to_string();
        if is_kept && !self.cfg.no_tools {
            // The prompt may still describe the format of the old one.
            note.push_str(" To view an image now, add this item to it: ");
            note.push_str(dst.image_part_hint());
        }
        self.notes.push(note);
        // `last_good` is now the converted live transcript, with the strips in it.
        self.stripped_images = false;
        self.stripped_reasoning = false;
        self.session.meta.last_context_estimate = 0;
        self.provider = provider;
        Ok(())
    }

    /// Queues a user message; the next iteration of the loop appends it.
    pub fn queue_user_message(&mut self, message: impl Into<UserMessage>) {
        self.queued.push(message);
    }

    /// Reads images to attach to a [`UserMessage`], checked as the session's provider needs it.
    pub fn image_reader(&self) -> ImageReader {
        ImageReader {
            workdir: self.cfg.workdir.clone(),
            images_dir: self.store.images_dir.clone(),
            max_bytes: self.cfg.max_image_bytes(),
            max_side: max_side(self.cfg.provider),
        }
    }

    /// The queue behind [`Agent::queue_user_message`], for adding messages during a turn.
    pub fn message_queue(&self) -> MessageQueue {
        self.queued.clone()
    }

    /// Moves queued messages into the transcript and saves it, without calling the model. For
    /// a turn that stopped before it reached them: the next turn answers them. What could not be
    /// saved before is saved, too, also if no message is queued.
    ///
    /// After an error all this is kept in memory only, and calling this again tries again. That
    /// includes a `transcript.json` with an unusable edit, which is never overwritten.
    pub fn save_queued_messages(&mut self) -> Result<(), AgentError> {
        if self.queued.is_empty() && !self.unsaved_messages && !self.has_unsaved_history() {
            return Ok(());
        }
        self.start()?;
        self.sync_transcript("between turns")?;
        // `commit` would save only `meta.json` and report success.
        if self.holding_unreadable_edit() {
            return Err(AgentError::Other(UNREADABLE_EDIT.to_string()));
        }
        self.unsaved_messages = true;
        let lost = self.drain_queue();
        let saved = self.commit(false);
        self.report_lost_images(lost);
        saved?;
        self.unsaved_messages = false;
        Ok(())
    }

    /// Whether the files lack something of the history, because a save failed or because
    /// `transcript.json` holds an edit that cannot be read.
    fn has_unsaved_history(&self) -> bool {
        self.started && !self.store.is_saved(&self.session.meta)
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
    /// After an error the message is not part of the session.
    pub fn submit_user_message(&mut self, text: &str) -> Result<(), AgentError> {
        self.submit_message(text.into())
    }

    /// [`Agent::submit_user_message`] for a message that can have images.
    pub fn submit_message(&mut self, message: UserMessage) -> Result<(), AgentError> {
        if message.is_empty() {
            return Err(AgentError::Usage("the message is empty".to_string()));
        }
        self.start()?;
        self.sync_transcript("between turns")?;
        // Now, while the caller can still be told.
        let stored = self.image_reader().store(&message);
        stored.map_err(|e| AgentError::Other(e.to_string()))?;
        if self.store.items.is_empty() {
            let context = self.context_block()?;
            let (item, _) = self.message_item(Some(&context), &message);
            self.push_item(item);
            if let Err(e) = self.commit(false) {
                // Take the message back, so the caller can submit it again. Also from the
                // file, in case only `meta.json` could not be saved.
                self.store
                    .rewrite_items(&mut self.session.meta, |items| items.clear());
                let _ = self.commit(false);
                return Err(e);
            }
            let turn = self.session.meta.turn;
            self.journal.emit(
                turn,
                "user",
                json!({
                    "text": message.text,
                    "images": message.images.len(),
                    "queued": false,
                    "context_only": false,
                }),
            );
        } else {
            self.leave_chain()?;
            self.queue_user_message(message);
        }
        Ok(())
    }

    /// The transcript item for `message`, with its images stored in the session, and what to tell
    /// the user about each that could not be stored. The model is told in place of the image.
    fn message_item(&self, context: Option<&str>, message: &UserMessage) -> (Value, Vec<String>) {
        // Providers reject empty text, which a message with an image can have.
        let text = Some(message.text.as_str())
            .filter(|t| message.images.is_empty() || !t.trim().is_empty());
        let parts: Vec<&str> = context.into_iter().chain(text).collect();
        let mut images = Vec::new();
        let mut lost = Vec::new();
        let reader = self.image_reader();
        for image in &message.images {
            let stored = reader.store_image(image);
            if let Err(e) = &stored {
                lost.push(format!(
                    "{} is not sent with the message: {e}",
                    image.path()
                ));
            }
            images.push(attachment_block(image.path(), stored));
        }
        (self.provider.user_message_with_images(&parts, images), lost)
    }

    /// Adopts a turn another process committed to this session directory. Holds
    /// `SessionLock` (this agent owns it) while `Session::sync` reads `meta.json` and
    /// `transcript.json`, then reloads the transcript, so the other process's turn is
    /// never logged as a manual edit. What this agent could not save follows it. Returns whether
    /// anything was reloaded.
    pub fn sync_with_disk(&mut self) -> Result<bool, AgentError> {
        if self.unsaved.is_some() {
            return Ok(false);
        }
        self.start()?;
        self.store.undo_unfinished_switch()?;
        self.report_edits_set_aside();
        let store = &self.store;
        let ours = self.session.meta.clone();
        // `start` has saved a new session, so there is a lock. `Ok(false)` would hide the turn of
        // another process if that ever changes.
        let Some(lock) = &self._lock else {
            let error = std::io::Error::other("the session is not locked");
            return Err(SessionError::Io(error).into());
        };
        let synced = (self.session).sync_unless(lock, |save| store.is_own_save(save));
        // It undoes a switch that another process left behind.
        self.report_edits_set_aside();
        if !synced? {
            return Ok(false);
        }
        match self.store.adopt_disk_transcript() {
            Ok(old) => self.keep_unsaved(&old.saved, old.unsaved),
            Err(e) => {
                // It is still the turn of another process when this is tried again.
                self.session.meta = ours;
                return Err(e.into());
            }
        }
        Ok(true)
    }

    /// Adds `unsaved`, which this process could not save, to the history that another one saved
    /// meanwhile. That one began with `saved`, and may have added a batch that it found in
    /// `inflight.json`, with results of its own. This is left out. Nothing else is, even if the
    /// other process has an equal item: it can have been said twice.
    ///
    /// A call is the same one if it has the same id, name, and arguments: some servers use an id
    /// again in each reply. Its results go with it, and so do the text and the reasoning of the
    /// reply if the other process has them. A message with several calls keeps only the others:
    /// its text is taken to be where the known one is.
    fn keep_unsaved(&mut self, saved: &[Value], unsaved: Vec<Value>) {
        if unsaved.is_empty() {
            return;
        }
        // An equal item in `saved` is another one, for example a call with an id that was used
        // again.
        let mut old = BTreeMap::new();
        for item in saved {
            *old.entry(item.to_string()).or_default() += 1;
        }
        let mut calls = BTreeMap::new();
        let mut closed = HashSet::new();
        let mut added = BTreeMap::new();
        for item in &self.store.items {
            let text = item.to_string();
            if take_one(&mut old, &text) {
                continue;
            }
            for call in call_keys(item) {
                *calls.entry(call).or_default() += 1;
            }
            closed.extend(result_ids(item).into_iter().map(str::to_string));
            *added.entry(text).or_default() += 1;
        }
        // The ids of the unsaved calls so far, and whether the last call with each was kept.
        let mut kept_calls: BTreeMap<String, bool> = BTreeMap::new();
        for reply in unsaved.chunk_by(|a, b| is_output(a) && is_output(b)) {
            let known: Vec<HashSet<String>> = reply
                .iter()
                .map(|item| {
                    let mut own_calls = call_keys(item);
                    own_calls.retain(|call| take_one(&mut calls, call));
                    own_calls.into_iter().map(|(id, _)| id).collect()
                })
                .collect();
            let recovered = known.iter().any(|ids| !ids.is_empty());
            for (item, known) in reply.iter().zip(&known) {
                let own_calls = calls_of(item);
                let kept = if !own_calls.is_empty() {
                    let ids = own_calls.iter().map(|(id, _)| *id);
                    kept_calls.extend(ids.map(|id| (id.to_string(), !known.contains(id))));
                    if own_calls.iter().all(|(id, _)| known.contains(*id)) {
                        None
                    } else {
                        strip_known_tool_uses(item, &own_calls, known)
                    }
                } else if is_output(item) {
                    let known = recovered && take_one(&mut added, &item.to_string());
                    (!known).then(|| item.clone())
                } else {
                    // A result whose call was saved is needed unless the other process closed that
                    // call.
                    let keep = |id: &str| *kept_calls.get(id).unwrap_or(&!closed.contains(id));
                    without_results(item, keep)
                };
                self.store.items.extend(kept);
            }
        }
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
        // This may have finished the undo of a switch, and be the last call.
        self.report_edits_set_aside();
        Ok(())
    }

    /// [`Agent::switch`] with nothing but a provider and a model. `None` keeps a setting.
    pub fn switch_model(
        &mut self,
        provider: Option<ProviderKind>,
        model: Option<String>,
    ) -> Result<(), AgentError> {
        self.switch(ModelSwitch {
            provider,
            model,
            ..ModelSwitch::default()
        })
    }

    /// Switches the model, and the provider if `to` names another one, for the next turn.
    ///
    /// With the provider unchanged the history stays as it is, and the session does not record
    /// the change. Another provider converts the history as [`Agent::switch_api`] does, and the
    /// session records it with its settings, so that it can be reopened.
    ///
    /// Another provider gets none of the settings in [`ProviderSettings`]: it starts with those
    /// it had when the session last used it, else with its defaults, its own address and key
    /// variable included, and then with what `to` says. Custom headers can hold a key as well,
    /// so with any of them set this fails with [`AgentError::HeadersNotConfirmed`] unless
    /// [`ModelSwitch::send_headers`] is set.
    ///
    /// The configuration, the headers, and the API key are checked before anything changes. On an
    /// error the provider, the model, and the history stay in effect.
    pub fn switch(&mut self, to: ModelSwitch) -> Result<(), AgentError> {
        let src = self.cfg.provider;
        let dst = to.provider.unwrap_or(src);
        if to.model.as_ref().is_some_and(|m| m.trim().is_empty()) {
            return Err(AgentError::Usage("the model is empty".to_string()));
        }
        if dst == src && (to.api_base.is_some() || to.api_key_env.is_some() || to.no_key) {
            return Err(AgentError::Usage(format!(
                "the API base and the key can only be set when changing the provider, which is \
                 {} already",
                src.name()
            )));
        }
        if to.no_key && to.api_key_env.is_some() {
            return Err(AgentError::Usage(
                "a key variable and no key cannot both be given".to_string(),
            ));
        }
        let mut cfg = self.cfg.clone();
        if dst != src {
            // Those the session already sent to `dst`, with these values, need no confirmation.
            let known = self.session.meta.provider_settings.get(&dst);
            let all_known = cfg.extra_headers.iter().all(|(name, value)| {
                known.is_some_and(|known| known.headers.contains(name, value))
            });
            if !all_known && !to.send_headers {
                let names: Vec<&str> = cfg.extra_headers.keys().map(String::as_str).collect();
                return Err(AgentError::HeadersNotConfirmed {
                    names: names.join(", "),
                    to: dst.name(),
                });
            }
            self.settings_for(dst, &to)?.apply_to(&mut cfg);
            cfg.provider = dst;
            cfg.enforce_no_tools();
        }
        if let Some(model) = to.model {
            cfg.model = Some(model);
        }
        if let Some(effort) = to.effort {
            cfg.reasoning_effort = effort;
        }
        cfg.validate()?;
        // Also covers `ANTHROPIC_CUSTOM_HEADERS`, which `validate` does not read.
        custom_headers(&cfg, dst)?;
        let provider = build_provider(&cfg, &self.home)?;
        if dst != src {
            let mut settings = self.session.meta.provider_settings.clone();
            let mut left = ProviderSettings::of(&self.cfg);
            if let Some(known) = settings.get(&src) {
                // A header added since may only have been warned about.
                left.headers.clone_from(&known.headers);
            }
            settings.insert(src, left);
            settings.insert(dst, ProviderSettings::of(&cfg));
            return self.change_api(cfg, provider, settings);
        }
        self.provider = provider;
        self.cfg = cfg;
        // Another model does not share the cache of this one.
        self.session.meta.prefix_changed = true;
        Ok(())
    }

    /// The settings `dst` starts with, with the address and key `to` names.
    fn settings_for(
        &self,
        dst: ProviderKind,
        to: &ModelSwitch,
    ) -> Result<ProviderSettings, AgentError> {
        let known = self.session.meta.provider_settings.get(&dst).cloned();
        let mut settings = known.unwrap_or_else(|| ProviderSettings::fresh(&self.cfg, dst));
        // The effort in use stays. The recorded one is for reopening the session.
        settings.reasoning_effort = None;
        if let Some(base) = &to.api_base {
            // Not echoed: it can hold a password.
            let url = reqwest::Url::parse(base)
                .ok()
                .filter(|u| u.has_host() && matches!(u.scheme(), "http" | "https"))
                .ok_or_else(|| {
                    AgentError::Usage("the API base is not an http or https URL".to_string())
                })?;
            // The path of the endpoint is appended to the text.
            if url.query().is_some() || url.fragment().is_some() {
                return Err(AgentError::Usage(
                    "the API base must not have a query or a fragment".to_string(),
                ));
            }
            // It is saved in `meta.json`, which the model can read.
            if !url.username().is_empty() || url.password().is_some() {
                return Err(AgentError::Usage(
                    "the API base must not hold a user or password; name the variable with \
                     the key in --api-key-env instead"
                        .to_string(),
                ));
            }
            settings.api_base = Some(base.clone());
            // A key named for another address is not for this one.
            settings.api_key_env = None;
            if settings.auth == GOOGLE_ADC {
                // Only for Vertex AI.
                settings.auth = "api_key".to_string();
            }
            // Nor is the provider's usual key, unless the user says so.
            let usual = base.trim_end_matches('/') == dst.default_api_base();
            if !usual && !to.no_key && to.api_key_env.is_none() {
                return Err(AgentError::Usage(format!(
                    "{} is not the usual address of {}, so its usual key is not sent there \
                     unasked: name the variable with the key for it in --api-key-env (also \
                     {} for the usual one), or add --no-key",
                    redact_url(base),
                    dst.name(),
                    dst.default_api_key_env()
                )));
            }
        }
        if to.no_key {
            settings.api_key_env = None;
            settings.auth = "none".to_string();
        }
        if let Some(var) = &to.api_key_env {
            settings.api_key_env = Some(var.clone());
            settings.auth = "api_key".to_string();
        }
        Ok(settings)
    }

    // ----- start -----

    /// Crash recovery (`StartResume`). Idempotent.
    ///
    /// `TranscriptStore::recover_on_start` classifies and saves the files (falling back to
    /// `last_good` and clearing a pending rollback state). The items of `inflight.json`, the
    /// tool calls of a batch the previous process started, are merged into the transcript
    /// and the pending tail so `repair_tool_pairs` can answer them (except a batch whose
    /// results `last_good` holds, see [`Self::batch_finished`]),
    /// then one `commit(false)` saves the repairs and the harness note and removes
    /// `inflight.json`. The tail keeps the calls and the note until a request is accepted, also
    /// when no edit is pending: `last_good` lacks them, so the rollback of an edit made before
    /// then would lose them.
    pub fn start(&mut self) -> Result<(), AgentError> {
        if self.started {
            return Ok(());
        }
        self.save_new_session()?;
        let meta_path = self.session.meta_path();
        let max_image_bytes = self.cfg.max_image_bytes();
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
        );
        // Before a failure of the recovery ends this: a saved edit may be all that is left of
        // the history then.
        self.report_edits_set_aside();
        let recovered = recovered?;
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

        // Only an earlier attempt of this agent, whose save failed after it replaced
        // `transcript.json`, leaves a tail here. The file then holds the calls and their note.
        let already_merged = !self.store.pending_tail().is_empty();
        let mut changed = false;
        let mut note = None;
        if self.batch_finished(&recovered.interrupted)? {
            // Nothing is lost. If an edit removed only results, the repair below fills in that
            // the calls were interrupted, so say that they were not. The note is in the tail too,
            // so it must stay true after a rollback restores the results.
            let open = self.provider.open_calls(&self.store.items);
            let commands: Vec<String> = recovered
                .interrupted
                .iter()
                .flat_map(calls_of)
                .filter(|(id, _)| open.iter().any(|o| o == id))
                .map(|(_, described)| described)
                .collect();
            if !commands.is_empty() {
                note = Some((
                    "finished_tool_calls",
                    format!(
                        "[harness] these tool calls finished before the agent process stopped; if their results are missing above, an edit of transcript.json removed them: {}",
                        commands.join("; ")
                    ),
                ));
            }
        } else if !recovered.interrupted.is_empty() && !already_merged {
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
                            self.store.append_pending_tail(&restored);
                        }
                    }
                }
                note = Some((
                    "interrupted_tool_calls",
                    format!(
                        "[harness] the agent process stopped while these tool calls were running; they may have run, and their results are lost: {}",
                        commands.join("; ")
                    ),
                ));
                changed = true;
            }
        }
        if self.repair_tool_pairs() {
            changed = true;
        }
        if let Some((action, note)) = note {
            self.event(AgentEvent::Recovery {
                turn,
                action,
                message: note.clone(),
            });
            let item = self.provider.user_message(&[&note]);
            self.store.append_pending_tail(&item);
            changed = true;
        }
        if changed || !recovered.interrupted.is_empty() {
            self.commit(false)?;
        }
        let _ = std::fs::remove_file(&marker);
        self.started = true;
        Ok(())
    }

    /// Whether `last_good` holds the calls of `batch` (the items of `inflight.json`) with
    /// their results. Their turn's save wrote `last_good`, then died before it removed
    /// `inflight.json`, so they are ordinary history: nothing is lost, an edit may remove
    /// them, and a rollback restores them with their results. Such a save leaves the batch as
    /// the last calls of `last_good`, unchanged, so an earlier call that a server repeats, or
    /// one with the same id and other arguments, does not count; only an exact repeat of the
    /// last batch cannot be told apart.
    fn batch_finished(&self, batch: &[Value]) -> Result<bool, AgentError> {
        let calls: Vec<&Value> = batch.iter().flat_map(raw_calls_of).collect();
        if calls.is_empty() {
            return Ok(false);
        }
        let good = self.store.read_last_good()?.unwrap_or_default();
        let held: Vec<&Value> = good.iter().flat_map(raw_calls_of).collect();
        let open = self.provider.open_calls(&good);
        let answered = !batch
            .iter()
            .flat_map(calls_of)
            .any(|(id, _)| open.iter().any(|o| o == id));
        Ok(answered && held.ends_with(&calls))
    }

    /// Repairs open calls and saves if that changed anything.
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
        let provider = &self.provider;
        self.store.rewrite_items(&mut self.session.meta, |items| {
            *items = provider.pair_calls(items);
        });
        let turn = self.session.meta.turn;
        self.journal
            .emit(turn, "tool_result_repair", json!({"inserted": added}));
        true
    }

    // ----- headless -----

    /// Cancels the running turn on `SIGINT`, `SIGTERM`, or `SIGHUP`, so `run_headless` ends as
    /// `interrupted` with exit code 130, 143, or 129. `SIGHUP` is left alone when the process
    /// started with it ignored (`nohup`). Opt-in: installing process-wide handlers is
    /// the host's decision, so `run_headless` does not do it. Tokio keeps its handlers for
    /// the life of the process; the watcher of this agent ends only when the agent is dropped
    /// or [`Agent::stop_handling_signals`] is called, so a signal is never ignored while a run
    /// is being wrapped up. Call it again after [`Agent::rearm`] or on a reopened agent. A
    /// second `SIGINT` or `SIGTERM` after the first signal ends the process with
    /// `128 + signal`, unless it comes within 100 ms after a `SIGHUP`: then the two were
    /// probably sent together. A further `SIGHUP` never ends the process, because a closed
    /// terminal often sends it twice (from the shell and from the kernel); after a `SIGINT` it
    /// makes the exit code 129. Call inside the Tokio runtime.
    pub fn handle_signals(&self) -> Result<(), AgentError> {
        let task = watch_signals(self.cancel.clone(), self.signal.clone())?;
        if let Some(old) = self
            .signal_task
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .replace(task)
        {
            old.stop();
        }
        Ok(())
    }

    /// Ends the watcher [`Agent::handle_signals`] started; does nothing without one. Every live
    /// watcher sees every signal, so a host that keeps a finished agent calls this before it
    /// runs another: otherwise the signal meant to cancel the new run may be the second one
    /// for the old agent, and end the process. Once this returns, the old watcher takes no
    /// further signal and cannot end the process, whichever thread it runs on; a signal it had
    /// already taken may still cancel this agent, and only this one. The default action of
    /// `SIGINT`, `SIGTERM`, and `SIGHUP` does not come back: while no agent handles them, they
    /// are lost, not deferred, unless the host handles them itself. To keep that gap short,
    /// build the next agent first, then call this right before its [`Agent::handle_signals`].
    pub fn stop_handling_signals(&self) {
        if let Some(task) = self
            .signal_task
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .take()
        {
            task.stop();
        }
    }

    /// The signal that [`Agent::handle_signals`] caught. It decides the exit code, unless the run
    /// failed ([`SessionStatus::headless_exit_code`]).
    pub fn caught_signal(&self) -> Option<InterruptSignal> {
        match self.signal.load(Ordering::SeqCst) {
            libc::SIGTERM => Some(InterruptSignal::Term),
            libc::SIGINT => Some(InterruptSignal::Int),
            // Windows has no `SIGHUP`.
            #[cfg(unix)]
            libc::SIGHUP => Some(InterruptSignal::Hup),
            _ => None,
        }
    }

    /// Runs the whole session to a final status, as `barehand -p` does: resume, run the
    /// task, write `log/result.md`, and map the status to an exit code. After
    /// [`Agent::handle_signals`], `SIGINT`, `SIGTERM`, and `SIGHUP` cancel the turn, close
    /// open tool calls, and end the run as `interrupted`. One that comes later, while the final
    /// status is saved, only decides the exit code, unless the run failed.
    pub async fn run_headless(&mut self) -> Result<HeadlessOutcome, AgentError> {
        self.failure_recorded = false;
        self.result_error = None;
        let result = self.run_headless_inner().await;
        let outcome = match result {
            Ok(o) => o,
            Err(e) => self.record_crash(&e),
        };
        self.settle_signals().await;
        let exit_code = outcome.status.headless_exit_code(self.caught_signal());
        Ok(HeadlessOutcome {
            status: outcome.status,
            summary: outcome.text,
            exit_code,
            result_error: self.result_error.take(),
        })
    }

    /// Waits until the watcher of [`Agent::handle_signals`] has recorded every signal that has
    /// arrived, so that [`Agent::caught_signal`] is up to date. Returns at once if there is none
    /// to wait for. `run_headless` calls it after the final save.
    pub async fn settle_signals(&self) {
        let pending = self
            .signal_task
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .as_ref()
            .map(|watcher| watcher.pending.clone());
        let Some(pending) = pending else { return };
        let deadline = Instant::now() + SIGNAL_SETTLE_LIMIT;
        while pending.load(Ordering::SeqCst) != 0 && Instant::now() < deadline {
            tokio::time::sleep(Duration::from_millis(1)).await;
        }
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
            // Resuming with a new task: it follows the existing history. First what can refuse it.
            self.leave_chain()?;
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
            Some(task) => (task.clone(), self.context_block()?),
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
        // The context of a `task.md` run never has project instructions.
        if self.task.is_some() {
            self.report_skipped_context();
        }
        Ok((context, task))
    }

    /// Records the final status in `meta.json`, the journal, and `log/result.md`.
    fn finish(&mut self, outcome: &TurnOutcome) -> Result<(), AgentError> {
        if self.unsaved.is_some() {
            // Nothing has happened in it, and its directory may be another session's.
            return Ok(());
        }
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
            if !matches!(err, AgentError::Usage(_)) && self.unsaved.is_none() {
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
        let result = self.run_turn_inner(interactive).await;
        if let Err(err) = &result {
            self.note_failure(err);
        }
        self.finish_snapshot().await;
        result
    }

    async fn run_turn_inner(&mut self, interactive: bool) -> Result<TurnOutcome, AgentError> {
        self.start()?;
        // Also for a run without a new message, which spends too.
        self.leave_chain()?;
        // One whose caller did not wait for it.
        self.finish_undo().await;
        self.interactive = interactive;
        let start_turn = self.session.meta.turn;
        let mut incomplete_continuations = 0u32;
        let mut silence = Silence::new(Instant::now());
        self.session.meta.status = SessionStatus::Running;
        self.session.meta.finish_summary = None;
        let meta_path = self.session.meta_path();
        self.store.persist_meta(&self.session.meta, &meta_path)?;
        self.start_snapshot();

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
            let lost = self.drain_queue();
            let saved = self.repair_and_save();
            // After the save, which would overwrite an edit that an event handler makes.
            self.report_lost_images(lost);
            saved?;
            // The history can be edited and messages can come in during the wait, so this starts
            // anew after it.
            if !self.is_ready() {
                self.report_model_call(true);
                self.wait_until_ready().await;
                self.report_model_call(false);
                continue;
            }

            // Step 3: one increment per outer turn, never on a retry.
            self.session.meta.turn += 1;
            self.recoveries = 0;
            self.compacted_this_turn = false;
            if self.is_over_compaction_limit() {
                // What was just queued is not on disk yet, and the summary takes a while.
                self.sync_transcript("before the call")?;
                self.close_and_save()?;
                let outcome = self.compact_context(Trigger::Threshold).await?;
                // An overflow may cut closer to the end, so it can still try.
                self.compacted_this_turn = outcome != CompactionOutcome::NothingToCompact;
                if outcome == CompactionOutcome::Cancelled {
                    return self.interrupted();
                }
                // The summary was billed.
                if let Some((status, text)) = self.cost_stop() {
                    // An event handler may have edited the transcript.
                    self.sync_transcript("mid-turn")?;
                    self.commit(false)?;
                    return self.stop_reporting(status, text);
                }
            }
            // Last, so that it ends the request and does not count toward the compaction limit. Like
            // a queued message, it is saved with the reply.
            if self.wants_reminders() && silence.take_reminder(Instant::now()) {
                let item = self.harness_message(REMINDER);
                self.push_item(item);
            }

            // Steps 4 to 8: the bounded inner loop around the model call.
            let mut empty_replies = 0u32;
            let (resp, new_items, tool_calls, reply_text) = loop {
                debug_assert!(
                    self.provider.open_calls(&self.store.items).is_empty(),
                    "every tool call must have a result before an API call"
                );
                let sent_item_count = self.store.items.len();
                let trace_before = self.trace.as_ref().map_or(0, CallTrace::len);
                self.report_model_call(true);
                // Not a part of the call. There is nothing to wait for any more, but the client may
                // not be built yet, which can fail.
                let ready = self.provider.ready(&self.cancel).await;
                let started = Instant::now();
                let retried = match ready {
                    Ok(()) => self.call_model(false).await,
                    Err(e) => Ok(Retried::not_sent(e)),
                };
                self.report_model_call(false);
                let retried = retried?;
                let times = CallTimes {
                    trace_before,
                    latency_s: started.elapsed().as_secs_f64(),
                    retry_sleep: retried.retry_sleep,
                    last_attempt_after: retried.last_attempt_after,
                };
                let resp = match retried.result {
                    Ok(resp) => resp,
                    Err(err) => {
                        if err.is_cancelled() || self.cancel.is_cancelled() {
                            return self.interrupted();
                        }
                        let recovery = match self.recover_model_error(&err)? {
                            Recovery::Compact(text) => match self.compact_overflow(text).await? {
                                Some(recovery) => recovery,
                                None => return self.interrupted(),
                            },
                            recovery => recovery,
                        };
                        match recovery {
                            Recovery::Stop(status, text) => return self.stop(status, text),
                            Recovery::Compact(text) => {
                                return self.stop(SessionStatus::ContextFull, text);
                            }
                            Recovery::Retry => {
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
                self.account_response(&resp, &times)?;
                self.confirm_accepted(sent_item_count)?;

                // Step 6: a refusal discards the response and ends the turn.
                if is_refusal(&resp) {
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
                    && !self.session.meta.chain_cost_known()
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
            silence.after_reply(&reply_text, Instant::now());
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
                            if !self.pass_tools_gate().await {
                                self.event(failed(INTERRUPTED_OUTPUT));
                                return self.interrupted();
                            }
                            if let Err(e) = self.note_uncovered(start_turn) {
                                self.event(failed(&e.to_string()));
                                return Err(e);
                            }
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
                                .run_with(
                                    Some(&self.login_shell),
                                    &args,
                                    turn,
                                    idx + 1,
                                    &self.cancel,
                                )
                                .await;
                            if let Some(message) = self.report_shell_problem() {
                                self.event(AgentEvent::Recovery {
                                    turn,
                                    action: SHELL_SNAPSHOT_FAILED,
                                    message,
                                });
                            }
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
            self.finish_turn_items()?;

            // Step 11: termination. Only runnable calls keep the turn going: a cut-off call
            // was answered with an error above but must still count as an incomplete cutoff.
            let any_runnable = tool_calls.iter().any(|tc| tc.invalid_reason.is_none());
            if !any_runnable {
                if resp.status != ResponseStatus::Incomplete {
                    if self.cfg.max_cost_usd.is_some()
                        && !self.session.meta.chain_cost_known()
                        && let Some((status, text)) = self.cost_stop()
                    {
                        return self.stop_reporting(status, text);
                    }
                    let status = if interactive {
                        SessionStatus::Replied
                    } else {
                        SessionStatus::Done
                    };
                    // A hook can change files too.
                    if !self.cfg.hooks.post_turn.is_empty() && !self.pass_tools_gate().await {
                        return self.interrupted();
                    }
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

    // ----- savepoint -----

    /// Whether a message waits for the next turn.
    pub(crate) fn has_queued_messages(&self) -> bool {
        self.unsaved_messages || !self.queued.is_empty()
    }

    /// Whether the next request is known not to start with what the last accepted one sent, or
    /// `transcript.json` holds an edit that cannot be read.
    pub(crate) fn next_request_changes_prefix(&mut self) -> bool {
        self.holding_unreadable_edit()
            || self.session.meta.prefix_changed
            || self.session.meta.transcript_edit_pending
    }

    /// Whether tools, thinking, or other settings differ from those of the last accepted request,
    /// or it went elsewhere, or neither is known.
    pub(crate) fn next_request_changes_settings(&self) -> bool {
        let meta = &self.session.meta;
        meta.last_call_backend != Some(self.cfg.cache_backend())
            || meta.last_request_settings != Some(self.request_settings())
    }

    /// Hash of what requests send besides the history and what [`CachedRequest`] covers.
    fn request_settings(&self) -> String {
        let body = self.provider.body_without_history(&SendContext {
            cfg: &self.cfg,
            meta: &self.session.meta,
            system_prompt: &self.system_prompt,
            tools: &self.tools,
            items: &[],
            workdir: &self.cfg.workdir,
            images_dir: &self.store.images_dir,
            trace: None,
            observer: None,
            on_abandoned: None,
            cancel: self.cancel.clone(),
        });
        // These change how the history is sent. The limit in effect, because its default can change.
        let history = (self.cfg.send_reasoning, self.cfg.max_image_bytes());
        sha256_hex(json!([body, history]).to_string().as_bytes())
    }

    /// Asks the model for a savepoint with `note`, in one request that differs from the one of a
    /// normal turn only by this message, so that it reads the prompt cache. Nothing is sent again,
    /// and no tool call is run.
    ///
    /// The caller has settled the cost of the chain ([`Agent::leave_chain`]).
    ///
    /// The note and the reply join the transcript only if the reply is usable. A note without an
    /// answer would make the model write a savepoint in reply to the user's next message.
    pub(crate) async fn request_savepoint(
        &mut self,
        note: &str,
    ) -> Result<SavepointAttempt, AgentError> {
        self.repair_and_save()?;
        let before = self.store.items.len();
        self.store.items.push(self.provider.user_message(&[note]));
        self.session.meta.turn += 1;
        // `call_model` saves this before it sends the request, so a crash does not repeat it.
        self.session.meta.savepoint_attempt_turn = self.session.meta.turn;
        let mut cost_usd = None;
        let (new_items, reply) = match self.savepoint_reply(&mut cost_usd).await {
            Ok(Ok(reply)) => reply,
            Ok(Err(outcome)) => {
                self.store.items.truncate(before);
                let saved = self
                    .store
                    .persist_meta(&self.session.meta, &self.session.meta_path());
                let outcome = match saved {
                    Ok(()) => outcome,
                    Err(e) => SavepointOutcome::NotSaved(e.to_string()),
                };
                return Ok(SavepointAttempt { outcome, cost_usd });
            }
            Err(e) => {
                self.store.items.truncate(before);
                return Err(e);
            }
        };
        let outcome = if latest_savepoint(&new_items).is_some() {
            SavepointOutcome::Written
        } else {
            SavepointOutcome::Declined
        };

        // Unlike in a normal turn, the reply is added before the first save, so that no failed
        // save and no crash leaves the note without it.
        self.store.items.extend(new_items);
        let outcome = match self.save_savepoint(before + 1, &reply) {
            Ok(()) => outcome,
            // The call is paid for, so this is not an `Err`, which would lose the cost. The items
            // stay in memory, and the next save of the transcript includes them.
            Err(e) => SavepointOutcome::NotSaved(e.to_string()),
        };
        Ok(SavepointAttempt { outcome, cost_usd })
    }

    /// Saves the request for a savepoint, which ends the first `sent` items, and its `reply`.
    fn save_savepoint(&mut self, sent: usize, reply: &str) -> Result<(), AgentError> {
        self.confirm_accepted(sent)?;
        let turn = self.session.meta.turn;
        self.journal.emit(turn, "assistant", json!({"text": reply}));
        self.finish_turn_items()
    }

    /// Sends the request of [`Agent::request_savepoint`] and returns the items and the text of the
    /// reply, or why there is none to use. `cost_usd` is set if there was a reply with a known cost.
    async fn savepoint_reply(
        &mut self,
        cost_usd: &mut Option<f64>,
    ) -> Result<Result<(Vec<Value>, String), SavepointOutcome>, AgentError> {
        let trace_before = self.trace.as_ref().map_or(0, CallTrace::len);
        let ready = self.provider.ready(&self.cancel).await;
        let started = Instant::now();
        let retried = match ready {
            Ok(()) => self.call_model(true).await?,
            Err(e) => Retried::not_sent(e),
        };
        let times = CallTimes {
            trace_before,
            latency_s: started.elapsed().as_secs_f64(),
            retry_sleep: retried.retry_sleep,
            last_attempt_after: retried.last_attempt_after,
        };
        let resp = match retried.result {
            Ok(resp) => resp,
            Err(e) if e.is_cancelled() => return Ok(Err(SavepointOutcome::Cancelled)),
            Err(e) => return Ok(Err(SavepointOutcome::Failed(e.to_string()))),
        };
        *cost_usd = self.account_response(&resp, &times)?;
        let digest = self.provider.digest(&resp, self.cfg.keep_reasoning_items);
        Ok(if is_refusal(&resp) {
            Err(SavepointOutcome::Refused)
        } else if !digest.tool_calls.is_empty() || first_tool_item(&resp.output).is_some() {
            Err(SavepointOutcome::ToolCall)
        } else if resp.status == ResponseStatus::Incomplete {
            Err(SavepointOutcome::CutOff)
        } else if digest.reply_text.trim().is_empty() {
            Err(SavepointOutcome::Empty)
        } else {
            Ok((digest.items, digest.reply_text))
        })
    }

    // ----- requests of their own -----

    /// Sends `text` with `system_prompt` in one request of its own, with the provider of this
    /// session and `cfg`. It is neither in the history nor in the call trace, and nothing that is
    /// known about the context and the prompt cache changes. Only the totals count it, and they are
    /// saved. With a `limit`, one request is sent at most, and given up after that time. Without one,
    /// a failed request is sent again as in a turn.
    ///
    /// The inner `Err` is that of the request, which the session does not depend on.
    pub(crate) async fn request_aside(
        &mut self,
        cfg: &Config,
        system_prompt: &str,
        text: &str,
        limit: Option<Duration>,
    ) -> Result<Result<Aside, ModelError>, AgentError> {
        if let Err(e) = self.provider.ready(&self.cancel).await {
            return Ok(Err(e));
        }
        let meta_path = self.session.meta_path();
        // As in `call_model`: its usage is never silently missing.
        self.session.meta.settle_usage(false);
        self.session.meta.usage_pending = true;
        self.store.persist_meta(&self.session.meta, &meta_path)?;

        // Not that of the session, which has the cache key and the cache anchors.
        let mut meta = Meta::new(String::new(), String::new(), now_ts(), None);
        meta.stream_options_rejected_by = self.session.meta.stream_options_rejected_by.clone();
        let items = [self.provider.user_message(&[text])];
        let abandoned = AtomicBool::new(false);
        let on_abandoned = || abandoned.store(true, Ordering::SeqCst);
        let cancel = self.cancel.child_token();
        let started = Instant::now();
        let retried = {
            let mut ctx = SendContext {
                cfg,
                meta: &meta,
                system_prompt,
                tools: &[],
                items: &items,
                workdir: &cfg.workdir,
                images_dir: &self.store.images_dir,
                trace: None,
                observer: None,
                on_abandoned: Some(&on_abandoned),
                cancel: cancel.clone(),
            };
            if let Some(limit) = limit {
                let send = self.provider.send_once(&mut ctx);
                tokio::pin!(send);
                tokio::select! {
                    biased;
                    retried = &mut send => retried,
                    () = tokio::time::sleep(limit) => {
                        cancel.cancel();
                        send.await
                    }
                }
            } else {
                self.provider.send(&mut ctx).await
            }
        };
        let cancelled = matches!(&retried.result, Err(e) if e.is_cancelled());
        self.session
            .meta
            .settle_usage(!cancelled && !abandoned.load(Ordering::SeqCst));
        let answer = retried.result.map(|resp| {
            let model = resp.model.as_deref().unwrap_or(cfg.request_model());
            let account = meter::account_aside(
                &mut self.session.meta,
                cfg,
                model,
                &resp.usage,
                started.elapsed().as_secs_f64(),
                retried.retry_sleep.as_secs_f64(),
            );
            Aside {
                model: model.to_string(),
                usage: resp.usage.clone(),
                latency_s: account.latency_s,
                text: self.provider.digest(&resp, false).reply_text,
                cut_off: resp.status == ResponseStatus::Incomplete,
                refused: is_refusal(&resp),
                cost_usd: account.cost_usd,
            }
        });
        self.store.persist_meta(&self.session.meta, &meta_path)?;
        Ok(answer)
    }

    /// Records that the model is asked for a title. [`Agent::request_aside`] saves it.
    #[cfg(feature = "cli")]
    pub(crate) fn mark_title_attempt(&mut self) {
        self.session.meta.title_attempted = true;
    }

    // ----- compaction -----

    /// Whether the context is so large that it is compacted before the next request.
    fn is_over_compaction_limit(&mut self) -> bool {
        let compaction = &self.cfg.compaction;
        let limit = compaction.limit(self.cfg.context_window);
        let Some(limit) = limit.filter(|_| compaction.enabled) else {
            return false;
        };
        let tokens = self.projected_tokens();
        if tokens <= limit {
            self.compact_above = 0;
        }
        tokens > limit.max(self.compact_above)
    }

    /// After a compaction that left `tokens`: the limit starts the next one only once the context
    /// has grown by a tenth of the limit, or by half of what is left of the window if that is less.
    /// Matters only while it is over the limit.
    pub(crate) fn wait_to_compact_again(&mut self, tokens: u64) {
        let window = self.cfg.context_window;
        let mut growth = self.cfg.compaction.limit(window).unwrap_or(0) / 10;
        if let Some(window) = window.filter(|window| *window > tokens) {
            growth = growth.min((window - tokens) / 2);
        }
        self.compact_above = tokens + growth;
    }

    /// Step 2 of the cascade with compaction (`EndCompaction*` in `RecoveryCascade.tla`), after an
    /// overflow that `text` describes. `None` if it was cancelled.
    async fn compact_overflow(&mut self, text: String) -> Result<Option<Recovery>, AgentError> {
        self.compacted_this_turn = true;
        let outcome = self.compact_context(Trigger::Overflow).await?;
        let why = match outcome {
            CompactionOutcome::Cancelled => return Ok(None),
            // The rejected request did not have the edit, so it is sent, as in step 3.
            CompactionOutcome::Compacted(_) | CompactionOutcome::EditWon => {
                self.recoveries += 1;
                let step = CascadeStep::ContextOverflow as u8;
                self.journal("recovery", json!({"step": step}));
                // The summary was billed.
                return Ok(Some(match self.cost_stop() {
                    Some((status, text)) => Recovery::Stop(status, text),
                    None => Recovery::Retry,
                }));
            }
            CompactionOutcome::NothingToCompact => "there is nothing to compact".to_string(),
            CompactionOutcome::Failed(why) | CompactionOutcome::CostLimit(why) => why,
        };
        // A summary that is of no use was billed too.
        if let Some((status, text)) = self.cost_stop() {
            return Ok(Some(Recovery::Stop(status, text)));
        }
        Ok(Some(Recovery::Stop(
            SessionStatus::ContextFull,
            format!("{text} (compaction did not help: {why})"),
        )))
    }

    /// [`TranscriptStore::compact`]. `None` if `transcript.json` was edited meanwhile.
    pub(crate) fn replace_history(
        &mut self,
        items: Vec<Value>,
        tokens_before: u64,
    ) -> Result<Option<u64>, AgentError> {
        let fixed = self.fixed_tokens();
        let meta_path = self.session.meta_path();
        let meta = &mut self.session.meta;
        let tokens = self
            .store
            .compact(meta, &meta_path, items, tokens_before, fixed)?;
        if tokens.is_some() {
            self.report_counted();
        }
        Ok(tokens)
    }

    /// Makes an adopted edit ready to be sent, and saves it.
    pub(crate) fn close_and_save(&mut self) -> Result<(), AgentError> {
        self.repair_tool_pairs();
        self.flush_notes();
        self.commit(false)
    }

    pub(crate) fn strip_reasoning_of(&self, items: &mut Vec<Value>) {
        self.provider.strip_reasoning(items);
    }

    /// A `role: "user"` message with `text`.
    pub(crate) fn harness_message(&self, text: &str) -> Value {
        self.provider.user_message(&[text])
    }

    // ----- recovery -----

    /// The single call site for the 8-step recovery cascade (`RecoveryCascade.tla`,
    /// `ErrStep1Config400` to `ErrStep8OtherOrRecoveryCap`). [`cascade_step`] picks the step;
    /// this runs it. A retry mutates history and saves before returning
    /// [`Recovery::Retry`]. Once the turn has used [`MAX_INNER_ITERATIONS`] retries, a step
    /// that would retry ends the turn instead, without touching the history.
    ///
    /// An edit made while the rejected request was in flight was never sent, so the rejection
    /// says nothing about it: instead of a repair, a rollback or a stop for an overflow, it gets
    /// a request of its own.
    ///
    /// An overflow that is not a growth-edit rollback is left to the caller if the history can be
    /// compacted ([`Recovery::Compact`]): compaction is enabled, did not run in this turn, and a
    /// retry is left. Otherwise it ends the turn as `context_full`.
    pub fn recover_model_error(&mut self, err: &ModelError) -> Result<Recovery, AgentError> {
        self.start()?;
        let turn = self.session.meta.turn;
        self.journal
            .emit(turn, "model_error", json!({"error": err.to_string()}));
        self.event(AgentEvent::Error {
            turn,
            message: err.to_string(),
        });
        let edited_in_flight = self.sync_transcript("mid-turn")?;

        let text = err.to_string();
        // The notes are for the model.
        let note_text = err.note_text();
        let mut facts = self.cascade_facts();
        let mut step = cascade_step(err, &facts);
        // Whatever step the error calls for, it was about the history without this edit.
        let send_edit = edited_in_flight && err.blames_history();
        if (send_edit || step.retries()) && self.recoveries >= MAX_INNER_ITERATIONS {
            let text = format!("gave up after {MAX_INNER_ITERATIONS} recovery retries in one turn");
            self.event(AgentEvent::Error {
                turn,
                message: text.clone(),
            });
            // An event handler may have edited the transcript again.
            self.sync_transcript("mid-turn")?;
            return self.give_up(text);
        }
        if send_edit {
            return self.finish_recovery(
                CascadeStep::RollbackEdit,
                "send_new_edit",
                &format!(
                    "[harness] the API rejected the previous request ({note_text}). transcript.json was edited while that request was running, so the edited transcript is sent now."
                ),
            );
        }
        let mut kept_tail = false;
        let mut undid_compaction = false;
        let summary = self
            .store
            .items
            .iter()
            .rfind(|item| is_summary(item))
            .cloned();
        if step == CascadeStep::RollbackEdit {
            // On disk before the restored transcript is: after a crash in between, that file
            // looks clean and the edit is no longer pending.
            self.session.meta.prefix_changed = true;
            self.store
                .persist_meta(&self.session.meta, &self.session.meta_path())?;
            // After an overflow, the longer history from before would not fit either.
            undid_compaction =
                !err.is_context_overflow() && self.store.undo_compaction(&mut self.session.meta);
            let rolled_back = match undid_compaction {
                true => Ok(true),
                false => self.store.rollback_pending(&mut self.session.meta),
            };
            match rolled_back {
                Ok(kept) => {
                    kept_tail = kept;
                    // The size of the context is another one now.
                    self.report_counted();
                }
                Err(_) => {
                    // An unreadable `last_good` is no rollback target, as if it were missing.
                    // The failed rollback changed nothing.
                    facts.last_good_exists = false;
                    step = cascade_step(err, &facts);
                }
            }
        }
        match step {
            CascadeStep::ConfigError | CascadeStep::Other => {
                self.commit(false)?;
                Ok(Recovery::Stop(SessionStatus::Error, text))
            }
            CascadeStep::ContextOverflow => {
                self.commit(false)?;
                let can_compact = self.cfg.compaction.enabled
                    && !self.compacted_this_turn
                    && self.recoveries < MAX_INNER_ITERATIONS;
                Ok(if can_compact {
                    Recovery::Compact(text)
                } else {
                    Recovery::Stop(SessionStatus::ContextFull, text)
                })
            }
            CascadeStep::Quota => {
                self.commit(false)?;
                Ok(Recovery::Stop(SessionStatus::StoppedUsageLimit, text))
            }
            CascadeStep::RollbackEdit => {
                // The harness made that one.
                let what = match summary {
                    Some(summary) if !self.store.items.contains(&summary) => {
                        "the transcript with the summary of its older part"
                    }
                    _ => "your transcript edit",
                };
                let note = if undid_compaction {
                    format!(
                        "[harness] the API rejected {what} ({note_text}). The transcript from before that is back, with everything added since."
                    )
                } else if kept_tail {
                    format!(
                        "[harness] the API rejected {what} ({note_text}). The edit was reverted; the messages, tool calls and results this process added since the last accepted request were kept; anything else that no accepted request included, such as user messages saved before a restart, was removed."
                    )
                } else {
                    format!(
                        "[harness] the API rejected {what} ({note_text}). The transcript was restored to its last accepted state; anything added since then, including user messages, was removed."
                    )
                };
                // Saved without the note first: after a crash, a file equal to `last_good` is
                // recognised as clean.
                self.commit(false)?;
                if self.stripped_images {
                    self.strip_images();
                }
                if self.stripped_reasoning {
                    self.strip_reasoning();
                }
                if self.compacted_this_turn {
                    // It may have been the compacted history that was rejected.
                    self.wait_to_compact_again(self.projected_tokens());
                }
                self.finish_recovery(step, step.name(), &note)
            }
            CascadeStep::RepairToolPairs => {
                if !self.repair_tool_pairs() {
                    return self.give_up(text);
                }
                self.finish_recovery(
                    step,
                    step.name(),
                    &format!(
                        "[harness] the API reported unpaired tool calls ({text}); results were filled in for them."
                    ),
                )
            }
            CascadeStep::StripImages => {
                if !self.strip_images() {
                    return self.give_up(text);
                }
                self.finish_recovery(
                    step,
                    step.name(),
                    &format!(
                        "[harness] the API rejected image data ({text}); images were replaced with text placeholders."
                    ),
                )
            }
            CascadeStep::StripReasoning => {
                if !self.strip_reasoning() {
                    return self.give_up(text);
                }
                self.finish_recovery(
                    step,
                    step.name(),
                    &format!(
                        "[harness] the API rejected reasoning items ({text}); they were removed (common after switching models or editing the transcript)."
                    ),
                )
            }
        }
    }

    /// Replaces images with placeholders, and remembers it for a rollback. Returns whether
    /// there were any.
    fn strip_images(&mut self) -> bool {
        let provider = &self.provider;
        let changed = self.store.rewrite_items(&mut self.session.meta, |items| {
            provider.strip_images(items);
        });
        self.stripped_images |= changed;
        changed
    }

    /// [`Agent::strip_images`] for reasoning items.
    fn strip_reasoning(&mut self) -> bool {
        let provider = &self.provider;
        let changed = self.store.rewrite_items(&mut self.session.meta, |items| {
            provider.strip_reasoning(items);
        });
        self.stripped_reasoning |= changed;
        changed
    }

    /// Saves, and ends the turn as step 8 would: the retries are used up, or a repair that
    /// [`cascade_step`] predicted changed nothing.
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

    /// Ends a retrying cascade step: closes tool calls left open by an edit adopted since the
    /// request, adds the `role: "user"` note, and saves.
    /// `action` names the recovery in events.
    fn finish_recovery(
        &mut self,
        step: CascadeStep,
        action: &'static str,
        note: &str,
    ) -> Result<Recovery, AgentError> {
        self.session.meta.prefix_changed = true;
        self.recoveries += 1;
        let turn = self.session.meta.turn;
        self.journal
            .emit(turn, "recovery", json!({"step": step as u8}));
        self.repair_tool_pairs();
        let item = self.provider.user_message(&[note]);
        self.push_item(item);
        self.commit(false)?;
        // After the save, which would overwrite an edit that an event handler makes.
        self.event(AgentEvent::Recovery {
            turn,
            action,
            message: note.to_string(),
        });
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
        let provider = &self.provider;
        self.store.rewrite_items(&mut self.session.meta, |items| {
            for id in provider.open_calls(items) {
                let result = provider.tool_result(&id, INTERRUPTED_OUTPUT);
                provider.insert_tool_result(items, &id, result);
            }
        });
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

    /// Whether a request would not wait for the certificates of the system.
    pub(crate) fn is_ready(&self) -> bool {
        self.provider.is_ready()
    }

    /// Waits until [`Agent::is_ready`], or until the turn is cancelled. Whatever depends on the
    /// time, the history, or the queue is to be looked at after this.
    pub(crate) async fn wait_until_ready(&self) {
        // The request reports an error.
        let _ = self.provider.ready(&self.cancel).await;
    }

    /// See [`AgentBuilder::on_model_call`].
    fn report_model_call(&self, starts: bool) {
        if let Some(f) = &self.model_calls {
            f(starts);
        }
    }

    pub(crate) fn event(&self, event: AgentEvent) {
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
    ///
    /// With `single_request` nothing is sent again after a failure, and no stream events are
    /// reported: the user may be typing.
    async fn call_model(
        &mut self,
        single_request: bool,
    ) -> Result<Retried<NormalizedResponse>, AgentError> {
        // Still pending: the previous call was dropped before it returned.
        self.session.meta.settle_usage(false);
        self.session.meta.usage_pending = true;
        let expired = self.mark_cache_expiry(now_ts());
        self.store
            .persist_meta(&self.session.meta, &self.session.meta_path())?;
        if let Some(event) = expired {
            self.journal_cache_expiry(event);
        }
        let sent_at = now_ts();
        // The saved history keeps its hints; only this request loses them.
        let without_hints = if self.cfg.no_tools {
            without_tool_hints(&self.store.items)
        } else {
            None
        };
        self.partial_stream.store(false, Ordering::SeqCst);
        let observer = if single_request {
            None
        } else {
            self.stream_observer()
        };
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
        let retried = if single_request {
            self.provider.send_once(&mut ctx).await
        } else {
            self.provider.send(&mut ctx).await
        };
        // The cache may have expired before the attempt that succeeded. The mark is saved while
        // the call is still pending, since its usage is not counted yet. A failed save only
        // leaves out the event: the response is paid for and must not be lost.
        if retried.result.is_ok()
            && let Some(event) =
                self.mark_cache_expiry(sent_at + retried.last_attempt_after.as_secs_f64())
            && self
                .store
                .persist_meta(&self.session.meta, &self.session.meta_path())
                .is_ok()
        {
            self.journal_cache_expiry(event);
        }
        // A cancelled request may be billed even if no response had begun.
        let cancelled = matches!(&retried.result, Err(e) if e.is_cancelled());
        self.session
            .meta
            .settle_usage(!cancelled && !abandoned.load(Ordering::SeqCst));
        Ok(retried)
    }

    /// Adds an answered request to the counters, the journal, and the cache clock, and saves
    /// them. The transcript is not touched. Returns what the call cost, if that is known.
    fn account_response(
        &mut self,
        resp: &NormalizedResponse,
        call: &CallTimes,
    ) -> Result<Option<f64>, AgentError> {
        // All are about the previous call, so they are read before `account`.
        let edited = self.session.meta.transcript_edit_pending;
        let prefix_changed = std::mem::take(&mut self.session.meta.prefix_changed) || edited;
        let prev = meter::PrevCall::of(&self.session.meta);
        let context_before = self.context_tokens();
        let backend = Some(self.cfg.cache_backend());
        let same_backend = self.session.meta.last_call_backend == backend;
        self.session.meta.last_call_backend = backend;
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
            call.latency_s,
            call.retry_sleep.as_secs_f64(),
            now_ts(),
        );
        self.session.meta.last_request = Some(CachedRequest::new(&self.cfg, &self.system_prompt));
        self.session.meta.last_request_settings = Some(self.request_settings());
        if self.provider.rejects_stream_options() {
            self.session.meta.stream_options_rejected_by =
                self.session.meta.last_call_backend.clone();
        }
        let context_tokens = match resp.usage.input_tokens {
            // Not reported. An unknown size must not pass for a small one.
            0 => context_before.max(self.store.estimate_tokens()),
            tokens => tokens,
        };
        self.session.meta.last_context_tokens = context_tokens;
        self.session.meta.last_context_estimate = match resp.usage.input_tokens {
            0 => 0,
            _ => self.store.estimate_tokens(),
        };
        let request = self
            .trace
            .as_ref()
            .filter(|t| t.len() > call.trace_before)
            .map(|t| t.len() - 1);
        self.session.meta.last_call_request = request;
        self.journal_model_call(resp, &model, request, &account);
        // A trace that lost its end, or was deleted, numbers its requests anew: then
        // the index of the previous call may name an attempt of this one.
        let compared = request
            .zip(prev.request.filter(|&n| n < call.trace_before))
            .filter(|_| same_backend);
        if !prefix_changed && let Some((request, prev_request)) = compared {
            self.journal_cache_miss(&prev, prev_request, &resp.usage, request);
        }
        if let Some(trace) = &mut self.trace
            && request.is_some()
        {
            trace.set_baseline();
        }
        self.store.context_est = Some(context_tokens);
        // The call is paid for once the response arrived: persist its counters
        // before the fallible acceptance writes and before any tool side effect, so
        // neither a failed save nor a crash can lose them.
        self.store.persist_meta(&self.session.meta, &meta_path)?;
        // After the save, because it reads the whole trace.
        if edited && let Some((request, _)) = compared {
            // Earlier attempts may have failed long before.
            let since_sent = call.latency_s - call.last_attempt_after.as_secs_f64();
            self.journal_edit_miss(&prev, &resp.usage, request, since_sent);
        }
        self.report_usage(&model, &resp.usage, account.cost_usd, account.latency_s);
        Ok(account.cost_usd)
    }

    /// Sends the event about a model call whose counters are saved.
    pub(crate) fn report_usage(
        &mut self,
        model: &str,
        usage: &Usage,
        cost_usd: Option<f64>,
        latency_s: f64,
    ) {
        self.report_counted();
        self.event(AgentEvent::Usage {
            turn: self.session.meta.turn,
            model: model.to_string(),
            reported: usage.reported,
            input_tokens: usage.input_tokens,
            cached_tokens: usage.cached_tokens,
            cache_write_tokens: usage.cache_write_tokens,
            output_tokens: usage.output_tokens,
            reasoning_tokens: usage.reasoning_tokens,
            cost_usd,
            latency_s,
            total: UsageTotals::from(&self.session.meta),
        });
    }

    /// Records that the API accepted the first `sent` items of the history.
    fn confirm_accepted(&mut self, sent: usize) -> Result<(), AgentError> {
        let meta_path = self.session.meta_path();
        // Acceptance rewrites `transcript.json` and `last_good`; an unreadable edit
        // must not be replaced by that.
        if !self.holding_unreadable_edit() {
            let accepted = self
                .store
                .confirm_accepted(&mut self.session.meta, &meta_path);
            // Also if it failed: that can be after an edit was replaced.
            self.report_edits_set_aside();
            accepted?;
            self.stripped_images = false;
            self.stripped_reasoning = false;
        }
        if self.cfg.provider == ProviderKind::Anthropic {
            self.session.meta.cache_anchors.push(sent);
            self.store.persist_meta(&self.session.meta, &meta_path)?;
        }
        Ok(())
    }

    /// Step 10: adopts an edit made meanwhile, adds the status line, and saves.
    fn finish_turn_items(&mut self) -> Result<(), AgentError> {
        self.sync_transcript("mid-turn")?;
        self.flush_notes();
        self.session.meta.elapsed_s = (now_ts() - self.session.meta.t0).max(0.0);
        if self.cfg.status_line {
            let line = meter::status_line(&self.session.meta, &self.cfg);
            let item = self.provider.user_message(&[&line]);
            self.push_item(item);
        }
        self.commit(true)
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
    pub(crate) fn cost_stop(&self) -> Option<(SessionStatus, String)> {
        let cap = self.cfg.max_cost_usd?;
        let meta = &self.session.meta;
        if !meta.chain_cost_known() {
            return Some((
                SessionStatus::Error,
                "max_cost_usd is set but the model has no known price, so the cost cannot be enforced; add a pricing_per_token entry or drop the cap".to_string(),
            ));
        }
        let spent = meta.chain_cost_usd();
        (spent >= cap).then(|| {
            (
                SessionStatus::StoppedMaxCost,
                format!("reached max_cost_usd ({cap}): spent {spent}"),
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

    /// Whether `transcript.json` still holds the unusable edit found earlier. Clears the
    /// record once the file has changed.
    pub(crate) fn holding_unreadable_edit(&mut self) -> bool {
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
        let saved = self.store.commit(good, &mut self.session.meta, &meta_path);
        // Also if it failed: that can be after an edit was replaced.
        self.report_edits_set_aside();
        Ok(saved?)
    }

    /// Appends `item`, also to the pending tail while an edit is pending. Without one, the
    /// next save adds it to the tail, where it stays until a request is accepted.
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

    /// Queues a note for the model, like those of the loop.
    pub(crate) fn queue_note(&mut self, note: String) {
        self.notes.push(note);
    }

    /// Adds a note for the model to the end of the history and saves it, so that it also lasts if
    /// no message follows. After an error, the next request has it nevertheless.
    pub(crate) fn add_note(&mut self, note: String) -> Result<(), AgentError> {
        self.queue_note(note);
        self.sync_transcript("between turns")?;
        self.flush_notes();
        self.unsaved_messages = true;
        self.commit(false)?;
        // Then `commit` has saved only `meta.json`.
        if self.holding_unreadable_edit() {
            return Err(AgentError::Other(UNREADABLE_EDIT.to_string()));
        }
        self.unsaved_messages = false;
        Ok(())
    }

    fn report_lost_images(&self, messages: Vec<String>) {
        for message in messages {
            self.event(AgentEvent::Recovery {
                turn: self.session.meta.turn,
                action: IMAGE_NOT_STORED,
                message,
            });
        }
    }

    /// Moves the queued messages into the transcript. Returns what to report about images that
    /// could not be stored, once the transcript is saved.
    #[must_use]
    fn drain_queue(&mut self) -> Vec<String> {
        let mut all_lost = Vec::new();
        while let Some(message) = self.queued.pop() {
            let (item, lost) = self.message_item(None, &message);
            let turn = self.session.meta.turn;
            self.journal.emit(
                turn,
                "user",
                json!({
                    "text": message.text,
                    "images": message.images.len() - lost.len(),
                    "queued": true,
                    "context_only": false,
                }),
            );
            self.push_item(item);
            all_lost.extend(lost);
        }
        all_lost
    }

    fn tool_error(&mut self, turn: u64, tool: &str, error: &str) -> String {
        self.journal
            .emit(turn, "tool_error", json!({"tool": tool, "error": error}));
        error.to_string()
    }

    /// Says where the edits of `transcript.json` went that were set aside, if anyone listens.
    /// Otherwise that is left to a later process. So is a list that cannot be read: a report
    /// must not stop the caller from handling what it loaded.
    ///
    /// Waits while a switch is still to be undone, since the report says that it was.
    ///
    /// They stay listed until the events are known to be delivered. This agent reports each only
    /// once, but the next process does it again if that was not confirmed.
    pub(crate) fn report_edits_set_aside(&mut self) {
        if self.unsaved.is_some() {
            // There are none, and its directory may be another session's.
            return;
        }
        if let Some(events) = &self.events
            && !self.hold_edit_reports
            && !self.store.switch_is_unfinished()
        {
            report_edits(
                &self.session.state_dir(),
                self.session.meta.turn,
                events,
                self.confirm_events.as_ref(),
                &mut self.edits_told,
            );
        }
    }

    /// While `hold` is set, [`Agent::report_edits_set_aside`] says nothing, because the user is
    /// typing. Clearing it makes up for that. Returns whether that reported anything.
    #[cfg(feature = "cli")]
    pub(crate) fn hold_edit_reports(&mut self, hold: bool) -> bool {
        self.hold_edit_reports = hold;
        let told = self.edits_told.len();
        if !hold {
            self.report_edits_set_aside();
        }
        self.edits_told.len() > told
    }

    /// [`Agent::load_edit`]. Returns whether an edit was adopted.
    pub(crate) fn sync_transcript(&mut self, when: &str) -> Result<bool, AgentError> {
        Ok(matches!(self.load_edit(when)?, EditSeen::Adopted { .. }))
    }

    /// Loads what the user changed in `transcript.json` at the prompt, and saves it, so that it
    /// also lasts if no message follows.
    #[cfg(feature = "cli")]
    pub(crate) fn adopt_user_edit(&mut self) -> Result<EditSeen, AgentError> {
        let was_unusable = self.unreadable_sha.is_some();
        let seen = self.load_edit("between turns")?;
        if !self.store.path.exists() {
            self.drop_unusable_edit_notes();
            self.commit(false)?;
            return Ok(EditSeen::Restored);
        }
        if self.holding_unreadable_edit() {
            return Ok(match seen {
                // It was reported before.
                EditSeen::Unchanged => EditSeen::Unusable("it was not repaired".to_string()),
                seen => seen,
            });
        }
        // The user has repaired it, so there is nothing to tell the model.
        self.drop_unusable_edit_notes();
        match seen {
            EditSeen::Adopted { .. } => self.commit(false)?,
            // Nothing could be saved until now, so the file lacks what was said meanwhile.
            EditSeen::Unchanged if was_unusable => {
                self.commit(false)?;
                return Ok(EditSeen::Repaired);
            }
            _ => {}
        }
        Ok(seen)
    }

    #[cfg(feature = "cli")]
    fn drop_unusable_edit_notes(&mut self) {
        self.notes.retain(|note| !note.ends_with(PREVIOUS_STAYS));
    }

    /// The `SKILL.md` of the skill the user calls `name`, if the session can use it: without
    /// tools, the model cannot open it.
    #[cfg(feature = "cli")]
    pub(crate) fn find_skill(&self, name: &str) -> Option<PathBuf> {
        self.skill_places()?.find(name)
    }

    /// Where [`Agent::find_skill`] looks. `None` if the session cannot use skills.
    #[cfg(feature = "cli")]
    pub(crate) fn skill_places(&self) -> Option<crate::session::SkillPlaces> {
        if self.cfg.no_tools {
            return None;
        }
        Some(crate::session::SkillPlaces {
            workdir: self.cfg.workdir.clone(),
            user_home: self.user_home.clone(),
            barehand_home: self.home.clone(),
            trust_root: trusted_root(&self.cfg),
        })
    }

    /// The Git root of the working directory. The first call starts the only lookup of the session,
    /// and does not wait for it.
    #[cfg(feature = "cli")]
    pub(crate) fn git_root(&self) -> crate::session::GitRoot {
        let look_up = || crate::session::GitRoot::look_up(self.cfg.workdir.clone());
        self.git_root.get_or_init(look_up).clone()
    }

    /// `load_transcript_if_edited`: adopts an edit and journals it, or queues a note when the
    /// file is unusable.
    fn load_edit(&mut self, when: &str) -> Result<EditSeen, AgentError> {
        let max = self.cfg.max_image_bytes();
        let outcome =
            self.store
                .load_if_edited(&mut self.session.meta, &self.cfg.workdir, max, when)?;
        self.report_edits_set_aside();
        let turn = self.session.meta.turn;
        Ok(match outcome {
            EditOutcome::Unchanged | EditOutcome::NoOpReformat => EditSeen::Unchanged,
            EditOutcome::Invalid { error } => {
                self.unreadable_sha = std::fs::read(self.session.dir.join("transcript.json"))
                    .ok()
                    .map(|raw| sha256_hex(&raw));
                self.notes.push(format!(
                    "[harness] transcript.json was edited but cannot be used ({error}){PREVIOUS_STAYS}"
                ));
                EditSeen::Unusable(error)
            }
            EditOutcome::SetAside { error, saved_as } => {
                self.notes.push(format!(
                    "[harness] transcript.json was edited but cannot be used ({error}); the edit was saved as {} and the previous transcript was put back.",
                    saved_as.display()
                ));
                EditSeen::SetAside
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
                EditSeen::Adopted {
                    items_before: old_items.len(),
                    items_after: new_items.len(),
                }
            }
        })
    }

    /// The `cache_expired` event, once per expiry, if a request sent at `sent_at` finds the
    /// session's prompt cache cold. The first request of a session has none to lose.
    ///
    /// Only marks it as logged in `meta`. The caller saves that before it writes the event, so
    /// a crash in between loses the event instead of repeating it.
    fn mark_cache_expiry(&mut self, sent_at: f64) -> Option<Value> {
        let meta = &self.session.meta;
        let last_call_ts = meta.last_call_ts;
        if last_call_ts <= 0.0
            || meta.cache_expiry_logged == Some(last_call_ts)
            || !matches!(self.cache_state(sent_at), CacheState::Cold { .. })
        {
            return None;
        }
        let tokens = self.context_tokens();
        let event = json!({
            "gap_s": (sent_at - last_call_ts).max(0.0),
            "ttl_s": meta.cache_ttl_s(&self.cfg),
            "rewrite_tokens": tokens,
            "rewrite_usd": meter::rewrite_cost(&self.cfg, tokens),
        });
        self.session.meta.cache_expiry_logged = Some(last_call_ts);
        Some(event)
    }

    /// Writes the event of [`Agent::mark_cache_expiry`], once its mark is saved.
    fn journal_cache_expiry(&mut self, event: Value) {
        self.journal
            .emit(self.session.meta.turn, "cache_expired", event);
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
                "backend": self.session.meta.last_call_backend,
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

    /// Logs `unexpected_cache_miss` when the call missed the cache that `prev` left, with
    /// whether the request prefix changed (by a bug here, or by another configuration on
    /// resume) or not (the provider dropped the entry).
    /// Only a diagnostic: without a readable trace there is nothing to log.
    fn journal_cache_miss(
        &mut self,
        prev: &meter::PrevCall,
        prev_request: usize,
        usage: &Usage,
        request: usize,
    ) {
        if !prev.is_missed_by(&self.cfg, usage, self.session.meta.last_call_ts) {
            return;
        }
        let Some(Ok(diff)) = self.trace.as_ref().map(|t| t.diff_last(prev_request)) else {
            return;
        };
        // A session resumed with another model: the request names a model only because the
        // configuration does.
        if diff.first_diff_field.as_deref() == Some("model") {
            return;
        }
        self.journal.emit(
            self.session.meta.turn,
            "unexpected_cache_miss",
            json!({
                "request": request,
                "expected_prefix_tokens": prev.expected_prefix_tokens(),
                "actual_cached_tokens": usage.cached_tokens,
                "wire_prefix_identical": diff.wire_prefix_identical,
                "first_diff_index": diff.first_diff_index,
                "first_diff_byte": diff.first_diff_byte,
            }),
        );
    }

    /// Logs `edit_cache_miss` when the first call after an edit of the transcript read little from
    /// the cache: whether that was to be expected from the entries that were alive, and why.
    /// Only a diagnostic, like [`Agent::journal_cache_miss`].
    fn journal_edit_miss(
        &mut self,
        prev: &meter::PrevCall,
        usage: &Usage,
        request: usize,
        since_sent_s: f64,
    ) {
        // Reading the whole trace takes time, so only for a call that lost most of the cache.
        if !prev.is_mostly_unread_by(&self.cfg, usage) {
            return;
        }
        let Some(trace_dir) = self.trace.as_ref().map(|t| t.dir().to_path_buf()) else {
            return;
        };
        let Ok(journal) = std::fs::read(self.journal.path()) else {
            return;
        };
        let accepted =
            cache_entries::accepted_calls(&journal, |model| min_cache_tokens(&self.cfg, model));
        let sent_at = self.session.meta.last_call_ts - since_sent_s.max(0.0);
        let miss = TraceReader::open(trace_dir).and_then(|trace| {
            explain_edit_miss(&trace, &accepted, request, sent_at, usage.cached_tokens)
        });
        let Ok(Some(miss)) = miss else {
            return;
        };
        self.journal.emit(
            self.session.meta.turn,
            "edit_cache_miss",
            json!({
                "request": request,
                "expected": miss.cause != MissCause::Unexpected,
                "cause": match miss.cause {
                    MissCause::Expired => Some("expired"),
                    MissCause::OutOfLookback => Some("out_of_lookback"),
                    MissCause::NoEntry => Some("no_entry"),
                    MissCause::Unexpected => None,
                },
                "nearest_entry_tokens": miss.nearest_tokens,
                "live_entry_tokens": miss.live_tokens,
                "actual_cached_tokens": usage.cached_tokens,
            }),
        );
    }

    /// Before a command starts in a run that began at `start_turn`: notes in `meta.json` if there is
    /// no snapshot from before it. Not later, because the process can be killed while it runs, and
    /// then nothing else shows that `/undo` must not go back past it.
    fn note_uncovered(&mut self, start_turn: u64) -> Result<(), AgentError> {
        if self.session.meta.uncovered_turn > start_turn || self.is_covered() {
            return Ok(());
        }
        self.session.meta.uncovered_turn = self.session.meta.turn;
        let meta_path = self.session.meta_path();
        Ok(self.store.persist_meta(&self.session.meta, &meta_path)?)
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
            "prior_cost_usd": self
                .session
                .meta
                .prior_cost_known
                .then_some(self.session.meta.prior_cost_usd),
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

fn is_refusal(resp: &NormalizedResponse) -> bool {
    resp.refusal.is_some()
        || matches!(
            resp.stop_reason.as_deref(),
            Some("refusal" | "content_filter")
        )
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
/// recovery note: a Responses `function_call` item, or the calls of an `assistant` message
/// (Anthropic `tool_use` blocks, Chat `tool_calls`).
pub(crate) fn calls_of(item: &Value) -> Vec<(&str, String)> {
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
    if let Some(calls) = item.get("tool_calls").and_then(Value::as_array) {
        return calls
            .iter()
            .filter_map(|tc| {
                let id = tc.get("id").and_then(Value::as_str)?;
                let function = tc.get("function").unwrap_or(&Value::Null);
                let args = function
                    .get("arguments")
                    .and_then(Value::as_str)
                    .unwrap_or("");
                Some((id, describe(&name_of(function), command_of(args), args)))
            })
            .collect();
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

/// The tool calls one transcript item holds, as they were saved: the item itself, or the call
/// entries of an `assistant` message. [`calls_of`] only describes them, so calls that differ
/// can read the same there.
fn raw_calls_of(item: &Value) -> Vec<&Value> {
    if item.get("type").and_then(Value::as_str) == Some("function_call") {
        return vec![item];
    }
    if item.get("role").and_then(Value::as_str) != Some("assistant") {
        return Vec::new();
    }
    if let Some(calls) = item.get("tool_calls").and_then(Value::as_array) {
        return calls.iter().collect();
    }
    item.get("content")
        .and_then(Value::as_array)
        .into_iter()
        .flatten()
        .filter(|b| b.get("type").and_then(Value::as_str) == Some("tool_use"))
        .collect()
}

/// What makes the tool calls of `item` the same as others: the id of each, and its name and
/// arguments as they were sent.
fn call_keys(item: &Value) -> Vec<(String, String)> {
    raw_calls_of(item)
        .into_iter()
        .filter_map(|call| {
            let id = call.get("call_id").or(call.get("id"))?.as_str()?;
            let call = call.get("function").unwrap_or(call);
            let arguments = call.get("arguments").or(call.get("input"));
            Some((
                id.to_string(),
                json!([call.get("name"), arguments]).to_string(),
            ))
        })
        .collect()
}

/// Whether the model has sent `item`: neither the user nor a tool did.
fn is_output(item: &Value) -> bool {
    item["role"] != "user" && result_ids(item).is_empty()
}

/// Takes one `key` out of `counts`. Returns whether there was one.
fn take_one<K: Ord + Borrow<Q>, Q: Ord + ?Sized>(counts: &mut BTreeMap<K, usize>, key: &Q) -> bool {
    match counts.get_mut(key) {
        Some(n) if *n > 0 => {
            *n -= 1;
            true
        }
        _ => false,
    }
}

/// `item` with only the results of the calls for whose ids `keep` is true. `None` if nothing is
/// left.
fn without_results(item: &Value, keep: impl Fn(&str) -> bool) -> Option<Value> {
    let ids = result_ids(item);
    if ids.iter().all(|id| keep(id)) {
        return Some(item.clone());
    }
    if item["role"] != "user" {
        return None;
    }
    let mut item = item.clone();
    let blocks = item["content"].as_array_mut()?;
    blocks.retain(|block| {
        block["type"] != "tool_result" || block["tool_use_id"].as_str().is_none_or(&keep)
    });
    (!blocks.is_empty()).then_some(item)
}

/// For an interrupted `assistant` message that holds multiple calls (Anthropic `tool_use`
/// blocks, or Chat `tool_calls`, whose text the edited transcript is taken to hold too)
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
    if let Some(calls) = item.get("tool_calls").and_then(Value::as_array) {
        let missing: Vec<Value> = calls
            .iter()
            .filter(|tc| {
                tc.get("id")
                    .and_then(Value::as_str)
                    .is_some_and(|id| !known_calls.contains(id))
            })
            .cloned()
            .collect();
        if missing.is_empty() {
            return None;
        }
        let mut restored = item.clone();
        if let Some(obj) = restored.as_object_mut() {
            obj.insert("content".into(), Value::Null);
            obj.insert("tool_calls".into(), Value::Array(missing));
        }
        return Some(restored);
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

/// How long after a `SIGHUP` a `SIGINT` or `SIGTERM` still counts as sent together with it.
#[cfg(unix)]
pub(crate) const HANGUP_WINDOW: Duration = Duration::from_millis(100);

/// The longest that [`Agent::settle_signals`] waits, in case the watcher cannot run at all.
const SIGNAL_SETTLE_LIMIT: Duration = Duration::from_secs(5);

/// The time after a `SIGHUP` in which a `SIGINT` or `SIGTERM` is no request to hurry. Signals
/// sent together can arrive in any order, so one sent before the `SIGHUP` can come after it.
#[cfg(unix)]
#[derive(Default)]
pub(crate) struct HangupWindow(Option<tokio::time::Instant>);

#[cfg(unix)]
impl HangupWindow {
    pub fn open(&mut self) {
        self.0 = Some(tokio::time::Instant::now() + HANGUP_WINDOW);
    }

    pub fn is_open(&self) -> bool {
        self.0.is_some()
    }

    /// Closes the window when its time is over; never resolves without an open one. Poll it
    /// after the signals: one that arrived in time then still counts as such if the task was
    /// blocked for longer. One that arrived late during such a block looks the same, since nothing
    /// here tells when it came, and is dropped too: the user can send it again, but a cleanup that
    /// was cut off is lost. In headless and RPC mode, `cli::LateSignals` knows when it arrived,
    /// and acts on it once a session that a `SIGHUP` ended is saved.
    pub async fn close(&mut self) {
        match self.0 {
            Some(end) => tokio::time::sleep_until(end).await,
            None => std::future::pending().await,
        }
        self.0 = None;
    }
}

/// A running [`watch_signals`] task.
struct SignalWatcher {
    task: tokio::task::JoinHandle<()>,
    stopped: Arc<std::sync::Mutex<bool>>,
    /// One bit for each signal that has arrived and is not recorded yet. The signal handler sets
    /// it, so it does not depend on when the watcher gets to run.
    pending: Arc<AtomicU32>,
    #[cfg(unix)]
    _marks: PendingMarks,
}

/// The handlers that set [`SignalWatcher::pending`]; they are removed on drop.
#[cfg(unix)]
struct PendingMarks(Vec<signal_hook_registry::SigId>);

#[cfg(unix)]
impl PendingMarks {
    fn install(signals: &[libc::c_int], pending: &Arc<AtomicU32>) -> std::io::Result<Self> {
        let mut marks = Self(Vec::new());
        for &sig in signals {
            let pending = pending.clone();
            // SAFETY: the action only changes an atomic, which is async-signal-safe.
            let id = unsafe {
                signal_hook_registry::register(sig, move || {
                    pending.fetch_or(1 << sig, Ordering::SeqCst);
                })
            }?;
            marks.0.push(id);
        }
        Ok(marks)
    }
}

#[cfg(unix)]
impl Drop for PendingMarks {
    fn drop(&mut self) {
        for id in self.0.drain(..) {
            signal_hook_registry::unregister(id);
        }
    }
}

impl SignalWatcher {
    /// `abort` alone does not wait for a poll already running on another thread, which could
    /// still take a later signal. The watcher checks `stopped` and records the signal (or exits)
    /// under the same lock, so it takes no signal once this returns. It cancels after releasing
    /// the lock, since cancelling wakes other code, which may call this.
    fn stop(self) {
        *self
            .stopped
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner) = true;
        self.task.abort();
    }
}

/// Cancels `cancel` on `SIGINT`, `SIGTERM`, or `SIGHUP` and records which one in `signal`.
/// The handlers are installed before this returns, so a signal sent right after cannot kill
/// the process. `SIGHUP` is not handled when it is ignored (`nohup`): a closed terminal must
/// not interrupt a run its caller detached from it.
/// Tokio's handlers are never reset (it installs each only once per process); a second
/// `SIGINT` or `SIGTERM` while the run is being cancelled ends the process, unless it comes
/// within [`HANGUP_WINDOW`] after a `SIGHUP`. A `SIGHUP` never does: a hangup often arrives
/// twice, so it is no request to hurry. After a `SIGINT` it only replaces the recorded signal.
#[cfg(unix)]
fn watch_signals(
    cancel: CancellationToken,
    signal: Arc<AtomicI32>,
) -> Result<SignalWatcher, AgentError> {
    use tokio::signal::unix::{SignalKind, signal as unix_signal};
    let mut sigint = unix_signal(SignalKind::interrupt())?;
    let mut sigterm = unix_signal(SignalKind::terminate())?;
    // Checked before Tokio's handler replaces `SIG_IGN`; once installed it stays, so a later
    // call sees Tokio's handler and installs it again, which is a no-op.
    let mut sighup = if signal_ignored(libc::SIGHUP) {
        None
    } else {
        Some(unix_signal(SignalKind::hangup())?)
    };
    let mut handled = vec![libc::SIGINT, libc::SIGTERM];
    if sighup.is_some() {
        handled.push(libc::SIGHUP);
    }
    let pending = Arc::new(AtomicU32::new(0));
    // After Tokio's handlers, so that every signal that is marked also reaches the watcher.
    let marks = PendingMarks::install(&handled, &pending)?;
    let unrecorded = pending.clone();
    let stopped = Arc::new(std::sync::Mutex::new(false));
    let gate = stopped.clone();
    let task = tokio::spawn(async move {
        let mut window = HangupWindow::default();
        loop {
            let got = tokio::select! {
                // `SIGHUP` after the others, so that it does not hide an earlier one.
                biased;
                _ = sigint.recv() => libc::SIGINT,
                _ = sigterm.recv() => libc::SIGTERM,
                Some(_) = async {
                    match sighup.as_mut() {
                        Some(s) => s.recv().await,
                        None => std::future::pending().await,
                    }
                } => libc::SIGHUP,
                () = window.close() => continue,
            };
            let interrupts = 'record: {
                let stopped = gate
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
                if *stopped {
                    return;
                }
                let earlier = signal.load(Ordering::SeqCst);
                if got == libc::SIGHUP {
                    window.open();
                    // A hangup often arrives twice: from the shell and from the kernel. The
                    // recorded signal decides the exit code. It stays, except that `SIGINT` and
                    // `SIGHUP` together give the same one in either order.
                    if earlier != 0 {
                        if earlier == libc::SIGINT {
                            signal.store(got, Ordering::SeqCst);
                        }
                        break 'record false;
                    }
                } else if window.is_open() {
                    break 'record false;
                }
                // Only an earlier signal counts: the host may have cancelled the token itself.
                if signal.swap(got, Ordering::SeqCst) != 0 {
                    // A second signal: the cancellation path is taking too long.
                    crate::login_shell::stop_all();
                    std::process::exit(128 + got);
                }
                true
            };
            unrecorded.fetch_and(!(1 << got), Ordering::SeqCst);
            if interrupts {
                cancel.cancel();
            }
        }
    });
    Ok(SignalWatcher {
        task,
        stopped,
        pending,
        _marks: marks,
    })
}

/// Whether `sig` is currently set to be ignored, as `nohup` leaves `SIGHUP`.
#[cfg(unix)]
pub(crate) fn signal_ignored(sig: libc::c_int) -> bool {
    // SAFETY: a null new action only reads the current one into `old`.
    unsafe {
        let mut old: libc::sigaction = std::mem::zeroed();
        libc::sigaction(sig, std::ptr::null(), &mut old) == 0 && old.sa_sigaction == libc::SIG_IGN
    }
}

/// Signals are only handled on Unix; elsewhere the host cancels through `cancel_token`.
#[cfg(not(unix))]
fn watch_signals(
    _cancel: CancellationToken,
    _signal: Arc<AtomicI32>,
) -> Result<SignalWatcher, AgentError> {
    Ok(SignalWatcher {
        task: tokio::spawn(async {}),
        stopped: Arc::default(),
        pending: Arc::default(),
    })
}

/// What the `projects` registry says about `workdir`: `Some(true)` trusted, `Some(false)`
/// declined, `None` no decision. The deepest registered folder containing `workdir` decides.
/// A folder maps to `true` or `{"trusted": true}` (`false` for a declined one).
pub fn trust_decision(projects: &BTreeMap<String, Value>, workdir: &Path) -> Option<bool> {
    trust_root(projects, workdir).map(|(_, decision)| decision)
}

/// The deepest registered folder containing `workdir`, and whether it is trusted.
pub(crate) fn trust_root(
    projects: &BTreeMap<String, Value>,
    workdir: &Path,
) -> Option<(PathBuf, bool)> {
    trust_root_by(projects, workdir, |path| std::fs::canonicalize(path))
}

/// [`trust_root`] with `resolve` in place of `canonicalize`, which fails for a missing folder.
/// Relative keys do not count: they would name another folder in every working directory.
pub(crate) fn trust_root_by(
    projects: &BTreeMap<String, Value>,
    workdir: &Path,
    resolve: impl Fn(&Path) -> std::io::Result<PathBuf>,
) -> Option<(PathBuf, bool)> {
    let work = resolve(workdir).ok()?;
    projects
        .iter()
        .filter(|(path, _)| Path::new(path).is_absolute())
        .filter_map(|(path, v)| {
            let decision = v
                .as_bool()
                .or_else(|| v.get("trusted").and_then(Value::as_bool))?;
            let root = resolve(Path::new(path)).ok()?;
            work.starts_with(&root).then_some((root, decision))
        })
        .max_by_key(|(root, _)| root.components().count())
}

/// The trusted folder that contains `cfg.workdir`: the deepest registered one, unless that
/// one is a declined folder. Project instructions and skills are read only from this folder
/// and below.
pub(crate) fn trusted_root(cfg: &Config) -> Option<PathBuf> {
    trust_root(&cfg.projects, &cfg.workdir).and_then(|(root, trusted)| trusted.then_some(root))
}

/// Held by tests that raise a signal. `cargo test` runs tests as threads of one process,
/// so every live watcher sees the signal, and a second one ends the process. Take it
/// before creating the agent, so that the agent is dropped first.
#[cfg(all(test, unix))]
pub(crate) static SIGNAL_TESTS: tokio::sync::Mutex<()> = tokio::sync::Mutex::const_new(());

#[cfg(test)]
mod tests {
    use super::*;
    use crate::providers::ModelErrorKind;
    use crate::session::{ParentSnapshot, failpoint};
    use crate::switch_undo::SwitchUndo;

    /// A session saved when it is needed has the same files as one saved at once.
    #[cfg(feature = "cli")]
    #[test]
    fn a_session_saved_later_has_the_same_files() {
        let append = |text: &str| Some(PromptOverride::Append(text.into()));
        let replace = |text: &str| Some(PromptOverride::Replace(text.into()));
        for change in [None, append("extra"), replace("see {transcript_path}")] {
            for no_tools in [false, true] {
                let home = tempfile::tempdir().unwrap();
                let root = home.path().join("sessions");
                let mut cfg = Config::defaults(true);
                cfg.auth = "none".into();
                cfg.no_tools = no_tools;
                let build = |later: bool, move_it: bool| {
                    let mut builder = Agent::create(&root, cfg.clone())
                        .barehand_home(home.path())
                        .interactive(true);
                    if let Some(change) = change.clone() {
                        builder = builder.prompt_override(change);
                    }
                    if !later {
                        return builder.build().unwrap();
                    }
                    let mut agent = builder.save_when_needed().build().unwrap();
                    let (dir, key) = (agent.session.dir.clone(), agent.session.cache_key.clone());
                    assert!(!dir.exists());
                    assert!(!default_trace_dir(home.path(), &agent.meta().session_id).exists());
                    if move_it {
                        std::fs::create_dir_all(&dir).unwrap();
                    }
                    agent.save_new_session().unwrap();
                    assert_eq!(agent.session.dir != dir, move_it);
                    assert_eq!(agent.session.cache_key.as_str(), key.as_str());
                    agent
                };
                let contents = |agent: &Agent| {
                    let dir = &agent.session.dir;
                    let read = |name: &str| {
                        let text = std::fs::read_to_string(dir.join(name)).unwrap();
                        text.replace(&*dir.to_string_lossy(), "DIR")
                    };
                    let mut meta: Value = serde_json::from_str(&read(".state/meta.json")).unwrap();
                    assert_eq!(meta["session_id"], agent.session.session_id.as_str());
                    assert_eq!(meta["cache_key"], agent.session.cache_key.as_str());
                    if change.is_some() {
                        let sha = sha256_hex(agent.system_prompt.as_bytes());
                        assert_eq!(meta["prompt_sha"], sha);
                    }
                    for own in ["session_id", "cache_key", "prompt_sha", "t0", "save_id"] {
                        meta.as_object_mut().unwrap().remove(own);
                    }
                    let prompt = std::fs::read_to_string(dir.join("prompt.md")).unwrap();
                    assert_eq!(prompt, agent.system_prompt);
                    assert!(agent.trace.is_some() && agent.journal.is_on());
                    let files = ["prompt.md", "config.json", "transcript.json"].map(read);
                    let good = read(".state/transcript.last_good.json");
                    let folders = ["log/outputs", ".state/images"].map(|d| dir.join(d).is_dir());
                    (meta, files, good, folders)
                };
                let at_once = contents(&build(false, false));
                assert_eq!(contents(&build(true, false)), at_once, "{change:?}");
                assert_eq!(contents(&build(true, true)), at_once, "{change:?}, moved");
            }
        }
    }

    /// The directory of a session that is not on disk yet can be another one's.
    #[cfg(feature = "cli")]
    #[test]
    fn a_session_not_saved_yet_reports_no_edits_of_another() {
        let home = tempfile::tempdir().unwrap();
        let mut cfg = Config::defaults(true);
        cfg.auth = "none".into();
        let events = Arc::new(std::sync::Mutex::new(Vec::new()));
        let sink = events.clone();
        let mut agent = Agent::create(home.path().join("sessions"), cfg)
            .barehand_home(home.path())
            .on_event(move |e| sink.lock().unwrap().push(e))
            .save_when_needed()
            .build()
            .unwrap();
        let state = agent.session.state_dir();
        std::fs::create_dir_all(&state).unwrap();
        std::fs::write(state.join("stale_edit.abc.json"), "[]").unwrap();
        let list = state.join("switch_edits.unreported");
        std::fs::write(&list, "stale_edit.abc.json\n").unwrap();
        assert_eq!(unreported_edits(&state).unwrap().len(), 1);
        agent.hold_edit_reports(true);
        assert!(!agent.hold_edit_reports(false));
        assert!(events.lock().unwrap().is_empty());
        assert!(list.exists());
    }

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

    #[test]
    fn an_image_has_the_limit_of_the_api_host_wherever_it_is_checked() {
        let root = tempfile::TempDir::new().unwrap();
        let mut image = b"\x89PNG\r\n\x1a\n\0\0\0\rIHDR\0\0\0\x01\0\0\0\x01\x08\x06\0\0\0".to_vec();
        for (api_base, image_max_bytes, limit) in [
            (None, None, 7_864_320),
            (Some("http://127.0.0.1:9"), None, 3_932_160),
            (None, Some(100), 100),
        ] {
            let mut cfg = Config::defaults(false);
            cfg.provider = ProviderKind::Anthropic;
            cfg.auth = "none".into();
            cfg.api_base = api_base.map(String::from);
            cfg.image_max_bytes = image_max_bytes;
            cfg.workdir = root.path().to_path_buf();
            let mut agent = Agent::create(root.path().join("sessions"), cfg)
                .barehand_home(root.path())
                .build()
                .unwrap();
            agent.start().unwrap();
            for (size, fits) in [(limit, true), (limit + 1, false)] {
                let case = format!("{api_base:?}, {image_max_bytes:?}, {size}");
                image.resize(size, 0);
                let path = format!("{size}.png");
                std::fs::write(root.path().join(&path), &image).unwrap();
                // An attachment.
                let read = agent.image_reader().read(&path);
                assert_eq!(read.is_ok(), fits, "attached: {case}");
                // The wire copy, here of a block without a snapshot.
                let items = [json!({"role": "user", "content": [
                    {"type": "image", "path": path}]})];
                let body = crate::providers::anthropic::build_body(&SendContext {
                    cfg: &agent.cfg,
                    meta: &agent.session.meta,
                    system_prompt: "",
                    tools: &[],
                    items: &items,
                    workdir: &agent.cfg.workdir,
                    images_dir: &agent.store.images_dir,
                    trace: None,
                    observer: None,
                    on_abandoned: None,
                    cancel: agent.cancel.clone(),
                });
                let sent = &body["messages"][0]["content"][0]["type"];
                assert_eq!(sent == "image", fits, "sent: {case}");
                // An edit of the transcript.
                std::fs::write(
                    agent.session.dir.join("transcript.json"),
                    json!(items).to_string(),
                )
                .unwrap();
                let seen = agent.load_edit("mid-turn").unwrap();
                assert!(matches!(seen, EditSeen::Adopted { .. }), "{case}");
                let snapshot = &agent.store.items[0]["content"][0]["snapshot"];
                assert_eq!(snapshot["sha256"].is_string(), fits, "edited: {case}");
                assert_eq!(snapshot["error"].is_string(), !fits, "edited: {case}");
            }
        }
    }

    #[test]
    fn request_settings_have_the_image_limit_in_effect() {
        let root = tempfile::TempDir::new().unwrap();
        let mut cfg = Config::defaults(false);
        cfg.provider = ProviderKind::Anthropic;
        cfg.auth = "none".into();
        cfg.api_base = Some("http://127.0.0.1:9".into());
        cfg.workdir = root.path().to_path_buf();
        let mut agent = Agent::create(root.path().join("sessions"), cfg)
            .barehand_home(root.path())
            .build()
            .unwrap();
        let by_default = agent.request_settings();
        agent.cfg.image_max_bytes = Some(3_932_160);
        assert_eq!(agent.request_settings(), by_default);
        // The default before it depended on the host.
        agent.cfg.image_max_bytes = Some(5 * 1024 * 1024);
        assert_ne!(agent.request_settings(), by_default);
    }

    #[test]
    fn skipped_context_is_not_reported_for_a_blank_task() {
        let root = tempfile::TempDir::new().unwrap();
        let work = root.path().join("work");
        std::fs::create_dir(&work).unwrap();
        std::fs::write(work.join("AGENTS.md"), "rules").unwrap();
        for (task, reports) in [(" \n", 0), ("go", 1)] {
            let mut cfg = Config::defaults(false);
            cfg.auth = "none".into();
            cfg.api_base = Some("http://127.0.0.1:9/v1".into());
            cfg.workdir = work.clone();
            let count = Arc::new(std::sync::atomic::AtomicUsize::new(0));
            let seen = count.clone();
            let agent = Agent::create(root.path().join("sessions"), cfg)
                .barehand_home(root.path().join("home"))
                .task(task)
                .on_context_skipped(move |_| {
                    seen.fetch_add(1, Ordering::SeqCst);
                })
                .build()
                .unwrap();
            assert_eq!(agent.first_message().is_ok(), reports == 1);
            assert_eq!(count.load(Ordering::SeqCst), reports, "{task:?}");
        }
    }

    #[tokio::test]
    async fn a_crash_at_any_write_of_a_rollback_still_excuses_a_cache_miss() {
        let mut session = Crashable::new(None, None);
        // `hello` was accepted, then the transcript was edited.
        let state = session.dir.join(".state");
        let transcript = session.dir.join("transcript.json");
        std::fs::copy(&transcript, state.join("transcript.last_good.json")).unwrap();
        let mut agent = session.open(false, None).unwrap();
        agent.start().unwrap();
        let mut items = agent.items().to_vec();
        items.push(agent.provider.user_message(&["edit"]));
        std::fs::write(&transcript, json!({"items": items}).to_string()).unwrap();
        assert!(agent.sync_transcript("between turns").unwrap());
        agent.commit(false).unwrap();
        assert!(agent.meta().transcript_edit_pending);
        drop(agent);
        session.save();

        let err = ModelError::new(ModelErrorKind::HttpStatus {
            status: 400,
            body: "Invalid 'input[1].content'".into(),
            retry_after: None,
        });
        for crash_at in 0.. {
            session.restore();
            let mut agent = session.open(false, None).unwrap();
            agent.start().unwrap();
            assert!(agent.meta().transcript_edit_pending);
            failpoint::arm(None, crash_at);
            let result = agent.recover_model_error(&err);
            let writes = failpoint::disarm();
            drop(agent);

            let mut agent = session.open(false, None).unwrap();
            agent.start().unwrap();
            let meta = agent.meta();
            assert!(
                meta.prefix_changed || meta.transcript_edit_pending,
                "write {crash_at}"
            );
            if writes <= crash_at {
                assert_eq!(result.unwrap(), Recovery::Retry);
                assert!(!meta.transcript_edit_pending, "rolled back");
                assert!(crash_at >= 4, "{crash_at}");
                break;
            }
            assert!(result.is_err(), "write {crash_at}");
        }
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

    /// The save blocks the only thread, so the watcher sees the signal only afterwards.
    #[cfg(unix)]
    #[tokio::test]
    async fn a_signal_during_the_final_save_decides_the_exit_code_unless_the_run_failed() {
        let _serial = SIGNAL_TESTS.lock().await;
        let (int, term, hup) = (libc::SIGINT, libc::SIGTERM, libc::SIGHUP);
        for (task, status, earlier, sig, recorded, code) in [
            ("task", SessionStatus::StoppedMaxTurns, 0, term, term, 143),
            // `SIGHUP` replaces a `SIGINT` that is already recorded.
            ("task", SessionStatus::StoppedMaxTurns, int, hup, hup, 129),
            (" ", SessionStatus::Error, 0, term, term, 1),
        ] {
            let root = tempfile::TempDir::new().unwrap();
            let mut cfg = Config::defaults(false);
            cfg.auth = "none".into();
            cfg.workdir = root.path().to_path_buf();
            cfg.max_turns = Some(0);
            let mut agent = Agent::create(root.path().join("sessions"), cfg)
                .barehand_home(root.path())
                .task(task)
                .build()
                .unwrap();
            // SAFETY: undoes a `nohup` of the test runner, with which `SIGHUP` is not handled.
            if signal_ignored(libc::SIGHUP) {
                unsafe { libc::signal(libc::SIGHUP, libc::SIG_DFL) };
            }
            agent.handle_signals().unwrap();
            agent.signal.store(earlier, Ordering::SeqCst);
            let meta_path = agent.session().meta_path();
            let saved_status = move || {
                let meta = std::fs::read(&meta_path).unwrap();
                serde_json::from_slice::<Value>(&meta).unwrap()["status"].clone()
            };
            let want = json!(crate::journal::status_name(status));
            let (now, last) = (saved_status.clone(), want.clone());
            let raised = Arc::new(std::sync::atomic::AtomicBool::new(false));
            let once = raised.clone();
            // The first write after the final status was saved.
            failpoint::watch(Some(Box::new(move || {
                if now() == last && !once.swap(true, Ordering::SeqCst) {
                    // SAFETY: the handler is installed, so this only wakes the watcher.
                    unsafe { libc::raise(sig) };
                }
            })));
            let out = agent.run_headless().await.unwrap();
            failpoint::watch(None);
            assert!(raised.load(Ordering::SeqCst), "{status:?}");
            assert_eq!(agent.signal.load(Ordering::SeqCst), recorded);
            assert_eq!((out.status, out.exit_code), (status, code));
            assert_eq!(saved_status(), want);
        }
    }

    /// The watcher is held up long after the signal arrived, as on a very busy machine.
    #[cfg(unix)]
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn a_finished_run_waits_for_a_delayed_signal_watcher() {
        let _serial = SIGNAL_TESTS.lock().await;
        let root = tempfile::TempDir::new().unwrap();
        let mut cfg = Config::defaults(false);
        cfg.auth = "none".into();
        cfg.workdir = root.path().to_path_buf();
        cfg.max_turns = Some(0);
        let mut agent = Agent::create(root.path().join("sessions"), cfg)
            .barehand_home(root.path())
            .task("task")
            .build()
            .unwrap();
        agent.handle_signals().unwrap();
        let gate = agent
            .signal_task
            .lock()
            .unwrap()
            .as_ref()
            .unwrap()
            .stopped
            .clone();
        let meta_path = agent.session().meta_path();
        let mut holder = None;
        failpoint::watch(Some(Box::new(move || {
            let meta = std::fs::read_to_string(&meta_path).unwrap();
            if holder.is_none() && meta.contains("stopped_max_turns") {
                let gate = gate.clone();
                let (locked, wait) = std::sync::mpsc::channel();
                holder = Some(std::thread::spawn(move || {
                    // The watcher needs this lock to record a signal.
                    let _held = gate.lock().unwrap();
                    locked.send(()).unwrap();
                    std::thread::sleep(Duration::from_millis(500));
                }));
                wait.recv().unwrap();
                // SAFETY: the handler is installed, so this only wakes the watcher.
                unsafe { libc::raise(libc::SIGTERM) };
            }
        })));
        let out = agent.run_headless().await.unwrap();
        failpoint::watch(None);
        assert_eq!(out.status, SessionStatus::StoppedMaxTurns);
        assert_eq!(out.exit_code, 143);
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

    /// A host may keep an interrupted agent and start another: once the old watcher is
    /// stopped, the next signal is the first one again.
    #[cfg(unix)]
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn a_stopped_watcher_leaves_the_next_signal_to_the_next_agent() {
        async fn interrupt(agent: &mut Agent, sig: libc::c_int) {
            agent.handle_signals().unwrap();
            // SAFETY: the handler is installed, so this only wakes the watchers.
            unsafe { libc::raise(sig) };
            tokio::time::timeout(Duration::from_secs(30), agent.cancel.cancelled())
                .await
                .expect("the signal cancels the run");
            let out = agent.run_headless().await.unwrap();
            assert_eq!(out.status, SessionStatus::Interrupted);
            assert_eq!(out.exit_code, 128 + sig);
        }
        let _serial = SIGNAL_TESTS.lock().await;
        let root = tempfile::TempDir::new().unwrap();
        let mut cfg = Config::defaults(false);
        cfg.auth = "none".into();
        cfg.workdir = root.path().to_path_buf();
        let build = || {
            Agent::create(root.path().join("sessions"), cfg.clone())
                .barehand_home(root.path())
                .task("task")
                .build()
                .unwrap()
        };
        let mut old = build();
        old.stop_handling_signals();
        interrupt(&mut old, libc::SIGTERM).await;
        old.stop_handling_signals();

        // With the old watcher still running, this signal would end the process.
        let mut new = build();
        interrupt(&mut new, libc::SIGINT).await;
        assert_eq!(old.signal.load(Ordering::SeqCst), libc::SIGTERM);
    }

    /// The watcher is stopped while its poll, on another thread, already holds a signal that
    /// would be the second one. The abort is left out: it cannot end a running poll.
    #[cfg(unix)]
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn a_watcher_stopped_in_the_middle_of_a_poll_does_not_act() {
        let _serial = SIGNAL_TESTS.lock().await;
        let cancel = CancellationToken::new();
        let signal = Arc::new(AtomicI32::new(libc::SIGTERM));
        let watcher = watch_signals(cancel.clone(), signal.clone()).unwrap();
        {
            let mut stopped = watcher.stopped.lock().unwrap();
            // SAFETY: the handler is installed, so this only wakes the watcher.
            unsafe { libc::raise(libc::SIGINT) };
            // Time for the watcher to take the signal and wait for the lock.
            std::thread::sleep(Duration::from_millis(200));
            *stopped = true;
        }
        tokio::time::timeout(Duration::from_secs(30), watcher.task)
            .await
            .expect("the watcher ends on its own")
            .unwrap();
        assert_eq!(signal.load(Ordering::SeqCst), libc::SIGTERM);
        assert!(!cancel.is_cancelled());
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

    /// Whatever write is the last, the next start has the old history or the compacted one, and
    /// the accepted one stays as it was.
    #[test]
    fn a_crash_while_a_compacted_history_is_saved_loses_nothing() {
        let note = |text: &str| json!({"type": "message", "role": "user", "content": text});
        let (old, new) = (
            vec![note("task"), note("old")],
            vec![note("task"), note("s")],
        );
        let mut crashes = 0;
        loop {
            let root = tempfile::TempDir::new().unwrap();
            let mut cfg = Config::defaults(false);
            cfg.auth = "none".into();
            cfg.workdir = root.path().to_path_buf();
            let mut agent = Agent::create(root.path().join("sessions"), cfg.clone())
                .barehand_home(root.path())
                .build()
                .unwrap();
            let dir = agent.session.dir.clone();
            agent.start().unwrap();
            old.iter().for_each(|item| agent.push_item(item.clone()));
            agent.commit(true).unwrap();
            let last_good = std::fs::read(&agent.store.last_good_path).unwrap();
            let mut left = crashes;
            agent.store.set_crash_hook(move |_| {
                left -= 1;
                left < 0
            });
            let result = agent.replace_history(new.clone(), 100);
            drop(agent);

            let mut agent = Agent::open(&dir)
                .barehand_home(root.path())
                .config(cfg)
                .build()
                .unwrap();
            agent.start().unwrap();
            let is_new = agent.items() == new;
            assert!(is_new || agent.items() == old, "{crashes}");
            assert_eq!(agent.meta().transcript_edit_pending, is_new, "{crashes}");
            assert_eq!(
                std::fs::read(&agent.store.last_good_path).unwrap(),
                last_good
            );
            if result.is_ok() {
                assert!(is_new);
                break;
            }
            crashes += 1;
        }
        assert!(crashes >= 3, "{crashes}");
    }

    #[cfg(feature = "cli")]
    #[test]
    fn a_compaction_and_its_rollback_report_the_new_size_of_the_context() {
        // After an edit, the compaction cannot be undone, and `last_good` is restored.
        for edited in [false, true] {
            let root = tempfile::TempDir::new().unwrap();
            let mut cfg = Config::defaults(false);
            cfg.auth = "none".into();
            cfg.workdir = root.path().to_path_buf();
            let sizes = Arc::new(std::sync::Mutex::new(Vec::new()));
            let sink = sizes.clone();
            let mut agent = Agent::create(root.path().join("sessions"), cfg)
                .barehand_home(root.path())
                .on_counted(move |agent| sink.lock().unwrap().push(agent.context_tokens()))
                .build()
                .unwrap();
            agent.start().unwrap();
            for text in ["task", &"old ".repeat(20_000)] {
                agent.push_item(agent.provider.user_message(&[text]));
            }
            agent.commit(true).unwrap();
            agent.session.meta.last_context_tokens = 20_000;
            assert_eq!(agent.context_tokens(), 20_000);

            let compacted = ["task", "s"].map(|text| agent.provider.user_message(&[text]));
            let after = agent.replace_history(compacted.into(), 20_000).unwrap();
            let after = after.unwrap();
            assert!(after < 10_000, "{after}");
            assert_eq!(*sizes.lock().unwrap(), [after]);

            if edited {
                let mut items = agent.items().to_vec();
                items.push(agent.provider.user_message(&["edit"]));
                let transcript = agent.session.dir.join("transcript.json");
                std::fs::write(&transcript, json!({"items": items}).to_string()).unwrap();
                assert!(agent.sync_transcript("before the call").unwrap());
                assert!(agent.context_tokens() < 10_000);
            }
            let err = ModelError::new(ModelErrorKind::HttpStatus {
                status: 400,
                body: "Invalid 'input[1].content'".into(),
                retry_after: None,
            });
            assert_eq!(agent.recover_model_error(&err).unwrap(), Recovery::Retry);
            let sizes = sizes.lock().unwrap();
            assert_eq!(sizes.len(), 2, "edited: {edited}");
            assert!(sizes[1] >= 20_000, "edited: {edited}, {sizes:?}");
        }
    }

    #[test]
    fn the_limit_starts_a_compaction_again_within_the_window() {
        let root = tempfile::TempDir::new().unwrap();
        let mut cfg = Config::defaults(false);
        cfg.auth = "none".into();
        cfg.workdir = root.path().to_path_buf();
        cfg.context_window = Some(200_000);
        cfg.compaction.enabled = true;
        let mut agent = Agent::create(root.path().join("sessions"), cfg)
            .barehand_home(root.path())
            .build()
            .unwrap();
        let now = agent.store.estimate_tokens();
        let over = |agent: &mut Agent, tokens| {
            agent.session.meta.last_context_tokens = tokens;
            agent.session.meta.last_context_estimate = now;
            agent.is_over_compaction_limit()
        };
        assert!(!over(&mut agent, 183_000));
        assert!(over(&mut agent, 184_000));
        agent.wait_to_compact_again(184_000);
        assert!(!over(&mut agent, 191_000));
        assert!(over(&mut agent, 193_000));
        // Once the context was small again, it starts at the limit.
        assert!(!over(&mut agent, 50_000));
        assert!(over(&mut agent, 184_000));
    }

    /// An operation to crash. It calls its second argument once its setup is done.
    type Op<'a> = dyn Fn(&Crashable, &dyn Fn()) -> Result<(), AgentError> + 'a;

    /// A session on disk that crash tests put back before every run.
    struct Crashable {
        root: tempfile::TempDir,
        dir: PathBuf,
        files: Vec<(PathBuf, Vec<u8>)>,
    }

    impl Crashable {
        /// A session with a message, after `change` was applied to its prompt (the caller's own
        /// with `own_prompt`).
        fn new(own_prompt: Option<&str>, change: Option<&str>) -> Self {
            let root = tempfile::tempdir().unwrap();
            let dir = root.path().join("session");
            std::fs::create_dir_all(&dir).unwrap();
            if let Some(own) = own_prompt {
                std::fs::write(dir.join("prompt.md"), own).unwrap();
            }
            let mut this = Self {
                root,
                dir,
                files: Vec::new(),
            };
            let mut agent = this.open(false, change).unwrap();
            agent.submit_user_message("hello").unwrap();
            drop(agent);
            this.save();
            this
        }

        /// Makes the files as they are now the ones `restore` puts back.
        fn save(&mut self) {
            self.files.clear();
            for dir in [self.dir.clone(), self.dir.join(".state")] {
                for entry in std::fs::read_dir(dir).unwrap() {
                    let path = entry.unwrap().path();
                    if path.is_file() && !path.ends_with("session.lock") {
                        self.files
                            .push((path.clone(), std::fs::read(path).unwrap()));
                    }
                }
            }
        }

        fn open(&self, no_tools: bool, append: Option<&str>) -> Result<Agent, AgentError> {
            let mut cfg = Config::defaults(false);
            cfg.auth = "none".into();
            cfg.workdir = self.root.path().to_path_buf();
            cfg.no_tools = no_tools;
            cfg.provider = recorded_format(&self.dir)?.unwrap_or_default();
            let mut b = Agent::open(&self.dir)
                .barehand_home(self.root.path().join("home"))
                .config(cfg);
            if let Some(text) = append {
                b = b.prompt_override(PromptOverride::Append(text.into()));
            }
            b.build()
        }

        fn restore(&self) {
            for dir in [&self.dir, &self.dir.join(".state")] {
                for entry in std::fs::read_dir(dir).unwrap() {
                    let path = entry.unwrap().path();
                    if path.is_file() && !path.ends_with("session.lock") {
                        std::fs::remove_file(path).unwrap();
                    }
                }
            }
            for (path, bytes) in &self.files {
                std::fs::write(path, bytes).unwrap();
            }
        }

        /// What must hold on the next opens, wherever the last process died.
        fn check(&self, own_prompt: Option<&str>, at: &str) {
            let read = || std::fs::read_to_string(self.dir.join("prompt.md")).unwrap();
            let mut agent = self.open(false, None).expect(at);
            let prompt = read();
            let meta = agent.meta().clone();
            assert_eq!(meta.prompt_pending, None, "{at}");
            if let Some(PromptOverride::Append(text)) = &meta.prompt_override {
                // The recorded override is the one in the file, and the file is known as ours.
                assert!(prompt.ends_with(&format!("\n{text}\n")), "{at}: {prompt}");
                assert_eq!(meta.prompt_sha, Some(sha256_hex(prompt.as_bytes())), "{at}");
            }
            agent.start().expect(at);
            let items = serde_json::to_string(agent.items()).unwrap();
            assert!(items.contains("hello"), "{at}: {items}");
            assert_format_is_known(&agent, at);
            drop(agent);

            drop(self.open(false, Some("LAST")).expect(at));
            let prompt = read();
            assert!(prompt.ends_with("\nLAST\n"), "{at}: {prompt}");
            for gone in ["FIRST", "SECOND"] {
                assert!(!prompt.contains(gone), "{at}: {prompt}");
            }
            if let Some(own) = own_prompt {
                assert_eq!(prompt, format!("{own}\nLAST\n"), "{at}");
            }
        }

        /// What must hold for a fork, whatever happened to this session while it was made.
        fn check_fork(&self, child: &Session, case: &str) {
            let read = || std::fs::read_to_string(child.dir.join("prompt.md")).unwrap();
            let Some(PromptOverride::Append(text)) = &child.meta.prompt_override else {
                panic!("{case}: {:?}", child.meta.prompt_override);
            };
            assert!(read().ends_with(&format!("\n{text}\n")), "{case}");
            assert_eq!(
                child.meta.prompt_sha,
                Some(sha256_hex(read().as_bytes())),
                "{case}"
            );
            assert_eq!(child.meta.prompt_pending, None, "{case}");

            let mut cfg = Config::defaults(false);
            cfg.auth = "none".into();
            cfg.provider = child.meta.transcript_format.unwrap_or_default();
            let agent = Agent::open(&child.dir)
                .barehand_home(self.root.path().join("home"))
                .config(cfg)
                .prompt_override(PromptOverride::Append("THIRD".into()))
                .build()
                .expect(case);
            drop(agent);
            let prompt = read();
            assert!(prompt.ends_with("\nTHIRD\n"), "{case}: {prompt}");
            assert!(!prompt.contains("FIRST"), "{case}: {prompt}");
            assert!(!prompt.contains("SECOND"), "{case}: {prompt}");
        }

        /// Runs `op` with a crash before each of its writes. Returns the number of writes of a run without a crash.
        fn crash_everywhere(
            &self,
            name: &str,
            fail_at: Option<usize>,
            own_prompt: Option<&str>,
            op: &Op,
        ) -> usize {
            for crash_at in fail_at.map_or(0, |f| f + 1).. {
                self.restore();
                let result = op(self, &|| failpoint::arm(fail_at, crash_at));
                let writes = failpoint::disarm();
                self.check(
                    own_prompt,
                    &format!("{name}, failed write {fail_at:?}, crash at {crash_at}"),
                );
                if writes <= crash_at {
                    assert_eq!(result.is_ok(), fail_at.is_none(), "{name}: {fail_at:?}");
                    return writes;
                }
            }
            unreachable!()
        }
    }

    #[tokio::test]
    async fn a_crash_at_any_write_of_a_prompt_change_is_recovered() {
        let generated = Crashable::new(None, Some("FIRST"));
        let reopen = |no_tools, append: Option<&'static str>| {
            move |s: &Crashable, arm: &dyn Fn()| {
                arm();
                s.open(no_tools, append).map(drop)
            }
        };
        let writes =
            generated.crash_everywhere("append", None, None, &reopen(false, Some("SECOND")));
        assert!(writes >= 3, "{writes}");
        generated.crash_everywhere("no tools", None, None, &reopen(true, None));
        generated.crash_everywhere("both", None, None, &reopen(true, Some("SECOND")));
        let writes = generated.crash_everywhere("missing prompt", None, None, &|s, arm| {
            std::fs::remove_file(s.dir.join("prompt.md"))?;
            arm();
            s.open(false, None).map(drop)
        });
        assert!(writes >= 3, "{writes}");

        let own = Some("CUSTOM\n");
        let container = Crashable::new(own, None);
        container.crash_everywhere("own prompt", None, own, &reopen(false, Some("SECOND")));
        let container = Crashable::new(own, Some("FIRST"));
        container.crash_everywhere(
            "own prompt again",
            None,
            own,
            &reopen(false, Some("SECOND")),
        );
    }

    #[tokio::test]
    async fn a_crash_at_any_write_of_an_api_switch_or_its_rollback_is_recovered() {
        let session = Crashable::new(None, Some("FIRST"));
        let switch = |s: &Crashable, arm: &dyn Fn()| {
            let mut agent = s.open(false, None)?;
            agent.start()?;
            let client = LazyClient::new("http://127.0.0.1:1");
            let provider = AnyProvider::Anthropic(AnthropicProvider::new(client, None));
            arm();
            agent.switch_api(ProviderKind::Anthropic, provider)
        };
        // undo record, prompt.md, transcript.json, last_good, meta.json, and the removal of the
        // undo record with its sync
        let writes = session.crash_everywhere("switch", None, None, &switch);
        assert_eq!(writes, 7);
        // One write fails, the switch rolls back, and the process dies during that.
        for fail_at in 0..writes {
            let total = session.crash_everywhere("switch", Some(fail_at), None, &switch);
            // Nothing to undo before the first write.
            assert!(
                total > fail_at + if fail_at == 0 { 0 } else { 3 },
                "failed write {fail_at}: {total}"
            );
        }
    }

    #[tokio::test]
    async fn a_fork_during_a_prompt_change_is_consistent() {
        let parent = Crashable::new(None, Some("FIRST"));
        let forks = parent.root.path().join("forks");
        // Another process changes the prompt just before read `at`, and is done with it or
        // stopped before one of its writes when the fork reads on.
        for at in 0..6 {
            for stop in [0, 1, 2, usize::MAX] {
                let case = format!("read {at}, stopped at write {stop}");
                parent.restore();
                let mut reads = 0;
                let child =
                    Session::fork_with_reader(&parent.dir, &forks, generate_session_id, |path| {
                        if reads == at {
                            failpoint::arm(None, stop);
                            let _ = parent.open(false, Some("SECOND"));
                            failpoint::disarm();
                        }
                        reads += 1;
                        std::fs::read(path)
                    })
                    .expect(&case);
                parent.check_fork(&child, &case);
            }
        }
    }

    /// The files a fork reads, as they were at one moment.
    #[derive(Clone, PartialEq)]
    struct Files {
        meta: Vec<u8>,
        prompt: Vec<u8>,
        transcript: Vec<u8>,
        last_good: Vec<u8>,
        undo: Option<Vec<u8>>,
    }

    impl Files {
        fn of(dir: &Path) -> Self {
            let read = |name: &str| std::fs::read(dir.join(name)).unwrap();
            Self {
                meta: read(".state/meta.json"),
                prompt: read("prompt.md"),
                transcript: read("transcript.json"),
                last_good: read(".state/transcript.last_good.json"),
                undo: std::fs::read(dir.join(".state/switch_undo.json")).ok(),
            }
        }

        /// What a fork makes of them: an unfinished switch is undone. `meta` is reduced to
        /// what [`Meta`] holds, which leaves out the `save_id`.
        fn undone(&self) -> Self {
            let mut snapshot = ParentSnapshot {
                meta: self.meta.clone(),
                prompt: Some(self.prompt.clone()),
                transcript: Some(self.transcript.clone()),
                last_good: Some(self.last_good.clone()),
                edits_set_aside: Vec::new(),
            };
            if let Some(undo) = &self.undo {
                let undo = SwitchUndo::parse(undo).unwrap();
                snapshot.undo_switch(&undo).unwrap();
            }
            let meta: Meta = serde_json::from_slice(&snapshot.meta).unwrap();
            Self {
                meta: serde_json::to_vec(&meta).unwrap(),
                prompt: snapshot.prompt.unwrap(),
                transcript: snapshot.transcript.unwrap(),
                last_good: snapshot.last_good.unwrap(),
                undo: None,
            }
        }

        fn get(&self, path: &Path) -> std::io::Result<Vec<u8>> {
            let found = match path.file_name().unwrap().to_str().unwrap() {
                "meta.json" => &self.meta,
                "prompt.md" => &self.prompt,
                "transcript.json" => &self.transcript,
                "transcript.last_good.json" => &self.last_good,
                "switch_undo.json" => match &self.undo {
                    Some(undo) => undo,
                    None => return Err(std::io::ErrorKind::NotFound.into()),
                },
                "switch_edits.unreported" => return Err(std::io::ErrorKind::NotFound.into()),
                other => panic!("{other}"),
            };
            Ok(found.clone())
        }
    }

    /// Every way to spread `reads` reads over `states` successive states of the files.
    fn schedules(reads: usize, states: usize) -> Vec<Vec<usize>> {
        let mut all = vec![vec![]];
        for _ in 0..reads {
            all = all
                .into_iter()
                .flat_map(|s: Vec<usize>| {
                    (s.last().copied().unwrap_or(0)..states).map(move |next| {
                        let mut s = s.clone();
                        s.push(next);
                        s
                    })
                })
                .collect();
        }
        all
    }

    fn items_of(raw: &[u8]) -> Vec<Value> {
        let doc: Value = serde_json::from_slice(raw).unwrap();
        doc["items"].as_array().unwrap().clone()
    }

    fn is_responses_format(items: &[Value]) -> bool {
        let typed = items.iter().filter(|i| i["type"] == "message").count();
        assert!(typed == 0 || typed == items.len(), "{items:?}");
        typed > 0
    }

    /// The session's provider is the one whose format its history is in.
    fn assert_format_is_known(agent: &Agent, case: &str) {
        let responses = agent.cfg.provider == ProviderKind::OpenaiResponses;
        assert_eq!(is_responses_format(agent.items()), responses, "{case}");
    }

    /// Forks a session at every point of what its agent does to the transcript.
    struct ForkRace {
        parent: Crashable,
        /// The transcripts the API accepted. A cache anchor is the length of one, and holds
        /// only for a transcript that starts with it.
        accepted: Vec<Vec<Value>>,
        /// States already forked from, without the `save_id`.
        forked: Vec<(Value, Files)>,
    }

    impl ForkRace {
        fn new() -> Self {
            Self {
                parent: Crashable::new(None, Some("FIRST")),
                accepted: Vec::new(),
                forked: Vec::new(),
            }
        }

        fn say(agent: &mut Agent, role: &str, text: &str) {
            let item = match role {
                "user" => agent.provider.user_message(&[text]),
                _ => json!({
                    "type": "message",
                    "role": "assistant",
                    "content": [{"type": "output_text", "text": text, "annotations": []}],
                }),
            };
            agent.push_item(item);
        }

        /// What the loop does when the API accepts a request and answers it.
        fn accept(&mut self, agent: &mut Agent, answer: &str) {
            let meta_path = agent.session.meta_path();
            let sent = agent.store.items.clone();
            agent
                .store
                .confirm_accepted(&mut agent.session.meta, &meta_path)
                .unwrap();
            agent.session.meta.cache_anchors.push(sent.len());
            self.accepted.push(sent);
            Self::say(agent, "assistant", answer);
            agent.commit(false).unwrap();
        }

        /// Another program shortens the second item, and the agent adopts that.
        fn edit(agent: &mut Agent) {
            let mut items = agent.store.items.clone();
            items[1]["content"][0]["text"] = json!("x");
            let bytes = TranscriptStore::serialize_items(&items).unwrap();
            std::fs::write(&agent.store.path, bytes).unwrap();
            let workdir = agent.cfg.workdir.clone();
            let meta = &mut agent.session.meta;
            agent
                .store
                .load_if_edited(meta, &workdir, 1 << 20, "between turns")
                .unwrap();
            assert!(meta.transcript_edit_pending);
            assert_eq!(meta.prev_cache_anchors, [1, 3]);
        }

        /// The session from its start, with two accepted turns.
        fn two_turns(&mut self) -> Agent {
            self.parent.restore();
            self.accepted.clear();
            let mut agent = self.parent.open(false, None).unwrap();
            agent.start().unwrap();
            self.accept(&mut agent, "a long first answer");
            Self::say(&mut agent, "user", "more");
            self.accept(&mut agent, "a second answer");
            agent.commit(true).unwrap();
            assert_eq!(agent.meta().cache_anchors, [1, 3]);
            agent
        }

        /// Runs `op` on an agent with two accepted turns, and forks between its writes.
        /// Returns how many states of the files it saw.
        fn run(&mut self, name: &str, op: impl FnOnce(&mut Self, &mut Agent)) -> usize {
            let mut agent = self.two_turns();
            let states = std::rc::Rc::new(std::cell::RefCell::new(Vec::<Files>::new()));
            let record = {
                let (states, dir) = (states.clone(), self.parent.dir.clone());
                move || {
                    let now = Files::of(&dir);
                    let mut states = states.borrow_mut();
                    if states.last() != Some(&now) {
                        states.push(now);
                    }
                }
            };
            failpoint::watch(Some(Box::new(record.clone())));
            op(self, &mut agent);
            failpoint::watch(None);
            record();
            drop(agent);
            let states = states.take();
            let undone: Vec<Files> = states.iter().map(Files::undone).collect();
            // After six reads the snapshot is taken or starts over from its last read, which
            // is one of the other schedules. So later reads can all see the last state.
            for schedule in schedules(6, states.len()) {
                let mut reads = schedule.iter();
                let mut at = 0;
                let got = ParentSnapshot::take(&self.parent.dir, |path| {
                    // There is none in any state, so it does not need a place in the schedule.
                    if path.ends_with("switch_edits.unreported") {
                        return Err(std::io::ErrorKind::NotFound.into());
                    }
                    at = reads.next().copied().unwrap_or(at);
                    states[at].get(path)
                })
                .unwrap();
                let got = Files {
                    meta: got.meta,
                    prompt: got.prompt.unwrap(),
                    transcript: got.transcript.unwrap(),
                    last_good: got.last_good.unwrap(),
                    undo: None,
                }
                .undone();
                // Exactly what a crash at some point would have left, once recovered.
                assert!(undone.contains(&got), "{name}: mixed files at {schedule:?}");
            }
            for (i, files) in states.iter().enumerate() {
                let mut meta: Value = serde_json::from_slice(&files.meta).unwrap();
                for varies in ["save_id", "elapsed_s"] {
                    meta.as_object_mut().unwrap().remove(varies);
                }
                let rest = Files {
                    meta: Vec::new(),
                    ..files.clone()
                };
                let state = (meta, rest);
                if !self.forked.contains(&state) {
                    self.forked.push(state);
                    self.fork_from(files, &format!("{name}, state {i}"));
                }
            }
            states.len()
        }

        /// A fork of `files` recovers, with anchors that fit what it has or rolls back to.
        fn fork_from(&self, files: &Files, case: &str) {
            let forks = self.parent.root.path().join("forks");
            let child =
                Session::fork_with_reader(&self.parent.dir, &forks, generate_session_id, |path| {
                    files.get(path)
                })
                .expect(case);
            let mut cfg = Config::defaults(false);
            cfg.auth = "none".into();
            cfg.workdir = self.parent.root.path().to_path_buf();
            cfg.provider = child.meta.transcript_format.unwrap_or_default();
            let mut agent = Agent::open(&child.dir)
                .barehand_home(self.parent.root.path().join("home"))
                .config(cfg)
                .build()
                .expect(case);
            agent.start().expect(case);

            let fits = |anchors: &[usize], items: &[Value]| {
                for &a in anchors {
                    assert!(
                        self.accepted
                            .iter()
                            .any(|sent| sent.len() == a && items.starts_with(sent)),
                        "{case}: anchor {a} of {anchors:?} does not fit {items:?}"
                    );
                }
            };
            assert_format_is_known(&agent, case);
            let files = files.undone();
            let last_good = items_of(&files.last_good);
            assert_eq!(agent.items(), items_of(&files.transcript), "{case}");
            assert_eq!(
                is_responses_format(agent.items()),
                is_responses_format(&last_good),
                "{case}: one history in two formats"
            );
            let meta = agent.meta().clone();
            fits(&meta.cache_anchors, agent.items());
            if meta.transcript_edit_pending {
                fits(&meta.prev_cache_anchors, &last_good);
                let meta = &mut agent.session.meta;
                agent.store.rollback_pending(meta).expect(case);
                agent.commit(false).expect(case);
                assert_eq!(agent.items(), last_good, "{case}");
                assert!(!agent.meta().transcript_edit_pending, "{case}");
                fits(&agent.meta().cache_anchors, &last_good);
            } else {
                // A later edit that is rejected puts these anchors onto `last_good`.
                fits(&meta.cache_anchors, &last_good);
            }
            drop(agent);
            self.parent.check_fork(&child, case);
        }
    }

    #[tokio::test]
    async fn a_fork_during_transcript_commits_is_consistent() {
        let mut race = ForkRace::new();
        let states = race.run("turn", |race, agent| {
            ForkRace::say(agent, "user", "next");
            agent.commit(false).unwrap();
            race.accept(agent, "a third answer");
            agent.commit(true).unwrap();
        });
        assert!(states > 2, "{states}");
        // Without a save before the request, `transcript.json` and `last_good` both change
        // between two saves of `meta.json`.
        let states = race.run("unsaved turn", |race, agent| {
            ForkRace::say(agent, "user", "next");
            race.accept(agent, "a third answer");
        });
        assert!(states > 2, "{states}");
        let states = race.run("accepted edit", |race, agent| {
            ForkRace::edit(agent);
            agent.commit(false).unwrap();
            race.accept(agent, "an answer to the edit");
        });
        assert!(states > 2, "{states}");
        let states = race.run("rejected edit", |_, agent| {
            ForkRace::edit(agent);
            ForkRace::say(agent, "user", "next");
            agent.commit(false).unwrap();
            // First `last_good` with the new message, then without.
            for kept_tail in [true, false] {
                let meta = &mut agent.session.meta;
                assert_eq!(agent.store.rollback_pending(meta).unwrap(), kept_tail);
                agent.commit(false).unwrap();
            }
        });
        assert!(states > 2, "{states}");
    }

    #[tokio::test]
    async fn a_fork_during_an_api_switch_is_consistent() {
        let mut race = ForkRace::new();
        let mut writes = 0;
        // A switch that works, then one rolled back after each write that can fail.
        for fail_at in std::iter::once(None).chain((0..7).map(Some)) {
            let states = race.run(&format!("switch, failed write {fail_at:?}"), |_, agent| {
                failpoint::arm(fail_at, usize::MAX);
                let switched = switch_to_anthropic(agent);
                let seen = failpoint::disarm();
                assert_eq!(switched.is_ok(), fail_at.is_none());
                if fail_at.is_none() {
                    writes = seen;
                }
            });
            // Nothing is changed before the first write, the undo record, is there.
            assert_eq!(states > 2, fail_at != Some(0), "{fail_at:?}: {states}");
        }
        assert_eq!(writes, 7, "every write of a switch has to fail once");
    }

    /// The rollback of a switch stops at one of its writes, and the next save finishes it.
    #[tokio::test]
    async fn a_fork_while_a_failed_api_switch_is_undone_later_is_consistent() {
        let mut race = ForkRace::new();
        // Write 4 is `meta.json`. Then the rollback syncs the undo record, restores three
        // files, syncs, and saves `meta.json`.
        for crash_at in 5..11 {
            let states = race.run(&format!("rollback stopped at {crash_at}"), |_, agent| {
                failpoint::arm(Some(4), crash_at);
                let error = switch_to_anthropic(agent).unwrap_err();
                failpoint::disarm();
                assert!(
                    matches!(
                        error,
                        AgentError::Session(SessionError::SwitchNotUndone { .. })
                    ),
                    "{error}"
                );
                ForkRace::say(agent, "user", "next");
                agent.commit(false).unwrap();
            });
            assert!(states > 2, "{states}");
        }
    }

    fn switch_to_anthropic(agent: &mut Agent) -> Result<(), AgentError> {
        let client = LazyClient::new("http://127.0.0.1:1");
        let provider = AnyProvider::Anthropic(AnthropicProvider::new(client, None));
        agent.switch_api(ProviderKind::Anthropic, provider)
    }

    /// A session with two accepted turns, which `restore` goes back to.
    fn session_with_two_turns() -> Crashable {
        let mut race = ForkRace::new();
        drop(race.two_turns());
        race.parent.save();
        race.parent
    }

    fn reopen(session: &Crashable) -> Agent {
        session.restore();
        let mut agent = session.open(false, None).unwrap();
        agent.start().unwrap();
        assert_eq!(agent.meta().cache_anchors, [1, 3]);
        agent
    }

    /// A session whose process died while it ran the call `c1`.
    fn session_with_an_interrupted_call() -> Crashable {
        let mut session = session_with_two_turns();
        session.restore();
        write_c1_inflight(&session.dir);
        session.save();
        session
    }

    fn write_c1_inflight(dir: &Path) {
        let c1 = json!([{"type": "function_call", "call_id": "c1", "name": "bash",
            "arguments": "{\"command\":\"make deploy\"}", "status": "completed"}]);
        std::fs::write(dir.join(".state/inflight.json"), c1.to_string()).unwrap();
    }

    fn append_to_file(agent: &Agent, text: &str) {
        let mut items = items_of(&std::fs::read(&agent.store.path).unwrap());
        items.push(agent.provider.user_message(&[text]));
        std::fs::write(&agent.store.path, json!({"items": items}).to_string()).unwrap();
    }

    /// Adopts a bad edit and rolls it back. The recovered call must then be there once, with
    /// one result and one note.
    fn assert_a_rollback_keeps_c1_once(agent: &mut Agent, case: &str) {
        append_to_file(agent, "BADEDIT");
        assert!(agent.sync_transcript("between turns").unwrap(), "{case}");
        let meta = &mut agent.session.meta;
        agent.store.rollback_pending(meta).unwrap();
        let of_type = |kind: &str| agent.items().iter().filter(|i| i["type"] == kind).count();
        assert_eq!(of_type("function_call"), 1, "{case}");
        assert_eq!(of_type("function_call_output"), 1, "{case}");
        let text = json!(agent.items()).to_string();
        let notes = text.matches("results are lost: bash: make deploy").count();
        assert_eq!(notes, 1, "{case}");
        assert!(!text.contains("BADEDIT"), "{case}");
    }

    #[tokio::test]
    async fn a_start_repeated_after_a_failed_write_keeps_the_recovered_call_for_a_rollback() {
        let session = session_with_an_interrupted_call();
        for (edited, renamed) in [(false, false), (false, true), (true, false), (true, true)] {
            for fail_at in 0.. {
                let case = format!("edited {edited}, failed write {fail_at} (renamed: {renamed})");
                session.restore();
                let mut agent = session.open(false, None).unwrap();
                if edited {
                    append_to_file(&agent, "edited before the restart");
                }
                arm_switch(fail_at, renamed, usize::MAX);
                let started = agent.start();
                let writes = failpoint::disarm();
                if writes <= fail_at {
                    started.unwrap();
                    assert!(fail_at >= 3, "{case}");
                    break;
                }
                started.unwrap_err();
                agent.start().unwrap();
                // What the first attempt wrote is not an edit.
                assert_eq!(agent.meta().transcript_edit_pending, edited, "{case}");
                if !edited {
                    assert_eq!(agent.meta().cache_anchors, [1, 3], "{case}");
                }
                assert_a_rollback_keeps_c1_once(&mut agent, &case);
            }
        }

        // Everything was saved, but `inflight.json` could not be removed.
        session.restore();
        let mut agent = session.open(false, None).unwrap();
        agent.start().unwrap();
        write_c1_inflight(&session.dir);
        agent.started = false;
        agent.start().unwrap();
        assert_a_rollback_keeps_c1_once(&mut agent, "inflight.json not removed");
    }

    /// What the first attempt found is reported once, by the attempt whose recovery is saved.
    #[tokio::test]
    async fn a_start_repeated_after_a_failed_write_reports_once_what_it_found() {
        let accepted = session_with_an_interrupted_call();
        // Here the last save has a message that is not in `last_good`.
        let mut unaccepted = session_with_two_turns();
        let mut agent = reopen(&unaccepted);
        agent.push_item(agent.harness_message("not accepted yet"));
        agent.commit(false).unwrap();
        drop(agent);
        write_c1_inflight(&unaccepted.dir);
        unaccepted.save();

        let unusable = "transcript.json was unusable; the last accepted transcript was restored";
        let adopted = "an edit of transcript.json was adopted";
        for (session, name) in [(&accepted, "accepted"), (&unaccepted, "unaccepted")] {
            for (expected, renamed) in [
                (None, false),
                (None, true),
                (Some(unusable), false),
                (Some(unusable), true),
                (Some(adopted), false),
                (Some(adopted), true),
            ] {
                for fail_at in 0.. {
                    let case = format!(
                        "{name}, {expected:?}, failed write {fail_at} (renamed: {renamed})"
                    );
                    session.restore();
                    let mut agent = session.open(false, None).unwrap();
                    if expected == Some(unusable) {
                        std::fs::write(&agent.store.path, "{broken").unwrap();
                    } else if expected == Some(adopted) {
                        append_to_file(&agent, "edited before the restart");
                    }
                    let reports = Arc::new(std::sync::Mutex::new(Vec::new()));
                    let sink = reports.clone();
                    agent.events = Some(Arc::new(move |event| {
                        if let AgentEvent::Recovery {
                            action: "resume",
                            message,
                            ..
                        } = event
                        {
                            sink.lock().unwrap().push(message);
                        }
                    }));
                    arm_switch(fail_at, renamed, usize::MAX);
                    let started = agent.start();
                    let writes = failpoint::disarm();
                    if writes > fail_at {
                        started.unwrap_err();
                        agent.start().unwrap();
                    }
                    let reports = reports.lock().unwrap();
                    assert_eq!(*reports, expected.as_slice(), "{case}");
                    let pending = agent.meta().transcript_edit_pending;
                    assert_eq!(pending, expected == Some(adopted), "{case}");
                    if writes <= fail_at {
                        assert!(fail_at >= 3, "{case}");
                        break;
                    }
                }
            }
        }
    }

    #[tokio::test]
    async fn an_acceptance_that_fails_at_any_write_never_restores_the_recovered_call_twice() {
        let session = session_with_an_interrupted_call();
        for (edited, renamed) in [(false, false), (false, true), (true, false), (true, true)] {
            for fail_at in 0.. {
                let case = format!("edited {edited}, failed write {fail_at} (renamed: {renamed})");
                session.restore();
                let mut agent = session.open(false, None).unwrap();
                if edited {
                    append_to_file(&agent, "edited before the restart");
                }
                agent.start().unwrap();
                assert_eq!(agent.meta().transcript_edit_pending, edited, "{case}");
                let meta_path = agent.session.meta_path();
                arm_switch(fail_at, renamed, usize::MAX);
                let meta = &mut agent.session.meta;
                let accepted = agent.store.confirm_accepted(meta, &meta_path);
                let writes = failpoint::disarm();
                if writes <= fail_at {
                    accepted.unwrap();
                    assert!(fail_at >= 3, "{case}");
                    break;
                }
                accepted.unwrap_err();
                agent.commit(false).unwrap();
                assert_a_rollback_keeps_c1_once(&mut agent, &case);
            }
        }
    }

    /// The transcripts that undoing a switch saved instead of keeping them.
    fn edits_set_aside(dir: &Path) -> Vec<Vec<Value>> {
        std::fs::read_dir(dir.join(".state"))
            .unwrap()
            .map(|entry| entry.unwrap().path())
            .filter(|path| {
                let name = path.file_name().unwrap().to_string_lossy();
                name.starts_with("switch_edit.")
            })
            .map(|path| items_of(&std::fs::read(path).unwrap()))
            .collect()
    }

    /// Makes write `fail_at` fail, before or after its rename, and all from `crash_at`.
    fn arm_switch(fail_at: usize, renamed: bool, crash_at: usize) {
        if renamed {
            failpoint::arm_after_rename(fail_at, crash_at);
        } else {
            failpoint::arm(Some(fail_at), crash_at);
        }
    }

    /// Every write of a switch that can fail, and whether it fails after its rename. Writes 5
    /// and 6 remove the undo record and sync that, and have none.
    fn failed_writes() -> impl Iterator<Item = (usize, bool)> {
        (0..7).map(|n| (n, false)).chain((0..5).map(|n| (n, true)))
    }

    /// A switch fails at one write, the rollback works or stops before one of its own writes,
    /// and the session is forked, and opened again, with the old provider.
    #[tokio::test]
    async fn a_failed_api_switch_keeps_the_history_in_the_old_format() {
        let session = session_with_two_turns();
        for (fail_at, renamed) in failed_writes() {
            // Write 6 syncs the removal of the undo record. If it fails and the record cannot be
            // written again either, the files are those of a finished switch, so a process that
            // ends there has switched. The same agent still undoes it: see the next test.
            let mut crash_at = fail_at + if fail_at == 6 { 2 } else { 1 };
            loop {
                let mut writes = 0;
                for edited in [false, true] {
                    let case = format!(
                        "failed write {fail_at} (renamed: {renamed}), crash at {crash_at}, \
                         edit {edited}"
                    );
                    let mut agent = reopen(&session);
                    let original = agent.items().to_vec();
                    assert!(is_responses_format(&original));
                    let native = "native image blocks";
                    let prompt_sha = agent.meta().prompt_sha.clone();
                    let before = Files::of(&session.dir);
                    arm_switch(fail_at, renamed, crash_at);
                    let switched = switch_to_anthropic(&mut agent);
                    writes = failpoint::disarm();
                    assert!(switched.is_err(), "{case}");
                    assert_eq!(agent.items(), original, "{case}");
                    drop(agent);

                    let after = Files::of(&session.dir);
                    if writes <= crash_at {
                        assert!(after.transcript == before.transcript, "{case}");
                        assert!(after.last_good == before.last_good, "{case}");
                        assert!(after.prompt == before.prompt, "{case}");
                        assert!(after.undo.is_none(), "{case}");
                    }
                    let mut live = items_of(&after.transcript);
                    live[1]["content"][0]["text"] = json!("edited offline");
                    if edited {
                        let bytes = TranscriptStore::serialize_items(&live).unwrap();
                        std::fs::write(session.dir.join("transcript.json"), bytes).unwrap();
                    }
                    // Until the switch is undone, any edit is set aside.
                    let kept = after.undo.is_none();
                    let forks = session.root.path().join("forks");
                    let fork = Session::fork(&session.dir, &forks).expect(&case).dir;

                    for dir in [&fork, &session.dir] {
                        let mut cfg = Config::defaults(false);
                        cfg.auth = "none".into();
                        cfg.workdir = session.root.path().to_path_buf();
                        let mut agent = Agent::open(dir)
                            .barehand_home(session.root.path().join("home"))
                            .config(cfg)
                            .build()
                            .expect(&case);
                        // None if the switch failed before it changed a file.
                        let format = agent.meta().transcript_format.unwrap_or_default();
                        assert_eq!(format, ProviderKind::OpenaiResponses, "{case}");
                        agent.start().expect(&case);
                        let now = Files::of(dir);
                        assert!(now.last_good == before.last_good, "{case}");
                        assert!(now.undo.is_none(), "{case}");
                        // The agent was built with the prompt of the old provider.
                        assert!(now.prompt == agent.system_prompt.as_bytes(), "{case}");
                        assert!(!agent.system_prompt.contains(native), "{case}");
                        if *dir == session.dir {
                            assert!(now.prompt == before.prompt, "{case}");
                            assert_eq!(agent.meta().prompt_sha, prompt_sha, "{case}");
                        }
                        let pending = edited && kept;
                        assert_eq!(agent.meta().transcript_edit_pending, pending, "{case}");
                        let saved = edits_set_aside(dir);
                        assert_eq!(saved.len(), usize::from(edited && !kept), "{case}");
                        assert!(saved.iter().all(|s| *s == live), "{case}");
                        if pending {
                            assert_eq!(agent.items(), live, "{case}");
                            let meta = &mut agent.session.meta;
                            agent.store.rollback_pending(meta).expect(&case);
                            agent.commit(false).expect(&case);
                        }
                        assert_eq!(agent.items(), original, "{case}");
                        assert_eq!(agent.meta().cache_anchors, [1, 3], "{case}");
                    }
                }
                if writes <= crash_at {
                    break;
                }
                crash_at += 1;
            }
        }
    }

    /// The configuration is loaded when the undo record is gone, but its removal then fails and
    /// the switch is undone. That configuration must not open the session.
    #[tokio::test]
    async fn a_provider_loaded_before_a_switch_was_undone_is_refused() {
        let session = session_with_two_turns();
        let mut agent = reopen(&session);
        let (home, dir) = (session.root.path().join("home"), session.dir.clone());
        let loaded = std::rc::Rc::new(std::cell::RefCell::new(None));
        let load = {
            let (home, dir, loaded) = (home.clone(), dir.clone(), loaded.clone());
            move || {
                let cfg = Config::load(&home, Some(&dir), false).unwrap().config;
                if cfg.provider == ProviderKind::Anthropic {
                    loaded.replace(Some(cfg));
                }
            }
        };
        failpoint::watch(Some(Box::new(load)));
        // Write 6 syncs the removal.
        failpoint::arm(Some(6), usize::MAX);
        let switched = switch_to_anthropic(&mut agent);
        failpoint::disarm();
        failpoint::watch(None);
        assert!(switched.is_err());
        // A later save keeps what the undo recorded.
        agent.commit(false).unwrap();
        drop(agent);

        let mut cfg = loaded
            .take()
            .expect("loaded between the removal and its sync");
        cfg.auth = "none".into();
        let open = |cfg| Agent::open(&dir).barehand_home(&home).config(cfg).build();
        let error = open(cfg.clone()).err().expect("refused").to_string();
        assert!(error.contains("cannot be opened with anthropic"), "{error}");
        cfg.provider = ProviderKind::OpenaiResponses;
        let mut agent = open(cfg).unwrap();
        agent.start().unwrap();
        assert!(is_responses_format(agent.items()));
    }

    /// The parent is switched right after it was copied.
    #[tokio::test]
    async fn a_fork_is_opened_with_its_own_provider() {
        let session = session_with_two_turns();
        let mut agent = reopen(&session);
        let root = session.root.path();
        let (home, forks) = (root.join("home"), root.join("forks"));
        let (child, mut cfg) = Session::fork_and_load(&session.dir, &forks, |dir| {
            switch_to_anthropic(&mut agent).unwrap();
            let loaded = Config::load(&home, Some(dir), false);
            Ok(loaded.unwrap().config)
        })
        .unwrap();
        cfg.auth = "none".into();
        let builder = Agent::open(&child.dir).barehand_home(&home).config(cfg);
        let mut fork = builder.build().unwrap();
        fork.start().unwrap();
        assert_format_is_known(&fork, "fork");
        assert!(is_responses_format(fork.items()));

        // One without a configuration does not stay.
        let count = || std::fs::read_dir(&forks).unwrap().count();
        let before = count();
        let failed = Session::fork_and_load(&session.dir, &forks, |_| Err::<(), _>("bad".into()));
        assert_eq!(failed.err().as_deref(), Some("bad"));
        assert_eq!(count(), before);
    }

    /// The agent goes on after a failed switch as if it had not been tried, whatever it does
    /// first and however much of the rollback failed.
    #[tokio::test]
    async fn an_agent_works_on_after_a_failed_api_switch() {
        let session = session_with_two_turns();
        for (fail_at, renamed) in failed_writes() {
            for crash_at in (1..=7).map(|n| fail_at + n).chain([usize::MAX]) {
                for (pending, first) in [false, true].into_iter().flat_map(|p| {
                    [
                        "load",
                        "save",
                        "roll back",
                        "accept",
                        "sync",
                        "switch",
                        "fail",
                    ]
                    .map(|first| (p, first))
                }) {
                    let case = format!(
                        "failed write {fail_at} (renamed: {renamed}), crash at {crash_at}, \
                         edit {pending}, then {first}"
                    );
                    let mut agent = reopen(&session);
                    let original = agent.items().to_vec();
                    if pending {
                        ForkRace::edit(&mut agent);
                        ForkRace::say(&mut agent, "user", "saved");
                        agent.commit(false).unwrap();
                    }
                    ForkRace::say(&mut agent, "user", "unsaved");
                    let items = agent.items().to_vec();
                    let tail = agent.store.pending_tail().to_vec();
                    let before = Files::of(&session.dir);
                    arm_switch(fail_at, renamed, crash_at);
                    let error = switch_to_anthropic(&mut agent).unwrap_err();
                    failpoint::disarm();
                    // The caller is told when the files are not back yet.
                    let not_undone = matches!(
                        error,
                        AgentError::Session(SessionError::SwitchNotUndone { .. })
                    );
                    let after = Files::of(&session.dir);
                    let record_lost = (fail_at, crash_at) == (6, 7);
                    let expected = after.undo.is_some() || record_lost;
                    assert_eq!(not_undone, expected, "{case}: {error}");
                    if !not_undone {
                        assert!(after.transcript == before.transcript, "{case}");
                        assert!(after.last_good == before.last_good, "{case}");
                    }
                    assert_eq!(agent.items(), items, "{case}");
                    assert_eq!(agent.store.pending_tail(), tail, "{case}");

                    let meta_path = agent.session.meta_path();
                    let workdir = agent.cfg.workdir.clone();
                    let meta = &mut agent.session.meta;
                    let mut expected = items.clone();
                    match first {
                        "load" => {
                            let seen = agent
                                .store
                                .load_if_edited(meta, &workdir, 1 << 20, "between turns")
                                .expect(&case);
                            // What is on disk is the agent's own, not an edit.
                            assert_eq!(seen, EditOutcome::Unchanged, "{case}");
                        }
                        "save" => agent.commit(false).expect(&case),
                        "roll back" => {
                            let kept_tail = agent.store.rollback_pending(meta).expect(&case);
                            assert_eq!(kept_tail, pending, "{case}");
                            assert_eq!(agent.meta().cache_anchors, [1, 3], "{case}");
                            if pending {
                                expected = [original, tail].concat();
                            }
                        }
                        "accept" => agent.store.confirm_accepted(meta, &meta_path).expect(&case),
                        "sync" => assert!(!agent.sync_with_disk().expect(&case), "{case}"),
                        "switch" => switch_to_anthropic(&mut agent).expect(&case),
                        _ => {
                            // All writes from here, as one may be a harmless failure of
                            // finishing the first undo.
                            failpoint::arm(None, 4);
                            switch_to_anthropic(&mut agent).unwrap_err();
                            failpoint::disarm();
                        }
                    }
                    let now = Files::of(&session.dir);
                    // Without an edit there is nothing to roll back, so no file was used. And
                    // the second failure can be one of finishing the undo.
                    if first != "fail" && (first != "roll back" || pending) {
                        assert!(now.undo.is_none(), "{case}");
                        match first {
                            "accept" => assert_eq!(items_of(&now.last_good), items, "{case}"),
                            "switch" => {
                                assert!(now.last_good == now.transcript, "{case}");
                                assert!(!is_responses_format(agent.items()), "{case}");
                                continue;
                            }
                            _ => assert!(now.last_good == before.last_good, "{case}"),
                        }
                    }
                    assert_eq!(agent.items(), expected, "{case}");
                    agent.commit(false).expect(&case);
                    let saved = Files::of(&session.dir);
                    assert!(saved.undo.is_none(), "{case}");
                    assert_eq!(items_of(&saved.transcript), expected, "{case}");
                    if first != "accept" {
                        assert!(saved.last_good == before.last_good, "{case}");
                    }
                }
            }
        }
    }

    /// Whether an edit grew the history is judged by the original `last_good`, not by the
    /// converted one that a failed rollback left on disk.
    #[tokio::test]
    async fn an_edit_after_a_failed_api_switch_is_measured_against_the_original() {
        let session = session_with_two_turns();
        let mut agent = reopen(&session);
        let original = Files::of(&session.dir).last_good;
        ForkRace::edit(&mut agent);
        failpoint::arm(Some(4), 5);
        switch_to_anthropic(&mut agent).unwrap_err();
        failpoint::disarm();
        let converted = Files::of(&session.dir).last_good;

        // Smaller than the original and larger than the converted history.
        let mut edited = items_of(&original);
        let text = edited[1]["content"][0]["text"].as_str().unwrap();
        edited[1]["content"][0]["text"] = json!(text[1..]);
        let bytes = TranscriptStore::serialize_items(&edited).unwrap();
        assert!(converted.len() < bytes.len() && bytes.len() < original.len());
        std::fs::write(&agent.store.path, &bytes).unwrap();

        // It was made before the switch was undone. The agent goes on with its own history, and
        // measures the edit when it is made again.
        let before = agent.items().to_vec();
        let workdir = agent.cfg.workdir.clone();
        let meta = &mut agent.session.meta;
        let seen = agent
            .store
            .load_if_edited(meta, &workdir, 1 << 20, "between turns")
            .unwrap();
        assert!(!matches!(seen, EditOutcome::Invalid { .. }));
        assert_eq!(agent.items(), before);
        assert_eq!(edits_set_aside(&session.dir), [edited.clone()]);
        std::fs::write(&agent.store.path, bytes).unwrap();
        let meta = &mut agent.session.meta;
        agent
            .store
            .load_if_edited(meta, &workdir, 1 << 20, "between turns")
            .unwrap();
        assert_eq!(agent.items(), edited);
        assert!(agent.meta().transcript_edit_pending);
        assert!(!agent.meta().edit_grew_context);
        assert!(Files::of(&session.dir).last_good == original);
    }

    /// The metadata in memory can be ahead of the files, which the undo record is about.
    #[tokio::test]
    async fn a_failed_api_switch_does_not_save_an_unsaved_rollback() {
        let session = session_with_two_turns();
        for crash_at in (5..13).chain([usize::MAX]) {
            let case = format!("crash at {crash_at}");
            let mut agent = reopen(&session);
            let original = agent.items().to_vec();
            ForkRace::edit(&mut agent);
            agent.commit(false).unwrap();
            let edited = agent.items().to_vec();
            let meta = &mut agent.session.meta;
            assert!(!agent.store.rollback_pending(meta).unwrap());
            assert!(!agent.meta().transcript_edit_pending);
            failpoint::arm(Some(4), crash_at);
            switch_to_anthropic(&mut agent).unwrap_err();
            failpoint::disarm();
            assert_eq!(agent.items(), original, "{case}");
            assert!(!agent.meta().transcript_edit_pending, "{case}");
            drop(agent);

            // The rejected edit is still on disk, and still not accepted.
            let mut agent = session.open(false, None).expect(&case);
            agent.start().expect(&case);
            assert_eq!(agent.items(), edited, "{case}");
            assert!(agent.meta().transcript_edit_pending, "{case}");
            let meta = &mut agent.session.meta;
            agent.store.rollback_pending(meta).expect(&case);
            assert_eq!(agent.items(), original, "{case}");
            assert_eq!(agent.meta().cache_anchors, [1, 3], "{case}");
        }
    }

    /// `adopt_disk_transcript` is public, and its caller may have looked at switched files.
    #[tokio::test]
    async fn a_history_that_is_still_switched_is_not_adopted() {
        let session = session_with_two_turns();
        let mut agent = reopen(&session);
        let items = agent.items().to_vec();
        failpoint::arm(Some(5), 6);
        switch_to_anthropic(&mut agent).unwrap_err();
        failpoint::disarm();
        assert!(agent.store.adopt_disk_transcript().is_err());
        assert!(
            TranscriptStore::new(&session.dir)
                .adopt_disk_transcript()
                .is_err()
        );
        assert_eq!(agent.items(), items);

        // `Session::sync` holds the lock, so it can undo the switch first.
        let Agent {
            session: s, _lock, ..
        } = &mut agent;
        assert!(!s.sync(_lock.as_ref().unwrap()).unwrap());
        assert!(Files::of(&session.dir).undo.is_none());
        agent.store.undo_unfinished_switch().unwrap();
        agent.store.adopt_disk_transcript().unwrap();
        assert_eq!(agent.items(), items);
    }

    /// Another program edits `transcript.json` while a switch fails or is undone.
    #[tokio::test]
    async fn an_edit_during_a_failed_api_switch_is_kept() {
        let session = session_with_two_turns();
        // Write 2 is `transcript.json`. When 3 fails, 4 syncs the undo record, 5 restores the
        // file, and 6 restores `prompt.md`. An edit at 5 comes after the rollback looked at the
        // file for the first time. Only one at 6 is made after the original was restored.
        for (fail_at, edit_at) in [(2, 2), (3, 5), (3, 6)] {
            let mut agent = reopen(&session);
            let mut edited = agent.items().to_vec();
            edited[1]["content"][0]["text"] = json!("edited");
            let bytes = TranscriptStore::serialize_items(&edited).unwrap();
            let path = agent.store.path.clone();
            let mut seen = 0;
            failpoint::watch(Some(Box::new(move || {
                if seen == edit_at {
                    std::fs::write(&path, &bytes).unwrap();
                }
                seen += 1;
            })));
            failpoint::arm(Some(fail_at), usize::MAX);
            let switched = switch_to_anthropic(&mut agent);
            failpoint::disarm();
            failpoint::watch(None);
            assert!(switched.is_err());
            if edit_at < 6 {
                assert_eq!(edits_set_aside(&session.dir), [edited]);
                let now = items_of(&Files::of(&session.dir).transcript);
                assert_eq!(now, agent.items());
                continue;
            }
            assert!(edits_set_aside(&session.dir).is_empty());
            assert_eq!(items_of(&Files::of(&session.dir).transcript), edited);
            let workdir = agent.cfg.workdir.clone();
            let meta = &mut agent.session.meta;
            agent
                .store
                .load_if_edited(meta, &workdir, 1 << 20, "between turns")
                .unwrap();
            assert!(agent.meta().transcript_edit_pending);
            assert_eq!(agent.items(), edited);
        }
    }

    /// Another program edits `transcript.json` before some write of a switch that would work.
    #[tokio::test]
    async fn an_edit_during_an_api_switch_is_kept() {
        let session = session_with_two_turns();
        let edit = |name: &str, items: &[Value]| match name {
            "edit" => {
                let mut items = items.to_vec();
                items[1]["content"][0]["text"] = json!("edited");
                TranscriptStore::serialize_items(&items).unwrap()
            }
            "reformat" => serde_json::to_vec(items).unwrap(),
            _ => b"{broken".to_vec(),
        };
        for name in ["edit", "reformat", "malformed"] {
            // Write 0 is the undo record, 1 `prompt.md`, 2 `transcript.json`, and 6 the last.
            for edit_at in 0..7 {
                let case = format!("{name} at {edit_at}");
                let mut agent = reopen(&session);
                let reports = Arc::new(AtomicI32::new(0));
                let seen = reports.clone();
                agent.events = Some(Arc::new(move |event| {
                    if let AgentEvent::Recovery {
                        action: UNDO_SWITCH,
                        ..
                    } = event
                    {
                        seen.fetch_add(1, Ordering::SeqCst);
                    }
                }));
                let before = Files::of(&session.dir);
                let original = agent.items().to_vec();
                let bytes = edit(name, &original);
                let (path, written) = (agent.store.path.clone(), bytes.clone());
                let mut writes = 0;
                failpoint::watch(Some(Box::new(move || {
                    if writes == edit_at {
                        std::fs::write(&path, &written).unwrap();
                    }
                    writes += 1;
                })));
                let switched = switch_to_anthropic(&mut agent);
                failpoint::watch(None);

                let now = Files::of(&session.dir);
                assert!(now.undo.is_none(), "{case}");
                let saved: Vec<_> = std::fs::read_dir(session.dir.join(".state"))
                    .unwrap()
                    .map(|entry| entry.unwrap())
                    .filter(|e| e.file_name().to_string_lossy().starts_with("switch_edit."))
                    .map(|e| std::fs::read(e.path()).unwrap())
                    .collect();
                if edit_at <= 2 && name != "reformat" {
                    let error = switched.unwrap_err();
                    let AgentError::Session(SessionError::EditedDuringSwitch {
                        saved_as: Some(path),
                    }) = &error
                    else {
                        panic!("{case}: {error}");
                    };
                    assert_eq!(std::fs::read(path).unwrap(), bytes, "{case}");
                    let message = error.to_string();
                    assert!(message.contains(&path.display().to_string()), "{message}");
                    assert_eq!(saved, [bytes], "{case}");
                    assert_eq!(reports.load(Ordering::SeqCst), 1, "{case}");
                    assert!(now.transcript == before.transcript, "{case}");
                    assert!(now.last_good == before.last_good, "{case}");
                    assert!(now.prompt == before.prompt, "{case}");
                    assert_eq!(agent.items(), original, "{case}");
                    // Nothing is in the way of another attempt.
                    switch_to_anthropic(&mut agent).expect(&case);
                } else {
                    switched.expect(&case);
                    assert!(saved.is_empty(), "{case}");
                    assert_eq!(reports.load(Ordering::SeqCst), 0, "{case}");
                    // A reformat before the write holds nothing that could be lost.
                    assert_eq!(now.transcript == bytes, edit_at > 2, "{case}");
                }
                assert!(!is_responses_format(agent.items()), "{case}");
            }
        }
    }

    /// A caller of the store alone has not checked whether the file can be parsed.
    #[tokio::test]
    async fn a_store_does_not_switch_over_a_malformed_edit() {
        let session = session_with_two_turns();
        for loaded in [false, true] {
            let mut agent = reopen(&session);
            std::fs::write(&agent.store.path, "{broken").unwrap();
            let workdir = agent.cfg.workdir.clone();
            let meta_path = agent.session.meta_path();
            let meta = &mut agent.session.meta;
            if loaded {
                let seen = agent.store.load_if_edited(meta, &workdir, 1, "mid-turn");
                assert!(matches!(seen, Ok(EditOutcome::Invalid { .. })));
            }
            let before = Files::of(&session.dir);
            let (src, dst) = (ProviderKind::OpenaiResponses, ProviderKind::Anthropic);
            let error = agent.store.switch_api(src, dst, meta, &meta_path);
            let error = error.unwrap_err().to_string();
            assert!(!loaded || error.contains("invalid JSON"), "{error}");
            assert!(Files::of(&session.dir) == before);
            assert!(is_responses_format(agent.items()));
        }
    }

    /// Counts the reports of edits that were set aside.
    fn count_reports(agent: &mut Agent) -> Arc<AtomicI32> {
        let reports = Arc::new(AtomicI32::new(0));
        let seen = reports.clone();
        agent.events = Some(Arc::new(move |event| {
            if let AgentEvent::Recovery {
                action: UNDO_SWITCH,
                ..
            } = event
            {
                seen.fetch_add(1, Ordering::SeqCst);
            }
        }));
        reports
    }

    /// `transcript.json` is edited right before the switch replaces it, and undoing the switch
    /// fails at write `fail_at`.
    fn switch_and_fail_to_undo(agent: &mut Agent, fail_at: usize) {
        let path = agent.store.path.clone();
        let mut writes = 0;
        failpoint::watch(Some(Box::new(move || {
            if writes == 2 {
                std::fs::write(&path, "{broken").unwrap();
            }
            writes += 1;
        })));
        failpoint::arm(Some(fail_at), usize::MAX);
        let error = switch_to_anthropic(agent).unwrap_err();
        failpoint::disarm();
        failpoint::watch(None);
        assert!(matches!(
            error,
            AgentError::Session(SessionError::SwitchNotUndone { .. })
        ));
    }

    /// The report says that the switch was undone, so it has to wait until that is true. Whatever
    /// finishes the undo then makes it.
    #[tokio::test]
    async fn an_edit_is_not_reported_before_the_switch_is_undone() {
        let session = session_with_two_turns();
        for next in ["load", "sync", "idle"] {
            let mut agent = reopen(&session);
            let reports = count_reports(&mut agent);
            // Write 3 syncs the undo record, 4 and 5 save the edit, and 6 restores the original.
            switch_and_fail_to_undo(&mut agent, 6);
            assert_eq!(reports.load(Ordering::SeqCst), 0, "{next}");
            match next {
                "load" => drop(agent.sync_transcript("between turns").unwrap()),
                "sync" => assert!(!agent.sync_with_disk().unwrap()),
                _ => {
                    agent.session.meta.status = SessionStatus::Done;
                    agent.set_idle().unwrap();
                }
            }
            assert_eq!(reports.load(Ordering::SeqCst), 1, "{next}");
        }
    }

    /// The original file was missing, so there is nothing to load before the next attempts. The
    /// first of them fails to finish the undo, and the second one does.
    #[tokio::test]
    async fn a_second_switch_reports_an_edit_only_once_the_first_is_undone() {
        let session = session_with_two_turns();
        let mut agent = reopen(&session);
        let reports = count_reports(&mut agent);
        std::fs::remove_file(&agent.store.path).unwrap();
        // Write 6 removes the edited file, and 7 restores `prompt.md`.
        switch_and_fail_to_undo(&mut agent, 7);
        assert!(!agent.store.path.exists());
        failpoint::arm(None, 0);
        switch_to_anthropic(&mut agent).unwrap_err();
        failpoint::disarm();
        assert_eq!(reports.load(Ordering::SeqCst), 0);
        assert!(
            !unreported_edits(&session.dir.join(".state"))
                .unwrap()
                .is_empty()
        );
        switch_to_anthropic(&mut agent).unwrap();
        assert_eq!(reports.load(Ordering::SeqCst), 1);
    }

    /// Opening the session undoes the switch and then fails, so there is no agent to report it.
    #[tokio::test]
    async fn an_edit_is_reported_when_the_session_cannot_be_opened() {
        let session = session_with_two_turns();
        for (undo_fails, expected) in [(true, 0), (false, 1)] {
            let mut agent = reopen(&session);
            switch_and_fail_to_undo(&mut agent, 6);
            drop(agent);
            let reports = Arc::new(AtomicI32::new(0));
            let seen = reports.clone();
            let mut cfg = Config::defaults(false);
            cfg.auth = "none".into();
            cfg.workdir = session.root.path().to_path_buf();
            let client = LazyClient::new("http://127.0.0.1:1");
            if undo_fails {
                failpoint::arm(None, 0);
            }
            // A provider object that does not fit is refused under the lock.
            let opened = Agent::open(&session.dir)
                .barehand_home(session.root.path().join("home"))
                .config(cfg)
                .provider(AnyProvider::Anthropic(AnthropicProvider::new(client, None)))
                .on_event(move |_| {
                    seen.fetch_add(1, Ordering::SeqCst);
                })
                .build();
            failpoint::disarm();
            assert!(opened.is_err());
            assert_eq!(Files::of(&session.dir).undo.is_some(), undo_fails);
            assert_eq!(reports.load(Ordering::SeqCst), expected);
            let listed = unreported_edits(&session.dir.join(".state")).unwrap();
            assert_eq!(listed.is_empty(), !undo_fails);
        }
    }

    /// The edit comes after the agent looked for one and before the store reads the original.
    #[tokio::test]
    async fn an_edit_that_was_not_loaded_before_an_api_switch_stays() {
        let session = session_with_two_turns();
        let mut agent = reopen(&session);
        let mut edited = agent.items().to_vec();
        edited[1]["content"][0]["text"] = json!("edited");
        let bytes = TranscriptStore::serialize_items(&edited).unwrap();
        std::fs::write(&agent.store.path, &bytes).unwrap();
        let before = Files::of(&session.dir);
        let meta_path = agent.session.meta_path();
        let (src, dst) = (ProviderKind::OpenaiResponses, ProviderKind::Anthropic);
        let meta = &mut agent.session.meta;
        let error = agent.store.switch_api(src, dst, meta, &meta_path);
        assert!(matches!(
            error,
            Err(SessionError::EditedDuringSwitch { saved_as: None })
        ));
        assert!(Files::of(&session.dir) == before);
        assert!(edits_set_aside(&session.dir).is_empty());

        // The next attempt converts it.
        switch_to_anthropic(&mut agent).unwrap();
        let now = String::from_utf8(Files::of(&session.dir).transcript).unwrap();
        assert!(now.contains("edited"), "{now}");
    }

    /// The edit is not silently dropped from the history.
    #[tokio::test]
    async fn an_edit_that_is_set_aside_is_reported() {
        let session = session_with_two_turns();
        let mut agent = reopen(&session);
        let original = agent.items().to_vec();
        failpoint::arm(Some(4), 5);
        switch_to_anthropic(&mut agent).unwrap_err();
        failpoint::disarm();
        drop(agent);
        let path = session.dir.join("transcript.json");
        let mut live = items_of(&std::fs::read(&path).unwrap());
        live[0]["content"][0]["text"] = json!("edited");
        std::fs::write(&path, TranscriptStore::serialize_items(&live).unwrap()).unwrap();

        // The fork undoes the switch in its copy. In the parent, a process undoes it and stops
        // before it told anyone.
        let forks = session.root.path().join("forks");
        let fork = Session::fork(&session.dir, &forks).unwrap().dir;
        drop(session.open(false, None).unwrap());
        assert!(Files::of(&session.dir).undo.is_none());

        for dir in [&fork, &session.dir] {
            for expected in [1, 0] {
                let events = Arc::new(std::sync::Mutex::new(Vec::new()));
                let sink = events.clone();
                let mut cfg = Config::defaults(false);
                cfg.auth = "none".into();
                cfg.workdir = session.root.path().to_path_buf();
                let mut agent = Agent::open(dir)
                    .barehand_home(session.root.path().join("home"))
                    .config(cfg)
                    .on_event(move |e| sink.lock().unwrap().push(e))
                    .build()
                    .unwrap();
                agent.start().unwrap();
                assert_eq!(agent.items(), original);
                assert_eq!(edits_set_aside(dir), [live.clone()]);
                let saved_in = dir.join(".state/switch_edit.").display().to_string();
                let events = events.lock().unwrap();
                let reports = events.iter().filter(|e| {
                    matches!(
                        e,
                        AgentEvent::Recovery { action: "undo_switch", message, .. }
                            if message.contains(&saved_in)
                    )
                });
                assert_eq!(reports.count(), expected, "{events:?}");
            }
        }
    }

    /// A listener that only queues events confirms them when they are out.
    #[tokio::test]
    async fn an_edit_is_reported_again_until_the_event_is_delivered() {
        let session = session_with_two_turns();
        let state = session.dir.join(".state");
        crate::switch_undo::set_edit_aside(&state, EditKind::Undone, b"{edit").unwrap();
        for (delivered, expected) in [(false, 1), (true, 1), (true, 0)] {
            let mut agent = session.open(false, None).unwrap();
            let count = Arc::new(AtomicI32::new(0));
            let seen = count.clone();
            agent.events = Some(Arc::new(move |event| {
                if let AgentEvent::Recovery {
                    action: "undo_switch",
                    ..
                } = event
                {
                    seen.fetch_add(1, Ordering::SeqCst);
                }
            }));
            agent.confirm_events = Some(Arc::new(move || delivered));
            agent.start().unwrap();
            // The same process does not repeat itself.
            agent.sync_transcript("between turns").unwrap();
            assert_eq!(count.load(Ordering::SeqCst), expected);
            assert_eq!(unreported_edits(&state).unwrap().is_empty(), delivered);
        }
    }

    /// An undo stops after it saved an edit and restored the original. A fork gets that edit, and
    /// one made since, each once.
    #[tokio::test]
    async fn a_fork_gets_the_edits_its_parent_has_not_reported() {
        let session = session_with_two_turns();
        let mut agent = reopen(&session);
        failpoint::arm(Some(4), 5);
        switch_to_anthropic(&mut agent).unwrap_err();
        failpoint::disarm();
        let path = agent.store.path.clone();
        drop(agent);
        let edit = |text: &str| {
            let mut live = items_of(&std::fs::read(&path).unwrap());
            live[0]["content"][0]["text"] = json!(text);
            std::fs::write(&path, TranscriptStore::serialize_items(&live).unwrap()).unwrap();
            live
        };
        let first = edit("first");
        // Writes: sync, `last_good`, the list, the edit, `transcript.json`, then `prompt.md`.
        failpoint::arm(None, 5);
        assert!(session.open(false, None).is_err());
        failpoint::disarm();
        assert!(Files::of(&session.dir).undo.is_some());
        assert!(is_responses_format(&items_of(
            &std::fs::read(&path).unwrap()
        )));
        let forks = session.root.path().join("forks");
        let saved_in_fork = || {
            let fork = Session::fork(&session.dir, &forks).unwrap().dir;
            let edits = unreported_edits(&fork.join(".state")).unwrap();
            edits
                .iter()
                .map(|path| items_of(&std::fs::read(path).unwrap()))
                .collect::<Vec<_>>()
        };
        assert_eq!(saved_in_fork(), std::slice::from_ref(&first));
        let second = edit("second");
        assert_eq!(saved_in_fork(), [first.clone(), second.clone()]);
        std::fs::write(&path, TranscriptStore::serialize_items(&first).unwrap()).unwrap();
        assert_eq!(saved_in_fork(), std::slice::from_ref(&first));
        // The switch is undone, but nobody listened.
        drop(session.open(false, None).unwrap());
        assert_eq!(saved_in_fork(), [first]);
    }

    /// Without an original and a `last_good`, the edit is all that is left of the history.
    #[tokio::test]
    async fn an_edit_that_is_set_aside_is_reported_when_recovery_fails() {
        let session = Crashable::new(None, None);
        let mut agent = session.open(false, None).unwrap();
        agent.start().unwrap();
        std::fs::remove_file(&agent.store.last_good_path).unwrap();
        let path = agent.store.path.clone();
        std::fs::remove_file(&path).unwrap();
        // Write 3 is `last_good`, after the converted transcript.
        failpoint::arm(Some(3), 4);
        switch_to_anthropic(&mut agent).unwrap_err();
        failpoint::disarm();
        drop(agent);
        let mut live = items_of(&std::fs::read(&path).unwrap());
        live[0]["content"][0]["text"] = json!("edited");
        std::fs::write(&path, TranscriptStore::serialize_items(&live).unwrap()).unwrap();

        let mut agent = session.open(false, None).unwrap();
        let reports = Arc::new(std::sync::Mutex::new(Vec::new()));
        let sink = reports.clone();
        agent.events = Some(Arc::new(move |event| {
            if let AgentEvent::Recovery {
                action: "undo_switch",
                message,
                ..
            } = event
            {
                sink.lock().unwrap().push(message);
            }
        }));
        let error = agent.start().unwrap_err();
        assert!(error.to_string().contains("unusable"), "{error}");
        assert!(!path.exists());
        assert_eq!(edits_set_aside(&session.dir), [live]);
        let reports = reports.lock().unwrap();
        assert_eq!(reports.len(), 1, "{reports:?}");
        assert!(reports[0].contains("switch_edit."), "{reports:?}");
    }

    /// The file changes after the last look, and again while the first edit is copied.
    #[tokio::test]
    async fn an_edit_right_before_a_save_is_kept_and_reported() {
        for (accept, edit_pending) in [(false, false), (false, true), (true, false), (true, true)] {
            let session = session_with_two_turns();
            let state = session.dir.join(".state");
            let mut agent = reopen(&session);
            let path = agent.store.path.clone();
            if edit_pending {
                let mut items = agent.items().to_vec();
                items.remove(0);
                std::fs::write(&path, TranscriptStore::serialize_items(&items).unwrap()).unwrap();
                assert!(agent.sync_transcript("between turns").unwrap());
                agent.commit(false).unwrap();
            }
            let events = Arc::new(std::sync::Mutex::new(Vec::new()));
            let sink = events.clone();
            agent.events = Some(Arc::new(move |e| sink.lock().unwrap().push(e)));
            assert!(!agent.sync_transcript("between turns").unwrap());
            agent.push_item(agent.harness_message("later"));
            let history = agent.items().to_vec();

            // The first write that finds an edit is that of `transcript.json`, and the next two
            // are the list and the copy.
            let first = if edit_pending && !accept { 1 } else { 0 };
            let (mut writes, target) = (0, path.clone());
            failpoint::watch(Some(Box::new(move || {
                if writes == first {
                    std::fs::write(&target, "{\"items\": [], \"n\": 1}").unwrap();
                } else if writes == first + 2 {
                    std::fs::write(&target, "{broken").unwrap();
                }
                writes += 1;
            })));
            let sent = history.len();
            let saved = match accept {
                true => agent.confirm_accepted(sent),
                false => agent.commit(false),
            };
            failpoint::watch(None);
            saved.unwrap();

            assert_eq!(items_of(&std::fs::read(&path).unwrap()), history);
            assert_eq!(agent.items(), history);
            assert_eq!(
                agent.session.meta.transcript_edit_pending,
                edit_pending && !accept
            );
            let mut messages: Vec<String> = events
                .lock()
                .unwrap()
                .iter()
                .filter_map(|e| match e {
                    AgentEvent::Recovery {
                        action: REPLACED_EDIT,
                        message,
                        ..
                    } => Some(message.clone()),
                    _ => None,
                })
                .collect();
            messages.sort();
            let mut expected: Vec<_> = ["{\"items\": [], \"n\": 1}", "{broken"]
                .into_iter()
                .map(|edit| {
                    let sha = sha256_hex(edit.as_bytes());
                    let copy = state.join(format!("replaced_edit.{}.json", &sha[..12]));
                    assert_eq!(std::fs::read_to_string(&copy).unwrap(), edit);
                    copy.display().to_string()
                })
                .collect();
            expected.sort();
            assert_eq!(messages.len(), 2, "{messages:?}");
            for (message, copy) in messages.iter().zip(&expected) {
                assert!(message.ends_with(copy), "{message}");
            }
            assert!(unreported_edits(&state).unwrap().is_empty());
            // It is not adopted later either.
            assert!(!agent.sync_transcript("between turns").unwrap());
        }
    }

    /// `transcript.json` is replaced, but the next write fails, so the caller gets an error.
    #[tokio::test]
    async fn a_replaced_edit_is_reported_when_the_save_fails_afterwards() {
        for accept in [false, true] {
            let session = session_with_two_turns();
            let state = session.dir.join(".state");
            let mut agent = reopen(&session);
            let path = agent.store.path.clone();
            let messages = Arc::new(std::sync::Mutex::new(Vec::new()));
            let sink = messages.clone();
            agent.events = Some(Arc::new(move |event| {
                if let AgentEvent::Recovery {
                    action: REPLACED_EDIT,
                    message,
                    ..
                } = event
                {
                    sink.lock().unwrap().push(message);
                }
            }));
            // Acceptance leaves an edit alone that is there when it begins.
            let (target, mut first) = (path.clone(), true);
            failpoint::watch(Some(Box::new(move || {
                if std::mem::take(&mut first) {
                    std::fs::write(&target, "{late").unwrap();
                }
            })));
            // Writes: an attempt, the list, the copy, `transcript.json`, and then `last_good` or
            // `meta.json`.
            failpoint::arm(Some(4), usize::MAX);
            let sent = agent.items().len();
            let saved = match accept {
                true => agent.confirm_accepted(sent),
                false => agent.commit(false),
            };
            failpoint::disarm();
            failpoint::watch(None);
            saved.unwrap_err();
            assert_eq!(items_of(&std::fs::read(&path).unwrap()), agent.items());
            {
                let messages = messages.lock().unwrap();
                assert_eq!(messages.len(), 1, "{messages:?}");
                assert!(messages[0].contains("may have replaced"), "{messages:?}");
            }
            assert!(unreported_edits(&state).unwrap().is_empty());
            agent.commit(false).unwrap();
            assert_eq!(messages.lock().unwrap().len(), 1);
        }
    }

    /// After an error, the agent loads `transcript.json` if that was edited, and saves again.
    #[tokio::test]
    async fn a_message_whose_save_failed_is_there_once() {
        let session = session_with_two_turns();
        // Write 0 is `transcript.json`, and 1 `meta.json`.
        for (fail_at, renamed) in [(0, false), (0, true), (1, false), (1, true)] {
            for edited in [false, true] {
                let case = format!("failed write {fail_at} (renamed: {renamed}), edited: {edited}");
                let mut agent = reopen(&session);
                let message = agent.harness_message("say this once");
                agent.push_item(message.clone());
                let mut expected = agent.items().to_vec();
                arm_switch(fail_at, renamed, usize::MAX);
                let error = agent.commit(false).unwrap_err();
                failpoint::disarm();
                let replaced = (fail_at, renamed) != (0, false);
                let saved = items_of(&std::fs::read(&agent.store.path).unwrap());
                assert_eq!(saved.contains(&message), replaced, "{case}");
                if edited {
                    append_to_file(&agent, "edited");
                    expected = items_of(&std::fs::read(&agent.store.path).unwrap());
                    if !replaced {
                        expected.push(message);
                    }
                }

                agent.note_failure(&error);
                assert_eq!(agent.items(), expected, "{case}");
                let saved = std::fs::read(&agent.store.path).unwrap();
                assert_eq!(items_of(&saved), expected, "{case}");
                let edits = usize::from(edited);
                assert_eq!(agent.meta().transcript_edits as usize, edits, "{case}");
                assert_eq!(agent.meta().transcript_edit_pending, edited, "{case}");
                assert_eq!(agent.notes.len(), edits, "{case}: {:?}", agent.notes);
            }
        }
    }

    /// How a write ends.
    #[derive(Debug, Clone, Copy, PartialEq)]
    enum Write {
        Works,
        /// Before its rename, for example because the disk is full.
        Fails,
        /// After its rename, for example because the directory cannot be synced.
        FailsLate,
    }

    /// Runs `op`, whose write `n` ends as `end(n)` says. Returns how many writes there were.
    fn with_writes(end: impl Fn(usize) -> Write + 'static, op: impl FnOnce()) -> usize {
        let writes = Arc::new(AtomicI32::new(0));
        let seen = writes.clone();
        failpoint::watch(Some(Box::new(move || {
            match end(seen.fetch_add(1, Ordering::SeqCst) as usize) {
                Write::Works => _ = failpoint::disarm(),
                Write::Fails => failpoint::arm(None, 0),
                Write::FailsLate => failpoint::arm_after_rename(0, usize::MAX),
            }
        })));
        op();
        failpoint::watch(None);
        failpoint::disarm();
        writes.load(Ordering::SeqCst) as usize
    }

    /// Replaces the first message of `agent` with another one, as a user would, and saves that.
    fn save_an_edit(agent: &mut Agent) {
        let mut items = agent.items().to_vec();
        items[0] = agent.provider.user_message(&["edited by the user"]);
        std::fs::write(&agent.store.path, json!({"items": items}).to_string()).unwrap();
        assert!(agent.sync_transcript("between turns").unwrap());
        agent.commit(false).unwrap();
    }

    /// The saves that [`failed_saves`] lets fail. All but `FullRollback` and `Compaction` save the
    /// message `m` for the first time.
    #[derive(Debug, Clone, Copy, PartialEq)]
    enum Save {
        Message,
        Turn,
        Accepted,
        /// Stage 1 of the rollback, which keeps the message.
        Rollback,
        /// Stage 2, which drops it. It was saved before.
        FullRollback,
        Compaction,
        /// The history from before a compaction comes back, followed by the message.
        UndoneCompaction,
    }

    impl Save {
        fn prepare(self, agent: &mut Agent, m: &Value) {
            if self == Self::UndoneCompaction {
                Self::Compaction.run(agent).unwrap();
            }
            agent.push_item(m.clone());
            match self {
                Self::Message | Self::Turn | Self::Accepted => {}
                Self::Compaction => agent.commit(false).unwrap(),
                Self::Rollback => assert!(self.roll_back(agent)),
                Self::FullRollback => {
                    agent.commit(false).unwrap();
                    assert!(self.roll_back(agent));
                    agent.commit(false).unwrap();
                    assert!(!self.roll_back(agent));
                }
                Self::UndoneCompaction => {
                    let meta = &mut agent.session.meta;
                    assert!(agent.store.undo_compaction(meta));
                }
            }
        }

        fn roll_back(self, agent: &mut Agent) -> bool {
            let meta = &mut agent.session.meta;
            agent.store.rollback_pending(meta).unwrap()
        }

        fn run(self, agent: &mut Agent) -> Result<(), AgentError> {
            match self {
                Self::Message | Self::Rollback | Self::FullRollback | Self::UndoneCompaction => {
                    agent.commit(false)
                }
                Self::Turn => agent.commit(true),
                Self::Accepted => agent.confirm_accepted(agent.items().len()),
                Self::Compaction => {
                    let mut items = agent.items().to_vec();
                    items.splice(1..3, [agent.harness_message("a summary")]);
                    let path = agent.session.meta_path();
                    let meta = &mut agent.session.meta;
                    let compacted = agent.store.compact(meta, &path, items, 1_000, 0)?;
                    assert!(compacted.is_some());
                    Ok(())
                }
            }
        }
    }

    /// A session after a save that failed, and with it the error path of the agent, or not.
    struct FailedSave<'a> {
        case: String,
        session: &'a Crashable,
        agent: Agent,
        save: Save,
        /// What `transcript.json` held before the save, and what it holds now.
        before: Vec<Value>,
        file: Vec<Value>,
        /// Whether the last write of `meta.json` worked.
        finished: bool,
    }

    /// Calls `check` for each way in which the writes of `save`, and then those of
    /// `note_failure`, can fail. All that is written later works.
    fn failed_saves(save: Save, edited: bool, m: &Value, check: impl Fn(FailedSave)) {
        let session = session_with_two_turns();
        let ways = |n: usize| [(n, Write::Fails), (n, Write::FailsLate)];
        let one = |at: Option<(usize, Write)>| {
            move |n| at.filter(|(k, _)| *k == n).map_or(Write::Works, |(_, w)| w)
        };
        for first in (0..).flat_map(ways) {
            let mut writes = usize::MAX;
            // `None`: the second save works.
            for second in [None].into_iter().chain((1..).flat_map(ways).map(Some)) {
                let mut done = false;
                for last in [Write::Works, Write::Fails] {
                    let mut agent = reopen(&session);
                    if edited {
                        save_an_edit(&mut agent);
                    }
                    save.prepare(&mut agent, m);
                    let read = |agent: &Agent| items_of(&std::fs::read(&agent.store.path).unwrap());
                    let before = read(&agent);
                    let mut result = Ok(());
                    writes = with_writes(one(Some(first)), || result = save.run(&mut agent));
                    let Err(error) = result else { break };
                    // After `last_error.txt` and the writes of the save, `finish` saves `meta.json`.
                    let meta_at = match second {
                        Some((n, _)) => n + 1,
                        None if agent.meta().transcript_edit_pending => 4,
                        None => 3,
                    };
                    let end = move |n: usize| match second {
                        Some((k, way)) if k == n => way,
                        _ if n == meta_at => last,
                        _ => Write::Works,
                    };
                    let seen = with_writes(end, || _ = agent.note_failure(&error));
                    // There was no such write to fail, so another case has this one.
                    if second.is_some_and(|(n, _)| n > 3) || seen <= meta_at {
                        done = true;
                        break;
                    }
                    check(FailedSave {
                        case: format!(
                            "{save:?}, edited: {edited}, failed writes: {first:?}, {second:?}, {last:?}"
                        ),
                        session: &session,
                        file: read(&agent),
                        agent,
                        save,
                        before,
                        finished: last == Write::Works,
                    });
                }
                if done || writes <= first.0 {
                    break;
                }
            }
            if writes <= first.0 {
                assert!(first.0 >= 2, "{save:?}");
                return;
            }
        }
    }

    /// [`failed_saves`] of all kinds, each in a thread of its own.
    fn all_failed_saves(m: &Value, check: impl Fn(FailedSave) + Sync) {
        use Save::*;
        let kinds = [
            (Message, false),
            (Message, true),
            (Turn, false),
            (Accepted, false),
            (Accepted, true),
            (Rollback, true),
            (FullRollback, true),
            (Compaction, false),
            (Compaction, true),
            (UndoneCompaction, false),
            (UndoneCompaction, true),
        ];
        std::thread::scope(|scope| {
            for (save, edited) in kinds {
                let check = &check;
                scope.spawn(move || {
                    let runtime = tokio::runtime::Builder::new_current_thread()
                        .enable_all()
                        .build()
                        .unwrap();
                    let _entered = runtime.enter();
                    failed_saves(save, edited, m, check);
                });
            }
        });
    }

    fn count(items: &[Value], item: &Value) -> usize {
        items.iter().filter(|i| *i == item).count()
    }

    fn message(text: &str) -> Value {
        json!({"type": "message", "role": "user",
               "content": [{"type": "input_text", "text": text}]})
    }

    #[test]
    fn after_a_failed_save_the_process_goes_on_without_loss() {
        let m = message("say this once");
        all_failed_saves(&m, |mut t: FailedSave| {
            let case = &t.case;
            let history = t.agent.items().to_vec();
            let pending = t.agent.meta().transcript_edit_pending;
            assert!(!t.agent.sync_with_disk().unwrap(), "{case}");
            assert!(!t.agent.sync_transcript("between turns").unwrap(), "{case}");
            assert_eq!(t.agent.items(), history, "{case}");
            assert_eq!(
                count(&history, &m),
                usize::from(t.save != Save::FullRollback),
                "{case}"
            );
            // As when the user leaves, with nothing queued.
            t.agent.save_queued_messages().unwrap();
            t.agent.set_idle().unwrap();
            let file = std::fs::read(&t.agent.store.path).unwrap();
            assert_eq!(items_of(&file), history, "{case}");
            let meta = saved_meta(&t.session.dir);
            assert_eq!(meta.transcript_sha, sha256_hex(&file), "{case}");
            assert_eq!(meta.transcript_edit_pending, pending, "{case}");
        });
    }

    #[test]
    fn after_a_failed_save_the_next_start_finds_no_edit() {
        let m = message("say this once");
        all_failed_saves(&m, |t: FailedSave| {
            let FailedSave {
                case,
                session,
                agent,
                ..
            } = t;
            drop(agent);
            let mut agent = session.open(false, None).unwrap();
            let found = findings(&mut agent);
            agent.start().unwrap();
            assert_eq!(agent.items(), t.file, "{case}");
            if !t.finished {
                // As after a crash.
                return;
            }
            assert_eq!(*found.lock().unwrap(), [""; 0], "{case}");
            let good = agent.store.read_last_good().unwrap().unwrap();
            let is_edit = json!(t.file).to_string().contains("edited by the user")
                || t.save == Save::FullRollback
                || t.file != t.before && matches!(t.save, Save::Rollback | Save::Compaction)
                || t.file == t.before && t.save == Save::UndoneCompaction;
            let pending = is_edit && t.file != good;
            assert_eq!(agent.meta().transcript_edit_pending, pending, "{case}");
        });
    }

    #[test]
    fn after_a_failed_save_an_edit_is_adopted_without_loss() {
        let m = message("say this once");
        all_failed_saves(&m, |mut t: FailedSave| {
            let case = &t.case;
            let had_m = count(t.agent.items(), &m) + count(&t.file, &m) > 0;
            let edits = t.agent.meta().transcript_edits;
            append_to_file(&t.agent, "a real edit");
            assert!(!t.agent.sync_with_disk().unwrap(), "{case}");
            assert!(t.agent.sync_transcript("between turns").unwrap(), "{case}");
            assert_eq!(t.agent.meta().transcript_edits, edits + 1, "{case}");
            assert!(t.agent.meta().transcript_edit_pending, "{case}");
            let mut expected = t.file.clone();
            expected.push(message("a real edit"));
            assert!(t.agent.items().starts_with(&expected), "{case}");
            assert_eq!(count(t.agent.items(), &m), usize::from(had_m), "{case}");
            t.agent.commit(false).unwrap();
            // A rejection of the edit does not lose it, either.
            let good = t.agent.store.read_last_good().unwrap().unwrap();
            let in_tail = count(t.agent.store.pending_tail(), &m) + count(&good, &m);
            let kept = usize::from(t.save != Save::FullRollback);
            assert_eq!(in_tail, kept, "{case}");
        });
    }

    #[test]
    fn after_a_failed_save_a_turn_of_another_process_is_loaded_without_loss() {
        let m = message("say this once");
        all_failed_saves(&m, |mut t: FailedSave| {
            let case = &t.case;
            let had_m = count(t.agent.items(), &m) + count(&t.file, &m) > 0;
            let edits = t.agent.meta().transcript_edits;
            let mut turn = t.file.clone();
            turn.push(message("typed in another process"));
            let bytes = TranscriptStore::serialize_items(&turn).unwrap();
            std::fs::write(&t.agent.store.path, &bytes).unwrap();
            std::fs::write(&t.agent.store.last_good_path, &bytes).unwrap();
            let mut meta = saved_meta(&t.session.dir);
            meta.set_edit_state(barehand_core::types::EditState::Clean);
            meta.transcript_sha = sha256_hex(&bytes);
            write_meta(&t.agent.session.meta_path(), &meta).unwrap();

            assert!(t.agent.sync_with_disk().unwrap(), "{case}");
            assert!(!t.agent.sync_transcript("between turns").unwrap(), "{case}");
            assert_eq!(t.agent.meta().transcript_edits.max(edits), edits, "{case}");
            assert!(!t.agent.meta().transcript_edit_pending, "{case}");
            assert!(t.agent.items().starts_with(&turn), "{case}");
            assert_eq!(count(t.agent.items(), &m), usize::from(had_m), "{case}");
            t.agent.save_queued_messages().unwrap();
            assert!(!t.agent.sync_with_disk().unwrap(), "{case}");
            let file = items_of(&std::fs::read(&t.agent.store.path).unwrap());
            assert_eq!(file, t.agent.items(), "{case}");
        });
    }

    /// The disk is full for a while, so `transcript.json` and `meta.json` stay as they are.
    #[tokio::test]
    async fn a_message_typed_while_the_disk_was_full_is_not_lost() {
        let session = session_with_two_turns();
        let mut agent = reopen(&session);
        save_an_edit(&mut agent);
        let m = message("say this once");
        agent.push_item(m.clone());
        let history = agent.items().to_vec();
        with_writes(
            |_| Write::Fails,
            || {
                let error = agent.commit(false).unwrap_err();
                agent.note_failure(&error);
            },
        );
        // They fit together, but nobody else has saved them.
        assert!(!agent.sync_with_disk().unwrap());
        assert_eq!(agent.items(), history);
        agent.commit(false).unwrap();
        let file = items_of(&std::fs::read(&agent.store.path).unwrap());
        assert_eq!(file, history);
    }

    /// `transcript.json` is replaced, then writing fails until `finish` saves the status.
    #[tokio::test]
    async fn a_start_takes_no_file_of_a_failed_save_for_an_edit() {
        let session = session_with_two_turns();
        let mut agent = reopen(&session);
        agent.push_item(message("say this once"));
        let history = agent.items().to_vec();
        with_writes(
            // `last_error.txt` comes between the two saves.
            |n| match n {
                0 => Write::FailsLate,
                1 | 2 => Write::Fails,
                _ => Write::Works,
            },
            || {
                let error = agent.commit(false).unwrap_err();
                agent.note_failure(&error);
            },
        );
        drop(agent);
        let mut agent = session.open(false, None).unwrap();
        agent.start().unwrap();
        assert_eq!(agent.items(), history);
        assert_eq!(agent.meta().status, SessionStatus::Error);
        assert!(!agent.meta().transcript_edit_pending);
    }

    /// `meta.json` could not be saved after `transcript.json`. Then someone puts the old file back,
    /// which that `meta.json` describes.
    #[tokio::test]
    async fn the_file_from_before_a_failed_save_is_an_edit_and_no_turn_of_another_process() {
        let session = session_with_two_turns();
        let mut agent = reopen(&session);
        let before = std::fs::read(&agent.store.path).unwrap();
        let m = message("say this once");
        agent.push_item(m.clone());
        with_writes(
            |n| if n == 0 { Write::Works } else { Write::Fails },
            || _ = agent.commit(false).unwrap_err(),
        );
        std::fs::write(&agent.store.path, &before).unwrap();
        assert!(!agent.sync_with_disk().unwrap());
        assert!(agent.sync_transcript("between turns").unwrap());
        assert_eq!(agent.items(), items_of(&before));
        assert_eq!(agent.store.pending_tail(), [m]);
    }

    /// What `start` says it found in the files.
    fn findings(agent: &mut Agent) -> Arc<std::sync::Mutex<Vec<String>>> {
        let found = Arc::new(std::sync::Mutex::new(Vec::new()));
        let sink = found.clone();
        agent.events = Some(Arc::new(move |event| {
            if let AgentEvent::Recovery {
                action: "resume",
                message,
                ..
            } = event
            {
                sink.lock().unwrap().push(message);
            }
        }));
        found
    }

    /// The recovery of a start replaces `transcript.json` as well: it adds a snapshot of an image.
    /// The process ends without another attempt, so the next one has to report a real edit.
    #[tokio::test]
    async fn after_a_failed_start_the_next_process_reports_only_a_real_edit() {
        let mut session = session_with_two_turns();
        let mut agent = reopen(&session);
        let image = session.root.path().join("image.png");
        std::fs::write(&image, b"\x89PNG\r\n\x1a\n").unwrap();
        agent.push_item(json!({"type": "message", "role": "user",
            "content": [{"type": "image", "path": image}]}));
        agent.commit(false).unwrap();
        drop(agent);
        session.save();
        for (edited, late) in [(false, false), (false, true), (true, false), (true, true)] {
            // The first one is the snapshot, without which a start goes on.
            for fail_at in 1.. {
                let case = format!("edited {edited}, failed write {fail_at} (late: {late})");
                session.restore();
                let mut agent = session.open(false, None).unwrap();
                let _ = std::fs::remove_dir_all(&agent.store.images_dir);
                if edited {
                    append_to_file(&agent, "a real edit");
                }
                let mut started = Ok(());
                let way = if late { Write::FailsLate } else { Write::Fails };
                let end = move |n| if n == fail_at { way } else { Write::Works };
                let writes = with_writes(end, || started = agent.start());
                let Err(error) = started else {
                    assert!(writes <= fail_at && fail_at >= 3, "{case}");
                    break;
                };
                agent.note_failure(&error);
                drop(agent);

                let mut agent = session.open(false, None).unwrap();
                let found = findings(&mut agent);
                agent.start().unwrap();
                let expected = edited.then_some("an edit of transcript.json was adopted");
                assert_eq!(*found.lock().unwrap(), expected.as_slice(), "{case}");
                assert_eq!(agent.meta().transcript_edit_pending, edited, "{case}");
                assert!(
                    json!(agent.items()).to_string().contains("\"snapshot\""),
                    "{case}"
                );
            }
        }
    }

    /// Saves `items` as another process does after a turn, whose request was accepted.
    fn saved_by_another_process(agent: &Agent, items: &[Value]) {
        let bytes = TranscriptStore::serialize_items(items).unwrap();
        std::fs::write(&agent.store.path, &bytes).unwrap();
        let mut meta = saved_meta(&agent.session.dir);
        meta.transcript_sha = sha256_hex(&bytes);
        write_meta(&agent.session.meta_path(), &meta).unwrap();
    }

    /// The save of a turn failed, so its calls are still in `inflight.json`, where another process
    /// finds them. It keeps them, with a note. The rest was only in the memory of this one.
    #[tokio::test]
    async fn a_batch_that_another_process_recovered_is_not_added_again() {
        type Batch = fn(&str) -> Vec<Value>;
        let session = session_with_two_turns();
        let responses: Batch = |output| {
            let text = json!({"type": "message", "role": "assistant",
                "content": [{"type": "output_text", "text": "I deploy it"}]});
            let call = json!({"type": "function_call", "call_id": "c1", "name": "bash",
                "arguments": "{\"command\":\"make deploy\"}"});
            let result = json!({"type": "function_call_output", "call_id": "c1", "output": output});
            // Servers that send no ids for these.
            vec![
                json!({"type": "reasoning", "summary": []}),
                text,
                call,
                result,
            ]
        };
        let chat: Batch = |output| {
            let call = json!({"id": "c1", "type": "function",
                "function": {"name": "bash", "arguments": "{\"command\":\"make deploy\"}"}});
            vec![
                json!({"role": "assistant", "content": "I deploy it", "tool_calls": [call]}),
                json!({"role": "tool", "tool_call_id": "c1", "content": output}),
            ]
        };
        let anthropic: Batch = |output| {
            let call = json!({"type": "tool_use", "id": "c1", "name": "bash",
                "input": {"command": "make deploy"}});
            let result = json!({"type": "tool_result", "tool_use_id": "c1", "content": output});
            vec![
                json!({"role": "assistant",
                    "content": [{"type": "text", "text": "I deploy it"}, call]}),
                json!({"role": "user", "content": [result]}),
            ]
        };
        for batch in [responses, chat, anthropic] {
            let mut agent = reopen(&session);
            // The user says the same again. That is no copy of the first one.
            let yes = message("yes");
            agent.push_item(yes.clone());
            agent.commit(false).unwrap();
            for item in batch("deployed").into_iter().chain([yes.clone()]) {
                agent.push_item(item);
            }
            with_writes(|_| Write::Fails, || _ = agent.commit(true).unwrap_err());

            let mut turn = items_of(&std::fs::read(&agent.store.path).unwrap());
            turn.extend(batch("lost"));
            turn.push(message("c1 may have run"));
            saved_by_another_process(&agent, &turn);
            assert!(agent.sync_with_disk().unwrap());
            assert_eq!(agent.items(), [turn, vec![yes]].concat());
            assert!(!agent.sync_transcript("between turns").unwrap());
        }
    }

    /// Neither the turn nor the compaction after it could be saved. The file has no summary, and the
    /// other process has recovered the call, which the compacted history has as well.
    #[tokio::test]
    async fn a_recovered_batch_is_not_added_again_after_a_compaction_that_could_not_be_saved() {
        let session = session_with_two_turns();
        for (format, turn) in turn_formats() {
            // The summary replaces an earlier call, which may have been the same.
            for earlier in ["pwd", "ls"] {
                let case = format!("{format}, {earlier}");
                let earlier = turn(&[("call_0", json!({"command": earlier}), "a")]);
                let call = |output| turn(&[("call_0", json!({"command": "ls"}), output)]);
                let mut agent = reopen(&session);
                agent.store.items.extend(earlier.clone());
                agent.commit(true).unwrap();
                let m = message("again");
                let unsaved = [vec![m.clone()], call("a b")].concat();
                agent.store.items.extend(unsaved.clone());
                with_writes(|_| Write::Fails, || _ = agent.commit(true).unwrap_err());
                let short = [vec![message("a summary")], unsaved].concat();
                let end = |n| if n == 1 { Write::Fails } else { Write::Works };
                with_writes(end, || _ = agent.replace_history(short, 1_000).unwrap_err());

                let mut turn = items_of(&std::fs::read(&agent.store.path).unwrap());
                assert!(turn.ends_with(&earlier), "{case}");
                turn.extend(call("lost"));
                saved_by_another_process(&agent, &turn);
                assert!(agent.sync_with_disk().unwrap());
                assert_eq!(agent.items(), [turn, vec![m]].concat(), "{case}");
            }
        }
    }

    /// Some servers count the calls of each reply from the start.
    #[tokio::test]
    async fn an_unsaved_call_with_the_id_of_an_earlier_one_follows_a_turn_of_another_process() {
        let session = session_with_two_turns();
        let mut agent = reopen(&session);
        let call = |command: &str, output: &str| {
            [
                json!({"type": "function_call", "call_id": "call_0", "name": "bash",
                    "arguments": json!({"command": command}).to_string()}),
                json!({"type": "function_call_output", "call_id": "call_0", "output": output}),
            ]
        };
        for item in call("ls", "a b") {
            agent.push_item(item);
        }
        agent.commit(true).unwrap();
        let unsaved = call("cat a", "text");
        for item in unsaved.clone() {
            agent.push_item(item);
        }
        with_writes(|_| Write::Fails, || _ = agent.commit(true).unwrap_err());

        let mut turn = items_of(&std::fs::read(&agent.store.path).unwrap());
        turn.push(message("typed in another process"));
        saved_by_another_process(&agent, &turn);
        assert!(agent.sync_with_disk().unwrap());
        assert_eq!(agent.items(), [turn, unsaved.to_vec()].concat());
    }

    /// A reply with the calls `(id, arguments, output)`, and their results, in the format of each
    /// provider.
    type Turn = fn(&[(&str, Value, &str)]) -> Vec<Value>;

    fn turn_formats() -> [(&'static str, Turn); 3] {
        let responses: Turn = |calls| {
            let call = |(id, arguments, _): &(&str, Value, &str)| {
                json!({"type": "function_call", "call_id": id, "name": "bash",
                    "arguments": arguments.to_string()})
            };
            let result = |(id, _, output): &(&str, Value, &str)| json!({"type": "function_call_output", "call_id": id, "output": output});
            let results = calls.iter().map(result);
            calls.iter().map(call).chain(results).collect()
        };
        let chat: Turn = |calls| {
            let call = |(id, arguments, _): &(&str, Value, &str)| {
                json!({"id": id, "type": "function",
                    "function": {"name": "bash", "arguments": arguments.to_string()}})
            };
            let all: Vec<Value> = calls.iter().map(call).collect();
            let result = |(id, _, output): &(&str, Value, &str)| json!({"role": "tool", "tool_call_id": id, "content": output});
            let reply = json!({"role": "assistant", "content": null, "tool_calls": all});
            let results = calls.iter().map(result);
            std::iter::once(reply).chain(results).collect()
        };
        let anthropic: Turn = |calls| {
            let call = |(id, input, _): &(&str, Value, &str)| json!({"type": "tool_use", "id": id, "name": "bash", "input": input});
            let result = |(id, _, output): &(&str, Value, &str)| json!({"type": "tool_result", "tool_use_id": id, "content": output});
            let results: Vec<Value> = calls.iter().map(result).collect();
            let calls: Vec<Value> = calls.iter().map(call).collect();
            vec![
                json!({"role": "assistant", "content": calls}),
                json!({"role": "user", "content": results}),
            ]
        };
        [
            ("Responses", responses),
            ("Chat", chat),
            ("Anthropic", anthropic),
        ]
    }

    /// `unsaved` could not be saved. Then another process has a turn that adds `theirs` to the file.
    /// Returns what this process has after that turn.
    fn after_a_turn_of_another_process(
        session: &Crashable,
        unsaved: &[Value],
        theirs: &[Value],
    ) -> Vec<Value> {
        let mut agent = reopen(session);
        for item in unsaved {
            agent.push_item(item.clone());
        }
        with_writes(|_| Write::Fails, || _ = agent.commit(true).unwrap_err());
        let mut turn = items_of(&std::fs::read(&agent.store.path).unwrap());
        turn.extend(theirs.iter().cloned());
        saved_by_another_process(&agent, &turn);
        assert!(agent.sync_with_disk().unwrap());
        assert!(!agent.sync_transcript("between turns").unwrap());
        assert!(agent.items().starts_with(&turn));
        agent.items()[turn.len()..].to_vec()
    }

    /// So does one that the other process has used in its own turn, for something else.
    #[tokio::test]
    async fn an_unsaved_call_with_the_id_of_one_of_another_process_is_kept() {
        let session = session_with_two_turns();
        for (format, turn) in turn_formats() {
            for theirs in [
                json!({"command": "ls"}),
                json!({"command": "cat a", "timeout": 5}),
            ] {
                let theirs = turn(&[("call_0", theirs, "a b")]);
                let unsaved = turn(&[("call_0", json!({"command": "cat a"}), "text")]);
                let kept = after_a_turn_of_another_process(&session, &unsaved, &theirs);
                assert_eq!(kept, unsaved, "{format}");
            }
        }
    }

    /// The model has made the same call twice, and the server gave both the same id. The other
    /// process has recovered one.
    #[tokio::test]
    async fn a_repeated_call_is_left_out_only_as_often_as_another_process_has_it() {
        let session = session_with_two_turns();
        for (format, turn) in turn_formats() {
            let call = |output| turn(&[("call_0", json!({"command": "ls"}), output)]);
            let unsaved = [call("a"), call("a b")].concat();
            let kept = after_a_turn_of_another_process(&session, &unsaved, &call("lost"));
            assert_eq!(kept, call("a b"), "{format}");
        }
    }

    /// The other process has only one of two calls that were made in the same reply.
    #[tokio::test]
    async fn the_calls_of_a_reply_that_another_process_lacks_are_kept_with_their_results() {
        let session = session_with_two_turns();
        for (format, turn) in turn_formats() {
            let c1 = |output| ("c1", json!({"command": "make"}), output);
            let c2 = ("c2", json!({"command": "make test"}), "passed");
            let c3 = ("c3", json!({"command": "ls"}), "a b");
            let theirs = turn(&[c1("lost")]);
            for others in [vec![c2.clone()], vec![c2.clone(), c3]] {
                for first in [true, false] {
                    let mut calls = others.clone();
                    calls.insert(if first { 0 } else { 1 }, c1("built"));
                    let kept = after_a_turn_of_another_process(&session, &turn(&calls), &theirs);
                    assert_eq!(kept, turn(&others), "{format}");
                }
            }
        }
    }

    /// Two people, or one in two windows, can say the same, and so can two replies.
    #[tokio::test]
    async fn an_unsaved_message_follows_an_equal_one_of_another_process() {
        let session = session_with_two_turns();
        let (asked, done) = (
            message("yes"),
            json!({"role": "assistant", "content": "Done."}),
        );
        let same = [asked, done];
        let kept = after_a_turn_of_another_process(&session, &same, &same);
        assert_eq!(kept, same);
    }

    /// `m` was accepted while someone edited the file, so it is only in `last_good`. Then no save
    /// works, and another process has a turn. If that rolls the edit back, `m` is there again.
    #[tokio::test]
    async fn only_a_rollback_of_another_process_adds_an_accepted_message() {
        let session = session_with_two_turns();
        let m = message("yes");
        for rolled_back in [false, true] {
            let mut agent = reopen(&session);
            agent.push_item(m.clone());
            append_to_file(&agent, "an edit");
            agent.confirm_accepted(agent.items().len()).unwrap();
            let edited = items_of(&std::fs::read(&agent.store.path).unwrap());
            assert!(agent.sync_transcript("between turns").unwrap());
            let n = message("later");
            agent.push_item(n.clone());
            with_writes(|_| Write::Fails, || _ = agent.commit(false).unwrap_err());

            let mut turn = if rolled_back {
                agent.store.read_last_good().unwrap().unwrap()
            } else {
                edited
            };
            // The user says the same there.
            turn.push(m.clone());
            saved_by_another_process(&agent, &turn);
            assert!(agent.sync_with_disk().unwrap());
            let kept = if rolled_back {
                vec![n]
            } else {
                vec![m.clone(), n]
            };
            assert_eq!(agent.items(), [turn, kept].concat(), "{rolled_back}");
        }
    }

    /// No save of an adopted edit works. The other process has it rejected, so it saves the history
    /// from before the edit again, with the hash that `meta.json` had all the time.
    #[tokio::test]
    async fn a_rollback_of_another_process_to_a_known_history_is_no_edit() {
        let session = session_with_two_turns();
        let mut agent = reopen(&session);
        let before = agent.items().to_vec();
        append_to_file(&agent, "a rejected edit");
        assert!(agent.sync_transcript("between turns").unwrap());
        let m = message("say this once");
        agent.push_item(m.clone());
        with_writes(
            |_| Write::Fails,
            || {
                let error = agent.commit(false).unwrap_err();
                agent.note_failure(&error);
            },
        );
        assert!(!agent.sync_with_disk().unwrap());
        assert_eq!(
            saved_meta(&session.dir).transcript_sha,
            sha256_hex(&TranscriptStore::serialize_items(&before).unwrap())
        );

        saved_by_another_process(&agent, &before);
        let edits = saved_meta(&session.dir).transcript_edits;
        assert!(agent.sync_with_disk().unwrap());
        assert!(!agent.sync_transcript("between turns").unwrap());
        assert_eq!(agent.items(), [before, vec![m]].concat());
        assert_eq!(agent.meta().transcript_edits, edits);
        assert!(!agent.meta().transcript_edit_pending);
        // It is a turn of another process only once.
        assert!(!agent.sync_with_disk().unwrap());
    }

    /// The call was saved, but not its result, so the other process has added one of its own.
    #[tokio::test]
    async fn a_call_that_another_process_has_closed_gets_no_second_result() {
        let session = session_with_two_turns();
        let mut agent = reopen(&session);
        let output =
            |text: &str| json!({"type": "function_call_output", "call_id": "c1", "output": text});
        agent.push_item(
            json!({"type": "function_call", "call_id": "c1", "name": "bash",
            "arguments": "{\"command\":\"ls\"}"}),
        );
        agent.commit(false).unwrap();
        agent.push_item(output("a b"));
        with_writes(|_| Write::Fails, || _ = agent.commit(true).unwrap_err());

        let mut turn = items_of(&std::fs::read(&agent.store.path).unwrap());
        turn.push(output("interrupted"));
        saved_by_another_process(&agent, &turn);
        assert!(agent.sync_with_disk().unwrap());
        assert_eq!(agent.items(), turn);
    }

    /// A save failed, and then the file was broken. Nothing is queued.
    #[tokio::test]
    async fn unsaved_messages_behind_an_unreadable_edit_are_reported_every_time() {
        let session = session_with_two_turns();
        let mut agent = reopen(&session);
        let good = std::fs::read(&agent.store.path).unwrap();
        agent.push_item(message("say this once"));
        let history = agent.items().to_vec();
        with_writes(
            |_| Write::Fails,
            || {
                let error = agent.commit(false).unwrap_err();
                agent.note_failure(&error);
            },
        );
        std::fs::write(&agent.store.path, "{broken").unwrap();
        for _ in 0..2 {
            let error = agent.save_queued_messages().unwrap_err();
            assert_eq!(error.to_string(), UNREADABLE_EDIT);
            assert_eq!(std::fs::read(&agent.store.path).unwrap(), b"{broken");
        }
        std::fs::write(&agent.store.path, good).unwrap();
        agent.save_queued_messages().unwrap();
        let saved = std::fs::read(&agent.store.path).unwrap();
        assert_eq!(items_of(&saved), history);
    }

    /// With nothing to save, such an edit is no failure.
    #[tokio::test]
    async fn an_unreadable_edit_alone_does_not_make_leaving_fail() {
        let session = session_with_two_turns();
        let mut agent = reopen(&session);
        std::fs::write(&agent.store.path, "{broken").unwrap();
        agent.sync_transcript("between turns").unwrap();
        assert!(agent.holding_unreadable_edit());
        agent.save_queued_messages().unwrap();
    }

    /// Otherwise the next look would take the turn for an edit.
    #[tokio::test]
    async fn a_turn_of_another_process_that_could_not_be_loaded_is_still_one_later() {
        let session = session_with_two_turns();
        let mut agent = reopen(&session);
        let ours = agent.meta().transcript_sha.clone();
        std::fs::write(&agent.store.path, "{").unwrap();
        let mut meta = saved_meta(&session.dir);
        meta.transcript_sha = sha256_hex(b"{");
        write_meta(&agent.session.meta_path(), &meta).unwrap();
        for _ in 0..2 {
            assert!(agent.sync_with_disk().is_err());
            assert_eq!(agent.meta().transcript_sha, ours);
        }
    }

    /// The agent leaves an unusable file alone. If it changes again before a save, that is kept.
    #[tokio::test]
    async fn only_a_change_of_an_unusable_file_is_kept_by_a_save() {
        let session = session_with_two_turns();
        let mut agent = reopen(&session);
        let path = agent.store.path.clone();
        std::fs::write(&path, "{broken").unwrap();
        agent.sync_transcript("between turns").unwrap();
        agent.commit(false).unwrap();
        assert_eq!(std::fs::read(&path).unwrap(), b"{broken");
        let state = session.dir.join(".state");
        assert!(unreported_edits(&state).unwrap().is_empty());

        std::fs::write(&path, "{half repaired").unwrap();
        agent.commit(false).unwrap();
        assert_eq!(items_of(&std::fs::read(&path).unwrap()), agent.items());
        let copies = unreported_edits(&state).unwrap();
        assert_eq!(copies.len(), 1);
        assert_eq!(std::fs::read(&copies[0]).unwrap(), b"{half repaired");
    }

    #[tokio::test]
    async fn a_failed_report_does_not_hide_a_malformed_edit() {
        let session = session_with_two_turns();
        std::fs::create_dir(session.dir.join(".state/switch_edits.unreported")).unwrap();
        let mut agent = session.open(false, None).unwrap();
        agent.events = Some(Arc::new(|_| {}));
        agent.start().unwrap();
        std::fs::write(&agent.store.path, "{broken").unwrap();
        agent.sync_transcript("between turns").unwrap();
        assert_eq!(agent.unreadable_sha, Some(sha256_hex(b"{broken")));
    }

    #[tokio::test]
    async fn switching_the_api_writes_a_missing_transcript_anew() {
        let session = session_with_two_turns();
        let mut agent = reopen(&session);
        let history = agent.items().to_vec();
        std::fs::remove_file(&agent.store.path).unwrap();
        switch_to_anthropic(&mut agent).unwrap();

        let converted = crate::providers::convert::convert(
            &history,
            ProviderKind::OpenaiResponses,
            ProviderKind::Anthropic,
        );
        assert_eq!(agent.items(), converted);
        for path in [&agent.store.path, &agent.store.last_good_path] {
            assert_eq!(items_of(&std::fs::read(path).unwrap()), converted);
        }
        // Only the note about the switch: the file is there again.
        assert_eq!(agent.notes.len(), 1, "{:?}", agent.notes);
        assert!(agent.notes[0].contains("the API changed"));
    }

    /// The undo record may have been left by another store or process.
    #[tokio::test]
    async fn a_new_store_does_not_use_switched_files() {
        let session = session_with_two_turns();
        let mut agent = reopen(&session);
        let original = agent.items().to_vec();
        let workdir = agent.cfg.workdir.clone();
        let meta_path = agent.session.meta_path();
        failpoint::arm(Some(4), 5);
        switch_to_anthropic(&mut agent).unwrap_err();
        failpoint::disarm();
        drop(agent);
        let left = Files::of(&session.dir);
        let mut meta: Meta = serde_json::from_slice(&left.meta).unwrap();

        let mut store = TranscriptStore::new(&session.dir);
        let when = "between turns";
        assert!(store.load_if_edited(&mut meta, &workdir, 1, when).is_err());
        assert!(store.commit(true, &mut meta, &meta_path).is_err());
        assert!(store.confirm_accepted(&mut meta, &meta_path).is_err());
        assert!(store.persist_meta(&meta, &meta_path).is_err());
        let (src, dst) = (ProviderKind::OpenaiResponses, ProviderKind::Anthropic);
        assert!(store.switch_api(src, dst, &mut meta, &meta_path).is_err());
        assert!(Files::of(&session.dir) == left);

        store
            .recover_on_start(&mut meta, &meta_path, &workdir, 1 << 20)
            .unwrap();
        assert_eq!(store.items, original);
        assert_eq!(meta.cache_anchors, [1, 3]);
        store.commit(false, &mut meta, &meta_path).unwrap();
    }

    /// Syncing the removal of the undo record fails, and so does writing the record again. Then
    /// it is in memory only, and whatever the agent does next has to finish the undo.
    #[tokio::test]
    async fn an_undo_that_only_the_agent_knows_of_is_finished_first() {
        let session = session_with_two_turns();
        for next in ["recover", "idle", "final"] {
            let mut agent = reopen(&session);
            let original = agent.items().to_vec();
            let before = Files::of(&session.dir);
            failpoint::arm(Some(6), 7);
            switch_to_anthropic(&mut agent).unwrap_err();
            failpoint::disarm();
            let left = Files::of(&session.dir);
            assert!(left.undo.is_none() && left.transcript != before.transcript);
            match next {
                "recover" => {
                    let meta_path = agent.session.meta_path();
                    let workdir = agent.cfg.workdir.clone();
                    let meta = &mut agent.session.meta;
                    agent
                        .store
                        .recover_on_start(meta, &meta_path, &workdir, 1 << 20)
                        .unwrap();
                    assert_eq!(agent.items(), original);
                    assert_eq!(agent.meta().cache_anchors, [1, 3]);
                }
                "idle" => {
                    agent.session.meta.status = SessionStatus::Running;
                    agent.set_idle().unwrap();
                }
                _ => agent
                    .write_final(&TurnOutcome {
                        status: SessionStatus::Done,
                        text: "done".into(),
                    })
                    .unwrap(),
            }
            drop(agent);
            let after = Files::of(&session.dir);
            assert!(after.transcript == before.transcript, "{next}");
            assert!(after.last_good == before.last_good, "{next}");
            assert!(after.prompt == before.prompt, "{next}");
            let mut agent = session.open(false, None).unwrap();
            agent.start().unwrap();
            assert_eq!(agent.items(), original, "{next}");
            assert_eq!(agent.meta().cache_anchors, [1, 3], "{next}");
        }
    }

    #[tokio::test]
    async fn a_fork_that_fails_on_the_prompt_leaves_nothing_behind() {
        let session = session_with_two_turns();
        std::fs::write(session.dir.join("prompt.md"), [0xff]).unwrap();
        let forks = session.root.path().join("no forks");
        assert!(Session::fork(&session.dir, &forks).is_err());
        assert!(!forks.exists());
    }

    #[tokio::test]
    async fn an_open_session_can_be_forked() {
        let parent = Crashable::new(None, Some("FIRST"));
        let agent = parent.open(false, None).unwrap();
        let child = Session::fork(&parent.dir, &parent.root.path().join("forks")).unwrap();
        assert_eq!(child.meta.cache_key, agent.meta().cache_key);
    }

    /// An agent on `session` that talks to `api_base` and retries once, with the clock of a
    /// last call `secs_ago` whose cache lives for a day.
    fn agent_with_clock(session: &Crashable, api_base: &str, secs_ago: f64) -> Agent {
        session.restore();
        let mut agent = session.open(false, None).unwrap();
        agent.cfg.api_base = Some(api_base.to_string());
        agent.cfg.prompt_cache_retention = Some("24h".into());
        agent.cfg.request_max_retries = 1;
        agent.cfg.stream_max_retries = 1;
        agent.cfg.unbounded_connection_retries = false;
        agent.provider = build_provider(&agent.cfg, &agent.home).unwrap();
        agent.start().unwrap();
        let last = CachedRequest::new(&agent.cfg, &agent.system_prompt);
        let meta = &mut agent.session.meta;
        meta.last_call_ts = now_ts() - secs_ago;
        meta.last_cache_ttl_s = Some(86_400);
        meta.last_request = Some(last);
        agent.commit(false).unwrap();
        agent
    }

    fn expiries_logged(dir: &Path) -> usize {
        let journal = std::fs::read_to_string(dir.join("log/journal.jsonl")).unwrap_or_default();
        journal.matches("\"cache_expired\"").count()
    }

    fn saved_meta(dir: &Path) -> Meta {
        serde_json::from_slice(&std::fs::read(dir.join(".state/meta.json")).unwrap()).unwrap()
    }

    /// Fails if an event is in the journal at a write that comes before its mark is saved.
    fn watch_for_unmarked_expiry(dir: &Path) {
        let dir = dir.to_path_buf();
        failpoint::watch(Some(Box::new(move || {
            let marked = saved_meta(&dir).cache_expiry_logged.is_some();
            assert!(marked || expiries_logged(&dir) == 0);
        })));
    }

    #[tokio::test]
    async fn a_crash_before_the_expiry_mark_is_saved_logs_nothing() {
        let session = Crashable::new(None, None);
        let mut agent = agent_with_clock(&session, "http://127.0.0.1:1", 100_000.0);
        watch_for_unmarked_expiry(&session.dir);
        failpoint::arm(None, 0);
        let result = agent.call_model(false).await;
        failpoint::disarm();
        assert!(result.is_err());
        assert_eq!(expiries_logged(&session.dir), 0);
        assert_eq!(saved_meta(&session.dir).cache_expiry_logged, None);
        let cfg = agent.cfg.clone();
        drop(agent);

        // The next processes log it once, although no request gets through.
        for _ in 0..2 {
            let mut agent = Agent::open(&session.dir)
                .barehand_home(session.root.path().join("home"))
                .config(cfg.clone())
                .build()
                .unwrap();
            agent.start().unwrap();
            assert!(agent.call_model(false).await.unwrap().result.is_err());
            assert_eq!(expiries_logged(&session.dir), 1);
        }
        failpoint::watch(None);
    }

    /// The cache expires while the call waits for its retry, so the mark needs its own save.
    #[tokio::test]
    async fn an_expiry_during_a_retry_is_marked_before_it_is_logged() {
        use axum::http::StatusCode;
        const REPLY: &str = include_str!("../tests/fixtures/responses_text.sse");
        for crash in [false, true] {
            let sent = Arc::new(std::sync::atomic::AtomicUsize::new(0));
            let count = sent.clone();
            let app = axum::Router::new().fallback(move || {
                let first = count.fetch_add(1, Ordering::SeqCst) == 0;
                async move {
                    if first {
                        (StatusCode::TOO_MANY_REQUESTS, [("retry-after", "3")], "")
                    } else {
                        let sse = [("content-type", "text/event-stream")];
                        (StatusCode::OK, sse, REPLY)
                    }
                }
            });
            let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
            let api_base = format!("http://{}", listener.local_addr().unwrap());
            let server = tokio::spawn(async move { axum::serve(listener, app).await });

            let session = Crashable::new(None, None);
            let mut agent = agent_with_clock(&session, &api_base, 86_400.0 - 2.0);
            watch_for_unmarked_expiry(&session.dir);
            // Set again, so that slow saves so far do not use up the two seconds.
            agent.session.meta.last_call_ts = now_ts() - (86_400.0 - 2.0);
            // Write 0 says that a call is pending, and write 1 saves the mark.
            failpoint::arm(None, if crash { 1 } else { usize::MAX });
            let retried = agent.call_model(false).await;
            let writes = failpoint::disarm();
            failpoint::watch(None);
            server.abort();
            assert!(retried.unwrap().result.is_ok(), "the response is kept");
            assert_eq!(sent.load(Ordering::SeqCst), 2);
            assert_eq!(writes, 2);
            assert_eq!(expiries_logged(&session.dir), usize::from(!crash));
            let saved = saved_meta(&session.dir);
            assert_eq!(saved.cache_expiry_logged.is_some(), !crash);
            assert!(saved.usage_pending, "the usage is not counted yet");
        }
    }

    /// An API that gives every request the same reply. Ends with the test process.
    fn serve_reply(text: &str) -> String {
        use std::io::{BufRead, BufReader, Read, Write};
        let event = json!({"type": "response.completed", "response": {
            "id": "r", "status": "completed", "model": "gpt-5.4",
            "output": [{"type": "message", "role": "assistant", "status": "completed",
                        "content": [{"type": "output_text", "text": text}]}],
            "usage": {"input_tokens": 1000, "output_tokens": 10},
        }});
        let body = format!("event: response.completed\ndata: {event}\n\n");
        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let base = format!("http://{}/v1", listener.local_addr().unwrap());
        std::thread::spawn(move || {
            for stream in listener.incoming() {
                let mut stream = BufReader::new(stream.unwrap());
                let mut length = 0;
                loop {
                    let mut line = String::new();
                    stream.read_line(&mut line).unwrap();
                    if let Some(n) = line.to_ascii_lowercase().strip_prefix("content-length:") {
                        length = n.trim().parse().unwrap();
                    }
                    if line.trim().is_empty() {
                        break;
                    }
                }
                stream.read_exact(&mut vec![0; length]).unwrap();
                let head = format!(
                    "HTTP/1.1 200 OK\r\ncontent-type: text/event-stream\r\n\
                     content-length: {}\r\nconnection: close\r\n\r\n",
                    body.len()
                );
                let _ = stream.get_mut().write_all((head + &body).as_bytes());
            }
        });
        base
    }

    /// Whichever write fails, alone or with all later ones, neither the session in memory nor
    /// the files hold the request for a savepoint without the reply.
    #[tokio::test]
    async fn a_failed_write_never_leaves_a_savepoint_request_without_its_reply() {
        let api_base = serve_reply("<!-- savepoint -->\ngoal: ship it");
        for (renamed, crash) in [(false, false), (true, false), (false, true), (true, true)] {
            for fail_at in 0.. {
                let case = format!("write {fail_at}, renamed {renamed}, crash {crash}");
                let root = tempfile::TempDir::new().unwrap();
                let mut cfg = Config::defaults(false);
                cfg.auth = "none".into();
                cfg.workdir = root.path().to_path_buf();
                cfg.api_base = Some(api_base.clone());
                let mut agent = Agent::create(root.path().join("sessions"), cfg.clone())
                    .barehand_home(root.path())
                    .build()
                    .unwrap();
                agent.start().unwrap();
                agent.push_item(json!({"type": "message", "role": "user", "content": "hi"}));
                agent.commit(true).unwrap();

                let crash_at = if crash { fail_at + 1 } else { usize::MAX };
                arm_switch(fail_at, renamed, crash_at);
                let result = agent.request_savepoint("the note").await;
                let writes = failpoint::disarm();
                let check = |items: &[Value], place: &str| {
                    let text = serde_json::to_string(items).unwrap();
                    let (note, reply) = (text.contains("the note"), text.contains("ship it"));
                    assert_eq!(note, reply, "{case}, {place}");
                    note
                };
                let kept = check(agent.items(), "in memory");
                let dir = agent.session.dir.clone();
                drop(agent);
                let mut agent = Agent::open(&dir)
                    .barehand_home(root.path())
                    .config(cfg)
                    .build()
                    .unwrap();
                agent.start().unwrap();
                let saved = check(agent.items(), "on disk");
                if writes <= fail_at {
                    assert_eq!(result.unwrap().outcome, SavepointOutcome::Written);
                    assert!(kept && saved, "{case}");
                    assert!(fail_at >= 4, "{case}");
                    break;
                }
                // Once the reply was counted, a failure comes with what it cost.
                if let Ok(attempt) = &result {
                    let not_saved = matches!(attempt.outcome, SavepointOutcome::NotSaved(_));
                    assert!(not_saved && attempt.cost_usd.is_some(), "{case}");
                }
                assert_eq!(result.is_ok(), kept, "{case}");
            }
        }
    }
}
