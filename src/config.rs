//! Session configuration, model pricing, cache thresholds, and prompt rendering.

use std::borrow::Cow;
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use barehand_core::cache_state::CacheClock;
pub use barehand_core::cache_state::CacheState;
use barehand_core::pricing::{CostRates, UsageTokens, compute_call_cost as core_compute_call_cost};
pub use barehand_core::types::CacheTtl;
use barehand_core::types::EditState;
use serde::{Deserialize, Serialize};
use serde_json::Value;
use thiserror::Error;

use crate::images::default_max_bytes;
use crate::providers::vertex;
use crate::session::sha256_hex;

use crate::headers::{ExtraHeaders, to_header_map};

pub const BASE_PROMPT_TEMPLATE: &str = include_str!("prompt.md");

/// The whole system prompt of a `no_tools` session. It names no tool and no transcript path,
/// since the model has no way to edit the file.
pub const NO_TOOLS_PROMPT: &str = include_str!("prompt_no_tools.md");

/// `request_extra` keys that would hand the model tools behind `no_tools`.
const TOOL_REQUEST_KEYS: &[&str] = &[
    "tools",
    "tool_choice",
    "parallel_tool_calls",
    "functions",
    "function_call",
    "mcp_servers",
];

/// `request_extra` keys, besides those in [`TOOL_REQUEST_KEYS`], that rule out asking for a
/// savepoint: they replace the history, so the model would not see the question, or can make the
/// API run something or keep the question.
const NO_SAVEPOINT_KEYS: &[&str] = &[
    "input",
    "messages",
    "prompt",
    "conversation",
    "web_search_options",
    "plugins",
];

/// `request_extra` keys, besides those in [`TOOL_REQUEST_KEYS`] and [`NO_SAVEPOINT_KEYS`], that are
/// about the conversation and not the endpoint, so a request for a title goes without them.
const CONVERSATION_KEYS: &[&str] = &[
    "system",
    "instructions",
    "previous_response_id",
    "cache_control",
    "prompt_cache_key",
    "response_format",
    "text",
    "stop",
    "stop_sequences",
];

/// `request_extra` keys that set how much the model thinks. A Chat host may need the spelling the
/// user chose. The other APIs have only one, which `reasoning_effort` covers.
const THINKING_KEYS: &[&str] = &[
    "reasoning",
    "reasoning_effort",
    "thinking",
    "enable_thinking",
    "output_config",
];

/// `request_extra` keys that replace the generated output limit.
const OUTPUT_LIMIT_KEYS: &[&str] = &["max_tokens", "max_completion_tokens", "max_output_tokens"];

/// Room for a title and a little thinking.
#[cfg(feature = "cli")]
const TITLE_MAX_OUTPUT_TOKENS: u64 = 2_048;

const INTERACTIVE_NOTE: &str = "In an interactive session, replying without a tool call ends the current turn and hands control back to the user.";

const PROMPT_CACHE_HINT_TEMPLATE: &str = "Prompt caching matches from the start of {transcript_path}: unchanged prefixes stay cached, while edits invalidate caching for everything after the earliest changed item.";

/// Configuration keys honored only from the user-level `$BAREHAND_HOME/config.json`.
/// These are never written to or loaded from a session's `config.json`.
pub const USER_LEVEL_ONLY_KEYS: &[&str] = &[
    "hooks",
    "mcp_servers",
    "projects",
    "prompt_history",
    "auto_title",
    "notify",
    "notify_min_s",
    "undo_snapshots",
    "spinner",
    "presets",
];

/// The value of [`Config::auth`] for Claude on Google Cloud (Vertex AI), with Google's Application
/// Default Credentials.
pub const GOOGLE_ADC: &str = "google_adc";

/// In the `config.json` of a session that barehand created: which defaults it saved there. Without
/// it, an interactive session has `progress_updates: true`, whether or not the user set that. From
/// [`CONFIG_VERSION`] 1 on, only the user turns it on.
pub(crate) const CONFIG_VERSION_KEY: &str = "config_version";
pub(crate) const CONFIG_VERSION: u64 = 1;

#[derive(Debug, Error)]
pub enum ConfigError {
    #[error("I/O error reading config: {0}")]
    Io(#[from] std::io::Error),
    #[error("config JSON must be an object")]
    NotAnObject,
    #[error("invalid JSON in config: {0}")]
    Json(#[from] serde_json::Error),
    #[error("invalid configuration value: {0}")]
    Validation(String),
    /// A preset that is invalid, or does not fit what it was combined with.
    #[error("{0}")]
    Preset(String),
}

/// Effective configuration loaded from defaults, user-level config, and session config,
/// together with any warnings the caller can queue as harness notes.
#[derive(Debug, Clone)]
pub struct LoadedConfig {
    pub config: Config,
    pub warnings: Vec<String>,
    /// The provider the files name, if the session was switched to another one.
    pub switched_from: Option<ProviderKind>,
    /// The custom headers that may go to `config.provider`, as recorded when the session's
    /// provider was switched. Empty for a session that never switched.
    pub confirmed_headers: ConfirmedHeaders,
    /// Whom the configured key is for, also when `config` does not use it because it is for
    /// another provider. `None` if no `api_key_env` is configured.
    pub configured_key: Option<ConfiguredKey>,
}

/// An `api_key_env`, with the settings that say whom its key is for. `provider` and `auth` are
/// those that go with the file it comes from, which need not be the ones in use.
#[derive(Debug, Clone)]
pub struct ConfiguredKey {
    /// The value of `api_key_env`. It may be a key, pasted by mistake, so do not show it.
    pub env: String,
    pub provider: ProviderKind,
    auth: String,
    /// Where the key goes with the settings in the files. If they do not use it, where it goes
    /// with those of its own file.
    api_base: Option<String>,
}

impl ConfiguredKey {
    /// The one in use in `cfg`.
    fn of(cfg: &Config) -> Option<Self> {
        Some(Self {
            env: cfg.api_key_env.clone()?,
            provider: cfg.provider,
            auth: cfg.auth.clone(),
            api_base: cfg.api_base.clone(),
        })
    }

    /// Whether the key may go to `provider` at the configured address `api_base`. Otherwise it
    /// would be the key of one company, sent to another.
    pub fn is_for(&self, provider: ProviderKind, api_base: Option<&str>) -> bool {
        // Such as a gateway for several providers. Without `api_key`, the key never went there.
        let same_address = self.auth == "api_key"
            && match (&self.api_base, api_base) {
                (Some(old), Some(new)) => old.trim_end_matches('/') == new.trim_end_matches('/'),
                _ => false,
            };
        same_address || self.is_for_provider(provider)
    }

    /// Whether the key is for `provider`, whatever the address.
    fn is_for_provider(&self, provider: ProviderKind) -> bool {
        // The sign-in is only for Claude, and did not use the key. So nothing says that the key is
        // for another provider, even if the file names that one, or none.
        let known = self.auth != GOOGLE_ADC || provider == ProviderKind::Anthropic;
        known && provider.default_api_key_env() == self.provider.default_api_key_env()
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize, Default)]
#[serde(rename_all = "kebab-case")]
pub enum ProviderKind {
    #[default]
    OpenaiResponses,
    Anthropic,
    OpenaiChat,
}

impl ProviderKind {
    /// The name used in `config.json`.
    pub fn name(self) -> &'static str {
        match self {
            Self::OpenaiResponses => "openai-responses",
            Self::Anthropic => "anthropic",
            Self::OpenaiChat => "openai-chat",
        }
    }

    pub fn default_model(self) -> &'static str {
        match self {
            Self::OpenaiResponses => "gpt-5.4",
            // Sonnet 5.6 is not yet available on every account (a 404 is fatal, with no fallback),
            // so new sessions use 5.5 until it is. Pricing and cache rules for 5.6 stay in place.
            Self::Anthropic => "claude-sonnet-5-5",
            Self::OpenaiChat => "gpt-5.4",
        }
    }

    pub fn default_api_base(self) -> &'static str {
        match self {
            Self::OpenaiResponses => "https://api.openai.com/v1",
            Self::Anthropic => "https://api.anthropic.com",
            Self::OpenaiChat => "https://api.openai.com/v1",
        }
    }

    pub fn default_api_key_env(self) -> &'static str {
        match self {
            Self::OpenaiResponses | Self::OpenaiChat => "OPENAI_API_KEY",
            Self::Anthropic => "ANTHROPIC_API_KEY",
        }
    }

    pub fn image_part_hint(self) -> &'static str {
        match self {
            Self::OpenaiResponses => {
                r#"{"role": "user", "content": [{"type": "image", "path": "<file>"}]} (or as a content part of a user message; relative paths resolve against workdir; native input_image parts are also accepted)"#
            }
            Self::Anthropic => {
                r#"{"role": "user", "content": [{"type": "image", "path": "<file>"}]} (or as a content part of a user message; relative paths resolve against workdir; native image blocks are also accepted)"#
            }
            Self::OpenaiChat => {
                r#"{"role": "user", "content": [{"type": "image", "path": "<file>"}]} (or as a content part of a user message; relative paths resolve against workdir; native image_url parts are also accepted)"#
            }
        }
    }
}

/// Serde representation of [`CacheTtl`] (`"5m"` / `"1h"`); the core type carries no serde impls.
mod cache_ttl_serde {
    use super::CacheTtl;
    use serde::{Deserialize, Deserializer, Serializer, de::Error};

    pub fn serialize<S: Serializer>(ttl: &CacheTtl, s: S) -> Result<S::Ok, S::Error> {
        s.serialize_str(match ttl {
            CacheTtl::FiveMin => "5m",
            CacheTtl::OneHour => "1h",
        })
    }

    pub fn deserialize<'de, D: Deserializer<'de>>(d: D) -> Result<CacheTtl, D::Error> {
        match String::deserialize(d)?.as_str() {
            "5m" => Ok(CacheTtl::FiveMin),
            "1h" => Ok(CacheTtl::OneHour),
            other => Err(D::Error::unknown_variant(other, &["5m", "1h"])),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PricingRate {
    pub input: f64,
    pub cached_input: f64,
    #[serde(default)]
    pub cache_write: Option<f64>,
    #[serde(default)]
    pub cache_write_1h: Option<f64>,
    pub output: f64,
    #[serde(default)]
    pub long: Option<Box<PricingRate>>,
    #[serde(default)]
    pub long_above: Option<u64>,
}

impl PricingRate {
    pub fn to_core(&self) -> CostRates {
        CostRates {
            input: self.input,
            cached_input: self.cached_input,
            cache_write: self.cache_write,
            cache_write_1h: self.cache_write_1h,
            output: self.output,
            long: self.long.as_deref().map(|r| Box::new(r.to_core())),
            long_above: self.long_above,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum SessionStatus {
    Running,
    #[default]
    Idle,
    Done,
    Replied,
    Interrupted,
    Error,
    ContextFull,
    StoppedMaxTurns,
    StoppedMaxCost,
    StoppedRefusal,
    StoppedIncomplete,
    StoppedUsageLimit,
}

/// The signal that a headless run got, which decides its exit code unless the run failed.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum InterruptSignal {
    /// `SIGINT`, exit code `130`.
    Int,
    /// `SIGTERM`, exit code `143`.
    Term,
    /// `SIGHUP`, exit code `129`.
    Hup,
}

impl SessionStatus {
    /// Returns the headless process exit code for a session that ended in `self`.
    ///
    /// `signal` is the signal that the run got, if any: `130` for `SIGINT`, `143` for
    /// `SIGTERM`, and `129` for `SIGHUP`. It decides the code also when it came too late to
    /// interrupt the run, such as during the final save of a `Done` one. A failed run maps to
    /// `1` in any case, and so does a session still marked `Running` at exit, which did not
    /// finish cleanly. `Interrupted` without a signal maps to `130`.
    pub fn headless_exit_code(self, signal: Option<InterruptSignal>) -> i32 {
        let by_signal = signal.map(|signal| match signal {
            InterruptSignal::Int => 130,
            InterruptSignal::Term => 143,
            InterruptSignal::Hup => 129,
        });
        match self {
            Self::Running | Self::Error | Self::StoppedUsageLimit => 1,
            Self::Done | Self::Replied | Self::Idle => by_signal.unwrap_or(0),
            Self::StoppedMaxTurns
            | Self::StoppedMaxCost
            | Self::StoppedRefusal
            | Self::StoppedIncomplete
            | Self::ContextFull => by_signal.unwrap_or(2),
            Self::Interrupted => by_signal.unwrap_or(130),
        }
    }
}

/// How long OpenAI's in-memory prompt cache is assumed to last; it has no published TTL.
const IN_MEMORY_TTL_S: u64 = 300;
/// The lifetime of `prompt_cache_retention: "24h"`.
const EXTENDED_RETENTION_TTL_S: u64 = 86_400;

/// `ttl` in seconds.
pub(crate) fn cache_ttl_secs(ttl: CacheTtl) -> u64 {
    match ttl {
        CacheTtl::FiveMin => 300,
        CacheTtl::OneHour => 3_600,
    }
}

fn default_savepoint_lead() -> u64 {
    180
}

fn default_notify_min() -> u64 {
    30
}

fn default_true() -> bool {
    true
}

/// What a request has to share with an earlier one to reuse its prompt cache.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CachedRequest {
    pub provider: ProviderKind,
    /// The model the request asked for. The response may name another one.
    pub model: String,
    /// SHA-256 of `prompt.md`. A system prompt in `request_extra` is not looked at.
    pub prompt_sha: String,
    /// On Vertex AI, where each project and location has a cache of its own. `None` elsewhere.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub vertex: Option<VertexConfig>,
}

impl CachedRequest {
    /// A request made with `cfg` and the system prompt `prompt`.
    pub fn new(cfg: &Config, prompt: &str) -> Self {
        Self {
            provider: cfg.provider,
            model: cfg.request_model().to_string(),
            prompt_sha: sha256_hex(prompt.as_bytes()),
            vertex: cfg.uses_vertex().then(|| cfg.vertex.clone()),
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Meta {
    pub turn: u64,
    pub t0: f64,
    pub elapsed_s: f64,
    pub status: SessionStatus,
    pub finish_summary: Option<String>,
    pub model_calls: u64,
    pub input_tokens: u64,
    pub cached_tokens: u64,
    pub cache_write_tokens: u64,
    pub cache_write_5m_tokens: u64,
    pub cache_write_1h_tokens: u64,
    pub output_tokens: u64,
    pub reasoning_tokens: u64,
    pub cost_usd: f64,
    pub cost_known: bool,
    /// The usage of every response is known, so the token counters are whole.
    #[serde(default = "default_true")]
    pub usage_complete: bool,
    /// A model call was started and its usage is not settled yet. Saved before the request,
    /// so a process that dies, or a run that is dropped, leaves it behind.
    #[serde(default)]
    pub usage_pending: bool,
    pub last_context_tokens: u64,
    /// What the harness estimated for the history in that request, without the prompt and the
    /// tools. 0 if that is unknown.
    #[serde(default)]
    pub last_context_estimate: u64,
    pub last_cached_tokens: u64,
    pub last_cache_write_tokens: u64,
    pub last_call_ts: f64,
    /// How long the prompt cache lives after the last accepted call, in seconds. `None` before
    /// the first call, and for sessions created before this field existed.
    #[serde(default)]
    pub last_cache_ttl_s: Option<u64>,
    /// Call-trace index of the request behind the other `last_*` fields, if it was traced.
    #[serde(default)]
    pub last_call_request: Option<usize>,
    /// Hash of the provider and endpoint that answered the last call. Another one does not
    /// have its cache.
    #[serde(default)]
    pub last_call_backend: Option<String>,
    /// The request prefix was changed on purpose (a recovery, a provider or model switch, a
    /// new system prompt) since the last accepted call, so a cache miss is expected.
    #[serde(default)]
    pub prefix_changed: bool,
    /// What the last accepted call sent. A fork copies it, so its first request is compared with
    /// the parent's last one. `None` before the first call, and for sessions whose last call was
    /// made before this field existed.
    #[serde(default)]
    pub last_request: Option<CachedRequest>,
    /// Hash of everything else the last accepted call sent besides the history: tools, thinking,
    /// and other settings, some of which a cache entry depends on. Kept like `last_request`.
    #[serde(default)]
    pub last_request_settings: Option<String>,
    /// The `last_call_backend` that rejected `stream_options`, if one did, so that the next
    /// process does not send them again.
    #[serde(default)]
    pub stream_options_rejected_by: Option<String>,
    /// The `last_call_ts` whose lost cache was already logged as `cache_expired`, so that a
    /// retry of a cold request, here or after a reopen, does not log it again. A fork starts
    /// with `None`, because it has its own journal.
    #[serde(default)]
    pub cache_expiry_logged: Option<f64>,
    /// `turn` right after the last time the model was asked for a savepoint, whatever came of
    /// it, or 0. It is not asked again before there was another turn.
    #[serde(default)]
    pub savepoint_attempt_turn: u64,
    /// The model was asked for a title, whatever came of it. It is asked once.
    #[serde(default)]
    pub title_attempted: bool,
    pub model_latency_s: f64,
    pub throttle_waits: u64,
    pub throttle_wait_s: f64,
    pub tool_calls: u64,
    pub bash_calls: u64,
    /// `turn` when a run last started a command without a snapshot from before it, or 0. `/undo`
    /// does not go back past that.
    #[serde(default)]
    pub uncovered_turn: u64,
    pub transcript_edits: u64,
    pub crashes: u64,
    pub transcript_sha: String,
    pub transcript_edit_pending: bool,
    #[serde(default)]
    pub edit_grew_context: bool,
    #[serde(default)]
    pub rollback_tried_with_tail: bool,
    #[serde(default)]
    pub cache_anchors: Vec<usize>,
    #[serde(default)]
    pub prev_cache_anchors: Vec<usize>,
    /// The exact `transcript.json` path rendered into `prompt.md`, so `/fork` can
    /// rewrite it for the child even when the session was reached through a symlink or
    /// a relative path. `None` for sessions created before this field existed.
    #[serde(default)]
    pub prompt_transcript_path: Option<String>,
    /// The caller's change to the built-in system prompt, kept so that rendering
    /// `prompt.md` again (a provider switch, a missing file) reproduces it.
    #[serde(default)]
    pub prompt_override: Option<PromptOverride>,
    /// SHA-256 of `prompt.md` as last written with `prompt_override`. With another hash on disk,
    /// or `None`, the file is the caller's own text, which is never cut or thrown away for an
    /// append.
    #[serde(default)]
    pub prompt_sha: Option<String>,
    /// The `no_tools` setting `prompt.md` was written for, along with `prompt_sha`.
    #[serde(default)]
    pub prompt_no_tools: Option<bool>,
    /// A change of `prompt.md` announced before the file is written, so that a crash between
    /// the two files leaves no doubt about which prompt is on disk.
    #[serde(default)]
    pub prompt_pending: Option<PendingPrompt>,
    /// What the sessions this one continues have cost. Counts towards `max_cost_usd`.
    #[serde(default)]
    pub prior_cost_usd: f64,
    /// Whether the price of every call in those sessions is known.
    #[serde(default = "default_true")]
    pub prior_cost_known: bool,
    /// The provider whose format the transcript is in, once a provider switch converted it or
    /// was undone. It then takes precedence over `provider` in `config.json`, which a switch
    /// leaves alone. `None` for a session that never switched.
    #[serde(default)]
    pub transcript_format: Option<ProviderKind>,
    /// What `/model` left behind for each provider the session used, so that reopening the
    /// session, or switching back, does not mix them up. Empty until the first switch.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub provider_settings: BTreeMap<ProviderKind, ProviderSettings>,
    pub session_id: String,
    pub cache_key: String,
    pub auth: Option<String>,
    /// The barehand version that created the session or, once there is one, made its last
    /// accepted model call.
    pub version: String,
}

impl Meta {
    /// Whether barehand created the directory of the session, which it names after the session. One
    /// that the user made for a container run has a name of its own.
    pub(crate) fn created_by_barehand(&self) -> bool {
        let transcript = self.prompt_transcript_path.as_ref().map(Path::new);
        let dir = transcript.and_then(Path::parent).and_then(Path::file_name);
        dir.is_some_and(|name| name == self.session_id.as_str())
    }

    pub fn new(session_id: String, cache_key: String, now_ts: f64, auth: Option<String>) -> Self {
        Self {
            turn: 0,
            t0: now_ts,
            elapsed_s: 0.0,
            status: SessionStatus::Idle,
            finish_summary: None,
            model_calls: 0,
            input_tokens: 0,
            cached_tokens: 0,
            cache_write_tokens: 0,
            cache_write_5m_tokens: 0,
            cache_write_1h_tokens: 0,
            output_tokens: 0,
            reasoning_tokens: 0,
            cost_usd: 0.0,
            cost_known: true,
            usage_complete: true,
            usage_pending: false,
            last_context_tokens: 0,
            last_context_estimate: 0,
            last_cached_tokens: 0,
            last_cache_write_tokens: 0,
            last_call_ts: 0.0,
            last_cache_ttl_s: None,
            last_call_request: None,
            last_call_backend: None,
            prefix_changed: false,
            last_request: None,
            last_request_settings: None,
            stream_options_rejected_by: None,
            cache_expiry_logged: None,
            savepoint_attempt_turn: 0,
            title_attempted: false,
            model_latency_s: 0.0,
            throttle_waits: 0,
            throttle_wait_s: 0.0,
            tool_calls: 0,
            bash_calls: 0,
            uncovered_turn: 0,
            transcript_edits: 0,
            crashes: 0,
            transcript_sha: String::new(),
            transcript_edit_pending: false,
            edit_grew_context: false,
            rollback_tried_with_tail: false,
            cache_anchors: Vec::new(),
            prev_cache_anchors: Vec::new(),
            prompt_transcript_path: None,
            prompt_override: None,
            prompt_sha: None,
            prompt_no_tools: None,
            prompt_pending: None,
            prior_cost_usd: 0.0,
            prior_cost_known: true,
            transcript_format: None,
            provider_settings: BTreeMap::new(),
            session_id,
            cache_key,
            auth,
            version: env!("CARGO_PKG_VERSION").to_string(),
        }
    }

    /// How long the prompt cache lives after the last accepted call, in seconds. A session saved
    /// without `last_cache_ttl_s` uses the TTL of `cfg`.
    pub(crate) fn cache_ttl_s(&self, cfg: &Config) -> u64 {
        self.last_cache_ttl_s
            .unwrap_or_else(|| cfg.configured_cache_ttl_s())
    }

    /// Whether the prompt cache of the last accepted call is still alive at `now`, if the
    /// session goes on with `cfg` and the system prompt `prompt` (the text of `prompt.md`).
    pub fn cache_state(&self, cfg: &Config, prompt: &str, now: f64) -> CacheState {
        self.cache_clock(cfg, prompt).state(now)
    }

    /// What [`Self::cache_state`] goes by.
    pub(crate) fn cache_clock(&self, cfg: &Config, prompt: &str) -> CacheClock {
        let ttl_s = self.cache_ttl_s(cfg);
        CacheClock {
            last_call_ts: self.last_call_ts,
            ttl_s,
            // OpenAI's in-memory retention has no published TTL.
            ttl_documented: cfg.sends_cache_ttl() || ttl_s > IN_MEMORY_TTL_S,
            same_version: self.version == env!("CARGO_PKG_VERSION"),
            same_request: self
                .last_request
                .as_ref()
                .map(|last| *last == CachedRequest::new(cfg, prompt)),
        }
    }

    /// What this session and the ones it continues have cost.
    pub fn chain_cost_usd(&self) -> f64 {
        self.prior_cost_usd + self.cost_usd
    }

    /// Whether [`Self::chain_cost_usd`] is complete.
    pub fn chain_cost_known(&self) -> bool {
        self.prior_cost_known && self.cost_known
    }

    /// Whether the token counters cover every response so far.
    pub fn usage_is_complete(&self) -> bool {
        self.usage_complete && !self.usage_pending
    }

    /// Ends the pending model call. `known` says whether nothing is missing from the
    /// counters because of it.
    pub(crate) fn settle_usage(&mut self, known: bool) {
        if self.usage_pending {
            self.usage_pending = false;
            self.usage_complete &= known;
        }
    }

    /// Resolves `prompt_pending` against the `prompt.md` on disk: adopts the change if the file
    /// was written, forgets it otherwise. Returns whether there was one.
    pub(crate) fn settle_prompt(&mut self, prompt_md: &[u8]) -> bool {
        let Some(pending) = self.prompt_pending.take() else {
            return false;
        };
        if pending.sha == sha256_hex(prompt_md) {
            self.prompt_override = pending.change;
            self.prompt_sha = Some(pending.sha);
            self.prompt_no_tools = Some(pending.no_tools);
            self.prompt_transcript_path = pending.transcript_path;
            self.cache_key = pending.cache_key;
            self.prefix_changed = true;
        }
        true
    }

    pub fn edit_state(&self) -> EditState {
        if self.transcript_edit_pending {
            EditState::Pending {
                grew_context: self.edit_grew_context,
                tried_with_tail: self.rollback_tried_with_tail,
                prev_cache_anchors: self.prev_cache_anchors.clone(),
            }
        } else {
            EditState::Clean
        }
    }

    pub fn set_edit_state(&mut self, state: EditState) {
        match state {
            EditState::Clean => {
                self.transcript_edit_pending = false;
                self.edit_grew_context = false;
                self.rollback_tried_with_tail = false;
                self.prev_cache_anchors.clear();
            }
            EditState::Pending {
                grew_context,
                tried_with_tail,
                prev_cache_anchors,
            } => {
                self.transcript_edit_pending = true;
                self.edit_grew_context = grew_context;
                self.rollback_tried_with_tail = tried_with_tail;
                self.prev_cache_anchors = prev_cache_anchors;
            }
        }
    }
}

/// The settings that belong to one provider: another one gets neither its key nor its address,
/// and would reject the rest.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ProviderSettings {
    pub model: Option<String>,
    pub api_base: Option<String>,
    pub api_key_env: Option<String>,
    pub auth: String,
    pub service_tier: Option<String>,
    /// This and `context_window` depend on the model. Too high a limit fails every request.
    #[serde(default)]
    pub max_output_tokens: Option<u64>,
    #[serde(default)]
    pub context_window: Option<u64>,
    pub request_extra: BTreeMap<String, Value>,
    /// The reasoning effort in use. `None` keeps the one configured: for sessions switched
    /// before this field existed, and for a provider the session has not used.
    #[serde(default)]
    pub reasoning_effort: Option<String>,
    /// The custom headers that may go to this provider.
    pub headers: ConfirmedHeaders,
}

/// Custom headers that may go to a provider: their lowercase names, each with a fingerprint of
/// the value, so that another value under the same name does not count as confirmed. It is
/// `<salt>.<hash>`, with too few digits of the hash to find the value by guessing.
///
/// That holds for keys and other values with many possibilities. One of a few known values,
/// such as a tenant id, can still be found by trying them against `meta.json`: accepted, since
/// that file is the user's, and a header that is not a secret needs no protection.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct ConfirmedHeaders(BTreeMap<String, String>);

impl ConfirmedHeaders {
    fn of(headers: &ExtraHeaders) -> Self {
        let salt = &crate::session::generate_cache_key().as_str()[..8].to_string();
        Self(
            headers
                .iter()
                .map(|(name, value)| {
                    let name = name.to_ascii_lowercase();
                    let mark = Self::fingerprint(salt, &name, value);
                    (name, mark)
                })
                .collect(),
        )
    }

    fn fingerprint(salt: &str, name: &str, value: &str) -> String {
        let hash = sha256_hex(format!("{salt}\n{name}\n{value}").as_bytes());
        format!("{salt}.{}", &hash[..6])
    }

    /// Whether the header was confirmed with this value.
    pub fn contains(&self, name: &str, value: &str) -> bool {
        let name = name.to_ascii_lowercase();
        self.0.get(&name).is_some_and(|mark| {
            let salt = mark.split('.').next().unwrap_or_default();
            *mark == Self::fingerprint(salt, &name, value)
        })
    }

    pub fn names(&self) -> impl Iterator<Item = &str> {
        self.0.keys().map(String::as_str)
    }
}

impl ProviderSettings {
    /// Those in use in `cfg`.
    pub(crate) fn of(cfg: &Config) -> Self {
        Self {
            model: cfg.model.clone(),
            api_base: cfg.api_base.clone(),
            api_key_env: cfg.api_key_env.clone(),
            auth: cfg.auth.clone(),
            service_tier: cfg.service_tier.clone(),
            max_output_tokens: cfg.max_output_tokens,
            context_window: cfg.context_window,
            request_extra: cfg.request_extra.clone(),
            reasoning_effort: Some(cfg.reasoning_effort.clone()),
            headers: ConfirmedHeaders::of(&cfg.extra_headers),
        }
    }

    /// Those of a provider nothing is known about, when `cfg` was made for another one.
    pub(crate) fn fresh(cfg: &Config, provider: ProviderKind) -> Self {
        // Both OpenAI APIs are at the same address, so the key is right for either.
        let same_host =
            cfg.effective_api_base().trim_end_matches('/') == provider.default_api_base();
        Self {
            model: None,
            api_base: None,
            api_key_env: cfg.api_key_env.clone().filter(|_| same_host),
            auth: if same_host {
                cfg.auth.clone()
            } else {
                // `none` was for a local server or a gateway.
                "api_key".to_string()
            },
            service_tier: None,
            max_output_tokens: None,
            context_window: None,
            request_extra: BTreeMap::new(),
            reasoning_effort: None,
            headers: ConfirmedHeaders::default(),
        }
    }

    pub(crate) fn apply_to(self, cfg: &mut Config) {
        cfg.model = self.model;
        cfg.api_base = self.api_base;
        cfg.api_key_env = self.api_key_env;
        cfg.auth = self.auth;
        cfg.service_tier = self.service_tier;
        cfg.max_output_tokens = self.max_output_tokens;
        cfg.context_window = self.context_window;
        cfg.request_extra = self.request_extra;
        if let Some(effort) = self.reasoning_effort {
            cfg.reasoning_effort = effort;
        }
    }
}

/// A named combination of provider, model, and reasoning effort: an entry of
/// [`Config::presets`].
#[derive(Debug, Clone, PartialEq, Eq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Preset {
    pub provider: ProviderKind,
    pub model: String,
    /// `None` keeps the effort in use.
    #[serde(default)]
    pub reasoning_effort: Option<String>,
}

impl Preset {
    fn parse(raw: &Value) -> Result<Self, String> {
        // Serde would also take an array of the values.
        if !raw.is_object() {
            return Err("it must be an object with provider and model".to_string());
        }
        let preset = Self::deserialize(raw).map_err(|e| e.to_string())?;
        if preset.model.trim().is_empty() {
            return Err("model is empty".to_string());
        }
        if preset
            .reasoning_effort
            .as_ref()
            .is_some_and(|e| e.trim().is_empty())
        {
            return Err("reasoning_effort is empty".to_string());
        }
        Ok(preset)
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct CompactionConfig {
    #[serde(default)]
    pub enabled: bool,
    #[serde(default)]
    pub threshold_tokens: Option<u64>,
    #[serde(default)]
    pub reserve_tokens: Option<u64>,
    #[serde(default)]
    pub keep_recent_tokens: Option<u64>,
}

impl CompactionConfig {
    /// `reserve_tokens` if it is not set.
    const DEFAULT_RESERVE: u64 = 16_384;
    /// `keep_recent_tokens` if it is not set.
    const DEFAULT_KEEP_RECENT: u64 = 20_000;

    /// The context size over which automatic compaction starts:
    /// `min(threshold_tokens, context_window - reserve_tokens)`, of what is known. `None` if
    /// neither is, and then only an overflow starts it.
    pub fn limit(&self, context_window: Option<u64>) -> Option<u64> {
        let below_window = context_window.map(|window| {
            let reserve = self.reserve_tokens.unwrap_or(Self::DEFAULT_RESERVE);
            // The reserve must not take a small window whole.
            window - reserve.min(window / 2)
        });
        self.threshold_tokens.into_iter().chain(below_window).min()
    }

    /// How much of the end of the history stays as it is, at least.
    pub fn keep_recent(&self) -> u64 {
        self.keep_recent_tokens.unwrap_or(Self::DEFAULT_KEEP_RECENT)
    }
}

/// Where Claude runs on Google Cloud (Vertex AI), for `auth` [`GOOGLE_ADC`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct VertexConfig {
    /// The ID of the Google Cloud project. There is no default.
    #[serde(default)]
    pub project: Option<String>,
    /// `global`, a multi-region (`us`, `eu`), or a region such as `us-east5`.
    #[serde(default = "default_vertex_location")]
    pub location: String,
}

fn default_vertex_location() -> String {
    vertex::GLOBAL.to_string()
}

impl Default for VertexConfig {
    fn default() -> Self {
        Self {
            project: None,
            location: default_vertex_location(),
        }
    }
}

impl VertexConfig {
    fn is_default(&self) -> bool {
        *self == Self::default()
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct ShellEnvironmentPolicy {
    #[serde(default)]
    pub inherit: Option<String>,
    #[serde(default)]
    pub ignore_default_excludes: bool,
    #[serde(default)]
    pub exclude: Vec<String>,
    #[serde(default)]
    pub include_only: Vec<String>,
    #[serde(default)]
    pub set: BTreeMap<String, String>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, Default)]
pub struct HookSpec {
    pub command: String,
    #[serde(default)]
    pub timeout_s: Option<u64>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, Default)]
pub struct HooksConfig {
    #[serde(default)]
    pub pre_bash: Vec<HookSpec>,
    #[serde(default)]
    pub post_bash: Vec<HookSpec>,
    #[serde(default)]
    pub post_turn: Vec<HookSpec>,
}

/// What the terminal gets when a long turn is over.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "lowercase")]
pub enum Notify {
    #[default]
    Off,
    /// The bell character.
    Bell,
    /// An OSC 9 sequence, which some terminals show as a desktop notification.
    Osc9,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Config {
    pub provider: ProviderKind,
    /// `None` uses the default of the provider: see [`Self::effective_model`].
    pub model: Option<String>,
    /// The default model of a provider when the session was created, saved so that the session
    /// keeps it when the default changes. Only for sessions: ignored in the user-level file.
    ///
    /// A session created with the configuration of another one, such as [`crate::Agent::config`],
    /// takes over its record. Clear this for an unrelated session that is to use the current
    /// default.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub default_models: BTreeMap<ProviderKind, String>,
    pub api_base: Option<String>,
    pub api_key_env: Option<String>,
    /// `api_key`, `none`, or [`GOOGLE_ADC`].
    pub auth: String,
    #[serde(default, skip_serializing_if = "VertexConfig::is_default")]
    pub vertex: VertexConfig,
    pub stream: bool,
    pub prompt_cache_key: bool,
    #[serde(with = "cache_ttl_serde")]
    pub cache_ttl: CacheTtl,
    pub cache_stride: usize,
    /// A session with an expired prompt cache is continued in a fresh one if its context is
    /// larger than this many tokens.
    pub resume_fresh_tokens: u64,
    /// The same for a session with a savepoint, which a fresh one can start from.
    pub resume_fresh_tokens_with_savepoint: u64,
    /// In interactive mode, ask the model for a savepoint shortly before the prompt cache of an
    /// idle session expires. This is a paid model call that the user did not type.
    #[serde(default)]
    pub auto_savepoint: bool,
    /// How many seconds before the expiry it is asked for.
    #[serde(default = "default_savepoint_lead")]
    pub savepoint_lead: u64,
    pub min_cache_tokens: Option<u64>,
    pub prompt_cache_retention: Option<String>,
    pub prompt_cache_hint: bool,
    pub reasoning_effort: String,
    pub reasoning_summary: Option<String>,
    pub keep_reasoning_items: bool,
    pub send_reasoning: Option<bool>,
    pub parallel_tool_calls: bool,
    /// Offer the model no tools and never run one it asks for.
    #[serde(default)]
    pub no_tools: bool,
    pub max_output_tokens: Option<u64>,
    pub service_tier: Option<String>,
    pub workdir: PathBuf,
    pub bash_timeout_s: u64,
    pub tool_output_max_chars: usize,
    pub image_max_bytes: Option<usize>,
    pub status_line: bool,
    pub max_turns: Option<u64>,
    pub max_cost_usd: Option<f64>,
    pub context_window: Option<u64>,
    pub pricing_per_token: BTreeMap<String, PricingRate>,
    pub shell_environment_policy: Option<ShellEnvironmentPolicy>,
    pub compaction: CompactionConfig,
    /// Ask the model for a short note when it has written no text for a while.
    pub progress_updates: bool,
    pub request_max_retries: u32,
    pub stream_max_retries: u32,
    /// Retry network-down and DNS failures until recovered. With
    /// `retry_budget_s = None` this only ends on success or cancellation.
    pub unbounded_connection_retries: bool,
    /// Seconds of retry backoff sleep allowed across all retry classes,
    /// excluding time spent in the attempts themselves. `None` means no limit.
    pub retry_budget_s: Option<f64>,
    pub stream_idle_timeout_ms: u64,
    pub request_extra: BTreeMap<String, Value>,
    /// HTTP headers added to every provider request, replacing generated ones with the same
    /// name. Values may be credentials: never log them or write them to a session.
    pub extra_headers: ExtraHeaders,
    pub hooks: HooksConfig,
    pub mcp_servers: BTreeMap<String, Value>,
    pub projects: BTreeMap<String, Value>,
    /// Keep the prompts typed in interactive sessions in `$BAREHAND_HOME/history`.
    #[serde(default = "default_true")]
    pub prompt_history: bool,
    /// In interactive mode, ask the model for a title after the first reply of a session. This is a
    /// paid model call that the user did not type.
    #[serde(default)]
    pub auto_title: bool,
    /// In interactive mode on a terminal, how to tell the user that a long turn is over.
    #[serde(default)]
    pub notify: Notify,
    /// How many seconds a turn has to take for that.
    #[serde(default = "default_notify_min")]
    pub notify_min_s: u64,
    /// In interactive mode, take snapshots of the working directory, so that `/undo` can restore
    /// it. They are kept in `$BAREHAND_HOME/snapshots`.
    #[serde(default = "default_true")]
    pub undo_snapshots: bool,
    /// In interactive mode, show a spinner next to the prompt while a turn runs. Without it, the
    /// prompt still says what the turn is waiting for.
    #[serde(default = "default_true")]
    pub spinner: bool,
    /// Presets by name, as written: one is only checked when it is used, so that a broken one
    /// does not get in the way of other sessions. See [`Config::preset`].
    #[serde(default)]
    pub presets: BTreeMap<String, Value>,
}

impl Default for Config {
    fn default() -> Self {
        Self::defaults(false)
    }
}

impl Config {
    pub fn defaults(interactive: bool) -> Self {
        Self {
            provider: ProviderKind::OpenaiResponses,
            model: None,
            default_models: BTreeMap::new(),
            api_base: None,
            api_key_env: None,
            auth: "api_key".to_string(),
            vertex: VertexConfig::default(),
            stream: true,
            prompt_cache_key: true,
            // A user often takes longer than 5 minutes to answer.
            cache_ttl: if interactive {
                CacheTtl::OneHour
            } else {
                CacheTtl::FiveMin
            },
            cache_stride: 20,
            resume_fresh_tokens: 150_000,
            resume_fresh_tokens_with_savepoint: 100_000,
            auto_savepoint: false,
            savepoint_lead: default_savepoint_lead(),
            min_cache_tokens: None,
            prompt_cache_retention: None,
            prompt_cache_hint: interactive,
            reasoning_effort: "high".to_string(),
            reasoning_summary: None,
            keep_reasoning_items: true,
            send_reasoning: None,
            parallel_tool_calls: true,
            no_tools: false,
            max_output_tokens: None,
            service_tier: None,
            workdir: std::env::current_dir().unwrap_or_else(|_| PathBuf::from("/app")),
            bash_timeout_s: 120,
            tool_output_max_chars: 40_000,
            image_max_bytes: None,
            status_line: true,
            max_turns: if interactive { None } else { Some(1000) },
            max_cost_usd: None,
            context_window: None,
            pricing_per_token: BTreeMap::new(),
            shell_environment_policy: None,
            compaction: CompactionConfig::default(),
            progress_updates: false,
            request_max_retries: 4,
            stream_max_retries: 5,
            unbounded_connection_retries: true,
            retry_budget_s: None,
            stream_idle_timeout_ms: 300_000,
            request_extra: BTreeMap::new(),
            extra_headers: ExtraHeaders::default(),
            hooks: HooksConfig::default(),
            mcp_servers: BTreeMap::new(),
            projects: BTreeMap::new(),
            prompt_history: true,
            auto_title: false,
            notify: Notify::Off,
            notify_min_s: default_notify_min(),
            undo_snapshots: true,
            spinner: true,
            presets: BTreeMap::new(),
        }
    }

    /// The preset called `name`, or `None` if there is none. `provider` is the one named along
    /// with it, if any: another one than the preset's does not have its model, so that is an
    /// error, as is an invalid preset.
    pub fn preset(
        &self,
        name: &str,
        provider: Option<ProviderKind>,
    ) -> Result<Option<Preset>, ConfigError> {
        let Some(raw) = self.presets.get(name) else {
            return Ok(None);
        };
        let preset = Preset::parse(raw).map_err(|e| {
            ConfigError::Preset(format!(
                "the preset {name:?} in $BAREHAND_HOME/config.json is invalid: {e}"
            ))
        })?;
        if let Some(other) = provider.filter(|p| *p != preset.provider) {
            return Err(ConfigError::Preset(format!(
                "the preset {name:?} is for the provider {}, so it cannot be used with {}",
                preset.provider.name(),
                other.name()
            )));
        }
        Ok(Some(preset))
    }

    /// Changes the provider. As with [`crate::Agent::switch`], another one gets none of the
    /// settings that belong to the current one ([`ProviderSettings`]), but it does get
    /// `extra_headers`.
    pub fn use_provider(&mut self, provider: ProviderKind) {
        if provider != self.provider {
            ProviderSettings::fresh(self, provider).apply_to(self);
            self.provider = provider;
        }
    }

    /// Loads partial JSON overlaid field-by-field onto defaults, then validates bounds.
    ///
    /// Honors all keys, including user-level-only keys ([`USER_LEVEL_ONLY_KEYS`]).
    /// For session `config.json` files, use [`Config::load`] or [`Config::load_from_json`].
    pub fn from_json_overlay(raw: &str, interactive: bool) -> Result<Self, ConfigError> {
        let overlay = parse_config_object(raw)?;
        Self::defaults(interactive).apply_json_overlay(overlay)
    }

    /// Loads the effective configuration by layering defaults, then optional user-level
    /// JSON (`$BAREHAND_HOME/config.json`), then optional session JSON with any
    /// user-level-only keys ([`USER_LEVEL_ONLY_KEYS`]) removed before overlaying.
    /// `no_tools` is an exception to the layering: either file can turn it on, and neither
    /// can turn off the other's. So is `request_extra`: that of a session for another provider
    /// than the user's replaces it instead of adding to it. And such a session only gets the
    /// user's `api_key_env` if the key is for its provider too ([`ConfiguredKey::is_for`]).
    ///
    /// Returns a warning for each user-level-only key found in the session JSON so the
    /// caller can queue it as a harness note.
    pub fn load_from_json(
        user_raw: Option<&str>,
        session_raw: Option<&str>,
        interactive: bool,
    ) -> Result<LoadedConfig, ConfigError> {
        let mut base = Self::defaults(interactive);
        if let Some(raw) = user_raw {
            let mut overlay = parse_config_object(raw)?;
            // The file may be a copy of a session's. Removed before it is read, so that an invalid
            // value has no effect either.
            if let Some(map) = overlay.as_object_mut() {
                map.shift_remove("default_models");
            }
            base = base.apply_json_overlay(overlay)?;
        }
        let mut warnings = Vec::new();
        let user_no_tools = base.no_tools;
        let mut configured_key = ConfiguredKey::of(&base);
        let mut config = match session_raw {
            Some(raw) => {
                let mut overlay = parse_config_object(raw)?;
                for key in strip_user_level_keys(&mut overlay) {
                    warnings.push(format!(
                        "ignored {key} in session config.json: set it in $BAREHAND_HOME/config.json"
                    ));
                }
                if let Some(provider) = overlay.get("provider")
                    && *provider != base.provider.name()
                {
                    // Fields for one provider's API, which another one rejects.
                    base.request_extra.clear();
                }
                // `null` counts: it asks for the default variable.
                let own_key = overlay.get("api_key_env").is_some();
                let mut config = base.apply_json_overlay(overlay)?;
                match &mut configured_key {
                    Some(key) if !own_key && config.provider != key.provider => {
                        if key.is_for(config.provider, config.api_base.as_deref()) {
                            key.api_base.clone_from(&config.api_base);
                        } else {
                            config.api_key_env = None;
                        }
                    }
                    key => *key = ConfiguredKey::of(&config),
                }
                config
            }
            None => base,
        };
        // A safety setting: every session saves a value, and it must not undo the user's.
        config.no_tools |= user_no_tools;
        Ok(LoadedConfig {
            config,
            warnings,
            switched_from: None,
            confirmed_headers: ConfirmedHeaders::default(),
            configured_key,
        })
    }

    /// Loads the effective configuration from `$BAREHAND_HOME/config.json` and an optional
    /// session directory's `config.json`. Missing files are treated as empty overlays.
    ///
    /// For a session whose provider was switched, `provider` is the one it was switched to,
    /// whatever the files say. If the files name another provider, the settings recorded by
    /// [`crate::Agent::switch`] replace theirs ([`ProviderSettings`]), and a warning names
    /// custom headers the user did not confirm for the new provider.
    ///
    /// `Agent::switch_api` records no settings. After it they come from the files, and a
    /// warning names those that are set.
    pub fn load(
        barehand_home: &Path,
        session_dir: Option<&Path>,
        interactive: bool,
    ) -> Result<LoadedConfig, ConfigError> {
        let user_raw = read_optional_file(&barehand_home.join("config.json"))?;
        let mut session_raw = None;
        if let Some(dir) = session_dir
            && let Some(raw) = read_optional_file(&dir.join("config.json"))?
        {
            session_raw = Some(without_old_progress_default(raw, dir)?);
        }
        let mut loaded =
            Self::load_from_json(user_raw.as_deref(), session_raw.as_deref(), interactive)?;
        if let Some(dir) = session_dir
            && let recorded = crate::switch_undo::recorded(dir)?
            && let Some(format) = recorded.transcript_format
        {
            let config = &mut loaded.config;
            let old = std::mem::replace(&mut config.provider, format);
            let settings = recorded.provider_settings.get(&format).cloned();
            if let Some(settings) = &settings {
                loaded.confirmed_headers.clone_from(&settings.headers);
            }
            if old != format {
                loaded.switched_from = Some(old);
                if let Some(settings) = settings {
                    settings.apply_to(config);
                    loaded.configured_key = ConfiguredKey::of(config);
                    let warning = config.unconfirmed_headers(old, &loaded.confirmed_headers);
                    loaded.warnings.extend(warning);
                } else {
                    let key = loaded.configured_key.as_ref();
                    loaded.warnings.extend(config.leftover_warning(old, key));
                    // The user's key may be for this provider, though not for the session file's.
                    if let Some(key) = key
                        && key.is_for(format, config.api_base.as_deref())
                    {
                        config.api_key_env = Some(key.env.clone());
                    }
                }
            }
        }
        Ok(loaded)
    }

    /// Names the custom headers not in `confirmed`, which the files set for the provider `old`.
    fn unconfirmed_headers(
        &self,
        old: ProviderKind,
        confirmed: &ConfirmedHeaders,
    ) -> Option<String> {
        let names: Vec<&str> = self
            .extra_headers
            .iter()
            .filter(|(name, value)| !confirmed.contains(name, value))
            .map(|(name, _)| name.as_str())
            .collect();
        (!names.is_empty()).then(|| {
            format!(
                "the session was switched to the provider {}, which also gets the custom headers \
                 configured for {}: {} (an API key could go to the wrong address)",
                self.provider.name(),
                old.name(),
                names.join(", ")
            )
        })
    }

    /// Names the settings that were configured for the provider `old` and may not fit the
    /// recorded one, which is used instead. `None` when there are none. `key` is the configured
    /// one: if it is for the recorded provider, it fits.
    fn leftover_warning(&self, old: ProviderKind, key: Option<&ConfiguredKey>) -> Option<String> {
        let key_fits = key.is_some_and(|key| key.is_for_provider(self.provider));
        let mut set = Vec::new();
        if self.model.is_some() {
            set.push("model");
        }
        let mut risk = "";
        if self.auth != "none" {
            let keys = [
                ("api_base", self.api_base.is_some()),
                ("api_key_env", self.api_key_env.is_some() && !key_fits),
            ];
            for (name, _) in keys.into_iter().filter(|(_, is_set)| *is_set) {
                set.push(name);
                risk = " (an API key could go to the wrong address)";
            }
        }
        // Its fields go into the request body, over the generated ones (`model` too).
        if !self.request_extra.is_empty() {
            set.push("request_extra");
        }
        // Whatever `auth` says: a header can hold a key too.
        if !self.extra_headers.is_empty() {
            set.push("extra_headers");
            risk = " (an API key could go to the wrong address)";
        }
        if set.is_empty() {
            return None;
        }
        let new = self.provider.name();
        Some(format!(
            "the session's history is in the format of the provider {new}, which is used, but its \
             configuration still has settings made for {}: {}. Check that they fit{risk}, \
             then set provider to \"{new}\" in the session's config.json to stop this warning",
            old.name(),
            set.join(", ")
        ))
    }

    /// Serializes `self` to a JSON object with user-level-only keys
    /// ([`USER_LEVEL_ONLY_KEYS`]) omitted, suitable for writing a session's `config.json`.
    ///
    /// `extra_headers` is omitted too. A session's `config.json` may set it by hand, but
    /// values from the user-level config or the command line are never copied there.
    pub fn to_session_json(&self) -> Result<Value, ConfigError> {
        let mut value = serde_json::to_value(self)?;
        strip_user_level_keys(&mut value);
        if let Some(map) = value.as_object_mut() {
            map.shift_remove("extra_headers");
            map.insert(CONFIG_VERSION_KEY.into(), CONFIG_VERSION.into());
        }
        Ok(value)
    }

    /// The configuration for display by another program: the settings of [`Self::to_session_json`]
    /// plus the names of `extra_headers`, with every value that may be a credential replaced by
    /// `<redacted>`.
    pub fn to_redacted_json(&self) -> Result<Value, ConfigError> {
        let mut value = self.to_session_json()?;
        if let Some(map) = value.as_object_mut() {
            map.shift_remove(CONFIG_VERSION_KEY);
        }
        let headers = self.extra_headers.keys();
        value["extra_headers"] = headers
            .map(|name| (name.clone(), Value::from(REDACTED)))
            .collect::<serde_json::Map<_, _>>()
            .into();
        if let Some(base) = &self.api_base {
            value["api_base"] = redact_url(base).into();
        }
        redact_values(&mut value["request_extra"], false);
        if let Some(set) = value.pointer_mut("/shell_environment_policy/set") {
            redact_values(set, true);
        }
        Ok(value)
    }

    fn apply_json_overlay(&self, overlay: Value) -> Result<Self, ConfigError> {
        let mut base = serde_json::to_value(self)?;
        check_header_types(&overlay)?;
        if overlay.get("presets").is_some_and(|p| !p.is_object()) {
            return Err(ConfigError::Validation(
                "presets must be an object that maps names to presets".to_string(),
            ));
        }
        drop_overridden_headers(&mut base, &overlay);
        merge_json_value(&mut base, overlay);
        let cfg: Self = serde_json::from_value(base)?;
        cfg.validate()?;
        Ok(cfg)
    }

    pub fn validate(&self) -> Result<(), ConfigError> {
        if !(1..=86_400).contains(&self.bash_timeout_s) {
            return Err(ConfigError::Validation(format!(
                "bash_timeout_s must be in 1..=86400, got {}",
                self.bash_timeout_s
            )));
        }
        if self.cache_stride < 1 {
            return Err(ConfigError::Validation(
                "cache_stride must be >= 1".to_string(),
            ));
        }
        if self.request_max_retries > 100 {
            return Err(ConfigError::Validation(format!(
                "request_max_retries must be in 0..=100, got {}",
                self.request_max_retries
            )));
        }
        if self.stream_max_retries > 100 {
            return Err(ConfigError::Validation(format!(
                "stream_max_retries must be in 0..=100, got {}",
                self.stream_max_retries
            )));
        }
        if let Some(cost) = self.max_cost_usd
            && (!cost.is_finite() || cost < 0.0)
        {
            return Err(ConfigError::Validation(
                "max_cost_usd must be finite and non-negative".to_string(),
            ));
        }
        for (model_key, rate) in &self.pricing_per_token {
            if model_key.is_empty() || model_key.trim() != model_key {
                return Err(ConfigError::Validation(format!(
                    "pricing_per_token key {model_key:?} must be non-empty without leading or trailing whitespace"
                )));
            }
            validate_pricing_rate(model_key, rate)?;
        }
        to_header_map(&self.extra_headers)?;
        // It decides who gets the conversation. Not shown: it could be a key.
        if !["api_key", "none", GOOGLE_ADC].contains(&self.auth.as_str()) {
            return Err(ConfigError::Validation(format!(
                "auth must be \"api_key\", \"none\", or {GOOGLE_ADC:?}"
            )));
        }
        vertex::check_names(&self.vertex)?;
        Ok(())
    }

    /// Whether requests go to Claude on Google Cloud (Vertex AI).
    pub fn uses_vertex(&self) -> bool {
        self.provider == ProviderKind::Anthropic && self.auth == GOOGLE_ADC
    }

    /// The `request_extra` keys that define or select tools and that `no_tools` keeps out of
    /// requests, so a frontend can warn about them.
    pub fn ignored_tool_keys(&self) -> Vec<&'static str> {
        if !self.no_tools {
            return Vec::new();
        }
        TOOL_REQUEST_KEYS
            .iter()
            .copied()
            .filter(|key| self.request_extra.contains_key(*key))
            .collect()
    }

    /// Whether `request_extra` replaces the history or can have the API run tools itself, which
    /// happens before the reply is there to be discarded.
    pub(crate) fn extra_rules_out_savepoints(&self) -> bool {
        TOOL_REQUEST_KEYS
            .iter()
            .chain(NO_SAVEPOINT_KEYS)
            // It only limits the tools there are.
            .filter(|key| **key != "parallel_tool_calls")
            .any(|key| self.request_extra.contains_key(*key))
    }

    /// The configuration for a request that asks for a title.
    #[cfg(feature = "cli")]
    pub(crate) fn for_title(&self) -> Self {
        self.for_aside(TITLE_MAX_OUTPUT_TOKENS, false)
    }

    /// The configuration for a request of its own, with at most `max_output` tokens of output: the
    /// same model and endpoint, without what is about the conversation of the session, and with
    /// little thinking.
    ///
    /// If `request_extra` asks for thinking, which only stays on Chat, `max_output` is not applied,
    /// since that may need more. With `strict` it always is, and settings for more thinking than
    /// that are dropped.
    pub(crate) fn for_aside(&self, max_output: u64, strict: bool) -> Self {
        use crate::providers::anthropic::is_effort_off;
        let mut cfg = self.clone();
        let chat = self.provider == ProviderKind::OpenaiChat;
        cfg.request_extra.retain(|key, _| {
            let mut dropped = TOOL_REQUEST_KEYS
                .iter()
                .chain(NO_SAVEPOINT_KEYS)
                .chain(CONVERSATION_KEYS)
                .chain(THINKING_KEYS.iter().filter(|_| !chat));
            !dropped.any(|k| k == key)
        });
        cfg.no_tools = true;
        cfg.prompt_cache_key = false;
        cfg.prompt_cache_retention = None;
        cfg.reasoning_summary = None;
        if !is_effort_off(&cfg.reasoning_effort) && cfg.reasoning_effort != "minimal" {
            cfg.reasoning_effort = "low".to_string();
        }
        if strict {
            cfg.request_extra.retain(|key, value| {
                let budget = ["budget_tokens", "max_tokens"]
                    .iter()
                    .find_map(|field| value.get(field)?.as_u64());
                !(THINKING_KEYS.contains(&key.as_str()) && budget.is_some_and(|b| b >= max_output))
            });
        }
        let thinks = |key: &&str| cfg.request_extra.contains_key(*key);
        if strict || !THINKING_KEYS.iter().any(thinks) {
            let max = cfg.max_output_tokens.unwrap_or(max_output);
            cfg.max_output_tokens = Some(max.min(max_output));
            // They win over it. The key stays, because a host may need that spelling.
            for key in OUTPUT_LIMIT_KEYS {
                if let Some(value) = cfg.request_extra.get_mut(*key) {
                    let max = value.as_u64().unwrap_or(max_output);
                    *value = max.min(max_output).into();
                }
            }
        }
        cfg
    }

    /// Says so when `reasoning_effort` asks for no thinking and the model cannot turn it off.
    pub fn effort_warning(&self) -> Option<String> {
        use crate::providers::anthropic::{always_thinks, is_effort_off};
        let (effort, model) = (&self.reasoning_effort, self.thinking_model());
        (self.provider == ProviderKind::Anthropic && is_effort_off(effort) && always_thinks(model))
            .then(|| {
                format!(
                    "{model} cannot turn thinking off (reasoning_effort \"{effort}\"); using effort \"low\""
                )
            })
    }

    /// Drops [`Self::ignored_tool_keys`] from the configuration requests are built with.
    pub(crate) fn enforce_no_tools(&mut self) {
        for key in self.ignored_tool_keys() {
            self.request_extra.remove(key);
        }
    }

    /// The configured model, else the default one of the provider: the one recorded for the
    /// session, if any, or the current one.
    pub fn effective_model(&self) -> &str {
        self.model
            .as_deref()
            .or_else(|| self.default_models.get(&self.provider).map(String::as_str))
            .unwrap_or_else(|| self.provider.default_model())
    }

    /// Records the default model for a new session, if it uses that. `model` stays `None`, so
    /// that another provider still gets its own default.
    pub(crate) fn record_default_model(&mut self) {
        if self.model.is_none() {
            let model = self.effective_model().to_string();
            self.default_models.insert(self.provider, model);
        }
    }

    /// Whether requests carry Anthropic cache markers with `cache_ttl`: on the Anthropic API,
    /// and for Claude models on OpenRouter.
    pub(crate) fn sends_cache_ttl(&self) -> bool {
        match self.provider {
            ProviderKind::Anthropic => true,
            ProviderKind::OpenaiChat => crate::providers::chat::sends_cache_markers(self),
            ProviderKind::OpenaiResponses => false,
        }
    }

    /// How long the prompt cache lives after a request made with this configuration, in
    /// seconds. `request_extra` replaces the configured retention in the body.
    pub(crate) fn configured_cache_ttl_s(&self) -> u64 {
        if self.sends_cache_ttl() {
            return cache_ttl_secs(self.cache_ttl);
        }
        let retention = match self.request_extra.get("prompt_cache_retention") {
            Some(v) => v.as_str(),
            None => self.prompt_cache_retention.as_deref(),
        };
        if retention == Some("24h") {
            EXTENDED_RETENTION_TTL_S
        } else {
            IN_MEMORY_TTL_S
        }
    }

    /// The model requests name: `request_extra.model` replaces the configured one in the body.
    pub fn request_model(&self) -> &str {
        self.request_extra
            .get("model")
            .and_then(Value::as_str)
            .unwrap_or_else(|| self.effective_model())
    }

    /// The model that decides the thinking fields of an Anthropic request: the one it names, or
    /// the configured one when that name is not a Claude ID, such as the alias of a gateway.
    pub(crate) fn thinking_model(&self) -> &str {
        let model = self.request_model();
        if base_model(model)
            .to_ascii_lowercase()
            .starts_with("claude-")
        {
            model
        } else {
            self.effective_model()
        }
    }

    /// The configured address, else the usual one of the provider. On Vertex AI that is the host
    /// of the location, without the path of a request.
    pub fn effective_api_base(&self) -> Cow<'_, str> {
        match &self.api_base {
            Some(base) => Cow::Borrowed(base),
            // Empty for an invalid location, for which nothing is ever sent.
            None if self.uses_vertex() => {
                Cow::Owned(vertex::api_base(&self.vertex).unwrap_or_default())
            }
            None => Cow::Borrowed(self.provider.default_api_base()),
        }
    }

    /// The size limit of the file of a `path` image: `image_max_bytes`, or the default of the
    /// provider and endpoint.
    pub(crate) fn max_image_bytes(&self) -> usize {
        self.image_max_bytes
            .unwrap_or_else(|| default_max_bytes(self.provider, &self.effective_api_base()))
    }

    /// Identifies the provider and endpoint, whose prompt cache no other one shares. A hash,
    /// because a URL can hold a password.
    pub(crate) fn cache_backend(&self) -> String {
        let base = self.effective_api_base();
        let base = base.trim_end_matches('/');
        let mut backend = format!("{:?} {base}", self.provider);
        if self.uses_vertex() {
            // Each project has a cache of its own. The model is in the URL and not in the body,
            // where a change of it would be found.
            let VertexConfig { project, location } = &self.vertex;
            let model = self.request_model();
            backend.push_str(&format!(" {project:?} {location} {model}"));
        }
        sha256_hex(backend.as_bytes())
    }

    pub fn effective_api_key_env(&self) -> &str {
        self.api_key_env
            .as_deref()
            .unwrap_or_else(|| self.provider.default_api_key_env())
    }
}

const REDACTED: &str = "<redacted>";

/// Replaces the strings and numbers in `value` with [`REDACTED`]: all of them with `secret`,
/// otherwise those below a key that names a credential or a set of headers. A number below a key
/// like `max_tokens` is a limit. URLs elsewhere are cut down to where they point.
fn redact_values(value: &mut Value, secret: bool) {
    match value {
        Value::String(_) | Value::Number(_) if secret => *value = REDACTED.into(),
        Value::String(s) if reqwest::Url::parse(s).is_ok_and(|u| u.has_host()) => {
            *s = redact_url(s);
        }
        Value::Array(items) => items.iter_mut().for_each(|v| redact_values(v, secret)),
        Value::Object(map) => {
            for (key, v) in map {
                let key = key.to_ascii_lowercase();
                let names_secret =
                    key != "prompt_cache_key" && (names_credential(&key) || key.contains("header"));
                let is_limit = v.is_number() && key.ends_with("tokens");
                redact_values(v, secret || (names_secret && !is_limit));
            }
        }
        _ => {}
    }
}

/// Whether what is called `name` is likely a credential.
pub(crate) fn names_credential(name: &str) -> bool {
    let name = name.to_ascii_lowercase();
    [
        "key",
        "secret",
        "token",
        "auth",
        "passw",
        "cookie",
        "credential",
    ]
    .iter()
    .any(|word| name.contains(word))
}

/// The scheme, host, and port of `url`. Everything else can hold a credential, the path too.
pub fn redact_url(url: &str) -> String {
    let Ok(mut parsed) = reqwest::Url::parse(url) else {
        return REDACTED.to_string();
    };
    if parsed.username().is_empty()
        && parsed.password().is_none()
        && parsed.query().is_none()
        && parsed.fragment().is_none()
        && matches!(parsed.path(), "" | "/")
    {
        return url.to_string();
    }
    // These fail only for a URL without a host, which has no user info.
    let _ = parsed.set_username("");
    let _ = parsed.set_password(None);
    parsed.set_path("");
    parsed.set_query(None);
    parsed.set_fragment(None);
    parsed.to_string()
}

fn parse_config_object(raw: &str) -> Result<Value, ConfigError> {
    parse_config_slice(raw.as_bytes())
}

pub(crate) fn parse_config_slice(bytes: &[u8]) -> Result<Value, ConfigError> {
    let value: Value = serde_json::from_slice(bytes)?;
    if !value.is_object() {
        return Err(ConfigError::NotAnObject);
    }
    Ok(value)
}

pub(crate) fn read_optional_file(path: &Path) -> Result<Option<String>, ConfigError> {
    match std::fs::read_to_string(path) {
        Ok(contents) => Ok(Some(contents)),
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => Ok(None),
        Err(err) => Err(ConfigError::Io(err)),
    }
}

/// Removes top-level user-level-only keys ([`USER_LEVEL_ONLY_KEYS`]) from
/// `value` if it is a JSON object, returning the removed key names in canonical order.
pub(crate) fn strip_user_level_keys(value: &mut Value) -> Vec<&'static str> {
    let Some(map) = value.as_object_mut() else {
        return Vec::new();
    };
    let mut stripped = Vec::new();
    for &key in USER_LEVEL_ONLY_KEYS {
        if map.shift_remove(key).is_some() {
            stripped.push(key);
        }
    }
    stripped
}

/// `raw`, the `config.json` of the session in `dir`, without the `progress_updates: true` that an
/// earlier version saved there as the default of interactive sessions. The user-level file then
/// decides. In a directory that barehand did not create, the user wrote the file, so it stays.
fn without_old_progress_default(raw: String, dir: &Path) -> Result<String, ConfigError> {
    // An invalid file is reported when it is loaded.
    let Ok(Value::Object(mut map)) = parse_config_object(&raw) else {
        return Ok(raw);
    };
    if map.contains_key(CONFIG_VERSION_KEY)
        || map.get("progress_updates") != Some(&Value::Bool(true))
    {
        return Ok(raw);
    }
    let meta = read_optional_file(&dir.join(".state").join("meta.json"))?;
    let meta = meta.and_then(|meta| serde_json::from_str::<Meta>(&meta).ok());
    if !meta.is_some_and(|meta| meta.created_by_barehand()) {
        return Ok(raw);
    }
    map.shift_remove("progress_updates");
    Ok(Value::Object(map).to_string())
}

/// Rejects an `extra_headers` that is not an object of strings. Serde would too, but its
/// message quotes the offending value, which may be a credential.
fn check_header_types(overlay: &Value) -> Result<(), ConfigError> {
    match overlay.get("extra_headers") {
        None => Ok(()),
        Some(Value::Object(map)) if map.values().all(Value::is_string) => Ok(()),
        Some(_) => Err(ConfigError::Validation(
            "extra_headers must be an object of header names to string values".to_string(),
        )),
    }
}

/// Removes from `base.extra_headers` every header that `overlay.extra_headers` sets under any
/// capitalization, because header names are case-insensitive and JSON keys are not.
fn drop_overridden_headers(base: &mut Value, overlay: &Value) {
    if let Some(Value::Object(old)) = base.get_mut("extra_headers")
        && let Some(Value::Object(new)) = overlay.get("extra_headers")
    {
        old.retain(|k, _| !new.keys().any(|n| n.eq_ignore_ascii_case(k)));
    }
}

fn merge_json_value(base: &mut Value, overlay: Value) {
    match (base, overlay) {
        (Value::Object(b), Value::Object(o)) => {
            for (k, v) in o {
                match b.get_mut(&k) {
                    Some(existing) if existing.is_object() && v.is_object() => {
                        merge_json_value(existing, v);
                    }
                    _ => {
                        b.insert(k, v);
                    }
                }
            }
        }
        (b, o) => *b = o,
    }
}

fn strip_prefix_ignore_ascii_case<'a>(s: &'a str, prefix: &str) -> Option<&'a str> {
    let (head, tail) = s.split_at_checked(prefix.len())?;
    head.eq_ignore_ascii_case(prefix).then_some(tail)
}

/// Strips gateway routing prefixes (`anthropic/`, `openrouter/anthropic/`, `bedrock/`,
/// `us.anthropic.`, `global.anthropic.`, etc.) and `:variant` suffixes to obtain the
/// canonical model name.
pub fn base_model(model: &str) -> &str {
    let trimmed = model.trim();
    let after_slash = trimmed.rsplit('/').next().unwrap_or(trimmed);
    let after_colon = after_slash.split(':').next().unwrap_or(after_slash);
    if let Some(after_vendor) = strip_prefix_ignore_ascii_case(after_colon, "anthropic.") {
        return after_vendor;
    }
    if let Some((region, rest)) = after_colon.split_once('.')
        && !region.is_empty()
        && region
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b == b'-')
        && let Some(after_vendor) = strip_prefix_ignore_ascii_case(rest, "anthropic.")
    {
        return after_vendor;
    }
    strip_prefix_ignore_ascii_case(after_colon, "us.")
        .or_else(|| strip_prefix_ignore_ascii_case(after_colon, "eu."))
        .or_else(|| strip_prefix_ignore_ascii_case(after_colon, "apac."))
        .or_else(|| strip_prefix_ignore_ascii_case(after_colon, "global."))
        .unwrap_or(after_colon)
}

/// Returns Anthropic's per-model minimum cacheable token prefix length, honoring
/// `cfg.min_cache_tokens` when configured.
pub fn min_cache_tokens(cfg: &Config, model: &str) -> u64 {
    if let Some(override_tokens) = cfg.min_cache_tokens {
        return override_tokens;
    }
    let m = base_model(model).to_ascii_lowercase();
    if m.starts_with("claude-opus-5-6")
        || m.starts_with("claude-sonnet-5-6")
        || m.starts_with("claude-opus-5-5")
        || m.starts_with("claude-sonnet-5-5")
        || m.starts_with("claude-haiku-5-5")
        || m.starts_with("claude-opus-5")
        || m.starts_with("claude-fable")
        || m.starts_with("claude-mythos")
    {
        512
    } else if m.starts_with("claude-sonnet-5")
        || m.starts_with("claude-opus-4-8")
        || m.starts_with("claude-sonnet-4-6")
        || m.starts_with("claude-sonnet-4-5")
        || m.starts_with("claude-3-7-sonnet")
    {
        1024
    } else if m.starts_with("claude-opus-4-7") {
        2048
    } else if m.starts_with("claude-opus-4-6")
        || m.starts_with("claude-opus-4-5")
        || m.starts_with("claude-haiku-4-5")
    {
        4096
    } else if m.starts_with("claude-") {
        2048
    } else {
        1024
    }
}

/// `(major, minor)` of a Claude model ID (`claude-sonnet-4-6` is `(4, 6)`, `claude-3-7-sonnet`
/// is `(3, 7)`, `claude-opus-4-20250514` is `(4, 0)`, and `claude-opus-4-5@20251101`, an ID on
/// Vertex AI, is `(4, 5)`). `None` for a non-Claude ID or an alias with no version
/// (`claude-opus-latest`).
pub fn claude_version(model: &str) -> Option<(u32, u32)> {
    let m = base_model(model).to_ascii_lowercase();
    let rest = m.strip_prefix("claude-")?.split('@').next()?;
    let mut parts = rest.split('-');
    let first = parts.next()?;
    let number = |s: &str| s.parse::<u32>().ok().filter(|_| s.len() <= 2);
    // `claude-3-7-sonnet` puts the version first, `claude-sonnet-4-6` after the family.
    let major = match number(first) {
        Some(n) => n,
        None => number(parts.next()?)?,
    };
    let minor = parts.next().and_then(number).unwrap_or(0);
    Some((major, minor))
}

/// The explicit `max_tokens` Anthropic requires when `cfg.max_output_tokens` is unset.
/// Non-streamed requests stay under the size the API accepts without streaming.
pub fn default_max_output_tokens(model: &str, stream: bool) -> u64 {
    let m = base_model(model).to_ascii_lowercase();
    let cap = match claude_version(model) {
        // Claude 3 (3.0) Haiku, Sonnet, and Opus cap output at 4096.
        Some(v) if v < (3, 5) => 4_096,
        // Claude 3.5 caps output at 8192.
        Some(v) if v < (3, 7) => 8_192,
        Some(v) if m.contains("opus") && v < (4, 5) => 32_000,
        Some(_) => 64_000,
        None => 32_000,
    };
    if stream { cap } else { cap.min(16_000) }
}

#[derive(Clone, Copy)]
struct TierUsdPerMtok {
    input: f64,
    cache_write_5m: f64,
    cache_write_1h: f64,
    cache_read: f64,
    output: f64,
}

impl TierUsdPerMtok {
    const fn new(
        input: f64,
        cache_write_5m: f64,
        cache_write_1h: f64,
        cache_read: f64,
        output: f64,
    ) -> Self {
        Self {
            input,
            cache_write_5m,
            cache_write_1h,
            cache_read,
            output,
        }
    }

    fn into_pricing_rate(self, long: Option<(u64, TierUsdPerMtok)>) -> PricingRate {
        const PER_MTOK: f64 = 1_000_000.0;
        let (long_rate, long_above) = match long {
            Some((threshold, tier)) => (
                Some(Box::new(tier.into_pricing_rate(None))),
                Some(threshold),
            ),
            None => (None, None),
        };
        PricingRate {
            input: self.input / PER_MTOK,
            cached_input: self.cache_read / PER_MTOK,
            cache_write: Some(self.cache_write_5m / PER_MTOK),
            cache_write_1h: Some(self.cache_write_1h / PER_MTOK),
            output: self.output / PER_MTOK,
            long: long_rate,
            long_above,
        }
    }
}

struct AnthropicPricingEntry {
    prefix: &'static str,
    standard: TierUsdPerMtok,
    long: Option<(u64, TierUsdPerMtok)>,
}

// Anthropic first-party API prices (USD per million tokens), verified against
// https://platform.claude.com/docs/en/about-claude/pricing on 2026-12-21.
// Columns: (base input, 5m cache write, 1h cache write, cache read, output).
// Claude 4.6+ models (except Haiku 5.5) include the full 1M context window at
// standard pricing; only Haiku 5.5 has a prompt-length pricing tier (> 100K).
const ANTHROPIC_PRICING: &[AnthropicPricingEntry] = &[
    AnthropicPricingEntry {
        prefix: "claude-fable-5-2",
        standard: TierUsdPerMtok::new(8.0, 10.0, 16.0, 0.20, 40.0),
        long: None,
    },
    AnthropicPricingEntry {
        prefix: "claude-mythos-5-2",
        standard: TierUsdPerMtok::new(8.0, 10.0, 16.0, 0.20, 40.0),
        long: None,
    },
    AnthropicPricingEntry {
        prefix: "claude-fable-5-1",
        standard: TierUsdPerMtok::new(10.0, 12.50, 20.0, 0.25, 50.0),
        long: None,
    },
    AnthropicPricingEntry {
        prefix: "claude-mythos-5-1",
        standard: TierUsdPerMtok::new(10.0, 12.50, 20.0, 0.25, 50.0),
        long: None,
    },
    AnthropicPricingEntry {
        prefix: "claude-fable-5",
        standard: TierUsdPerMtok::new(10.0, 12.50, 20.0, 1.0, 50.0),
        long: None,
    },
    AnthropicPricingEntry {
        prefix: "claude-mythos-5",
        standard: TierUsdPerMtok::new(10.0, 12.50, 20.0, 1.0, 50.0),
        long: None,
    },
    AnthropicPricingEntry {
        prefix: "claude-opus-5-6",
        standard: TierUsdPerMtok::new(4.0, 5.0, 8.0, 0.20, 20.0),
        long: None,
    },
    AnthropicPricingEntry {
        prefix: "claude-opus-5-5",
        standard: TierUsdPerMtok::new(4.0, 5.0, 8.0, 0.20, 20.0),
        long: None,
    },
    AnthropicPricingEntry {
        prefix: "claude-opus-5",
        standard: TierUsdPerMtok::new(5.0, 6.25, 10.0, 0.50, 25.0),
        long: None,
    },
    AnthropicPricingEntry {
        prefix: "claude-opus-4-8",
        standard: TierUsdPerMtok::new(5.0, 6.25, 10.0, 0.50, 25.0),
        long: None,
    },
    AnthropicPricingEntry {
        prefix: "claude-opus-4-7",
        standard: TierUsdPerMtok::new(5.0, 6.25, 10.0, 0.50, 25.0),
        long: None,
    },
    AnthropicPricingEntry {
        prefix: "claude-opus-4-6",
        standard: TierUsdPerMtok::new(5.0, 6.25, 10.0, 0.50, 25.0),
        long: None,
    },
    AnthropicPricingEntry {
        prefix: "claude-opus-4-5",
        standard: TierUsdPerMtok::new(5.0, 6.25, 10.0, 0.50, 25.0),
        long: None,
    },
    AnthropicPricingEntry {
        prefix: "claude-opus-4-1",
        standard: TierUsdPerMtok::new(15.0, 18.75, 30.0, 1.50, 75.0),
        long: None,
    },
    AnthropicPricingEntry {
        prefix: "claude-opus-4",
        standard: TierUsdPerMtok::new(15.0, 18.75, 30.0, 1.50, 75.0),
        long: None,
    },
    AnthropicPricingEntry {
        prefix: "claude-sonnet-5-6",
        standard: TierUsdPerMtok::new(2.0, 2.50, 4.0, 0.10, 10.0),
        long: None,
    },
    AnthropicPricingEntry {
        prefix: "claude-sonnet-5-5",
        standard: TierUsdPerMtok::new(2.0, 2.50, 4.0, 0.10, 10.0),
        long: None,
    },
    AnthropicPricingEntry {
        prefix: "claude-sonnet-5",
        standard: TierUsdPerMtok::new(2.0, 2.50, 4.0, 0.20, 10.0),
        long: None,
    },
    AnthropicPricingEntry {
        prefix: "claude-sonnet-4-6",
        standard: TierUsdPerMtok::new(3.0, 3.75, 6.0, 0.30, 15.0),
        long: None,
    },
    AnthropicPricingEntry {
        prefix: "claude-sonnet-4-5",
        standard: TierUsdPerMtok::new(3.0, 3.75, 6.0, 0.30, 15.0),
        long: None,
    },
    AnthropicPricingEntry {
        prefix: "claude-sonnet-4",
        standard: TierUsdPerMtok::new(3.0, 3.75, 6.0, 0.30, 15.0),
        long: None,
    },
    AnthropicPricingEntry {
        prefix: "claude-haiku-5-5",
        standard: TierUsdPerMtok::new(0.10, 0.125, 0.20, 0.01, 0.50),
        long: Some((100_000, TierUsdPerMtok::new(0.50, 0.625, 1.0, 0.05, 2.50))),
    },
    AnthropicPricingEntry {
        prefix: "claude-haiku-4-5",
        standard: TierUsdPerMtok::new(1.0, 1.25, 2.0, 0.10, 5.0),
        long: None,
    },
];

fn is_yyyymmdd(s: &str) -> bool {
    s.len() == 8 && s.bytes().all(|b| b.is_ascii_digit())
}

fn is_version_tag(s: &str) -> bool {
    s.strip_prefix('v')
        .is_some_and(|digits| !digits.is_empty() && digits.bytes().all(|b| b.is_ascii_digit()))
}

/// Matches an Anthropic model ID against a canonical prefix while allowing snapshot
/// dates (`-YYYYMMDD`, `@YYYYMMDD`), Bedrock `-vN` suffixes (optionally after a date),
/// `-latest`, and Vertex `@default`/`@latest`, without falling back across distinct
/// minor versions or unknown variant suffixes (for example, `claude-opus-5-7` or
/// `claude-opus-5-20260101-fast` will not match `claude-opus-5`).
pub(crate) fn matches_anthropic_prefix(model: &str, prefix: &str) -> bool {
    let Some(rest) = model.strip_prefix(prefix) else {
        return false;
    };
    if rest.is_empty() {
        return true;
    }
    if let Some(after_at) = rest.strip_prefix('@') {
        return is_yyyymmdd(after_at) || after_at == "default" || after_at == "latest";
    }
    let Some(after_dash) = rest.strip_prefix('-') else {
        return false;
    };
    if after_dash == "latest" || is_version_tag(after_dash) || is_yyyymmdd(after_dash) {
        return true;
    }
    match after_dash.split_once('-') {
        Some((date, version)) => is_yyyymmdd(date) && is_version_tag(version),
        None => false,
    }
}

/// Request-level pricing modifiers that are not encoded in the model ID.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct PricingModifiers {
    /// Fast mode (`speed: "fast"`). Only some models have fast-mode rates; others ignore it.
    pub fast: bool,
    /// `inference_geo: "us"`: 1.1x on all token categories for Claude 4.6+.
    pub inference_geo_us: bool,
}

impl PricingModifiers {
    /// Reads `speed` and `inference_geo` from the extra request body fields.
    pub fn from_request_extra(extra: &BTreeMap<String, Value>) -> Self {
        let is = |key: &str, want: &str| {
            extra
                .get(key)
                .and_then(Value::as_str)
                .is_some_and(|v| v.trim().eq_ignore_ascii_case(want))
        };
        Self {
            fast: is("speed", "fast"),
            inference_geo_us: is("inference_geo", "us"),
        }
    }
}

/// Fast-mode base rates in USD per MTok as (input, output); cache rates scale with input.
/// Verified against https://platform.claude.com/docs/en/about-claude/pricing on 2026-12-21:
/// caching multipliers apply on top of fast input pricing (write 1.25x/2x; read 0.025x for
/// Fable/Mythos 5.2, 0.05x for Opus 5.6/5.5, 0.1x for Opus 5), which the scaled standard rows match.
/// Opus 5.6 has fast mode only on Google Cloud, where the listed rate is for the Anthropic-managed
/// offering; Sonnet 5.6 has no fast mode.
/// Fast mode does not alter any `long` tier (none of the fast-capable models has one).
fn fast_mode_rates(prefix: &str) -> Option<(f64, f64)> {
    match prefix {
        "claude-fable-5-2" | "claude-mythos-5-2" => Some((16.0, 80.0)),
        "claude-opus-5-6" | "claude-opus-5-5" => Some((8.0, 40.0)),
        "claude-opus-5" => Some((10.0, 50.0)),
        _ => None,
    }
}

/// Claude 4.5+ models carry the 10% regional / multi-region endpoint premium.
fn has_regional_premium(prefix: &str) -> bool {
    !matches!(
        prefix,
        "claude-opus-4" | "claude-opus-4-1" | "claude-sonnet-4"
    )
}

/// Claude 4.6+ models carry the `inference_geo` 1.1x multiplier.
fn has_inference_geo_premium(prefix: &str) -> bool {
    has_regional_premium(prefix)
        && !matches!(
            prefix,
            "claude-opus-4-5" | "claude-sonnet-4-5" | "claude-haiku-4-5"
        )
}

/// True for Bedrock-style regional or multi-region profiles (`us.anthropic.*`,
/// `eu.anthropic.*`, `apac.anthropic.*`, bare `us.`/`eu.`/`apac.`), but not `global.`.
fn is_regional_profile(model: &str) -> bool {
    let trimmed = model.trim();
    let after_slash = trimmed.rsplit('/').next().unwrap_or(trimmed);
    let after_colon = after_slash.split(':').next().unwrap_or(after_slash);
    let Some((region, rest)) = after_colon.split_once('.') else {
        return false;
    };
    if region.is_empty()
        || region.eq_ignore_ascii_case("anthropic")
        || region.eq_ignore_ascii_case("global")
        || !region
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b == b'-')
    {
        return false;
    }
    strip_prefix_ignore_ascii_case(rest, "anthropic.").is_some()
        || ["us", "eu", "apac"]
            .iter()
            .any(|r| region.eq_ignore_ascii_case(r))
}

fn scale_rate(rate: &mut PricingRate, factor: f64) {
    rate.input *= factor;
    rate.cached_input *= factor;
    rate.output *= factor;
    if let Some(v) = rate.cache_write.as_mut() {
        *v *= factor;
    }
    if let Some(v) = rate.cache_write_1h.as_mut() {
        *v *= factor;
    }
    if let Some(long) = rate.long.as_deref_mut() {
        scale_rate(long, factor);
    }
}

/// Returns the built-in per-token pricing table entry for a logical model name, including
/// the regional-endpoint premium implied by Bedrock-style `us.`/`eu.`/... profile IDs.
pub fn builtin_pricing(model: &str) -> Option<PricingRate> {
    builtin_pricing_with(model, PricingModifiers::default())
}

/// Like [`builtin_pricing`], also applying request-level modifiers (fast mode,
/// `inference_geo`). The 1.1x geo/regional premium is applied at most once.
pub fn builtin_pricing_with(model: &str, mods: PricingModifiers) -> Option<PricingRate> {
    let m = base_model(model).to_ascii_lowercase();
    // At most one row can match: `matches_anthropic_prefix` only accepts a date, `vN`,
    // or `latest` after the prefix, so `claude-opus-5-5` never matches the
    // `claude-opus-5` row. Row order does not matter.
    if let Some(entry) = ANTHROPIC_PRICING
        .iter()
        .find(|entry| matches_anthropic_prefix(&m, entry.prefix))
    {
        let mut standard = entry.standard;
        if mods.fast
            && let Some((input, output)) = fast_mode_rates(entry.prefix)
        {
            // Keep each model's own cache ratios: scale the standard row by the
            // fast/standard input ratio (output scales by its own ratio).
            let k = input / standard.input;
            standard = TierUsdPerMtok::new(
                input,
                standard.cache_write_5m * k,
                standard.cache_write_1h * k,
                standard.cache_read * k,
                output,
            );
        }
        let mut rate = standard.into_pricing_rate(entry.long);
        let geo = mods.inference_geo_us && has_inference_geo_premium(entry.prefix);
        let regional = is_regional_profile(model) && has_regional_premium(entry.prefix);
        if geo || regional {
            scale_rate(&mut rate, 1.1);
        }
        return Some(rate);
    }

    let per_m = |n: f64| n / 1_000_000.0;
    if m.starts_with("gpt-5") && !m.contains("-mini") && !m.contains("-nano") {
        // Smaller gpt-5 variants have their own, much lower prices that are not in this
        // table. Returning `None` reports their cost as unknown instead of overstating it
        // at full gpt-5 rates.
        Some(PricingRate {
            input: per_m(2.50),
            cached_input: per_m(0.25),
            cache_write: Some(per_m(2.50)),
            cache_write_1h: None,
            output: per_m(15.0),
            long: Some(Box::new(PricingRate {
                input: per_m(5.0),
                cached_input: per_m(0.50),
                cache_write: Some(per_m(5.0)),
                cache_write_1h: None,
                output: per_m(22.5),
                long: None,
                long_above: None,
            })),
            long_above: Some(272_000),
        })
    } else {
        None
    }
}

fn validate_pricing_rate(model_key: &str, rate: &PricingRate) -> Result<(), ConfigError> {
    let mut current = rate;
    let mut depth = 0usize;
    loop {
        let check = |field: &str, value: f64| -> Result<(), ConfigError> {
            if !value.is_finite() || value < 0.0 {
                let mut path = format!("pricing_per_token[{model_key:?}]");
                for _ in 0..depth {
                    path.push_str(".long");
                }
                return Err(ConfigError::Validation(format!(
                    "{path}.{field} must be finite and non-negative, got {value}"
                )));
            }
            Ok(())
        };

        check("input", current.input)?;
        check("cached_input", current.cached_input)?;
        if let Some(v) = current.cache_write {
            check("cache_write", v)?;
        }
        if let Some(v) = current.cache_write_1h {
            check("cache_write_1h", v)?;
        }
        check("output", current.output)?;

        match current.long.as_deref() {
            Some(long_rate) => {
                current = long_rate;
                depth += 1;
            }
            None => return Ok(()),
        }
    }
}

fn lookup_pricing_override<'a>(
    overrides: &'a BTreeMap<String, PricingRate>,
    model: &str,
) -> Option<&'a PricingRate> {
    if overrides.is_empty() {
        return None;
    }
    let trimmed = model.trim();
    if !trimmed.is_empty() {
        if let Some(rate) = overrides.get(trimmed) {
            return Some(rate);
        }
        if let Some((_, rate)) = overrides
            .iter()
            .find(|(k, _)| k.eq_ignore_ascii_case(trimmed))
        {
            return Some(rate);
        }
        let base = base_model(trimmed);
        if !base.is_empty() && base != trimmed {
            if let Some(rate) = overrides.get(base) {
                return Some(rate);
            }
            if let Some((_, rate)) = overrides.iter().find(|(k, _)| k.eq_ignore_ascii_case(base)) {
                return Some(rate);
            }
        }
    }
    overrides.get("*")
}

/// Computes unrounded USD cost for one call, consulting `cfg.pricing_per_token` in
/// precedence order (exact trimmed model, case-insensitive trimmed model, exact
/// `base_model`, case-insensitive `base_model`, wildcard `"*"`) before falling back
/// to the built-in pricing table. That one has Anthropic's prices, so on Vertex AI it only counts
/// where Google's are known to be the same.
pub fn estimate_call_cost(cfg: &Config, model: &str, usage: &UsageTokens) -> Option<f64> {
    let owned;
    let rate = match lookup_pricing_override(&cfg.pricing_per_token, model) {
        Some(rate) => rate,
        None => {
            let modifiers = PricingModifiers::from_request_extra(&cfg.request_extra);
            if cfg.uses_vertex() && !vertex::has_anthropic_prices(cfg, model, modifiers) {
                return None;
            }
            owned = builtin_pricing_with(model, modifiers)?;
            &owned
        }
    };
    Some(core_compute_call_cost(
        usage,
        &rate.to_core(),
        cfg.cache_ttl,
    ))
}

/// How a caller changes the built-in system prompt (`--append-system-prompt`,
/// `--system-prompt`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PromptOverride {
    /// Literal text added after the rendered prompt.
    Append(String),
    /// A template used instead of [`BASE_PROMPT_TEMPLATE`], with the same placeholders. The
    /// interactive and prompt-cache notes still follow it.
    Replace(String),
}

/// The metadata that goes with a `prompt.md` about to be written.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PendingPrompt {
    /// The override rendered into the file, if any.
    pub change: Option<PromptOverride>,
    /// SHA-256 of the new file.
    pub sha: String,
    /// The setting the file is written for.
    #[serde(default)]
    pub no_tools: bool,
    pub transcript_path: Option<String>,
    pub cache_key: String,
}

/// Renders the `prompt.md` of a session that talks to `provider`: [`NO_TOOLS_PROMPT`] with
/// `no_tools`, else the base prompt.
pub fn render_session_prompt(
    cfg: &Config,
    provider: ProviderKind,
    transcript_path: &str,
    interactive: bool,
) -> String {
    render_overridden_prompt(cfg, provider, None, transcript_path, interactive)
}

/// [`render_session_prompt`] with the caller's change applied.
pub fn render_overridden_prompt(
    cfg: &Config,
    provider: ProviderKind,
    change: Option<&PromptOverride>,
    transcript_path: &str,
    interactive: bool,
) -> String {
    // The notes speak of tool calls and of editing the transcript.
    let tools = !cfg.no_tools;
    let render = |template| {
        render_prompt(
            template,
            transcript_path,
            provider,
            interactive && tools,
            cfg.prompt_cache_hint && tools,
        )
    };
    let builtin = || {
        if tools {
            render(BASE_PROMPT_TEMPLATE)
        } else {
            NO_TOOLS_PROMPT.to_string()
        }
    };
    match change {
        Some(PromptOverride::Replace(template)) => render(template),
        Some(PromptOverride::Append(text)) => append_to_prompt(builtin(), text),
        None => builtin(),
    }
}

/// The replacement for a `prompt.md` rendered under the other `no_tools` setting, or `None`
/// when `prompt` already fits. `meta` is the session's. A prompt the user wrote or changed is
/// never replaced.
pub(crate) fn rerender_for_tool_mode(
    prompt: &str,
    cfg: &Config,
    meta: &Meta,
    transcript_path: &str,
    interactive: bool,
) -> Option<String> {
    let change = meta.prompt_override.as_ref();
    let render =
        || render_overridden_prompt(cfg, cfg.provider, change, transcript_path, interactive);
    // Sessions without an override may predate the hash and go by the text alone. With one, a
    // caller's own prompt can read like a generated one, so the hash decides.
    if change.is_some() && meta.prompt_sha.as_deref() != Some(&sha256_hex(prompt.as_bytes())) {
        return None;
    }
    // A replaced prompt is always rendered whole, but its text does not tell the mode: a
    // headless run with tools adds no notes either.
    if let Some(PromptOverride::Replace(_)) = change {
        return (meta.prompt_no_tools != Some(cfg.no_tools)).then(render);
    }
    let mut other = cfg.clone();
    other.no_tools = !cfg.no_tools;
    let stale = if cfg.no_tools {
        // The session may have been created with another provider, `interactive`, or hint.
        [
            ProviderKind::OpenaiResponses,
            ProviderKind::Anthropic,
            ProviderKind::OpenaiChat,
        ]
        .into_iter()
        .any(|provider| {
            [(false, false), (false, true), (true, false), (true, true)]
                .into_iter()
                .any(|(interactive, hint)| {
                    other.prompt_cache_hint = hint;
                    prompt
                        == render_overridden_prompt(
                            &other,
                            provider,
                            change,
                            transcript_path,
                            interactive,
                        )
                })
        })
    } else {
        prompt
            == render_overridden_prompt(&other, cfg.provider, change, transcript_path, interactive)
    };
    stale.then(render)
}

/// Whether all of `prompt`, the `prompt.md` of the session with `meta`, was generated here, for
/// any provider and mode, so that rendering it again loses nothing. `paths` are the ones of
/// `transcript.json` it may hold.
pub(crate) fn is_generated_prompt(
    prompt: &str,
    cfg: &Config,
    meta: &Meta,
    paths: &[String],
) -> bool {
    let ours = meta.prompt_sha.as_deref() == Some(&sha256_hex(prompt.as_bytes()));
    let base = match &meta.prompt_override {
        Some(PromptOverride::Replace(_)) => return ours,
        None if ours => return true,
        None => Some(prompt),
        // The text may have been added to a prompt of the user.
        Some(PromptOverride::Append(text)) if ours => strip_appended(prompt, text),
        Some(PromptOverride::Append(_)) => None,
    };
    let Some(base) = base else {
        return false;
    };
    let mut cfg = cfg.clone();
    [
        (false, false, false),
        (false, false, true),
        (false, true, false),
        (false, true, true),
        (true, false, false),
    ]
    .into_iter()
    .any(|(no_tools, interactive, hint)| {
        cfg.no_tools = no_tools;
        cfg.prompt_cache_hint = hint;
        paths.iter().any(|path| {
            [
                ProviderKind::OpenaiResponses,
                ProviderKind::Anthropic,
                ProviderKind::OpenaiChat,
            ]
            .into_iter()
            .any(|provider| {
                let builtin = render_session_prompt(&cfg, provider, path, interactive);
                // Adding text to it may have ended its last line.
                base == builtin || base.strip_suffix('\n') == Some(builtin.as_str())
            })
        })
    })
}

/// Adds `text` to `prompt` as its own paragraph. `text` is literal: placeholders in it are
/// not substituted.
pub(crate) fn append_to_prompt(mut prompt: String, text: &str) -> String {
    if !prompt.ends_with('\n') {
        prompt.push('\n');
    }
    prompt.push_str(&appended_paragraph(text));
    prompt
}

/// Undoes [`append_to_prompt`]. `None` when `prompt` does not end with `text`.
pub(crate) fn strip_appended<'a>(prompt: &'a str, text: &str) -> Option<&'a str> {
    prompt.strip_suffix(appended_paragraph(text).as_str())
}

/// Renders the replacement `template` at the start of `prompt` again with `new_path`, and
/// returns it with the rest of `prompt` (the notes). `None` when `prompt` does not start with
/// `template` rendered for `old_path`.
pub(crate) fn retarget_replacement<'a>(
    prompt: &'a str,
    template: &str,
    old_path: &str,
    new_path: &str,
) -> Option<(String, &'a str)> {
    // The provider it was rendered for is not recorded with it.
    [
        ProviderKind::OpenaiResponses,
        ProviderKind::Anthropic,
        ProviderKind::OpenaiChat,
    ]
    .into_iter()
    .find_map(|provider| {
        let image_part = provider.image_part_hint();
        let rest = prompt.strip_prefix(&single_pass_substitute(template, old_path, image_part))?;
        Some((single_pass_substitute(template, new_path, image_part), rest))
    })
}

/// `text` as it is, with a final newline if it has none.
fn appended_paragraph(text: &str) -> String {
    let end = if text.ends_with('\n') { "" } else { "\n" };
    format!("\n{text}{end}")
}

/// Renders `prompt.md` in a single pass so literal `{image_part}` or `{transcript_path}`
/// sequences inside `transcript_path` are never re-expanded.
pub fn render_prompt(
    template: &str,
    transcript_path: &str,
    provider: ProviderKind,
    interactive: bool,
    prompt_cache_hint: bool,
) -> String {
    let image_part = provider.image_part_hint();
    let mut out = single_pass_substitute(template, transcript_path, image_part);

    if interactive {
        if !out.ends_with('\n') {
            out.push('\n');
        }
        out.push('\n');
        out.push_str(INTERACTIVE_NOTE);
        out.push('\n');
    }

    if prompt_cache_hint {
        if !out.ends_with('\n') {
            out.push('\n');
        }
        out.push('\n');
        out.push_str(&single_pass_substitute(
            PROMPT_CACHE_HINT_TEMPLATE,
            transcript_path,
            image_part,
        ));
        out.push('\n');
    }

    out
}

fn single_pass_substitute(template: &str, transcript_path: &str, image_part: &str) -> String {
    const TOK_PATH: &str = "{transcript_path}";
    const TOK_IMG: &str = "{image_part}";

    let mut out = String::with_capacity(template.len() + transcript_path.len() + image_part.len());
    let mut rest = template;
    while !rest.is_empty() {
        let next_path = rest.find(TOK_PATH);
        let next_img = rest.find(TOK_IMG);
        match (next_path, next_img) {
            (None, None) => {
                out.push_str(rest);
                break;
            }
            (Some(p), None) => {
                out.push_str(&rest[..p]);
                out.push_str(transcript_path);
                rest = &rest[p + TOK_PATH.len()..];
            }
            (None, Some(i)) => {
                out.push_str(&rest[..i]);
                out.push_str(image_part);
                rest = &rest[i + TOK_IMG.len()..];
            }
            (Some(p), Some(i)) if p < i => {
                out.push_str(&rest[..p]);
                out.push_str(transcript_path);
                rest = &rest[p + TOK_PATH.len()..];
            }
            (Some(_), Some(i)) => {
                out.push_str(&rest[..i]);
                out.push_str(image_part);
                rest = &rest[i + TOK_IMG.len()..];
            }
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn redacted_json_keeps_settings_and_hides_credentials() {
        let mut cfg = Config::defaults(true);
        cfg.api_base = Some("https://me:S3CRET@host/v1?key=S3CRET".into());
        cfg.extra_headers.insert("x-a".into(), "S3CRET".into());
        cfg.mcp_servers.insert("m".into(), "S3CRET".into());
        cfg.request_extra = serde_json::from_value(serde_json::json!({
            "tools": [{"type": "mcp", "server_url": "https://m", "headers": {"X-A": "S3CRET"}}],
            "api_key": ["S3CRET"],
            "mcp": ["https://me:S3CRET@m/x?api_key=S3CRET"],
            "cookie": "S3CRET",
            "password": 123456,
            "webhook": "https://m:8443/S3CRET/v1",
            "max_tokens": 5,
            "prompt_cache_key": "k",
        }))
        .unwrap();
        cfg.shell_environment_policy = serde_json::from_value(serde_json::json!({
            "inherit": "core", "set": {"A": "S3CRET"},
        }))
        .unwrap();
        let v = cfg.to_redacted_json().unwrap();
        assert!(!v.to_string().contains("S3CRET"), "{v}");
        assert_eq!(v["api_base"], "https://host/");
        assert_eq!(v["extra_headers"]["x-a"], REDACTED);
        assert_eq!(v["request_extra"]["tools"][0]["server_url"], "https://m");
        assert_eq!(v["request_extra"]["mcp"][0], "https://m/");
        assert_eq!(v["request_extra"]["webhook"], "https://m:8443/");
        assert_eq!(v["request_extra"]["password"], REDACTED);
        assert_eq!(v["request_extra"]["max_tokens"], 5);
        assert_eq!(v["request_extra"]["prompt_cache_key"], "k");
        assert_eq!(v["shell_environment_policy"]["inherit"], "core");
        // Only for a session's file.
        assert!(v.get("config_version").is_none(), "{v}");
        assert_eq!(cfg.to_session_json().unwrap()["config_version"], 1);

        // An ordinary URL is shown as it was written.
        cfg.api_base = Some("http://127.0.0.1:1".into());
        assert_eq!(
            cfg.to_redacted_json().unwrap()["api_base"],
            "http://127.0.0.1:1"
        );
    }

    #[test]
    fn appended_text_is_literal_and_follows_the_notes() {
        let cfg = Config::defaults(true);
        let render = |change: Option<&PromptOverride>| {
            render_overridden_prompt(&cfg, ProviderKind::Anthropic, change, "/s/t.json", true)
        };
        let base = render(None);
        let append = PromptOverride::Append("Keep {transcript_path} literal.\n".into());
        let appended = render(Some(&append));
        assert_eq!(
            appended,
            format!("{base}\nKeep {{transcript_path}} literal.\n")
        );
        assert_eq!(
            strip_appended(&appended, "Keep {transcript_path} literal."),
            Some(base.as_str())
        );
        assert_eq!(strip_appended(&base, "something else"), None);
        // Only a missing final newline is added.
        for (text, end) in [("a  ", "a  \n"), ("a\n\n", "a\n\n"), ("  a\t\n", "  a\t\n")] {
            let appended = append_to_prompt(base.clone(), text);
            assert_eq!(appended, format!("{base}\n{end}"));
            assert_eq!(strip_appended(&appended, text), Some(base.as_str()));
        }
    }

    #[test]
    fn a_replacement_template_is_substituted_and_keeps_the_notes() {
        let replace = PromptOverride::Replace("You are a PM. See {transcript_path}.".into());
        let cfg = Config::defaults(false);
        let render = |interactive| {
            render_overridden_prompt(
                &cfg,
                ProviderKind::Anthropic,
                Some(&replace),
                "/s/t.json",
                interactive,
            )
        };
        assert_eq!(render(false), "You are a PM. See /s/t.json.");
        assert_eq!(
            render(true),
            format!("You are a PM. See /s/t.json.\n\n{INTERACTIVE_NOTE}\n")
        );
    }

    #[test]
    fn every_pricing_row_has_an_explicit_premium_classification() {
        // (prefix, regional 4.5+, inference_geo 4.6+). A new table row must be added here,
        // so its premium flags are decided deliberately.
        let expected: &[(&str, bool, bool)] = &[
            ("claude-fable-5-2", true, true),
            ("claude-mythos-5-2", true, true),
            ("claude-fable-5-1", true, true),
            ("claude-mythos-5-1", true, true),
            ("claude-fable-5", true, true),
            ("claude-mythos-5", true, true),
            ("claude-opus-5-6", true, true),
            ("claude-opus-5-5", true, true),
            ("claude-opus-5", true, true),
            ("claude-opus-4-8", true, true),
            ("claude-opus-4-7", true, true),
            ("claude-opus-4-6", true, true),
            ("claude-opus-4-5", true, false),
            ("claude-opus-4-1", false, false),
            ("claude-opus-4", false, false),
            ("claude-sonnet-5-6", true, true),
            ("claude-sonnet-5-5", true, true),
            ("claude-sonnet-5", true, true),
            ("claude-sonnet-4-6", true, true),
            ("claude-sonnet-4-5", true, false),
            ("claude-sonnet-4", false, false),
            ("claude-haiku-5-5", true, true),
            ("claude-haiku-4-5", true, false),
        ];
        assert_eq!(expected.len(), ANTHROPIC_PRICING.len(), "table/test drift");
        for entry in ANTHROPIC_PRICING {
            let (_, regional, geo) = expected
                .iter()
                .find(|(p, _, _)| *p == entry.prefix)
                .unwrap_or_else(|| panic!("{} missing from premium classification", entry.prefix));
            assert_eq!(
                has_regional_premium(entry.prefix),
                *regional,
                "{}",
                entry.prefix
            );
            assert_eq!(
                has_inference_geo_premium(entry.prefix),
                *geo,
                "{}",
                entry.prefix
            );
        }
    }

    #[test]
    fn each_anthropic_pricing_row_is_matched_only_by_its_own_ids() {
        for entry in ANTHROPIC_PRICING {
            for suffix in [
                "",
                "-20260101",
                "-20260101-v1",
                "-v2",
                "-latest",
                "@default",
            ] {
                let id = format!("{}{suffix}", entry.prefix);
                let matching: Vec<&str> = ANTHROPIC_PRICING
                    .iter()
                    .filter(|other| matches_anthropic_prefix(&id, other.prefix))
                    .map(|other| other.prefix)
                    .collect();
                assert_eq!(matching, [entry.prefix], "{id}");
            }
        }
    }

    #[cfg(feature = "cli")]
    #[test]
    fn a_title_request_keeps_only_the_endpoint_settings() {
        use serde_json::json;
        let raw = r#"{"request_extra": {
            "tools": [], "input": "x", "instructions": "x", "user": "u",
            "reasoning": {"effort": "high"}, "output_config": {"format": {}}
        }, "max_output_tokens": 9000}"#;
        let mut cfg = Config::from_json_overlay(raw, true).unwrap();
        let keys = |cfg: &Config| cfg.request_extra.keys().cloned().collect::<Vec<_>>();
        for provider in [ProviderKind::OpenaiResponses, ProviderKind::Anthropic] {
            cfg.provider = provider;
            let title = cfg.for_title();
            assert_eq!(keys(&title), ["user"]);
            assert_eq!(title.max_output_tokens, Some(TITLE_MAX_OUTPUT_TOKENS));
            assert_eq!(title.reasoning_effort, "low");
        }
        // The host may need that spelling.
        cfg.provider = ProviderKind::OpenaiChat;
        let title = cfg.for_title();
        assert_eq!(keys(&title), ["output_config", "reasoning", "user"]);
        assert_eq!(title.max_output_tokens, Some(9_000));
        cfg.reasoning_effort = "none".into();
        assert_eq!(cfg.for_title().reasoning_effort, "none");

        // A summary has to fit in what is left of the window.
        cfg.max_output_tokens = None;
        cfg.request_extra = BTreeMap::from([
            ("reasoning_effort".to_string(), json!("high")),
            (
                "thinking".to_string(),
                json!({"type": "enabled", "budget_tokens": 30_000}),
            ),
            ("max_tokens".to_string(), json!(64_000)),
        ]);
        let summary = cfg.for_aside(4_000, true);
        assert_eq!(keys(&summary), ["max_tokens", "reasoning_effort"]);
        assert_eq!(summary.max_output_tokens, Some(4_000));
        assert_eq!(summary.request_extra["max_tokens"], 4_000);

        // An output limit in `request_extra` replaces the generated one, so it is capped too.
        for key in OUTPUT_LIMIT_KEYS {
            for (limit, sent) in [
                (json!(64_000), 2_048),
                (json!(500), 500),
                (json!(null), 2_048),
            ] {
                cfg.request_extra = BTreeMap::from([(key.to_string(), limit)]);
                assert_eq!(cfg.for_title().request_extra[*key], sent, "{key}");
            }
            // Unless the thinking the user asked for needs it.
            cfg.request_extra = BTreeMap::from([
                (key.to_string(), json!(64_000)),
                ("reasoning".to_string(), json!({"effort": "high"})),
            ]);
            assert_eq!(cfg.for_title().request_extra[*key], 64_000, "{key}");
        }
    }
}
