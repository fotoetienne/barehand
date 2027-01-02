mod bug_report;
mod docs;
mod skill;

use std::borrow::Cow;
use std::cell::Cell;
use std::io::{IsTerminal, Read, Write};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, OnceLock};
use std::time::Duration;

use barehand::agent::{default_home as barehand_home, default_user_home};
use barehand::auth::GOOGLE_TOKEN_HOST;
use barehand::cli::{
    LateSignals, Start, Target, TrustChange, change_trust, exit_on_signals, resolve_start,
};
use barehand::config::{
    Config, ConfirmedHeaders, GOOGLE_ADC, InterruptSignal, LoadedConfig, ProviderKind,
};
use barehand::events::{AgentEvent, JsonlWriter, print_diagnostic};
use barehand::extensions::mcp;
use barehand::headers::{parse_header, set_header};
use barehand::providers::StreamEvent;
use barehand::providers::client::{
    RootSource, build_client_with_diagnostics, load_roots, preload_roots,
};
use barehand::resume::ColdPolicy;
use barehand::{Agent, AgentBuilder, PromptOverride, Session, SessionStatus};
use clap::{Parser, Subcommand};
use serde_json::Value;

/// Hidden diagnostic (not in `--help`): `barehand __tls-check [URL]` makes one
/// HTTPS GET and prints which root store was used. Exits 0 on any HTTP response.
const TLS_CHECK_ARG: &str = "__tls-check";
const TLS_CHECK_DEFAULT_URL: &str = "https://example.com/";

/// `-p -` reads the prompt from stdin.
const STDIN_PROMPT: &str = "-";

fn tls_check(url: &str) -> i32 {
    let rt = match tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
    {
        Ok(rt) => rt,
        Err(e) => {
            eprintln!("tls-check: runtime error: {e}");
            return 2;
        }
    };
    if !url.to_ascii_lowercase().starts_with("https://") {
        eprintln!("tls-check: URL must use https:// (got {url})");
        return 2;
    }
    rt.block_on(async {
        let (client, diag) = match build_client_with_diagnostics(url) {
            Ok(v) => v,
            Err(e) => {
                eprintln!("tls-check: client build error: {e}");
                return 2;
            }
        };
        let roots = match diag.source {
            RootSource::Native => "native",
            RootSource::WebpkiFallback => "webpki-roots",
        };
        println!("roots={roots} native_errors={}", diag.native_errors);
        match client
            .get(url)
            .timeout(std::time::Duration::from_secs(30))
            .send()
            .await
        {
            Ok(resp) => {
                println!("status={}", resp.status().as_u16());
                0
            }
            Err(e) => {
                println!(
                    "error_kind={}",
                    if e.is_connect() {
                        "connect"
                    } else if e.is_timeout() {
                        "timeout"
                    } else {
                        "other"
                    }
                );
                println!("error={e:?}");
                1
            }
        }
    })
}

#[derive(Clone, Parser)]
#[command(
    name = "barehand",
    version = env!("BAREHAND_VERSION"),
    about = "A minimal, Rust-based coding agent harness"
)]
struct Cli {
    #[command(subcommand)]
    command: Option<Cmd>,
    /// Run headless: do this task, print the final reply on stdout. `-` reads the task from stdin.
    #[arg(short = 'p', long = "prompt", allow_hyphen_values = true, value_parser = not_a_flag)]
    prompt: Option<String>,
    /// Container mode: read task.md, config.json, and prompt.md from this directory.
    #[arg(long, conflicts_with_all = ["continue_session", "resume"])]
    session: Option<PathBuf>,
    /// With -p or --session, stream events to stdout as JSON lines instead of the final
    /// reply.
    #[arg(long)]
    json: bool,
    /// Drive one session from another program: read commands from stdin and write events to
    /// stdout, both as JSON lines.
    #[arg(long, conflicts_with_all = ["prompt", "session", "json", "initial_prompt"])]
    rpc: bool,
    /// Continue the most recent session in the current directory.
    #[arg(short = 'c', long = "continue", conflicts_with = "resume")]
    continue_session: bool,
    /// Resume the session whose id starts with this prefix.
    #[arg(long)]
    resume: Option<String>,
    /// With --resume, branch into a new session.
    // clap waives `requires` when the required flag conflicts with one that is present, so
    // `-c --fork` and `--session <dir> --fork` need their own conflicts.
    #[arg(long, requires = "resume", conflicts_with_all = ["continue_session", "session"])]
    fork: bool,
    /// With -c or --resume, continue in a fresh session that can read the old one, whatever the
    /// size of its context.
    #[arg(long, conflicts_with_all = ["fork", "session", "full", "on_cold"])]
    fresh: bool,
    /// Always resend a session in full, also when its prompt cache has expired.
    #[arg(long, conflicts_with_all = ["session", "on_cold"])]
    full: bool,
    /// With -p or --rpc, what to do with a large session whose prompt cache has expired: resend
    /// it, continue in a fresh session, or fail [default: reopen].
    #[arg(long, value_name = "ACTION", conflicts_with_all = ["fork", "session"])]
    on_cold: Option<OnCold>,
    /// openai-responses, anthropic, or openai-chat.
    #[arg(long)]
    provider: Option<String>,
    /// Model name, or a preset from $BAREHAND_HOME/config.json.
    #[arg(short = 'm', long)]
    model: Option<String>,
    /// Set once `model` named a preset, whose provider and model then replace those flags.
    #[arg(skip)]
    preset: Option<UsedPreset>,
    /// Reasoning effort.
    #[arg(long)]
    effort: Option<String>,
    #[arg(long)]
    api_base: Option<String>,
    /// Environment variable holding the API key.
    #[arg(long)]
    api_key_env: Option<String>,
    #[arg(long)]
    max_turns: Option<u64>,
    /// Stop once the session cost reaches this many USD.
    #[arg(long)]
    max_cost: Option<f64>,
    /// Anthropic prompt-cache TTL: 5m or 1h.
    #[arg(long)]
    cache_ttl: Option<String>,
    /// Extra HTTP header for provider requests (repeatable).
    #[arg(short = 'H', long = "header", value_name = "NAME: VALUE")]
    headers: Vec<String>,
    /// Offer the model no tools and never run shell commands it asks for. Saved in the
    /// session, so resuming it later stays tool-free.
    #[arg(long)]
    no_tools: bool,
    /// Append this text to the system prompt.
    #[arg(long, value_name = "TEXT", allow_hyphen_values = true)]
    append_system_prompt: Option<String>,
    /// Use this text instead of the built-in system prompt.
    #[arg(
        long,
        value_name = "TEXT",
        allow_hyphen_values = true,
        value_parser = non_blank,
        conflicts_with = "append_system_prompt"
    )]
    system_prompt: Option<String>,
    /// First message of an interactive session.
    #[arg(last = true, value_name = "PROMPT", conflicts_with_all = ["prompt", "session"])]
    initial_prompt: Option<String>,
}

/// What [`Cli::expand_preset`] keeps of a preset, besides the flags it sets.
#[derive(Clone)]
struct UsedPreset {
    name: String,
    effort: Option<String>,
    /// `--provider` was given too, and agrees.
    provider_given: bool,
}

#[derive(Clone, Copy, clap::ValueEnum)]
enum OnCold {
    Reopen,
    Fresh,
    Fail,
}

fn non_blank(raw: &str) -> Result<String, String> {
    if raw.trim().is_empty() {
        return Err("the text is empty".into());
    }
    Ok(raw.to_string())
}

/// A `-p` text may start with `-`, but one of barehand's own flags, alone or as `--flag=value`,
/// is a forgotten prompt.
fn not_a_flag(raw: &str) -> Result<String, String> {
    use clap::CommandFactory;
    let mut cmd = Cli::command();
    // Adds `--help` and `--version`.
    cmd.build();
    // `--` starts the interactive PROMPT, which `-p` excludes.
    if raw == "--" {
        return Err("`--` is not a prompt; `-p -` reads a prompt like that from stdin".into());
    }
    let long = raw
        .strip_prefix("--")
        .map(|l| l.split_once('=').map_or(l, |(name, _)| name));
    let is_flag = cmd.get_arguments().any(|a| {
        let longs = a.get_long_and_visible_aliases().unwrap_or_default();
        let shorts = a.get_short_and_visible_aliases().unwrap_or_default();
        longs.iter().any(|l| long == Some(l)) || shorts.iter().any(|c| raw == format!("-{c}"))
    });
    if is_flag {
        return Err(format!(
            "`{raw}` is a barehand flag, not a prompt; `-p -` reads a prompt like that from stdin"
        ));
    }
    Ok(raw.to_string())
}

impl Cli {
    fn prompt_override(&self) -> Option<PromptOverride> {
        // clap rejects the two flags together.
        self.system_prompt
            .clone()
            .map(PromptOverride::Replace)
            .or_else(|| {
                self.append_system_prompt
                    .clone()
                    .map(PromptOverride::Append)
            })
    }
}

#[derive(Clone, Subcommand)]
enum Cmd {
    /// Store an API key in $BAREHAND_HOME/auth.json.
    Login { service: String },
    /// Print documentation built into this binary, or list it when no name is given.
    Docs {
        /// Document name, or the start of one.
        name: Option<String>,
    },
    /// Trust a folder and those below it: new sessions there load its AGENTS.md, CLAUDE.md, and
    /// skills. Folders below that have their own decision keep it. Refuses to run inside a barehand session.
    Trust {
        /// The folder [default: the current directory].
        dir: Option<PathBuf>,
        /// Record that the folder is not trusted.
        #[arg(long, conflicts_with = "remove")]
        decline: bool,
        /// Remove the decision recorded for the folder.
        #[arg(long)]
        remove: bool,
    },
    /// Print version, platform, configuration, and session status for an issue report.
    /// Never prints API keys, auth.json, headers, prompts, or transcripts.
    BugReport {
        /// Also include this session's configuration and counters: an id or the start of one.
        #[arg(long, value_name = "ID")]
        session: Option<String>,
    },
    /// Read the transcript of a session.
    #[command(subcommand)]
    Transcript(TranscriptCmd),
    /// Look at the prompt cache of a session.
    #[command(subcommand)]
    Cache(CacheCmd),
    /// Read the call trace of a session.
    #[command(subcommand)]
    Trace(TraceCmd),
    /// List skills, or install the one that teaches other agents to use barehand.
    #[command(subcommand)]
    Skill(SkillCmd),
    /// Use the tools of the MCP servers in $BAREHAND_HOME/config.json (`mcp_servers`).
    #[command(subcommand)]
    Mcp(McpCmd),
}

#[derive(Clone, Subcommand)]
enum McpCmd {
    /// List the tools of a server, or print the whole description and input schema of one.
    Tools {
        /// The name of the server in the configuration.
        server: String,
        /// Only this tool.
        tool: Option<String>,
    },
    /// Call a tool and print its result. Images and audio are saved to files, whose paths are
    /// printed.
    Call {
        /// The name of the server in the configuration.
        server: String,
        tool: String,
        /// The arguments, as a JSON object [default: {}]. `-` reads them from stdin, for example
        /// if they are too long for the command line.
        json: Option<String>,
    },
    /// Store the value of a `${NAME}` in the settings of a server, in $BAREHAND_HOME/auth.json. It
    /// is asked for without echo, or read from stdin (then with all its lines), and used where the
    /// environment has no variable of this name.
    SetSecret {
        /// The name of the variable.
        name: String,
    },
}

#[derive(Clone, Subcommand)]
enum TranscriptCmd {
    /// Print the prompts, replies, commands, and tool errors of a session, each after the index of
    /// its transcript item.
    Digest {
        /// The start of a session id, or a session directory.
        session: String,
        /// Start at this item.
        #[arg(long, value_name = "IDX", default_value_t = 0)]
        from: usize,
    },
}

#[derive(Clone, Subcommand)]
enum CacheCmd {
    /// Print the live cache entries: the index of the last transcript item of each, the tokens up
    /// to there, and the seconds left. After an edit of later items, the next request can still
    /// read the entry, unless it is more than about 20 content blocks before each of the cache
    /// breakpoints of that request. An estimate, for providers with cache breakpoints (Anthropic).
    Points {
        /// The start of a session id, or a session directory [default: $BAREHAND_SESSION].
        session: Option<String>,
    },
}

#[derive(Clone, Subcommand)]
enum TraceCmd {
    /// Print the body of a request exactly as it was sent.
    Body {
        /// The start of a session id, or a session directory.
        session: String,
        /// Which request, from 0. The journal has it as `request`.
        n: usize,
    },
}

#[derive(Clone, Subcommand)]
enum SkillCmd {
    /// Print the name, path, and full description of the skills the model can use in the configured
    /// `workdir` (the current directory by default), or inside a barehand session, in that session.
    /// Leaves out those of a folder you do not trust, and those that only you can start.
    List {
        /// Only these skills.
        #[arg(value_name = "NAME")]
        names: Vec<String>,
    },
    /// Copy the skill built into this binary to ~/.agents/skills/barehand/.
    Install {
        /// Install into ./.agents/skills/barehand/ instead.
        #[arg(long, conflicts_with = "dir")]
        project: bool,
        /// Install into <PATH>/barehand/ instead, such as ~/.claude/skills.
        #[arg(long, value_name = "PATH")]
        dir: Option<PathBuf>,
        /// Replace an installed skill that was edited or came from another version.
        #[arg(long)]
        force: bool,
    },
}

fn parse_enum<T: serde::de::DeserializeOwned>(flag: &str, raw: &str) -> Result<T, String> {
    serde_json::from_value(Value::String(raw.to_string()))
        .map_err(|_| format!("invalid value for --{flag}: {raw}"))
}

/// Prints `barehand: message` on stderr. Not `eprintln!`, which panics when nobody reads
/// stderr any more: that must neither stop a headless run nor change its exit code. A slow
/// reader is waited for, unlike with [`print_diagnostic`], so no message is cut off.
fn say(message: &str) {
    let _ = std::io::stderr().write_all(format!("barehand: {message}\n").as_bytes());
}

/// Prints a configuration warning.
fn warn(message: &str) {
    print_diagnostic(&format!("warning: {message}"));
}

/// The host of the API base URL, without the rest, which may hold credentials.
fn api_host(cfg: &Config) -> String {
    reqwest::Url::parse(&cfg.effective_api_base())
        .ok()
        .and_then(|url| url.host_str().map(str::to_string))
        .unwrap_or_default()
}

/// Says once per model call that it waits for the network, which may take forever.
fn warn_network_wait(event: &StreamEvent, api_host: &str) {
    if let StreamEvent::Retrying {
        network_wait: Some(1),
        error,
        ..
    } = event
    {
        let api_host = if error.contains(GOOGLE_TOKEN_HOST) {
            GOOGLE_TOKEN_HOST
        } else {
            api_host
        };
        warn(&format!(
            "cannot reach the API host {api_host:?}: the network is down, or the host (or a proxy) \
             is unreachable or its name does not resolve. Retrying without a limit, unless \
             \"retry_budget_s\" is set. To limit the wait, set that or \
             \"unbounded_connection_retries\": false, in $BAREHAND_HOME/config.json for new \
             sessions or in config.json of an existing session"
        ));
    }
}

/// The loaded configuration with the runtime-override flags applied on top.
fn apply_overrides(loaded: LoadedConfig, cli: &Cli) -> Result<Config, String> {
    let api_key_env = configured_key_env(&loaded, cli);
    let mut cfg = loaded.config;
    cfg.api_key_env = api_key_env;
    if let Some(p) = &cli.provider {
        let provider = parse_enum("provider", p)?;
        if cli.preset.is_some() {
            cfg.use_provider(provider);
        }
        if provider != ProviderKind::Anthropic && cfg.auth == GOOGLE_ADC {
            // Only for Claude on Vertex AI.
            cfg.auth = "api_key".to_string();
            if cli.preset.is_some() {
                // It did not use the key, which is not for the other one. Without a preset,
                // `configured_key_env` has decided that.
                cfg.api_key_env = None;
            }
        }
        cfg.provider = provider;
    }
    if let Some(m) = &cli.model {
        cfg.model = Some(m.clone());
    }
    let preset_effort = cli.preset.as_ref().and_then(|p| p.effort.as_ref());
    if let Some(e) = cli.effort.as_ref().or(preset_effort) {
        cfg.reasoning_effort = e.clone();
    }
    if let Some(b) = &cli.api_base {
        cfg.api_base = Some(b.clone());
    }
    if let Some(k) = &cli.api_key_env {
        cfg.api_key_env = Some(k.clone());
    }
    if let Some(n) = cli.max_turns {
        cfg.max_turns = Some(n);
    }
    if let Some(c) = cli.max_cost {
        cfg.max_cost_usd = Some(c);
    }
    if let Some(t) = &cli.cache_ttl {
        cfg.cache_ttl = match t.as_str() {
            "5m" => barehand::config::CacheTtl::FiveMin,
            "1h" => barehand::config::CacheTtl::OneHour,
            _ => return Err(format!("invalid value for --cache-ttl: {t}")),
        };
    }
    for raw in &cli.headers {
        let (name, value) = parse_header(raw).map_err(|e| format!("--header: {e}"))?;
        set_header(&mut cfg.extra_headers, name, value);
    }
    if cli.no_tools {
        cfg.no_tools = true;
    }
    for key in cfg.ignored_tool_keys() {
        warn(&format!(
            "ignored request_extra.{key}: tools are disabled (no_tools)"
        ));
    }
    if let Some(w) = cfg.effort_warning() {
        warn(&w);
    }
    cfg.validate().map_err(|e| e.to_string())?;
    Ok(cfg)
}

/// The configured `api_key_env`, unless the flags in `cli` would send its key to another company.
/// A container's file may name another provider than the user's file, where the variable is from.
/// Then `--provider` can also bring it back. `--api-key-env` is not looked at.
fn configured_key_env(loaded: &LoadedConfig, cli: &Cli) -> Option<String> {
    let cfg = &loaded.config;
    let key = loaded.configured_key.as_ref()?;
    // An invalid one is reported when it is applied.
    let named = cli.provider.as_deref();
    let named = named.and_then(|p| parse_enum("provider", p).ok());
    let provider = named.unwrap_or(cfg.provider);
    // A preset for another provider has rules of its own: see [`Config::use_provider`].
    let by_preset = cli.preset.is_some();
    let redirected = cli.api_base.is_some() || (named.is_some() && !by_preset);
    if !redirected || (by_preset && provider != cfg.provider) {
        return cfg.api_key_env.clone();
    }
    let api_base = cli.api_base.as_deref().or(cfg.api_base.as_deref());
    key.is_for(provider, api_base).then(|| key.env.clone())
}

/// Names the variable that is used if the flags in `cli` drop the configured one, which is not
/// shown: it may be a key, pasted where the name belongs.
fn key_env_warning(loaded: &LoadedConfig, cli: &Cli) -> Option<String> {
    let cfg = &loaded.config;
    let old = cfg.api_key_env.as_deref()?;
    let named = cli.provider.as_deref();
    // An invalid one is reported when it is applied.
    let provider = named.map_or(Ok(cfg.provider), |p| parse_enum("provider", p));
    let provider = provider.ok()?;
    let var = provider.default_api_key_env();
    let vertex = cfg.auth == GOOGLE_ADC && provider == ProviderKind::Anthropic;
    let uses_key = cfg.auth != "none" && !vertex;
    let changes = uses_key && cli.api_key_env.is_none() && old != var;
    if !changes || configured_key_env(loaded, cli).is_some() {
        return None;
    }
    let old = loaded.configured_key.as_ref()?.provider.name();
    // The provider in use may need the same key as the one that `--provider` names.
    let by_address = cli.api_base.is_some() && cfg.provider.default_api_key_env() == var;
    let change = match named.filter(|_| cli.preset.is_none() && !by_address) {
        Some(new) => format!(
            "--provider {new} replaces the configured provider {old} and uses {var} instead of \
             the configured api_key_env"
        ),
        None => format!(
            "with --api-base, {var} is used instead of the api_key_env configured for the \
             provider {old}"
        ),
    };
    Some(format!(
        "{change}; pass --api-key-env to choose another variable"
    ))
}

/// Names the custom headers of the configuration `cfg` if the preset in `cli` sends them to
/// another provider. That is not as plain to see as with `--provider`.
fn preset_headers_warning(cfg: &Config, cli: &Cli) -> Option<String> {
    let preset = cli.preset.as_ref()?;
    let provider = cli.provider.as_deref()?;
    if provider == cfg.provider.name() || cfg.extra_headers.is_empty() {
        return None;
    }
    let names: Vec<&str> = cfg.extra_headers.keys().map(String::as_str).collect();
    Some(format!(
        "the preset {:?} uses the provider {provider}, which also gets the custom headers \
         configured for {}: {}",
        preset.name,
        cfg.provider.name(),
        names.join(", ")
    ))
}

/// Names the flags that may have been meant for the provider a session had before it was
/// switched: a model the new one does not have, or a key or address that is not for it. `None` if there are
/// none, or if `--provider` says which provider they are for. A preset does not say that about
/// the other flags, but its own model is for the provider it names.
fn switched_flags_warning(loaded: &LoadedConfig, cli: &Cli) -> Option<String> {
    let provider_given = match &cli.preset {
        Some(preset) => preset.provider_given,
        None => cli.provider.is_some(),
    };
    let old = loaded.switched_from.filter(|_| !provider_given)?;
    let cfg = &loaded.config;
    let mut flags: Vec<String> = Vec::new();
    if cli.preset.is_none()
        && cli
            .model
            .as_ref()
            .is_some_and(|m| m != cfg.effective_model())
    {
        flags.push("--model".into());
    }
    // Also together: they may be the old provider's gateway and its key.
    if cli
        .api_base
        .as_ref()
        .is_some_and(|base| *base != cfg.effective_api_base())
    {
        flags.push("--api-base".into());
    }
    if cli
        .api_key_env
        .as_ref()
        .is_some_and(|var| var != cfg.effective_api_key_env())
    {
        flags.push("--api-key-env".into());
    }
    for raw in &cli.headers {
        // An invalid one is reported when it is applied.
        if let Ok((name, value)) = parse_header(raw)
            && !loaded.confirmed_headers.contains(&name, &value)
        {
            flags.push(format!("--header {name}"));
        }
    }
    (!flags.is_empty()).then(|| {
        format!(
            "the session was switched from the provider {} to {}, which is used with {} (if \
             that was meant for {0}, requests may fail, or an API key go to the wrong address; \
             if not, add --provider {1})",
            old.name(),
            cfg.provider.name(),
            flags.join(", ")
        )
    })
}

impl Cli {
    /// The flags with the preset that `--model` names, if it names one of `cfg`, in place of
    /// its name.
    fn expand_preset(&self, cfg: &Config) -> Result<Self, String> {
        let mut flags = self.clone();
        let Some(name) = &self.model else {
            return Ok(flags);
        };
        let provider = match &self.provider {
            // An invalid one is reported when it is applied, unless there is a preset.
            Some(p) if cfg.presets.contains_key(name) => Some(parse_enum("provider", p)?),
            _ => None,
        };
        if let Some(preset) = cfg.preset(name, provider).map_err(|e| e.to_string())? {
            flags.provider = Some(preset.provider.name().to_string());
            flags.model = Some(preset.model);
            flags.preset = Some(UsedPreset {
                name: name.clone(),
                effort: preset.reasoning_effort,
                provider_given: provider.is_some(),
            });
        }
        Ok(flags)
    }

    /// Refuses a preset for another provider than the one of the session in `dir`, which `cfg`
    /// was loaded for: its history would be misread. With `--provider` the user has said which
    /// one is right. A container's configuration does not say which provider its history is for,
    /// as nothing is saved there: like `--provider`, the preset is needed again for every run.
    fn check_preset_fits(&self, cfg: &Config, dir: Option<&Path>) -> Result<(), String> {
        let Some(preset) = self.preset.as_ref().filter(|p| !p.provider_given) else {
            return Ok(());
        };
        if dir.is_none() || self.session.is_some() {
            return Ok(());
        }
        let (name, session) = (&preset.name, cfg.provider.name());
        match self.provider.as_deref() {
            Some(provider) if provider != session => Err(format!(
                "the preset {name:?} is for the provider {provider}, but the session uses \
                 {session}; open it without the preset, then switch with /model {name}"
            )),
            _ => Ok(()),
        }
    }

    /// The flags without those that belong to one provider. Of the headers, those in
    /// `confirmed` stay.
    fn for_another_provider(&self, confirmed: &ConfirmedHeaders) -> Self {
        let mut flags = self.clone();
        flags.provider = None;
        flags.model = None;
        flags.preset = None;
        flags.api_base = None;
        flags.api_key_env = None;
        flags.headers.retain(|raw| {
            // An invalid one is kept, to be reported.
            parse_header(raw).map_or(true, |(name, value)| confirmed.contains(&name, &value))
        });
        flags
    }

    /// The session `--resume`, `--fork`, and `--continue` select.
    fn start(&self) -> Start {
        match (&self.resume, self.continue_session) {
            (Some(prefix), _) => Start::Resume {
                prefix: prefix.clone(),
                fork: self.fork,
                exact: self.cold_policy().unwrap_or_else(|| self.default_policy())
                    == ColdPolicy::Reopen,
            },
            (None, true) => Start::Continue,
            (None, false) => Start::New,
        }
    }

    /// What `--fresh`, `--full`, and `--on-cold` ask for, if there is one of them.
    fn cold_policy(&self) -> Option<ColdPolicy> {
        if self.fresh {
            return Some(ColdPolicy::Fresh);
        }
        if self.full {
            return Some(ColdPolicy::Reopen);
        }
        self.on_cold.map(|action| match action {
            OnCold::Reopen => ColdPolicy::Reopen,
            OnCold::Fresh => ColdPolicy::Auto,
            OnCold::Fail => ColdPolicy::Fail,
        })
    }

    /// Only an interactive session is replaced unasked: a script or another program expects the
    /// one it names.
    fn default_policy(&self) -> ColdPolicy {
        if self.rpc || self.prompt.is_some() || self.session.is_some() {
            ColdPolicy::Reopen
        } else {
            ColdPolicy::Auto
        }
    }

    /// Why the flags cannot be combined, where clap does not say so.
    fn usage_error(&self) -> Option<&'static str> {
        let headless = self.prompt.is_some() || self.session.is_some();
        if self.json && !headless {
            return Some("--json needs -p or --session");
        }
        if self.rpc && self.command.is_some() {
            return Some("--rpc cannot be combined with a subcommand");
        }
        if self.fresh && !self.continue_session && self.resume.is_none() {
            return Some("--fresh needs -c or --resume");
        }
        if self.on_cold.is_some() && !headless && !self.rpc {
            return Some("--on-cold needs -p or --rpc; use --fresh or --full");
        }
        None
    }
}

/// The headless configuration for a new session (`None`) or the one in `dir`, with the
/// override flags applied.
fn load_headless_config(cli: &Cli, home: &Path, dir: Option<&Path>) -> Result<Config, String> {
    let loaded = Config::load(home, dir, false).map_err(|e| e.to_string())?;
    for w in &loaded.warnings {
        say(&format!("warning: {w}"));
    }
    let cli = &cli.expand_preset(&loaded.config)?;
    cli.check_preset_fits(&loaded.config, dir)?;
    if let Some(w) = switched_flags_warning(&loaded, cli) {
        say(&format!("warning: {w}"));
    }
    if let Some(w) = preset_headers_warning(&loaded.config, cli) {
        say(&format!("warning: {w}"));
    }
    if let Some(w) = key_env_warning(&loaded, cli) {
        say(&format!("warning: {w}"));
    }
    apply_overrides(loaded, cli)
}

/// [`load_headless_config`] for a session found by `--resume` or `--continue`. An
/// interactive session records `max_turns: null`; a headless run of it gets the headless
/// cap back instead of running unbounded.
fn load_resumed_config(cli: &Cli, home: &Path, dir: &Path) -> Result<Config, String> {
    let mut cfg = load_headless_config(cli, home, Some(dir))?;
    if cfg.max_turns.is_none() {
        cfg.max_turns = Config::load(home, None, false)
            .map_err(|e| e.to_string())?
            .config
            .max_turns;
    }
    Ok(cfg)
}

/// Events of a session that may turn out not to be the one that runs. They wait here until
/// `session_start` is out.
#[derive(Clone)]
struct Held {
    out: Arc<JsonlWriter>,
    /// `None` once events go straight out.
    waiting: Arc<Mutex<Option<Vec<AgentEvent>>>>,
}

impl Held {
    /// Holds nothing back unless `hold`.
    fn new(out: Arc<JsonlWriter>, hold: bool) -> Self {
        Self {
            out,
            waiting: Arc::new(Mutex::new(hold.then(Vec::new))),
        }
    }

    fn lock(&self) -> std::sync::MutexGuard<'_, Option<Vec<AgentEvent>>> {
        self.waiting
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
    }

    fn write(&self, event: AgentEvent) {
        match &mut *self.lock() {
            Some(waiting) => waiting.push(event),
            None => self.out.write(&event),
        }
    }

    fn release(&self) {
        for event in self.lock().take().unwrap_or_default() {
            self.out.write(&event);
        }
    }

    /// Reports what was found when `agent` was opened, whose session is not the one that runs.
    fn release_for(&self, agent: &mut Agent) {
        for event in self.lock().take().unwrap_or_default() {
            self.out.write(&match event {
                AgentEvent::Recovery {
                    turn,
                    action,
                    message,
                } => AgentEvent::Recovery {
                    turn,
                    action,
                    message: format!("session {}: {message}", agent.meta().session_id),
                },
                other => other,
            });
        }
        agent.confirm_edits_set_aside();
    }

    fn delivered(&self) -> bool {
        self.lock().is_none() && self.out.delivered(CONFIRM_LIMIT)
    }

    fn observe(this: Option<&Self>, builder: AgentBuilder, api_host: String) -> AgentBuilder {
        let builder = builder.on_context_skipped(|skipped| say(&format!("warning: {skipped}")));
        let Some(this) = this else {
            return builder
                .print_edits_set_aside()
                .on_stream(move |e| warn_network_wait(&e, &api_host));
        };
        let (events, confirm) = (this.clone(), this.clone());
        builder
            .on_event(move |e| events.write(e))
            .confirm_events(move || confirm.delivered())
    }
}

/// A session ready to run headless.
struct Headless {
    agent: Agent,
    held: Option<Held>,
    /// It continues a session whose cache has expired, for this reason.
    switched: Option<String>,
    /// That session, until its events are out.
    source: Option<(Agent, Held)>,
}

/// Creates, opens, or forks the session the flags select, or continues it in a fresh one.
fn build_agent(cli: &Cli, home: &Path, events: &Events) -> Result<Headless, String> {
    let root = home.join("sessions");
    let target = match &cli.session {
        Some(dir) => Target::Dir(dir.clone()),
        None => resolve_start(&cli.start(), &root, || {
            Config::load(home, None, false)
                .map(|l| l.config.workdir)
                .map_err(|e| e.to_string())
        })?,
    };
    // A fork was asked for with its whole history. Without a flag nothing is checked.
    let policy = match &target {
        Target::Dir(_) => cli.cold_policy(),
        Target::New | Target::Fork { .. } => None,
    };
    let mut forked = None;
    let (mut builder, host) = match target {
        Target::New => {
            let cfg = load_headless_config(cli, home, None)?;
            let host = api_host(&cfg);
            (Agent::create(root, cfg), host)
        }
        Target::Dir(dir) => {
            let cfg = if cli.session.is_some() {
                load_headless_config(cli, home, Some(&dir))?
            } else {
                load_resumed_config(cli, home, &dir)?
            };
            let host = api_host(&cfg);
            (Agent::open(dir).config(cfg), host)
        }
        Target::Fork { dir: parent, .. } => {
            let (child, cfg) =
                Session::fork_and_load(&parent, &root, |dir| load_resumed_config(cli, home, dir))?;
            forked = Some(child.dir.clone());
            let host = api_host(&cfg);
            (Agent::open(child.dir).config(cfg), host)
        }
    };
    builder = builder.barehand_home(home).user_home(default_user_home());
    if let Some(p) = &cli.prompt {
        builder = builder.task(p.clone());
    }
    let held = events.clone().map(|w| Held::new(w, policy.is_some()));
    builder = Held::observe(held.as_ref(), builder, host.clone());
    if let Some(change) = cli.prompt_override() {
        builder = builder.prompt_override(change);
    }
    let mut agent = builder.build().map_err(|e| {
        // A bad setup: a missing API key, say.
        if let Some(dir) = forked {
            Session::discard_fork(&dir);
        }
        e.to_string()
    })?;
    if let Some(policy) = policy {
        if matches!(policy, ColdPolicy::Auto | ColdPolicy::Fail) {
            // The cache could expire while the request waits for them.
            load_roots();
        }
        let fresh_held = events.clone().map(|w| Held::new(w, true));
        let fresh = agent.continue_if_cold(policy, |b| {
            let task = cli.prompt.clone().unwrap_or_default();
            Held::observe(fresh_held.as_ref(), b, host).task(task)
        });
        match fresh {
            Ok(Some((fresh, decision))) => {
                return Ok(Headless {
                    agent: fresh,
                    held: fresh_held,
                    switched: Some(decision.report()),
                    source: held.map(|held| (agent, held)),
                });
            }
            Ok(None) => {}
            Err(e) => {
                // No later run would find what opening it has repaired.
                if let Some(held) = held {
                    held.release_for(&mut agent);
                }
                return Err(e.to_string());
            }
        }
    }
    Ok(Headless {
        agent,
        held,
        switched: None,
        source: None,
    })
}

/// Reads the whole task from `input` for `-p -`. The text is kept verbatim, like `task.md`.
fn read_prompt(mut input: impl Read) -> Result<String, String> {
    let mut text = String::new();
    input
        .read_to_string(&mut text)
        .map_err(|e| format!("cannot read the prompt from stdin: {e}"))?;
    if text.trim().is_empty() {
        return Err(
            "the prompt on stdin is empty; usage: barehand -p - reads the task from stdin".into(),
        );
    }
    Ok(text)
}

/// The `--json` event stream on stdout.
type Events = Option<Arc<JsonlWriter>>;

/// How long the agent waits for an event that must not get lost to reach stdout. If it takes
/// longer, the next run reports it again.
const CONFIRM_LIMIT: Duration = Duration::from_secs(1);

/// How long a cancelled run waits for a reader that takes no more output.
const INTERRUPTED_STALL: Duration = Duration::from_secs(10);

/// How long the final output may wait for a stalled reader. One signal must be enough to end
/// the process, also when nobody reads, and also when it arrived too late to change `status`.
fn stall_limit(status: SessionStatus, cancelled: bool) -> Option<Duration> {
    (cancelled || status == SessionStatus::Interrupted).then_some(INTERRUPTED_STALL)
}

/// How often a run that waits for its reader looks whether it was cancelled meanwhile.
const CANCEL_POLL: Duration = Duration::from_millis(500);

/// Waits until stdout has taken everything, or has taken nothing for the time `limit` gives.
/// `limit` is asked again while the reader stalls: the agent's watcher may act on a signal
/// only after the first look. Returns whether everything was written.
fn drain_events(w: &JsonlWriter, limit: impl Fn() -> Option<Duration>) -> bool {
    loop {
        if let Some(stall) = limit() {
            return w.drain(Some(stall));
        }
        if w.drain(Some(CANCEL_POLL)) {
            return true;
        }
    }
}

/// Writes the last event of a `--json` run and waits until stdout has taken everything.
fn emit_end(
    events: &Events,
    agent: Option<&Agent>,
    status: SessionStatus,
    summary: &str,
    exit_code: i32,
) {
    if let Some(w) = events {
        w.write(&AgentEvent::session_end(agent, status, summary, exit_code));
        drain_events(w, || {
            let cancelled = agent.is_some_and(|a| a.cancel_token().is_cancelled());
            stall_limit(status, cancelled)
        });
    }
}

/// Reports a failure outside the agent loop and returns the exit code.
fn fail_headless(events: &Events, agent: Option<&Agent>, message: &str) -> i32 {
    say(message);
    if let Some(w) = events {
        w.write(&AgentEvent::Error {
            turn: agent.map_or(0, |a| a.meta().turn),
            message: message.to_string(),
        });
    }
    emit_end(events, agent, SessionStatus::Error, message, 1);
    1
}

/// Runs a headless session and returns the process exit code.
fn run_headless(cli: &Cli, events: &Events) -> i32 {
    let home = barehand_home();
    let Headless {
        mut agent,
        held,
        switched,
        source,
    } = match build_agent(cli, &home, events) {
        Ok(built) => built,
        Err(e) => return fail_headless(events, None, &e),
    };
    say(&format!("session {}", agent.session().dir.display()));
    if let Some(report) = switched {
        let _ = writeln!(std::io::stderr(), "{report}");
    }
    let rt = match tokio::runtime::Builder::new_multi_thread()
        .enable_all()
        .build()
    {
        Ok(rt) => rt,
        Err(e) => return fail_headless(events, Some(&agent), &format!("runtime error: {e}")),
    };
    // Before `session_start`, whose reader may send a signal right away.
    let handlers = {
        let _runtime = rt.enter();
        LateSignals::watch(|| agent.handle_signals())
    };
    let late = match handlers {
        Ok(((), late)) => late,
        Err(e) => {
            exit_on_signals();
            return fail_headless(events, Some(&agent), &e.to_string());
        }
    };
    // Commands come after the first model call, so they rarely have to wait for it. Not before the
    // handlers are there: a signal would end this process, but not the shell.
    agent.preload_shell();
    if let Some(w) = events {
        w.write(&AgentEvent::session_start(&agent));
    }
    if let Some(held) = held {
        held.release();
        agent.confirm_edits_set_aside();
    }
    if let Some((mut old, held)) = source {
        held.release_for(&mut old);
    }
    let result = rt.block_on(agent.run_headless());
    // Takes over from the agent's signal watcher, which is still running.
    if agent.caught_signal() == Some(InterruptSignal::Hup) {
        // After a slow cleanup, the watcher would end the process on the next signal.
        agent.stop_handling_signals();
        late.exit_on_signals_after_hangup();
    } else {
        exit_on_signals();
        // `run_headless` returned with every earlier signal recorded. One that came after that,
        // but before these handlers, still counts for the exit code. If it is a `SIGHUP`, a
        // second one ends the process at once, like any signal after the run.
        rt.block_on(agent.settle_signals());
    }
    match result {
        Ok(outcome) => {
            say(&barehand::journal::status_name(outcome.status));
            if let Some(e) = &outcome.result_error {
                say(&format!("warning: could not write log/result.md: {e}"));
            }
            if outcome.status != SessionStatus::Done {
                say(&outcome.summary);
            } else if !cli.json {
                // Not `println!`, for the same reason as in `say`.
                let _ = writeln!(std::io::stdout(), "{}", outcome.summary);
            }
            // Not `outcome.exit_code`, which does not know such a late signal.
            let exit_code = outcome.status.headless_exit_code(agent.caught_signal());
            emit_end(
                events,
                Some(&agent),
                outcome.status,
                &outcome.summary,
                exit_code,
            );
            exit_code
        }
        Err(e) => fail_headless(events, Some(&agent), &e.to_string()),
    }
}

#[cfg(unix)]
static SAVED_TERMIOS: std::sync::OnceLock<libc::termios> = std::sync::OnceLock::new();

#[cfg(unix)]
/// Restores the terminal and re-raises the signal with its default action.
extern "C" fn restore_and_die(sig: libc::c_int) {
    if let Some(t) = SAVED_TERMIOS.get() {
        // SAFETY: tcsetattr, signal, and raise are async-signal-safe.
        unsafe { libc::tcsetattr(0, libc::TCSANOW, t) };
    }
    // SAFETY: as above.
    unsafe {
        libc::signal(sig, libc::SIG_DFL);
        libc::raise(sig);
    }
}

#[cfg(unix)]
/// Reads one line from stdin. On a terminal echo is turned off, and restored afterwards or
/// when `SIGINT` or `SIGTERM` ends the read. Fails when echo cannot be turned off.
fn read_secret_line() -> std::io::Result<String> {
    // SAFETY: termios calls on fd 0 with a zeroed, then kernel-filled, struct.
    let is_tty = unsafe { libc::isatty(0) == 1 };
    let mut old: Option<libc::termios> = None;
    if is_tty {
        let mut t: libc::termios = unsafe { std::mem::zeroed() };
        // SAFETY: `t` is a valid termios.
        if unsafe { libc::tcgetattr(0, &mut t) } != 0 {
            return Err(std::io::Error::last_os_error());
        }
        let _ = SAVED_TERMIOS.set(t);
        let mut quiet = t;
        quiet.c_lflag &= !libc::ECHO;
        // SAFETY: handlers are installed before echo goes off.
        unsafe {
            libc::signal(
                libc::SIGINT,
                restore_and_die as *const () as libc::sighandler_t,
            );
            libc::signal(
                libc::SIGTERM,
                restore_and_die as *const () as libc::sighandler_t,
            );
        }
        // SAFETY: `quiet` is a valid termios.
        if unsafe { libc::tcsetattr(0, libc::TCSANOW, &quiet) } != 0 {
            let err = std::io::Error::last_os_error();
            // SAFETY: back to the defaults.
            unsafe {
                libc::signal(libc::SIGINT, libc::SIG_DFL);
                libc::signal(libc::SIGTERM, libc::SIG_DFL);
            }
            return Err(err);
        }
        old = Some(t);
    }
    let mut line = String::new();
    let res = std::io::stdin().read_line(&mut line);
    if let Some(t) = old {
        // SAFETY: restores the settings read above and the default signal actions.
        unsafe {
            libc::tcsetattr(0, libc::TCSANOW, &t);
            libc::signal(libc::SIGINT, libc::SIG_DFL);
            libc::signal(libc::SIGTERM, libc::SIG_DFL);
        }
        eprintln!();
    }
    res.map(|_| line)
}

/// Non-Unix fallback: echo cannot be turned off here, so refuse a terminal and read piped
/// input only.
#[cfg(not(unix))]
fn read_secret_line() -> std::io::Result<String> {
    use std::io::IsTerminal;
    if std::io::stdin().is_terminal() {
        return Err(std::io::Error::other(
            "cannot turn off echo on this platform; pipe the key on stdin",
        ));
    }
    let mut line = String::new();
    std::io::stdin().read_line(&mut line).map(|_| line)
}

fn login(service: &str) -> i32 {
    eprintln!("API key for {service}:");
    store_secret("key", read_secret_line(), |home, key| {
        barehand::auth::save_api_key(home, service, key.trim())
    })
}

/// Stores the value of the variable `name` for the MCP servers.
fn set_secret(name: &str) -> i32 {
    if !mcp::is_variable_name(name) {
        // Not echoed: it may be the value.
        eprintln!("barehand: that is not the name of a variable (letters, digits, and _)");
        return 1;
    }
    eprintln!("Value of {name}:");
    // A value from a pipe can have several lines, as a private key does.
    let value = match std::io::stdin().is_terminal() {
        true => read_secret_line(),
        false => std::io::read_to_string(std::io::stdin()),
    };
    store_secret("value", value, |home, value| {
        // The end of the line is not a part of it, but a space can be.
        let value = value.strip_suffix('\n').unwrap_or(value);
        let value = value.strip_suffix('\r').unwrap_or(value);
        barehand::auth::save_mcp_secret(home, name, value)
    })
}

/// Stores the secret `read`, which messages call `what`, in `auth.json` with `save`.
fn store_secret(
    what: &str,
    read: std::io::Result<String>,
    save: impl FnOnce(&Path, &str) -> Result<PathBuf, barehand::auth::AuthError>,
) -> i32 {
    let secret = match read {
        Ok(s) if !s.trim().is_empty() => s,
        Err(e) => {
            eprintln!("barehand: cannot read the {what}: {e}");
            return 1;
        }
        Ok(_) => {
            eprintln!("barehand: no {what} read from stdin");
            return 1;
        }
    };
    match save(&barehand_home(), &secret) {
        Ok(path) => {
            eprintln!("barehand: saved to {}", path.display());
            0
        }
        Err(e) => {
            eprintln!("barehand: {e}");
            1
        }
    }
}

/// Runs the interactive loop (`barehand`, `-c`, `--resume <prefix> [--fork]`), or with
/// `--rpc` the same session driven over stdin and stdout.
fn run_interactive(cli: Cli) -> i32 {
    let run = if cli.rpc {
        barehand::rpc::run
    } else {
        barehand::cli::run
    };
    let home = barehand_home();
    let start = cli.start();
    let new_session = matches!(start, Start::New);
    let load_home = home.clone();
    // Expanded once, so that a preset edited meanwhile does not change what the flags mean.
    let expanded = OnceLock::new();
    // The configuration is loaded more than once for a session.
    let headers_warned = Cell::new(false);
    let key_env_warned = Cell::new(false);
    run(barehand::cli::Options {
        home,
        start,
        prompt_override: cli.prompt_override(),
        initial_prompt: cli.initial_prompt.clone(),
        cold: cli.cold_policy().unwrap_or_else(|| cli.default_policy()),
        load_config: Box::new(move |dir, first_provider, running| {
            let loaded = Config::load(&load_home, dir, true).map_err(|e| e.to_string())?;
            for w in &loaded.warnings {
                warn(w);
            }
            let cli = match expanded.get() {
                Some(cli) => cli,
                None => {
                    let flags = cli.expand_preset(&loaded.config)?;
                    expanded.get_or_init(|| flags)
                }
            };
            let mut flags = Cow::Borrowed(cli);
            // Later sessions, and forks of one whose provider was switched, can use another
            // provider than the flags were written for. It must not get their key or address.
            let named = cli.provider.as_deref().filter(|_| dir.is_none());
            let provider = match named {
                Some(name) => parse_enum("provider", name)?,
                None => running.unwrap_or(loaded.config.provider),
            };
            if first_provider.is_some_and(|first| first != provider) {
                flags = Cow::Owned(cli.for_another_provider(&loaded.confirmed_headers));
            }
            flags.check_preset_fits(&loaded.config, dir)?;
            if let Some(w) = switched_flags_warning(&loaded, &flags) {
                warn(&w);
            }
            // The first look at the configuration for `-c` only asks for the working directory.
            let looking = dir.is_none() && first_provider.is_none() && !new_session;
            if !looking
                && let Some(w) = preset_headers_warning(&loaded.config, &flags)
                && !headers_warned.replace(true)
            {
                warn(&w);
            }
            if !looking
                && let Some(w) = key_env_warning(&loaded, &flags)
                && !key_env_warned.replace(true)
            {
                warn(&w);
            }
            apply_overrides(loaded, &flags)
        }),
    })
}

fn main() {
    let mut args = std::env::args().skip(1);
    match args.next().as_deref() {
        Some(TLS_CHECK_ARG) => {
            let url = args.next().unwrap_or_else(|| TLS_CHECK_DEFAULT_URL.into());
            std::process::exit(tls_check(&url));
        }
        Some(mcp::WATCH_ARG) => std::process::exit(mcp::watch()),
        _ => {}
    }
    // Usage errors exit 1; exit code 2 is reserved for bounded stops.
    let mut cli = match Cli::try_parse() {
        Ok(cli) => cli,
        Err(e) => {
            let _ = e.print();
            std::process::exit(if e.use_stderr() { 1 } else { 0 });
        }
    };
    if let Some(e) = cli.usage_error() {
        say(e);
        std::process::exit(1);
    }
    match &cli.command {
        Some(Cmd::Login { service }) => std::process::exit(login(service)),
        Some(Cmd::Docs { name }) => std::process::exit(docs::run(name.as_deref())),
        Some(Cmd::Trust {
            dir,
            decline,
            remove,
        }) => {
            let change = match (decline, remove) {
                (true, _) => TrustChange::Decline,
                (_, true) => TrustChange::Remove,
                _ => TrustChange::Trust,
            };
            let dir = dir.as_deref().unwrap_or(Path::new("."));
            std::process::exit(change_trust(&barehand_home(), dir, change));
        }
        Some(Cmd::BugReport { session }) => {
            std::process::exit(bug_report::run(&barehand_home(), session.as_deref()))
        }
        Some(Cmd::Transcript(TranscriptCmd::Digest { session, from })) => {
            std::process::exit(barehand::cli::print_digest(
                &barehand_home(),
                session,
                *from,
            ));
        }
        Some(Cmd::Cache(CacheCmd::Points { session })) => {
            std::process::exit(barehand::cli::print_cache_points(
                &barehand_home(),
                session.as_deref(),
            ));
        }
        Some(Cmd::Trace(TraceCmd::Body { session, n })) => {
            std::process::exit(barehand::cli::print_trace_body(
                &barehand_home(),
                session,
                *n,
            ));
        }
        Some(Cmd::Skill(SkillCmd::List { names })) => {
            std::process::exit(barehand::cli::print_skills(&barehand_home(), names))
        }
        Some(Cmd::Skill(SkillCmd::Install {
            project,
            dir,
            force,
        })) => std::process::exit(skill::install(*project, dir.clone(), *force)),
        Some(Cmd::Mcp(McpCmd::Tools { server, tool })) => {
            std::process::exit(mcp::tools(&barehand_home(), server, tool.as_deref()))
        }
        Some(Cmd::Mcp(McpCmd::Call { server, tool, json })) => {
            std::process::exit(mcp::call(&barehand_home(), server, tool, json.as_deref()))
        }
        Some(Cmd::Mcp(McpCmd::SetSecret { name })) => std::process::exit(set_secret(name)),
        None => {}
    }
    if cli.rpc && std::io::stdin().is_terminal() {
        say("--rpc reads commands from another program, but stdin is a terminal");
        std::process::exit(1);
    }
    // The slowest part of the start on macOS. The first request waits for it, not the prompt.
    preload_roots();
    if cli.prompt.is_none() && cli.session.is_none() {
        std::process::exit(run_interactive(cli));
    }
    let events: Events = cli
        .json
        .then(|| Arc::new(JsonlWriter::new(std::io::stdout())));
    // Before any session is created, so a bad prompt leaves nothing behind.
    if cli.prompt.as_deref() == Some(STDIN_PROMPT) {
        let stdin = std::io::stdin();
        if stdin.is_terminal() {
            say("reading the prompt from stdin; end it with EOF (Ctrl-D on Unix)");
        }
        match read_prompt(stdin.lock()) {
            Ok(text) => cli.prompt = Some(text),
            Err(e) => std::process::exit(fail_headless(&events, None, &e)),
        }
    }
    // Likewise a blank `-p`, which would otherwise mark the resumed session as failed.
    if cli.prompt.as_deref().is_some_and(|p| p.trim().is_empty()) {
        std::process::exit(fail_headless(&events, None, "the prompt is empty"));
    }
    std::process::exit(run_headless(&cli, &events));
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn another_provider_does_not_get_the_google_sign_in() {
        let auth_with = |args: &[&str]| {
            // The key is not used with it.
            let google = json!({"provider": "anthropic", "auth": GOOGLE_ADC,
                                "api_key_env": "ANTHROPIC_API_KEY"});
            let loaded = Config::load_from_json(Some(&google.to_string()), None, true).unwrap();
            let cli = Cli::try_parse_from([&["barehand"], args].concat()).unwrap();
            let cfg = apply_overrides(loaded, &cli).unwrap();
            let key = cfg.effective_api_key_env().to_string();
            (cfg.auth, key)
        };
        let with = |auth: &str, key: &str| (auth.to_string(), key.to_string());
        let chat = ["--provider", "openai-chat"];
        assert_eq!(auth_with(&chat), with("api_key", "OPENAI_API_KEY"));
        let named = [&chat[..], &["--api-key-env", "MY_KEY"]].concat();
        assert_eq!(auth_with(&named), with("api_key", "MY_KEY"));
        for args in [["--provider", "anthropic"], ["--model", "claude-opus-5-6"]] {
            assert_eq!(auth_with(&args), with(GOOGLE_ADC, "ANTHROPIC_API_KEY"));
        }
    }

    /// The key variable in use after `args` are applied to `config`, and the warning about it.
    fn key_env_with(config: Value, args: &[&str]) -> (String, Option<String>) {
        container_key_env_with(&config, &json!({}), args)
    }

    /// [`key_env_with`] for a container whose own file is `session`.
    fn container_key_env_with(
        user: &Value,
        session: &Value,
        args: &[&str],
    ) -> (String, Option<String>) {
        let (user, session) = (user.to_string(), session.to_string());
        loaded_key_env_with(
            Config::load_from_json(Some(&user), Some(&session), true).unwrap(),
            args,
        )
    }

    fn loaded_key_env_with(loaded: LoadedConfig, args: &[&str]) -> (String, Option<String>) {
        let cli = Cli::try_parse_from([&["barehand"], args].concat()).unwrap();
        let cli = cli.expand_preset(&loaded.config).unwrap();
        let warning = key_env_warning(&loaded, &cli);
        let cfg = apply_overrides(loaded, &cli).unwrap();
        (cfg.effective_api_key_env().to_string(), warning)
    }

    const CHAT: [&str; 2] = ["--provider", "openai-chat"];
    const GATEWAY: &str = "https://gateway.example.com";

    #[test]
    fn another_provider_does_not_get_the_configured_key() {
        let anthropic = json!({"provider": "anthropic", "api_key_env": "ANTHROPIC_API_KEY"});
        let mut gateway = anthropic.clone();
        gateway["api_base"] = GATEWAY.into();
        let elsewhere = [&CHAT[..], &["--api-base", "https://other.example.com"]].concat();
        // The sign-in used neither the key nor the address.
        let mut google = gateway.clone();
        google["auth"] = GOOGLE_ADC.into();
        let google_alone = json!({"auth": GOOGLE_ADC, "api_key_env": "MY_KEY"});
        for (config, args) in [
            (anthropic, &CHAT[..]),
            (gateway, &elsewhere),
            (google, &CHAT),
            (google_alone, &CHAT),
        ] {
            let (var, warning) = key_env_with(config.clone(), args);
            assert_eq!(var, "OPENAI_API_KEY", "{config} {args:?}");
            // The default, if the configuration names none.
            let old = config["provider"].as_str().unwrap_or("openai-responses");
            let expected = format!(
                "--provider openai-chat replaces the configured provider {old} and uses \
                 OPENAI_API_KEY instead of the configured api_key_env; pass --api-key-env to \
                 choose another variable"
            );
            assert_eq!(warning, Some(expected), "{config} {args:?}");
        }
        // A key pasted in place of the name is not shown.
        let pasted = json!({"api_key_env": "sk-SECRET"});
        let (var, warning) = key_env_with(pasted, &["--provider", "anthropic"]);
        assert_eq!(var, "ANTHROPIC_API_KEY");
        let warning = warning.unwrap();
        assert!(warning.contains("ANTHROPIC_API_KEY"), "{warning}");
        assert!(!warning.contains("SECRET"), "{warning}");
    }

    #[test]
    fn the_configured_key_stays_where_it_is_not_for_another_company() {
        let anthropic = json!({"provider": "anthropic", "api_key_env": "MY_KEY"});
        let openai = json!({"provider": "openai-responses", "api_key_env": "MY_KEY"});
        let mut gateway = anthropic.clone();
        gateway["api_base"] = GATEWAY.into();
        let named = [&CHAT[..], &["--api-key-env", "NAMED_KEY"]].concat();
        let elsewhere = ["--api-base", "https://other.example.com"];
        let slash = format!("{GATEWAY}/");
        let repeated = [&CHAT[..], &["--api-base", &slash]].concat();
        for (config, args, expected) in [
            (&anthropic, &named[..], "NAMED_KEY"),
            (&openai, &CHAT, "MY_KEY"),
            (&gateway, &CHAT, "MY_KEY"),
            (&gateway, &repeated, "MY_KEY"),
            // The provider is the configured one, named or not.
            (&anthropic, &["--provider", "anthropic"], "MY_KEY"),
            (&gateway, &elsewhere, "MY_KEY"),
        ] {
            let with = key_env_with(config.clone(), args);
            assert_eq!(with, (expected.to_string(), None), "{config} {args:?}");
        }
    }

    #[test]
    fn the_flags_know_whom_the_users_key_is_for_in_a_container_for_another_provider() {
        let anthropic = json!({"provider": "anthropic", "api_key_env": "MY_KEY"});
        let openai = json!({"provider": "openai-responses", "api_key_env": "MY_KEY"});
        let mut gateway = anthropic.clone();
        gateway["api_base"] = GATEWAY.into();
        let mut google = anthropic.clone();
        google["auth"] = GOOGLE_ADC.into();
        let google_alone = json!({"auth": GOOGLE_ADC, "api_key_env": "MY_KEY"});
        let mut no_auth = gateway.clone();
        no_auth["auth"] = "none".into();
        let chat = json!({"provider": "openai-chat"});
        let claude = json!({"provider": "anthropic"});
        let chat_with_key = json!({"provider": "openai-chat", "auth": "api_key"});
        let claude_with_key = json!({"provider": "anthropic", "auth": "api_key"});
        let vertex = json!({"provider": "anthropic", "auth": GOOGLE_ADC});
        let elsewhere = json!({"provider": "openai-chat", "api_base": "https://other.example.com"});
        let with_key = json!({"provider": "openai-chat", "api_key_env": "BOX_KEY"});
        let no_key = json!({"provider": "openai-chat", "api_key_env": null});
        let to_claude = ["--provider", "anthropic"];
        let to_gateway = ["--api-base", GATEWAY];
        for (user, session, args, expected) in [
            // The user's key is not for the container's provider, but for the one of the flag.
            (&anthropic, &chat, &CHAT[..], "OPENAI_API_KEY"),
            (
                &anthropic,
                &chat,
                &["--provider", "openai-responses"],
                "OPENAI_API_KEY",
            ),
            (&anthropic, &chat, &to_claude, "MY_KEY"),
            (&openai, &claude, &to_claude, "ANTHROPIC_API_KEY"),
            (&openai, &claude, &CHAT, "MY_KEY"),
            (&openai, &vertex, &CHAT, "MY_KEY"),
            // It is for either.
            (&openai, &chat, &CHAT, "MY_KEY"),
            // The sign-in did not use it.
            (
                &google,
                &json!({"provider": "openai-chat", "auth": "api_key"}),
                &[],
                "OPENAI_API_KEY",
            ),
            // It is for Claude if its file says so, not if that names no provider.
            (&google, &chat_with_key, &to_claude, "MY_KEY"),
            (&google_alone, &claude_with_key, &[], "ANTHROPIC_API_KEY"),
            (
                &google_alone,
                &chat_with_key,
                &to_claude,
                "ANTHROPIC_API_KEY",
            ),
            // It never went to that address.
            (&no_auth, &chat_with_key, &[], "OPENAI_API_KEY"),
            (&no_auth, &chat_with_key, &CHAT, "OPENAI_API_KEY"),
            (&no_auth, &chat_with_key, &to_claude, "MY_KEY"),
            // But the container uses it, at an address that stays.
            (&no_auth, &json!({"auth": "api_key"}), &CHAT, "MY_KEY"),
            (
                &google,
                &json!({"auth": "api_key", "api_base": GATEWAY}),
                &CHAT,
                "MY_KEY",
            ),
            // The address decides.
            (&gateway, &chat, &CHAT, "MY_KEY"),
            (&gateway, &elsewhere, &CHAT, "OPENAI_API_KEY"),
            (&gateway, &elsewhere, &to_gateway, "MY_KEY"),
            // Also the container's own one, if the user's key goes there without the flag.
            (&openai, &elsewhere, &to_claude, "MY_KEY"),
            // The container's own is for its provider, and `null` is one.
            (&anthropic, &with_key, &CHAT, "BOX_KEY"),
            (&anthropic, &no_key, &to_claude, "ANTHROPIC_API_KEY"),
            // Without a provider in the container's file, that of the user's file counts.
            (&anthropic, &json!({"api_base": GATEWAY}), &CHAT, "MY_KEY"),
            (
                &anthropic,
                &chat,
                &["--api-key-env", "NAMED_KEY"],
                "NAMED_KEY",
            ),
        ] {
            let with = container_key_env_with(user, session, args);
            let expected = (expected.to_string(), None);
            assert_eq!(with, expected, "{user} {session} {args:?}");
        }

        // What the container could use, and the flags take away. It is the address that does:
        // the container's provider needs the same key as the one of the flag.
        let away = ["--api-base", "https://other.example.com"];
        let chat_away = [&CHAT[..], &away].concat();
        let responses_away = [&["--provider", "openai-responses"][..], &away].concat();
        let mut preset = gateway.clone();
        preset["presets"] = json!({"gpt": {"provider": "openai-chat", "model": "gpt-5.4"}});
        let preset_away = [&["--model", "gpt"][..], &away].concat();
        for (user, args) in [
            (&gateway, &away[..]),
            (&gateway, &chat_away),
            (&gateway, &responses_away),
            (&preset, &preset_away),
        ] {
            let with = container_key_env_with(user, &chat, args);
            let expected = address_warning("OPENAI_API_KEY", "anthropic");
            assert_eq!(with, expected, "{user} {args:?}");
        }
        // The container's own key replaces the user's, but is not for the provider of the flag.
        let (var, warning) = container_key_env_with(&anthropic, &with_key, &to_claude);
        assert_eq!(var, "ANTHROPIC_API_KEY");
        let expected = "--provider anthropic replaces the configured provider openai-chat";
        assert!(warning.unwrap().starts_with(expected));
    }

    /// The key variable in use if `--api-base` drops the one configured for `old`, and the warning.
    fn address_warning(var: &str, old: &str) -> (String, Option<String>) {
        let warning = format!(
            "with --api-base, {var} is used instead of the api_key_env configured for the \
             provider {old}; pass --api-key-env to choose another variable"
        );
        (var.to_string(), Some(warning))
    }

    #[test]
    fn another_address_does_not_get_the_key_of_the_provider_before_a_switch() {
        let root = tempfile::tempdir().unwrap();
        let (home, dir) = (root.path().join("home"), root.path().join("session"));
        std::fs::create_dir_all(dir.join(".state")).unwrap();
        // As `Agent::switch_api` leaves it: no address is configured, and no settings recorded.
        let config = json!({"provider": "openai-chat", "api_key_env": "BOX_KEY"}).to_string();
        std::fs::write(dir.join("config.json"), config).unwrap();
        let meta = json!({"transcript_format": "anthropic"}).to_string();
        std::fs::write(dir.join(".state/meta.json"), meta).unwrap();
        let with = |args: &[&str]| {
            loaded_key_env_with(Config::load(&home, Some(&dir), true).unwrap(), args)
        };
        assert_eq!(with(&[]), ("BOX_KEY".to_string(), None));
        let expected = address_warning("ANTHROPIC_API_KEY", "openai-chat");
        assert_eq!(with(&["--api-base", GATEWAY]), expected);
    }

    #[test]
    fn a_dropped_key_variable_is_only_worth_a_warning_if_the_key_changes() {
        let named = |var: &str| json!({"provider": "anthropic", "api_key_env": var});
        let mut no_key = named("MY_KEY");
        no_key["auth"] = "none".into();
        let not_configured = json!({"provider": "anthropic"});
        for config in [named("OPENAI_API_KEY"), no_key, not_configured] {
            let with = key_env_with(config.clone(), &CHAT);
            assert_eq!(with, ("OPENAI_API_KEY".to_string(), None), "{config}");
        }
        // Vertex AI, with the provider named only by the flag.
        let google = json!({"auth": GOOGLE_ADC, "api_key_env": "MY_KEY"});
        let (_, warning) = key_env_with(google, &["--provider", "anthropic"]);
        assert_eq!(warning, None);
        // Presets have rules of their own.
        let mut preset = named("MY_KEY");
        preset["presets"] = json!({"gpt": {"provider": "openai-chat", "model": "gpt-5.4"}});
        let with = key_env_with(preset, &["--model", "gpt"]);
        assert_eq!(with, ("OPENAI_API_KEY".to_string(), None));
    }

    #[test]
    fn a_prompt_may_start_with_a_hyphen_unless_it_is_a_flag() {
        let prompt =
            |args: &[&str]| Cli::try_parse_from([&["barehand"], args].concat()).map(|c| c.prompt);
        for text in [
            "- fix the bug",
            "-",
            "-x",
            "--jsonl",
            "--=x",
            "-cH",
            "-Hfoo",
        ] {
            assert_eq!(prompt(&["-p", text]).unwrap().as_deref(), Some(text));
        }
        assert_eq!(
            prompt(&["--prompt=- a list"]).unwrap().as_deref(),
            Some("- a list")
        );
        for flag in [
            "--json",
            "-c",
            "--continue",
            "--help",
            "-h",
            "--version",
            "-p",
            "--json=1",
            "--max-cost=1",
        ] {
            let err = prompt(&["-p", flag]).unwrap_err();
            assert!(err.use_stderr(), "{flag}");
            assert!(
                err.to_string().contains("is a barehand flag"),
                "{flag}: {err}"
            );
        }
        for args in [&["-p", "--"][..], &["--prompt=--json"]] {
            let err = prompt(args).unwrap_err();
            assert!(err.to_string().contains("not a prompt"), "{args:?}: {err}");
        }
    }

    #[test]
    fn only_a_run_nobody_cancelled_waits_forever() {
        use SessionStatus::{Done, Error, Interrupted};
        assert_eq!(stall_limit(Done, false), None);
        assert_eq!(stall_limit(Error, false), None);
        assert_eq!(stall_limit(Interrupted, false), Some(INTERRUPTED_STALL));
        // A signal during the final saves.
        assert_eq!(stall_limit(Done, true), Some(INTERRUPTED_STALL));
        assert_eq!(stall_limit(Error, true), Some(INTERRUPTED_STALL));
    }

    /// Takes nothing until the sender is dropped.
    struct Stuck(std::sync::mpsc::Receiver<()>);

    impl std::io::Write for Stuck {
        fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
            let _ = self.0.recv();
            Ok(buf.len())
        }
        fn flush(&mut self) -> std::io::Result<()> {
            Ok(())
        }
    }

    #[test]
    fn a_cancellation_during_the_final_wait_bounds_it() {
        let (gate, opened) = std::sync::mpsc::channel();
        let w = JsonlWriter::new(Stuck(opened));
        w.write(&AgentEvent::ResponseCompleted { turn: 1 });
        let looks = std::cell::Cell::new(0);
        let cancelled_late = || {
            looks.set(looks.get() + 1);
            (looks.get() > 1).then_some(Duration::from_millis(20))
        };
        assert!(!drain_events(&w, cancelled_late));
        assert_eq!(looks.get(), 2);

        // Without a cancellation it outlasts several looks and gets everything out.
        let looks = std::cell::Cell::new(0);
        let gate = std::cell::Cell::new(Some(gate));
        assert!(drain_events(&w, || {
            looks.set(looks.get() + 1);
            if looks.get() == 3 {
                gate.take();
            }
            None
        }));
    }
}
