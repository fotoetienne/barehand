//! `barehand bug-report`: the environment block for an issue report.
//!
//! Every line is chosen field by field, never copied wholesale from a file, so API keys,
//! `auth.json`, extra headers, prompts, and transcripts cannot get in. A URL keeps only its
//! scheme, host, and port, and an error names its kind and position, never a value.

use std::fmt::Write as _;
use std::io::{IsTerminal, Write as _};
use std::path::{Path, PathBuf};

use barehand::auth::AuthError;
use barehand::cli::{SessionEntry, latest_in, list_sessions};
use barehand::config::{Config, ConfigError};
use serde_json::Value;

/// Fields of a session's `.state/meta.json` that hold counters, flags, and names only.
/// Anything else (the finish summary, the prompt override, the cache key, paths) is left out.
const META_FIELDS: &[&str] = &[
    "session_id",
    "version",
    "status",
    "turn",
    "elapsed_s",
    "model_calls",
    "input_tokens",
    "cached_tokens",
    "cache_write_tokens",
    "output_tokens",
    "reasoning_tokens",
    "cost_usd",
    "cost_known",
    "prior_cost_usd",
    "usage_complete",
    "usage_pending",
    "last_context_tokens",
    "last_cache_ttl_s",
    "last_call_ts",
    "prefix_changed",
    "throttle_waits",
    "tool_calls",
    "bash_calls",
    "transcript_edits",
    "transcript_edit_pending",
    "crashes",
    "transcript_format",
];

/// The values of `auth` that are printed. It is free text, so another one could be a key.
const AUTH_MODES: &[&str] = &["api_key", "none"];

/// Prints the report on stdout. `session` is an id prefix whose meta is added.
pub fn run(home: &Path, session: Option<&str>) -> i32 {
    match report(home, session, &Terminal::detect()) {
        Ok(text) => {
            let mut out = std::io::stdout().lock();
            match out.write_all(text.as_bytes()).and_then(|()| out.flush()) {
                Ok(()) => 0,
                // The reader, such as `head`, has seen enough.
                Err(e) if e.kind() == std::io::ErrorKind::BrokenPipe => 0,
                Err(e) => {
                    eprintln!("barehand: cannot write to stdout: {e}");
                    1
                }
            }
        }
        Err(e) => {
            eprintln!("barehand: {e}");
            1
        }
    }
}

/// What is known about the terminal barehand runs in.
struct Terminal {
    vars: Vec<(&'static str, Option<String>)>,
    stdin_tty: bool,
    stdout_tty: bool,
}

impl Terminal {
    fn detect() -> Self {
        let vars = ["TERM", "TERM_PROGRAM", "TERM_PROGRAM_VERSION", "COLORTERM"]
            .into_iter()
            .map(|name| (name, std::env::var(name).ok().filter(|v| !v.is_empty())))
            .collect();
        Self {
            vars,
            stdin_tty: std::io::stdin().is_terminal(),
            stdout_tty: std::io::stdout().is_terminal(),
        }
    }
}

/// The report as a fenced block, or why the session `session` names cannot be found.
fn report(home: &Path, session: Option<&str>, terminal: &Terminal) -> Result<String, String> {
    let root = home.join("sessions");
    // Fails early on a bad prefix, before anything is printed.
    let named = session.map(|p| find_session_dir(&root, p)).transpose()?;
    let sessions = list_sessions(&root);
    let mut out = String::from("```\n");
    let line = |out: &mut String, key: &str, value: &dyn std::fmt::Display| {
        let _ = writeln!(out, "{key}: {value}");
    };
    line(&mut out, "barehand", &env!("BAREHAND_VERSION"));
    line(
        &mut out,
        "os",
        &format_args!("{} {}", std::env::consts::OS, std::env::consts::ARCH),
    );
    let source = if std::env::var_os("BAREHAND_HOME").is_some() {
        "$BAREHAND_HOME"
    } else {
        "default"
    };
    line(
        &mut out,
        "barehand_home",
        &format_args!("{} ({source})", home.display()),
    );
    let cfg = match Config::load(home, None, true) {
        Ok(loaded) => {
            config_lines(&mut out, home, &loaded.config);
            Some(loaded.config)
        }
        Err(e) => {
            line(
                &mut out,
                "config",
                &format_args!("error: {}", config_error(&e)),
            );
            None
        }
    };
    // Where `barehand -c` looks: the configured workdir, which is the current directory unless
    // config.json sets another one.
    match cfg
        .map(|c| c.workdir)
        .or_else(|| std::env::current_dir().ok())
    {
        Some(dir) => {
            line(&mut out, "workdir", &dir.display());
            match latest_in(&root, &dir) {
                Some(s) => line(&mut out, "latest_session", &summary(&s)),
                None => line(&mut out, "latest_session", &"none in this workdir"),
            }
        }
        None => line(&mut out, "workdir", &"unknown"),
    }
    // Sessions without a readable meta.json are not listed, so the latest one may be among them.
    let unreadable = session_dirs(&root).len().saturating_sub(sessions.len());
    if unreadable > 0 {
        line(
            &mut out,
            "unreadable_sessions",
            &format_args!("{unreadable} (meta.json missing or invalid; not searched)"),
        );
    }
    let mut term = terminal
        .vars
        .iter()
        .map(|(name, value)| format!("{name}={}", value.as_deref().unwrap_or("-")))
        .collect::<Vec<_>>();
    term.push(format!("stdin_tty={}", terminal.stdin_tty));
    term.push(format!("stdout_tty={}", terminal.stdout_tty));
    line(&mut out, "terminal", &term.join(" "));
    if let Some(dir) = named {
        session_lines(&mut out, home, &dir, &sessions);
    }
    out.push_str("```\n");
    Ok(out)
}

fn config_lines(out: &mut String, home: &Path, cfg: &Config) {
    let _ = writeln!(out, "provider: {}", cfg.provider.name());
    let _ = writeln!(out, "model: {}", cfg.request_model());
    let _ = writeln!(out, "api_base: {}", api_base(cfg));
    if cfg.auth == "none" {
        let _ = writeln!(out, "api_key: not used (auth: none)");
        return;
    }
    // The key is looked up only to say whether there is one.
    let key = match barehand::auth::resolve_api_key(cfg, home) {
        Ok(Some(_)) => "found".to_string(),
        Ok(None) => "not used".to_string(),
        Err(AuthError::MissingKey { .. }) => "missing".to_string(),
        Err(AuthError::Io(e)) => format!("auth.json unreadable ({})", e.kind()),
        Err(AuthError::Json(e)) => format!("auth.json invalid ({})", json_position(&e)),
    };
    let _ = writeln!(out, "api_key: {key} (env {})", key_env(cfg));
}

/// The name of the variable the key is read from, if it is safe to print. A key pasted where
/// the name belongs can look like a name, so a custom one is printed only if it is set.
fn key_env(cfg: &Config) -> &str {
    let env = cfg.effective_api_key_env();
    let set = std::env::var_os(env).is_some_and(|v| !v.is_empty());
    if env == cfg.provider.default_api_key_env() || set {
        env
    } else {
        "custom name, not set, hidden"
    }
}

/// The API base reduced to scheme, host, and port, saying so when something was cut.
fn api_base(cfg: &Config) -> String {
    let url = cfg.effective_api_base();
    if url == cfg.provider.default_api_base() {
        return url.to_string();
    }
    let shown = barehand::config::redact_url(url);
    if shown == url {
        shown
    } else {
        format!("{shown} (rest hidden)")
    }
}

/// A configuration error without its message, which may quote a value from the file.
fn config_error(e: &ConfigError) -> String {
    match e {
        // Also raised for a session's meta.json, which records its transcript format.
        ConfigError::Io(e) => format!("cannot read config.json or meta.json ({})", e.kind()),
        ConfigError::NotAnObject => "config.json is not a JSON object".into(),
        ConfigError::Json(e) => format!("config.json invalid ({})", json_position(e)),
        ConfigError::Validation(_) => {
            "invalid value in config.json; run barehand to see which".into()
        }
    }
}

/// What kind of JSON error `e` is, and where.
fn json_position(e: &serde_json::Error) -> String {
    let kind = match e.classify() {
        serde_json::error::Category::Io => "I/O error",
        serde_json::error::Category::Syntax => "syntax error",
        serde_json::error::Category::Data => "wrong type or value",
        serde_json::error::Category::Eof => "unexpected end",
    };
    format!("{kind} at line {} column {}", e.line(), e.column())
}

fn summary(s: &SessionEntry) -> String {
    let mut text = format!("{} ({}, turn {})", s.id, s.status, s.turn);
    if let Some(next) = &s.continued_in {
        let _ = write!(text, ", continued in {next}");
    }
    text
}

/// Every directory under `root`, which holds one per session, readable or not.
fn session_dirs(root: &Path) -> Vec<PathBuf> {
    let Ok(read) = std::fs::read_dir(root) else {
        return Vec::new();
    };
    read.flatten()
        .map(|e| e.path())
        .filter(|p| p.is_dir())
        .collect()
}

/// The one session directory whose name starts with `prefix`. Matches names rather than
/// listed sessions, so a session with a broken meta.json can still be reported.
fn find_session_dir(root: &Path, prefix: &str) -> Result<PathBuf, String> {
    // Every name starts with "", so an unset shell variable would select the only session.
    if prefix.trim().is_empty() {
        return Err("the session id prefix is empty".into());
    }
    let mut found: Vec<PathBuf> = session_dirs(root)
        .into_iter()
        .filter(|d| {
            d.file_name()
                .is_some_and(|n| n.to_string_lossy().starts_with(prefix))
        })
        .collect();
    match found.len() {
        0 => Err(format!("no session starts with {prefix:?}")),
        1 => Ok(found.remove(0)),
        n => Err(format!(
            "{n} sessions start with {prefix:?}; type more of the id"
        )),
    }
}

/// The session in `dir`: its configuration and the allowed fields of its meta.
fn session_lines(out: &mut String, home: &Path, dir: &Path, sessions: &[SessionEntry]) {
    let id = dir.file_name().unwrap_or_default().to_string_lossy();
    match sessions
        .iter()
        .find(|s| s.dir.file_name() == dir.file_name())
    {
        Some(s) => {
            let _ = writeln!(out, "session: {}", summary(s));
        }
        None => {
            let _ = writeln!(out, "session: {id} (meta.json missing or invalid)");
        }
    }
    match Config::load(home, Some(dir), false) {
        Ok(loaded) => {
            let cfg = loaded.config;
            let _ = writeln!(out, "session_provider: {}", cfg.provider.name());
            let _ = writeln!(out, "session_model: {}", cfg.request_model());
            let _ = writeln!(out, "session_api_base: {}", api_base(&cfg));
        }
        Err(e) => {
            let _ = writeln!(out, "session_config: error: {}", config_error(&e));
        }
    }
    let meta = std::fs::read_to_string(dir.join(".state").join("meta.json"))
        .map_err(|e| format!("unreadable ({})", e.kind()))
        .and_then(|raw| {
            serde_json::from_str::<Value>(&raw)
                .map_err(|e| format!("invalid ({})", json_position(&e)))
        });
    match meta {
        Ok(Value::Object(meta)) => {
            let mut kept: serde_json::Map<String, Value> = META_FIELDS
                .iter()
                .filter_map(|&k| Some((k.to_string(), meta.get(k)?.clone())))
                .collect();
            if let Some(auth) = meta.get("auth").and_then(Value::as_str) {
                let auth = if AUTH_MODES.contains(&auth) {
                    auth
                } else {
                    "hidden"
                };
                kept.insert("auth".into(), auth.into());
            }
            let _ = writeln!(out, "session_meta: {}", Value::Object(kept));
        }
        Ok(_) => {
            let _ = writeln!(out, "session_meta: error: not a JSON object");
        }
        Err(e) => {
            let _ = writeln!(out, "session_meta: error: {e}");
        }
    }
    let inflight = dir.join(".state").join("inflight.json").exists();
    let _ = writeln!(out, "session_inflight: {inflight}");
}
