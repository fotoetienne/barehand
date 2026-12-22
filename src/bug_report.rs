//! `barehand bug-report`: the environment block for an issue report.
//!
//! Every line is chosen field by field, never copied wholesale from a file, so API keys,
//! `auth.json`, extra headers, prompts, and transcripts cannot get in. A URL keeps only its
//! scheme, host, and port, and an error names its kind and position, never a value.

use std::fmt::Write as _;
use std::io::IsTerminal;
use std::path::Path;

use barehand::auth::AuthError;
use barehand::cli::{SessionEntry, find_by_prefix, latest_in};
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
            print!("{text}");
            0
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
    let named = session.map(|p| find_by_prefix(&root, p)).transpose()?;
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
    let mut term = terminal
        .vars
        .iter()
        .map(|(name, value)| format!("{name}={}", value.as_deref().unwrap_or("-")))
        .collect::<Vec<_>>();
    term.push(format!("stdin_tty={}", terminal.stdin_tty));
    term.push(format!("stdout_tty={}", terminal.stdout_tty));
    line(&mut out, "terminal", &term.join(" "));
    if let Some(s) = named {
        session_lines(&mut out, home, &s);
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
    let env = cfg.effective_api_key_env();
    // A key pasted where the variable's name belongs is not printed.
    let env = if is_env_name(env) {
        env
    } else {
        "not a variable name, hidden"
    };
    let _ = writeln!(out, "api_key: {key} (env {env})");
}

/// The API base reduced to scheme, host, and port, saying so when something was cut.
fn api_base(cfg: &Config) -> String {
    let url = cfg.effective_api_base();
    let shown = barehand::config::redact_url(url);
    if shown == url {
        shown
    } else {
        format!("{shown} (rest hidden)")
    }
}

fn is_env_name(name: &str) -> bool {
    let mut chars = name.chars();
    chars
        .next()
        .is_some_and(|c| c.is_ascii_alphabetic() || c == '_')
        && chars.all(|c| c.is_ascii_alphanumeric() || c == '_')
        && name.len() <= 64
}

/// A configuration error without its message, which may quote a value from the file.
fn config_error(e: &ConfigError) -> String {
    match e {
        ConfigError::Io(e) => format!("cannot read config.json ({})", e.kind()),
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

/// The named session: its configuration and the allowed fields of its meta.
fn session_lines(out: &mut String, home: &Path, s: &SessionEntry) {
    let _ = writeln!(out, "session: {}", summary(s));
    match Config::load(home, Some(&s.dir), false) {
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
    let meta = std::fs::read_to_string(s.dir.join(".state").join("meta.json"))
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
    let inflight = s.dir.join(".state").join("inflight.json").exists();
    let _ = writeln!(out, "session_inflight: {inflight}");
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_variable_names_are_printed() {
        assert!(is_env_name("ANTHROPIC_API_KEY"));
        assert!(is_env_name("_key1"));
        assert!(!is_env_name("sk-ant-abc123"));
        assert!(!is_env_name("1KEY"));
        assert!(!is_env_name(""));
        assert!(!is_env_name(&"K".repeat(65)));
    }
}
