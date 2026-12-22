//! `barehand bug-report`: the environment block for an issue report.
//!
//! Every line is chosen field by field, never copied wholesale from a file, so API keys,
//! `auth.json`, extra headers, prompts, and transcripts cannot get in. A URL loses its user
//! name, password, query, and fragment, which may carry credentials.

use std::fmt::Write as _;
use std::io::IsTerminal;
use std::path::Path;

use barehand::cli::{SessionEntry, find_by_prefix, latest_in};
use barehand::config::Config;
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
    "auth",
];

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
pub struct Terminal {
    pub vars: Vec<(&'static str, Option<String>)>,
    pub stdin_tty: bool,
    pub stdout_tty: bool,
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

pub fn report(home: &Path, session: Option<&str>, terminal: &Terminal) -> Result<String, String> {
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
            line(&mut out, "config", &format_args!("error: {e}"));
            None
        }
    };
    let cwd = cfg
        .map(|c| c.workdir)
        .or_else(|| std::env::current_dir().ok());
    match cwd.as_deref().and_then(|cwd| latest_in(&root, cwd)) {
        Some(s) => line(&mut out, "latest_session", &summary(&s)),
        None => line(&mut out, "latest_session", &"none in this directory"),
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
    let _ = writeln!(out, "api_base: {}", redact_url(cfg.effective_api_base()));
    if cfg.auth == "none" {
        let _ = writeln!(out, "api_key: not used (auth: none)");
        return;
    }
    // The key is looked up only to say whether there is one.
    let key = match barehand::auth::resolve_api_key(cfg, home) {
        Ok(Some(_)) => "found",
        Ok(None) => "not used",
        Err(_) => "missing",
    };
    let _ = writeln!(out, "api_key: {key} (env {})", cfg.effective_api_key_env());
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
            let _ = writeln!(
                out,
                "session_api_base: {}",
                redact_url(cfg.effective_api_base())
            );
        }
        Err(e) => {
            let _ = writeln!(out, "session_config: error: {e}");
        }
    }
    let meta = std::fs::read_to_string(s.dir.join(".state").join("meta.json"))
        .map_err(|e| e.to_string())
        .and_then(|raw| serde_json::from_str::<Value>(&raw).map_err(|e| e.to_string()));
    match meta {
        Ok(Value::Object(meta)) => {
            let kept: serde_json::Map<String, Value> = META_FIELDS
                .iter()
                .filter_map(|&k| Some((k.to_string(), meta.get(k)?.clone())))
                .collect();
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

/// `url` without user name, password, query, or fragment. Text that does not parse as a URL is
/// hidden, since it cannot be cleaned.
pub fn redact_url(url: &str) -> String {
    let Ok(mut parsed) = reqwest::Url::parse(url) else {
        return "(set, not a URL)".into();
    };
    let mut hidden = Vec::new();
    if !parsed.username().is_empty() || parsed.password().is_some() {
        let _ = parsed.set_username("");
        let _ = parsed.set_password(None);
        hidden.push("credentials");
    }
    if parsed.query().is_some() {
        parsed.set_query(None);
        hidden.push("query");
    }
    if parsed.fragment().is_some() {
        parsed.set_fragment(None);
        hidden.push("fragment");
    }
    if hidden.is_empty() {
        parsed.to_string()
    } else {
        format!("{parsed} ({} hidden)", hidden.join(", "))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn urls_lose_what_may_be_secret() {
        assert_eq!(
            redact_url("https://api.example.com/v1"),
            "https://api.example.com/v1"
        );
        assert_eq!(
            redact_url("https://user:hunter2@api.example.com/v1?key=abc#x"),
            "https://api.example.com/v1 (credentials, query, fragment hidden)"
        );
        assert_eq!(redact_url("hunter2"), "(set, not a URL)");
    }
}
