use std::path::{Path, PathBuf};

use barehand::agent::default_home as barehand_home;
use barehand::config::Config;
use barehand::providers::client::{RootSource, build_client_with_diagnostics};
use barehand::{Agent, AgentBuilder};
use clap::{Parser, Subcommand};
use serde_json::Value;

/// Hidden diagnostic (not in `--help`): `barehand __tls-check [URL]` makes one
/// HTTPS GET and prints which root store was used. Exits 0 on any HTTP response.
const TLS_CHECK_ARG: &str = "__tls-check";
const TLS_CHECK_DEFAULT_URL: &str = "https://example.com/";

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

#[derive(Parser)]
#[command(
    name = "barehand",
    version,
    about = "A minimal, Rust-based coding agent harness"
)]
struct Cli {
    #[command(subcommand)]
    command: Option<Cmd>,
    /// Run headless: do this task, print the final reply on stdout.
    #[arg(short = 'p', long = "prompt")]
    prompt: Option<String>,
    /// Container mode: read task.md, config.json, and prompt.md from this directory.
    #[arg(long)]
    session: Option<PathBuf>,
    /// Continue the most recent session in the current directory.
    #[arg(short = 'c', long = "continue")]
    continue_session: bool,
    /// Resume the session whose id starts with this prefix.
    #[arg(long)]
    resume: Option<String>,
    /// With --resume, branch into a new session.
    #[arg(long, requires = "resume")]
    fork: bool,
    /// openai-responses, anthropic, or openai-chat.
    #[arg(long)]
    provider: Option<String>,
    #[arg(long)]
    model: Option<String>,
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
}

#[derive(Subcommand)]
enum Cmd {
    /// Store an API key in $BAREHAND_HOME/auth.json.
    Login { service: String },
}

fn parse_enum<T: serde::de::DeserializeOwned>(flag: &str, raw: &str) -> Result<T, String> {
    serde_json::from_value(Value::String(raw.to_string()))
        .map_err(|_| format!("invalid value for --{flag}: {raw}"))
}

/// Applies the runtime-override flags on top of the loaded configuration.
fn apply_overrides(cfg: &mut Config, cli: &Cli) -> Result<(), String> {
    if let Some(p) = &cli.provider {
        cfg.provider = parse_enum("provider", p)?;
    }
    if let Some(m) = &cli.model {
        cfg.model = Some(m.clone());
    }
    if let Some(e) = &cli.effort {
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
    cfg.validate().map_err(|e| e.to_string())
}

fn builder(cli: &Cli, home: &Path) -> Result<AgentBuilder, String> {
    if let Some(dir) = &cli.session {
        let loaded = Config::load(home, Some(dir), false).map_err(|e| e.to_string())?;
        for w in &loaded.warnings {
            eprintln!("barehand: warning: {w}");
        }
        let mut cfg = loaded.config;
        apply_overrides(&mut cfg, cli)?;
        let mut b = Agent::open(dir).barehand_home(home).config(cfg);
        if let Some(p) = &cli.prompt {
            b = b.task(p.clone());
        }
        return Ok(b);
    }
    let Some(prompt) = &cli.prompt else {
        return Err(
            "interactive sessions are not implemented yet; use -p \"<task>\" or --session <dir>"
                .into(),
        );
    };
    let loaded = Config::load(home, None, false).map_err(|e| e.to_string())?;
    for w in &loaded.warnings {
        eprintln!("barehand: warning: {w}");
    }
    let mut cfg = loaded.config;
    apply_overrides(&mut cfg, cli)?;
    Ok(Agent::create(home.join("sessions"), cfg)
        .barehand_home(home)
        .task(prompt.clone()))
}

/// Runs a headless session and returns the process exit code.
fn run_headless(cli: &Cli) -> i32 {
    let home = barehand_home();
    let agent = builder(cli, &home).and_then(|b| b.build().map_err(|e| e.to_string()));
    let mut agent = match agent {
        Ok(a) => a,
        Err(e) => {
            eprintln!("barehand: {e}");
            return 1;
        }
    };
    eprintln!("barehand: session {}", agent.session().dir.display());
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
    let result = rt.block_on(async {
        agent.handle_signals()?;
        agent.run_headless().await
    });
    match result {
        Ok(outcome) => {
            let name = barehand::journal::status_name(outcome.status);
            eprintln!("barehand: {name}");
            if outcome.status == barehand::SessionStatus::Done {
                println!("{}", outcome.summary);
            } else {
                eprintln!("barehand: {}", outcome.summary);
            }
            outcome.exit_code
        }
        Err(e) => {
            eprintln!("barehand: {e}");
            1
        }
    }
}

/// Reads one line from stdin, with terminal echo off when stdin is a terminal.
fn read_secret_line() -> std::io::Result<String> {
    // SAFETY: termios calls on fd 0 with a zeroed, then kernel-filled, struct.
    let saved = unsafe {
        let mut t: libc::termios = std::mem::zeroed();
        if libc::isatty(0) == 1 && libc::tcgetattr(0, &mut t) == 0 {
            let mut quiet = t;
            quiet.c_lflag &= !libc::ECHO;
            libc::tcsetattr(0, libc::TCSANOW, &quiet);
            Some(t)
        } else {
            None
        }
    };
    let mut line = String::new();
    let res = std::io::stdin().read_line(&mut line);
    if let Some(t) = saved {
        // SAFETY: restores the settings read above.
        unsafe { libc::tcsetattr(0, libc::TCSANOW, &t) };
        eprintln!();
    }
    res.map(|_| line)
}

fn login(service: &str) -> i32 {
    eprintln!("API key for {service}:");
    let key = match read_secret_line() {
        Ok(k) if !k.trim().is_empty() => k,
        _ => {
            eprintln!("barehand: no key read from stdin");
            return 1;
        }
    };
    match barehand::auth::save_api_key(&barehand_home(), service, key.trim()) {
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

fn main() {
    let mut args = std::env::args().skip(1);
    if args.next().as_deref() == Some(TLS_CHECK_ARG) {
        let url = args.next().unwrap_or_else(|| TLS_CHECK_DEFAULT_URL.into());
        std::process::exit(tls_check(&url));
    }
    // Usage errors exit 1; exit code 2 is reserved for bounded stops.
    let cli = match Cli::try_parse() {
        Ok(cli) => cli,
        Err(e) => {
            let _ = e.print();
            std::process::exit(if e.use_stderr() { 1 } else { 0 });
        }
    };
    if let Some(Cmd::Login { service }) = &cli.command {
        std::process::exit(login(service));
    }
    if cli.continue_session || cli.resume.is_some() {
        eprintln!(
            "barehand: --continue and --resume need interactive mode, which is not implemented yet"
        );
        std::process::exit(1);
    }
    std::process::exit(run_headless(&cli));
}
