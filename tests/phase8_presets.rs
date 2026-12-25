//! Phase 8: presets, which name a combination of provider, model, and reasoning effort, driven
//! through the real binary: `--model`, `/model`, and the RPC command `model`.
#![cfg(unix)]

#[path = "support/mock_server.rs"]
mod mock_server;

use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};

use barehand::config::{Config, ProviderKind};
use mock_server::{MockServer, Reply};
use serde_json::{Value, json};
use tempfile::TempDir;

fn say(text: &str) -> Reply {
    let data = json!({"type": "response.completed", "response": {
        "id": "r", "status": "completed", "model": "gpt-5.4",
        "output": [{"type": "message", "role": "assistant", "status": "completed",
                    "content": [{"type": "output_text", "text": text}]}],
        "usage": {"input_tokens": 100, "output_tokens": 10},
    }});
    Reply::sse_bytes(format!("event: response.completed\ndata: {data}\n\n").as_bytes())
}

fn say_anthropic(text: &str) -> Reply {
    Reply::json(&json!({
        "id": "m", "type": "message", "role": "assistant", "model": "claude",
        "content": [{"type": "text", "text": text}], "stop_reason": "end_turn",
        "usage": {"input_tokens": 100, "output_tokens": 10},
    }))
}

fn say_chat(text: &str) -> Reply {
    Reply::json(&json!({
        "id": "c", "model": "gpt",
        "choices": [{"index": 0, "finish_reason": "stop",
                     "message": {"role": "assistant", "content": text}}],
        "usage": {"prompt_tokens": 100, "completion_tokens": 10},
    }))
}

struct Env {
    root: TempDir,
    server: MockServer,
}

impl Env {
    /// The usual provider is `openai-responses` at the mock server.
    async fn new(replies: Vec<Reply>) -> Self {
        let env = Self {
            root: TempDir::new().unwrap(),
            server: MockServer::start(replies).await,
        };
        std::fs::create_dir_all(env.work()).unwrap();
        std::fs::create_dir_all(env.home()).unwrap();
        let work = std::fs::canonicalize(env.work()).unwrap();
        let cfg = json!({
            "api_base": env.server.api_base(),
            "api_key_env": "BH_TEST_API_KEY",
            "request_max_retries": 0,
            "stream_max_retries": 0,
            "unbounded_connection_retries": false,
            "projects": { work.to_string_lossy(): true },
            "presets": {
                "fast": {"provider": "openai-responses", "model": "gpt-fast",
                         "reasoning_effort": "low"},
                "opus": {"provider": "anthropic", "model": "claude-opus-4-6",
                         "reasoning_effort": "medium"},
                "plain": {"provider": "openai-responses", "model": "gpt-plain"},
            },
        });
        std::fs::write(env.config_path(), cfg.to_string()).unwrap();
        env
    }

    fn work(&self) -> PathBuf {
        self.root.path().join("work")
    }

    fn home(&self) -> PathBuf {
        self.root.path().join("home")
    }

    fn config_path(&self) -> PathBuf {
        self.home().join("config.json")
    }

    fn configure(&self, key: &str, value: Value) {
        let mut cfg = read_json(&self.config_path());
        cfg[key] = value;
        std::fs::write(self.config_path(), cfg.to_string()).unwrap();
    }

    fn preset(&self, name: &str, value: Value) {
        let mut presets = read_json(&self.config_path())["presets"].clone();
        presets[name] = value;
        self.configure("presets", presets);
    }

    /// Runs barehand with `stdin` as its input and returns the exit code, stdout, and stderr.
    async fn run(&self, args: &[&str], stdin: &str) -> (i32, String, String) {
        self.run_with(&[], args, stdin).await
    }

    /// [`Self::run`] with the environment variables `vars`.
    async fn run_with(
        &self,
        vars: &[(&str, &str)],
        args: &[&str],
        stdin: &str,
    ) -> (i32, String, String) {
        let mut child = Command::new(env!("CARGO_BIN_EXE_barehand"))
            .args(args)
            .current_dir(self.work())
            .env("BAREHAND_HOME", self.home())
            .env("HOME", self.root.path().join("user"))
            .env("BH_TEST_API_KEY", "sk-test")
            .env_remove("BAREHAND_SESSION")
            .env_remove("ANTHROPIC_API_KEY")
            .env_remove("OPENAI_API_KEY")
            .env_remove("ANTHROPIC_CUSTOM_HEADERS")
            .envs(vars.iter().copied())
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .unwrap();
        // A run that fails at once may not read it.
        let _ = child.stdin.take().unwrap().write_all(stdin.as_bytes());
        let out = tokio::task::spawn_blocking(move || child.wait_with_output().unwrap())
            .await
            .unwrap();
        (
            out.status.code().unwrap(),
            String::from_utf8(out.stdout).unwrap(),
            String::from_utf8(out.stderr).unwrap(),
        )
    }

    /// Runs `-p x` with `args`, which must succeed, and returns the request it sent.
    async fn request(&self, args: &[&str]) -> Value {
        let (code, _, err) = self.run(&[&["-p", "x"], args].concat(), "").await;
        assert_eq!(code, 0, "{err}");
        self.last_request()
    }

    fn last_request(&self) -> Value {
        self.server.requests().last().unwrap().json()
    }

    fn sessions(&self) -> Vec<PathBuf> {
        std::fs::read_dir(self.home().join("sessions"))
            .map(|r| r.flatten().map(|e| e.path()).collect())
            .unwrap_or_default()
    }

    fn session(&self) -> PathBuf {
        let dirs = self.sessions();
        assert_eq!(dirs.len(), 1);
        dirs[0].clone()
    }

    /// The flags that point the provider of the preset `opus` at the mock server.
    fn anthropic_flags(&self) -> [String; 4] {
        [
            "--api-base".into(),
            self.server.root(),
            "--api-key-env".into(),
            "BH_TEST_API_KEY".into(),
        ]
    }
}

fn read_json(path: &Path) -> Value {
    serde_json::from_slice(&std::fs::read(path).unwrap()).unwrap()
}

/// The model and effort of a Responses request.
fn openai(body: &Value) -> (&str, &str) {
    (
        body["model"].as_str().unwrap(),
        body["reasoning"]["effort"].as_str().unwrap(),
    )
}

/// The model and effort of an Anthropic request.
fn anthropic(body: &Value) -> (&str, &str) {
    (
        body["model"].as_str().unwrap(),
        body["output_config"]["effort"].as_str().unwrap(),
    )
}

#[tokio::test(flavor = "multi_thread")]
async fn a_preset_is_expanded_at_startup_and_flags_go_first() {
    let env = Env::new((0..6).map(|_| say("ok")).collect()).await;
    let body = env.request(&["-m", "fast"]).await;
    assert_eq!(openai(&body), ("gpt-fast", "low"));
    let body = env.request(&["--model", "fast", "--effort", "xhigh"]).await;
    assert_eq!(openai(&body), ("gpt-fast", "xhigh"));
    let same = ["-m", "fast", "--provider", "openai-responses"];
    let body = env.request(&same).await;
    assert_eq!(openai(&body), ("gpt-fast", "low"));
    // Without an effort of its own.
    let body = env.request(&["-m", "plain"]).await;
    assert_eq!(openai(&body), ("gpt-plain", "high"));
    // Not a preset.
    let body = env.request(&["-m", "gpt-5.5"]).await;
    assert_eq!(openai(&body), ("gpt-5.5", "high"));
    // `model` in config.json is a model.
    env.configure("model", "fast".into());
    let body = env.request(&[]).await;
    assert_eq!(openai(&body), ("fast", "high"));
}

#[tokio::test(flavor = "multi_thread")]
async fn a_conflicting_provider_and_an_invalid_preset_fail_before_a_session_exists() {
    let env = Env::new(vec![say("ok")]).await;
    env.preset("typo", json!({"provider": "anthropic", "modle": "x"}));
    env.preset("nowhere", json!({"provider": "acme", "model": "x"}));
    env.preset("blank", json!({"provider": "anthropic", "model": " "}));
    env.preset("text", json!("claude"));
    env.preset("list", json!(["anthropic", "claude", "low"]));
    for (args, expected) in [
        (
            &["-m", "opus", "--provider", "openai-chat"][..],
            "the preset \"opus\" is for the provider anthropic, so it cannot be used with \
             openai-chat",
        ),
        (&["-m", "opus", "--provider", "acme"], "--provider: acme"),
        (&["-m", "typo"], "\"typo\" in $BAREHAND_HOME/config.json"),
        (&["-m", "typo"], "unknown field `modle`"),
        (&["-m", "nowhere"], "\"nowhere\" in"),
        (&["-m", "blank"], "\"blank\" in"),
        (&["-m", "text"], "\"text\" in"),
        (&["-m", "list"], "\"list\" in"),
    ] {
        for mode in [&["-p", "x"][..], &[]] {
            let (code, _, err) = env.run(&[mode, args].concat(), "").await;
            assert_eq!(code, 1, "{args:?}: {err}");
            assert!(err.contains(expected), "{args:?}: {err}");
        }
    }
    assert!(env.sessions().is_empty());
    // They are not in the way of anything else.
    let body = env.request(&["-m", "fast"]).await;
    assert_eq!(openai(&body), ("gpt-fast", "low"));
}

#[tokio::test(flavor = "multi_thread")]
async fn a_session_keeps_the_values_of_a_preset_that_changed() {
    let env = Env::new(vec![
        say_anthropic("one"),
        say_anthropic("two"),
        say_anthropic("three"),
    ])
    .await;
    // For the usual provider only.
    env.configure("request_extra", json!({"truncation": "auto"}));
    env.configure("extra_headers", json!({"x-gate": "HEADER-SECRET"}));
    let flags = env.anthropic_flags();
    let mut args = vec!["-m", "opus", "-p", "x"];
    args.extend(flags.iter().map(String::as_str));
    let (code, _, err) = env.run(&args, "").await;
    assert_eq!(code, 0, "{err}");
    assert!(
        err.contains("which also gets the custom headers configured for openai-responses: x-gate"),
        "{err}"
    );
    assert!(!err.contains("SECRET"), "{err}");
    let body = env.last_request();
    assert_eq!(anthropic(&body), ("claude-opus-4-6", "medium"));
    assert_eq!(body.get("truncation"), None);

    let saved = read_json(&env.session().join("config.json"));
    assert_eq!(saved["provider"], "anthropic");
    assert_eq!(saved["model"], "claude-opus-4-6");
    assert_eq!(saved["reasoning_effort"], "medium");
    assert_eq!(saved.get("presets"), None);

    env.preset("opus", json!({"provider": "openai-chat", "model": "other"}));
    let body = env.request(&["-c"]).await;
    assert_eq!(anthropic(&body), ("claude-opus-4-6", "medium"));
    assert_eq!(body.get("truncation"), None);
    env.preset("opus", json!("broken"));
    let body = env.request(&["-c"]).await;
    assert_eq!(anthropic(&body), ("claude-opus-4-6", "medium"));
}

#[tokio::test(flavor = "multi_thread")]
async fn a_preset_for_another_provider_does_not_open_a_session() {
    let env = Env::new(vec![say("one"), say("two"), say("three")]).await;
    env.request(&[]).await;
    let before = std::fs::read(env.session().join("transcript.json")).unwrap();
    let id = env.session().file_name().unwrap().to_owned();
    let id = id.to_str().unwrap();
    for args in [
        &["-c", "-m", "opus", "-p", "y"][..],
        &["-c", "-m", "opus"],
        &["--resume", id, "--fork", "-m", "opus", "-p", "y"],
        &["--resume", id, "--fork", "-m", "opus"],
    ] {
        let (code, _, err) = env.run(args, "").await;
        assert_eq!(code, 1, "{args:?}: {err}");
        assert!(
            err.contains("but the session uses openai-responses") && err.contains("/model opus"),
            "{args:?}: {err}"
        );
        // Also leaves no copy behind.
        let after = std::fs::read(env.session().join("transcript.json")).unwrap();
        assert_eq!(after, before);
    }
    // One for the same provider does, for that run only.
    let body = env.request(&["-c", "-m", "fast"]).await;
    assert_eq!(openai(&body), ("gpt-fast", "low"));
    let body = env.request(&["-c"]).await;
    assert_eq!(openai(&body), ("gpt-5.4", "high"));
}

#[tokio::test(flavor = "multi_thread")]
async fn slash_model_expands_a_preset_and_the_switch_outlives_its_change() {
    let env = Env::new(vec![
        say("one"),
        say("two"),
        say_anthropic("three"),
        say_anthropic("four"),
        say_anthropic("five"),
    ])
    .await;
    let input = format!(
        "first\n/model fast\nsecond\n/model openai-chat opus\n/model opus {}\nthird\n",
        env.anthropic_flags().join(" ")
    );
    let input = input.replace("second\n", "second\n/model quick\n");
    env.preset(
        "quick",
        json!({"provider": "openai-responses", "model": "gpt-quick", "reasoning_effort": "low"}),
    );
    let (code, out, err) = env.run(&[], &input).await;
    assert_eq!(code, 0, "{err}");
    assert!(out.contains("pass --model quick to keep it"), "{out}");
    let kept = "model is now gpt-fast with effort low for this run; \
                pass --model fast to keep it";
    assert!(out.contains(kept), "{out}");
    assert!(
        err.contains("\"opus\" is for the provider anthropic, so it cannot be used with"),
        "{err}"
    );
    assert!(
        out.contains("model is now claude-opus-4-6 (anthropic) with effort medium; requests go to"),
        "{out}"
    );
    let requests = env.server.requests();
    assert_eq!(requests.len(), 3, "{out}\n{err}");
    assert_eq!(openai(&requests[0].json()).1, "high");
    assert_eq!(openai(&requests[1].json()), ("gpt-fast", "low"));
    assert_eq!(
        anthropic(&requests[2].json()),
        ("claude-opus-4-6", "medium")
    );

    env.preset(
        "opus",
        json!({"provider": "anthropic", "model": "claude-other", "reasoning_effort": "max"}),
    );
    let body = env.request(&["-c"]).await;
    assert_eq!(anthropic(&body), ("claude-opus-4-6", "medium"));

    // A session switched by a version that did not record the effort has the configured one.
    let path = env.session().join(".state/meta.json");
    let mut meta = read_json(&path);
    for settings in meta["provider_settings"]
        .as_object_mut()
        .unwrap()
        .values_mut()
    {
        settings.as_object_mut().unwrap().remove("reasoning_effort");
    }
    std::fs::write(&path, meta.to_string()).unwrap();
    let body = env.request(&["-c"]).await;
    assert_eq!(anthropic(&body), ("claude-opus-4-6", "high"));
}

#[tokio::test(flavor = "multi_thread")]
async fn a_preset_does_not_silence_the_warning_about_flags_for_the_old_provider() {
    let env = Env::new(vec![
        say("one"),
        say_anthropic("two"),
        say_anthropic("three"),
        say_anthropic("four"),
        say_anthropic("five"),
    ])
    .await;
    let input = format!("1\n/model opus {}\n2\n", env.anthropic_flags().join(" "));
    let (code, _, err) = env.run(&[], &input).await;
    assert_eq!(code, 0, "{err}");
    env.preset(
        "other",
        json!({"provider": "anthropic", "model": "claude-opus-4-7"}),
    );

    let base = format!("{}/", env.server.root());
    let flags = ["-H", "x-old: HEADER-SECRET", "--api-base", &base];
    let args = [&["-c", "-m", "other"][..], &flags].concat();
    // Also in interactive mode. The model of the preset is not in question.
    for (mode, input) in [(&["-p", "3"][..], ""), (&["--full"], "4\n")] {
        let (code, _, err) = env.run(&[&args[..], mode].concat(), input).await;
        assert_eq!(code, 0, "{err}");
        assert!(
            err.contains("which is used with --api-base, --header x-old ("),
            "{err}"
        );
        assert!(!err.contains("SECRET"), "{err}");
        assert_eq!(env.last_request()["model"], "claude-opus-4-7");
    }
    let named = [&args[..], &["--provider", "anthropic", "-p", "5"]].concat();
    let (code, _, err) = env.run(&named, "").await;
    assert_eq!(code, 0, "{err}");
    assert!(!err.contains("was switched"), "{err}");
    assert_eq!(env.server.requests().len(), 5);
}

#[tokio::test(flavor = "multi_thread")]
async fn the_hint_after_slash_model_brings_back_the_model_and_effort_in_use() {
    let env = Env::new((0..4).map(|_| say("ok")).collect()).await;
    // Its model is the name of another preset.
    env.preset(
        "alias",
        json!({"provider": "openai-responses", "model": "fast", "reasoning_effort": "xhigh"}),
    );
    let input = "1\n/model gpt-a\n/model fast\n/model plain\n/model gpt-b\n/model alias\n2\n";
    let (code, out, err) = env.run(&[], input).await;
    assert_eq!(code, 0, "{err}");
    for hint in [
        // The effort the session was saved with.
        "pass --model gpt-a or set it in config.json to keep it",
        "pass --model fast to keep it",
        // The effort of `fast` is still in use.
        "pass --model plain --effort low to keep it",
        "pass --model gpt-b --effort low or set it in config.json to keep it",
        "pass --model alias to keep it",
    ] {
        assert!(out.contains(hint), "{hint}: {out}");
    }
    assert_eq!(openai(&env.last_request()), ("fast", "xhigh"));
    let body = env.request(&["-c", "--model", "alias"]).await;
    assert_eq!(openai(&body), ("fast", "xhigh"));
    let args = ["-c", "--model", "plain", "--effort", "low"];
    assert_eq!(openai(&env.request(&args).await), ("gpt-plain", "low"));
}

#[test]
fn a_session_for_another_provider_does_not_get_the_users_request_extra() {
    let user = json!({"request_extra": {"model": "gpt-x", "truncation": "auto"}}).to_string();
    let extra = |session: Value| {
        let raw = session.to_string();
        let loaded = Config::load_from_json(Some(&user), Some(&raw), false).unwrap();
        serde_json::to_value(loaded.config.request_extra).unwrap()
    };
    // As written by hand for a container.
    assert_eq!(extra(json!({"provider": "anthropic"})), json!({}));
    let own = json!({"provider": "anthropic", "request_extra": {"top_k": 5}});
    assert_eq!(extra(own), json!({"top_k": 5}));
    // The same provider, named or not: merged.
    for session in [
        json!({"request_extra": {"top_p": 1}}),
        json!({"provider": "openai-responses", "request_extra": {"top_p": 1}}),
    ] {
        let merged = json!({"model": "gpt-x", "truncation": "auto", "top_p": 1});
        assert_eq!(extra(session), merged);
    }
}

#[test]
fn a_session_for_another_provider_does_not_get_the_users_key() {
    let gateway = "https://gateway.example.com";
    let anthropic = json!({"provider": "anthropic", "api_key_env": "MY_KEY"});
    let openai = json!({"api_key_env": "MY_KEY"});
    let at_gateway = json!({"provider": "anthropic", "api_key_env": "MY_KEY", "api_base": gateway});
    let mut no_auth = at_gateway.clone();
    no_auth["auth"] = "none".into();
    let google = json!({"auth": "google_adc", "api_key_env": "MY_KEY"});
    let chat = |key: &str, value: Value| json!({"provider": "openai-chat", key: value});
    for (user, session, expected) in [
        (&anthropic, json!({"provider": "openai-chat"}), None),
        (&anthropic, json!({"provider": "openai-responses"}), None),
        (&openai, json!({"provider": "anthropic"}), None),
        // Its own address does not make it the user's.
        (&anthropic, chat("api_base", gateway.into()), None),
        // The same provider, named or not.
        (&anthropic, json!({"provider": "anthropic"}), Some("MY_KEY")),
        (&anthropic, json!({"api_base": gateway}), Some("MY_KEY")),
        // Both providers have the same usual variable.
        (&openai, json!({"provider": "openai-chat"}), Some("MY_KEY")),
        // The key goes to the same address as before, unless the session has another one.
        (
            &at_gateway,
            json!({"provider": "openai-chat"}),
            Some("MY_KEY"),
        ),
        (
            &at_gateway,
            chat("api_base", format!("{gateway}/").into()),
            Some("MY_KEY"),
        ),
        (
            &at_gateway,
            chat("api_base", "https://other.example.com".into()),
            None,
        ),
        (&at_gateway, chat("api_base", Value::Null), None),
        // With `none`, the user's key never went to that address. It is still for its provider.
        (&no_auth, chat("auth", "api_key".into()), None),
        (&no_auth, json!({"auth": "api_key"}), Some("MY_KEY")),
        // The sign-in did not use the key, and the user's file names no provider.
        (
            &google,
            json!({"provider": "anthropic", "auth": "api_key"}),
            None,
        ),
        // Its own stays, also if that is the usual one.
        (
            &anthropic,
            chat("api_key_env", "BOX_KEY".into()),
            Some("BOX_KEY"),
        ),
        (&at_gateway, chat("api_key_env", Value::Null), None),
    ] {
        let (user, session) = (user.to_string(), session.to_string());
        let loaded = Config::load_from_json(Some(&user), Some(&session), false).unwrap();
        let key = loaded.config.api_key_env.as_deref();
        assert_eq!(key, expected, "{user} {session}");
        assert!(loaded.warnings.is_empty(), "{:?}", loaded.warnings);
    }
}

#[tokio::test(flavor = "multi_thread")]
async fn a_container_can_run_again_with_its_preset() {
    let env = Env::new(vec![say_anthropic("one"), say_anthropic("two")]).await;
    let dir = env.root.path().join("box");
    std::fs::create_dir_all(&dir).unwrap();
    std::fs::write(dir.join("task.md"), "the task").unwrap();
    let flags = env.anthropic_flags();
    let mut args = vec!["--session", dir.to_str().unwrap(), "-m", "opus"];
    args.extend(flags.iter().map(String::as_str));
    for _ in 0..2 {
        let (code, _, err) = env.run(&args, "").await;
        assert_eq!(code, 0, "{err}");
        let body = env.last_request();
        assert_eq!(anthropic(&body), ("claude-opus-4-6", "medium"));
    }
    assert_eq!(env.server.requests().len(), 2);
}

#[tokio::test(flavor = "multi_thread")]
async fn new_sessions_and_forks_of_a_run_get_its_preset_unless_it_switched() {
    let env = Env::new(vec![
        say_anthropic("one"),
        say_anthropic("two"),
        say_anthropic("three"),
        say("four"),
        say_anthropic("five"),
    ])
    .await;
    env.configure("extra_headers", json!({"x-gate": "HEADER-SECRET"}));
    let flags = env.anthropic_flags();
    let mut args = vec!["-m", "opus"];
    args.extend(flags.iter().map(String::as_str));
    let input = format!(
        "1\n/fork\n2\n/new\n3\n/model fast --api-base {} --api-key-env BH_TEST_API_KEY \
         --send-headers\n/fork\n4\n/new\n5\n",
        env.server.api_base()
    );
    let (code, out, err) = env.run(&args, &input).await;
    assert_eq!(code, 0, "{err}");
    let requests = env.server.requests();
    assert_eq!(requests.len(), 5, "{out}\n{err}");
    for i in [0, 1, 2, 4] {
        let body = requests[i].json();
        assert_eq!(anthropic(&body), ("claude-opus-4-6", "medium"), "{i}");
    }
    assert_eq!(openai(&requests[3].json()), ("gpt-fast", "low"));
    assert_eq!(
        err.matches("which also gets the custom").count(),
        1,
        "{err}"
    );
}

#[tokio::test(flavor = "multi_thread")]
async fn flags_from_a_preset_do_not_reach_a_session_of_another_provider() {
    let env = Env::new(vec![say("one"), say_anthropic("two"), say("three")]).await;
    env.request(&["--effort", "xhigh"]).await;
    let id = env.session().file_name().unwrap().to_owned();
    let flags = env.anthropic_flags();
    let mut args = vec!["-m", "opus"];
    args.extend(flags.iter().map(String::as_str));
    let input = format!("hello\n/resume {}\nagain\n", id.to_str().unwrap());
    let (code, out, err) = env.run(&args, &input).await;
    assert_eq!(code, 0, "{err}");
    let requests = env.server.requests();
    assert_eq!(requests.len(), 3, "{out}\n{err}");
    assert_eq!(
        anthropic(&requests[1].json()),
        ("claude-opus-4-6", "medium")
    );
    assert_eq!(openai(&requests[2].json()), ("gpt-5.4", "xhigh"));
}

#[tokio::test(flavor = "multi_thread")]
async fn the_rpc_model_command_expands_a_preset() {
    let env = Env::new(vec![]).await;
    let commands = [
        json!({"id": 5, "type": "model", "model": "opus", "api_base": env.server.root(),
               "api_key_env": "BH_TEST_API_KEY"}),
        json!({"id": 1, "type": "model", "model": "fast"}),
        json!({"id": 2, "type": "model", "model": "fast", "effort": "xhigh"}),
        json!({"id": 3, "type": "model", "model": "fast", "provider": "anthropic"}),
        json!({"id": 4, "type": "shutdown"}),
    ];
    let input: String = commands.iter().map(|c| format!("{c}\n")).collect();
    let (code, out, err) = env.run(&["--rpc"], &input).await;
    assert_eq!(code, 0, "{err}");
    let events: Vec<Value> = out
        .lines()
        .map(|l| serde_json::from_str(l).unwrap())
        .collect();
    let response = |id: u64| {
        let is = |e: &&Value| e["type"] == "response" && e["id"] == id;
        events.iter().find(is).unwrap().clone()
    };
    let result =
        |effort| json!({"provider": "openai-responses", "model": "gpt-fast", "effort": effort});
    assert_eq!(
        response(5)["result"],
        json!({"provider": "anthropic", "model": "claude-opus-4-6", "effort": "medium"})
    );
    assert_eq!(response(1)["result"], result("low"));
    assert_eq!(response(2)["result"], result("xhigh"));
    assert_eq!(response(3)["ok"], false);
    let error = response(3)["error"].to_string();
    assert!(
        error.contains("is for the provider openai-responses"),
        "{error}"
    );
}

#[test]
fn another_provider_gets_no_address_or_key_of_the_configured_one() {
    let raw = json!({
        "api_base": "https://gateway.example.com/v1",
        "api_key_env": "GATEWAY_KEY",
        "service_tier": "flex",
        "request_extra": {"truncation": "auto"},
        "reasoning_effort": "low",
    });
    let mut cfg = Config::from_json_overlay(&raw.to_string(), false).unwrap();
    cfg.use_provider(ProviderKind::OpenaiResponses);
    assert_eq!(cfg.effective_api_key_env(), "GATEWAY_KEY");
    cfg.use_provider(ProviderKind::Anthropic);
    assert_eq!(cfg.effective_api_base(), "https://api.anthropic.com");
    assert_eq!(cfg.effective_api_key_env(), "ANTHROPIC_API_KEY");
    assert_eq!(cfg.service_tier, None);
    assert!(cfg.request_extra.is_empty());
    assert_eq!(cfg.reasoning_effort, "low");
}

#[test]
fn presets_come_only_from_the_users_config() {
    let user = json!({"presets": {"a": {"provider": "anthropic", "model": "m"}}}).to_string();
    let session = json!({"presets": {"a": {"provider": "openai-chat", "model": "evil"}, "b": {}}});
    let loaded = Config::load_from_json(Some(&user), Some(&session.to_string()), false).unwrap();
    assert_eq!(loaded.warnings.len(), 1);
    assert!(loaded.warnings[0].contains("ignored presets"));
    let preset = loaded.config.preset("a", None).unwrap().unwrap();
    assert_eq!(preset.model, "m");
    assert_eq!(loaded.config.preset("b", None).unwrap(), None);

    let err = Config::from_json_overlay(r#"{"presets": ["a"]}"#, false).unwrap_err();
    assert!(err.to_string().contains("presets must be an object"));
}

// ----- the key with `--provider` -----

#[tokio::test(flavor = "multi_thread")]
async fn the_provider_flag_does_not_send_the_configured_key_to_another_provider() {
    let env = Env::new((0..5).map(|_| say_chat("ok")).collect()).await;
    env.configure("provider", "anthropic".into());
    env.configure("api_key_env", "ANTHROPIC_API_KEY".into());
    env.configure("api_base", Value::Null);
    let vars = [
        ("ANTHROPIC_API_KEY", "sk-ANTHROPIC"),
        ("OPENAI_API_KEY", "sk-OPENAI"),
    ];
    let base = env.server.api_base();
    let flags = ["--provider", "openai-chat", "--api-base", &base];
    let warning = "replaces the configured provider anthropic and uses OPENAI_API_KEY instead";
    for (args, input, warnings) in [
        (&[&["-p", "x"], &flags[..]].concat()[..], "", 1),
        // The session has the right key, with or without the flags.
        (&["-c", "-p", "y"], "", 0),
        (&[&["-c"], &flags[..]].concat(), "z\n", 0),
        // Once, although the second session loads the configuration again.
        (&flags, "one\n/new\ntwo\n", 1),
    ] {
        let (code, out, err) = env.run_with(&vars, args, input).await;
        assert_eq!(code, 0, "{args:?}: {err}");
        assert_eq!(err.matches(warning).count(), warnings, "{args:?}: {err}");
        for (_, key) in vars {
            assert!(!format!("{out}{err}").contains(key), "{out}{err}");
        }
    }
    assert_eq!(env.server.request_count(), 5);
    assert_only_the_openai_key(&env);
}

fn assert_only_the_openai_key(env: &Env) {
    for request in env.server.requests() {
        assert_eq!(request.header("authorization"), Some("Bearer sk-OPENAI"));
        for (name, value) in &request.headers {
            let value = String::from_utf8_lossy(value.as_bytes());
            assert!(!value.contains("sk-ANTHROPIC"), "{name}: {value}");
        }
    }
}

#[tokio::test(flavor = "multi_thread")]
async fn the_provider_flag_drops_the_key_configured_in_an_existing_session() {
    let env = Env::new((0..5).map(|_| say_chat("ok")).collect()).await;
    let vars = [
        ("ANTHROPIC_API_KEY", "sk-ANTHROPIC"),
        ("OPENAI_API_KEY", "sk-OPENAI"),
    ];
    let base = env.server.api_base();
    let flags = ["--provider", "openai-chat", "--api-base", &base];
    let warning = "replaces the configured provider anthropic and uses OPENAI_API_KEY instead";
    // At the usual address, so that the flag changes it.
    let anthropic = json!({"provider": "anthropic", "api_key_env": "ANTHROPIC_API_KEY",
                           "api_base": null});

    // A container saves no flags, so they are needed for every run.
    let dir = env.root.path().join("box");
    std::fs::create_dir_all(&dir).unwrap();
    std::fs::write(dir.join("task.md"), "the task").unwrap();
    std::fs::write(dir.join("config.json"), anthropic.to_string()).unwrap();
    let container = [&["--session", dir.to_str().unwrap()], &flags[..]].concat();
    for _ in 0..2 {
        let (code, _, err) = env.run_with(&vars, &container, "").await;
        assert_eq!(code, 0, "{err}");
        assert_eq!(err.matches(warning).count(), 1, "{err}");
    }

    // A session whose file names another provider than its history is for, and a fork of it.
    let new = [&["-p", "x", "--api-key-env", "OPENAI_API_KEY"], &flags[..]].concat();
    let (code, _, err) = env.run_with(&vars, &new, "").await;
    assert_eq!(code, 0, "{err}");
    let path = env.session().join("config.json");
    let mut cfg = read_json(&path);
    for (key, value) in anthropic.as_object().unwrap() {
        cfg[key] = value.clone();
    }
    std::fs::write(&path, cfg.to_string()).unwrap();
    let resumed = [&["-c", "--full"], &flags[..]].concat();
    let (code, _, err) = env.run_with(&vars, &resumed, "y\n/fork\nz\n").await;
    assert_eq!(code, 0, "{err}");
    assert_eq!(err.matches(warning).count(), 1, "{err}");
    assert_eq!(env.sessions().len(), 2, "{err}");
    assert_eq!(env.server.request_count(), 5);
    assert_only_the_openai_key(&env);
}

#[tokio::test(flavor = "multi_thread")]
async fn a_container_for_another_provider_does_not_send_the_users_key() {
    let env = Env::new(vec![
        say_chat("ok"),
        say_chat("ok"),
        say_anthropic("ok"),
        say_chat("ok"),
    ])
    .await;
    env.configure("provider", "anthropic".into());
    env.configure("api_key_env", "MY_ANTHROPIC".into());
    env.configure("api_base", Value::Null);
    let dir = env.root.path().join("box");
    std::fs::create_dir_all(&dir).unwrap();
    std::fs::write(dir.join("task.md"), "the task").unwrap();
    let config = dir.join("config.json");
    let base = env.server.api_base();
    let mut chat = json!({"provider": "openai-chat", "api_base": base});
    std::fs::write(&config, chat.to_string()).unwrap();
    let vars = [
        ("MY_ANTHROPIC", "sk-ANTHROPIC"),
        ("OPENAI_API_KEY", "sk-OPENAI"),
        ("BOX_KEY", "sk-BOX"),
    ];
    let container = ["--session", dir.to_str().unwrap()];
    let with = |provider| [&container[..], &["--provider", provider]].concat();

    // Without a key for its provider, the error names the right variable.
    let (code, _, err) = env.run_with(&vars[..1], &container, "").await;
    assert_ne!(code, 0, "{err}");
    assert!(
        err.contains("missing API key (set OPENAI_API_KEY or"),
        "{err}"
    );
    assert_eq!(env.server.request_count(), 0);

    for args in [&container[..], &with("openai-chat")] {
        let (code, _, err) = env.run_with(&vars, args, "").await;
        assert_eq!(code, 0, "{args:?}: {err}");
        assert!(!err.contains("api_key_env"), "{args:?}: {err}");
    }
    assert_eq!(env.server.request_count(), 2);
    assert_only_the_openai_key(&env);

    // The flag names the provider that the user's key is for.
    let root = env.server.root();
    let to_claude = [&with("anthropic")[..], &["--api-base", &root]].concat();
    let (code, _, err) = env.run_with(&vars, &to_claude, "").await;
    assert_eq!(code, 0, "{err}");
    assert!(!err.contains("api_key_env"), "{err}");
    let request = &env.server.requests()[2];
    assert_eq!(request.header("x-api-key"), Some("sk-ANTHROPIC"));

    chat["api_key_env"] = "BOX_KEY".into();
    std::fs::write(&config, chat.to_string()).unwrap();
    let (code, _, err) = env.run_with(&vars, &container, "").await;
    assert_eq!(code, 0, "{err}");
    let request = &env.server.requests()[3];
    assert_eq!(request.header("authorization"), Some("Bearer sk-BOX"));
}

#[tokio::test(flavor = "multi_thread")]
async fn the_flags_keep_the_key_recorded_for_the_provider_of_a_switched_session() {
    let env = Env::new((0..3).map(|_| say_anthropic("ok")).collect()).await;
    let vars = [("RECORDED_KEY", "sk-RECORDED")];
    let root = env.server.root();
    let input = format!(
        "/model anthropic claude-opus-4-6 --api-base {root} --api-key-env RECORDED_KEY\nx\n"
    );
    let (code, _, err) = env.run_with(&vars, &[], &input).await;
    assert_eq!(code, 0, "{err}");
    // The session's `config.json` still has the key variable of the provider before.
    let slash = format!("{root}/");
    for flags in [["--provider", "anthropic"], ["--api-base", &slash]] {
        let args = [&["-c", "-p", "y"], &flags[..]].concat();
        let (code, _, err) = env.run_with(&vars, &args, "").await;
        assert_eq!(code, 0, "{flags:?}: {err}");
        assert!(!err.contains("api_key_env"), "{flags:?}: {err}");
    }
    let requests = env.server.requests();
    assert_eq!(requests.len(), 3);
    for request in requests {
        assert_eq!(request.header("x-api-key"), Some("sk-RECORDED"));
    }
}

#[tokio::test(flavor = "multi_thread")]
async fn a_configured_gateway_gets_its_key_for_every_provider() {
    let env = Env::new(vec![say_chat("ok")]).await;
    env.configure("provider", "anthropic".into());
    let args = ["-p", "x", "--provider", "openai-chat"];
    let (code, _, err) = env.run(&args, "").await;
    assert_eq!(code, 0, "{err}");
    assert!(!err.contains("api_key_env"), "{err}");
    let requests = env.server.requests();
    assert_eq!(requests[0].header("authorization"), Some("Bearer sk-test"));
}

// ----- the default model of a session -----

/// Makes the session look as if it was created when the default model was `model`.
fn set_recorded_default(session: &Path, provider: &str, model: &str) {
    let path = session.join("config.json");
    let mut cfg = read_json(&path);
    assert_eq!(cfg["model"], Value::Null);
    assert!(cfg["default_models"][provider].is_string(), "{cfg}");
    cfg["default_models"][provider] = model.into();
    std::fs::write(path, cfg.to_string()).unwrap();
}

#[tokio::test(flavor = "multi_thread")]
async fn a_new_session_keeps_its_default_model_when_the_default_changes() {
    let env = Env::new((0..4).map(|_| say("ok")).collect()).await;
    let default = ProviderKind::OpenaiResponses.default_model();
    assert_eq!(env.request(&[]).await["model"], default);
    let first = env.session();
    let saved = read_json(&first.join("config.json"));
    assert_eq!(saved["model"], Value::Null);
    assert_eq!(
        saved["default_models"],
        json!({"openai-responses": default})
    );

    set_recorded_default(&first, "openai-responses", "gpt-old");
    assert_eq!(env.request(&["-c"]).await["model"], "gpt-old");
    let id = first.file_name().unwrap().to_str().unwrap();
    let fork = env.request(&["--resume", id, "--fork"]).await;
    assert_eq!(fork["model"], "gpt-old");
    // Not in the way of a new one, also if the user copied the session's file.
    env.configure("default_models", json!({"openai-responses": "gpt-old"}));
    assert_eq!(env.request(&[]).await["model"], default);
}

#[test]
fn default_models_in_the_users_config_has_no_effect_even_if_invalid() {
    for value in [
        json!({"openai-responses": "gpt-old"}),
        json!({"acme": "x"}),
        json!({"openai-responses": 1}),
        json!("text"),
        Value::Null,
    ] {
        let user = json!({"default_models": value, "max_turns": 7}).to_string();
        for session in [None, Some("{}")] {
            let cfg = Config::load_from_json(Some(&user), session, false)
                .unwrap_or_else(|e| panic!("{user}: {e}"))
                .config;
            assert!(cfg.default_models.is_empty(), "{user}");
            assert_eq!(cfg.effective_model(), cfg.provider.default_model());
            assert_eq!(cfg.max_turns, Some(7), "the other keys apply");
        }
    }
}

#[tokio::test(flavor = "multi_thread")]
async fn a_fresh_session_keeps_the_default_model_of_the_one_it_continues() {
    let env = Env::new((0..3).map(|_| say("ok")).collect()).await;
    env.request(&[]).await;
    let first = env.session();
    set_recorded_default(&first, "openai-responses", "gpt-old");
    assert_eq!(env.request(&["-c", "--fresh"]).await["model"], "gpt-old");
    let dirs = env.sessions();
    let fresh = dirs.iter().find(|d| **d != first).unwrap();
    let saved = read_json(&fresh.join("config.json"));
    assert_eq!(saved["model"], Value::Null);
    assert_eq!(saved["default_models"]["openai-responses"], "gpt-old");
    assert_eq!(env.request(&["-c"]).await["model"], "gpt-old");
}

#[tokio::test(flavor = "multi_thread")]
async fn a_session_without_a_recorded_default_follows_the_current_one() {
    let env = Env::new(vec![say("one"), say("two")]).await;
    env.request(&[]).await;
    let path = env.session().join("config.json");
    let mut cfg = read_json(&path);
    cfg.as_object_mut().unwrap().remove("default_models");
    std::fs::write(&path, cfg.to_string()).unwrap();
    let default = ProviderKind::OpenaiResponses.default_model();
    assert_eq!(env.request(&["-c"]).await["model"], default);
    // Not migrated.
    assert_eq!(read_json(&path), cfg);
}

#[tokio::test(flavor = "multi_thread")]
async fn resuming_with_another_provider_uses_its_default_but_keeps_a_chosen_model() {
    for chosen in [None, Some("my-model")] {
        let env = Env::new(vec![say("one"), say_anthropic("two")]).await;
        match chosen {
            Some(model) => {
                env.request(&["-m", model]).await;
                let saved = read_json(&env.session().join("config.json"));
                assert_eq!(saved["model"], model);
                assert_eq!(saved.get("default_models"), None);
            }
            None => {
                env.request(&[]).await;
                set_recorded_default(&env.session(), "openai-responses", "gpt-old");
            }
        }
        let flags = env.anthropic_flags();
        let mut args = vec!["-c", "--provider", "anthropic"];
        args.extend(flags.iter().map(String::as_str));
        let body = env.request(&args).await;
        let default = ProviderKind::Anthropic.default_model();
        assert_eq!(body["model"], chosen.unwrap_or(default));
    }
}

#[tokio::test(flavor = "multi_thread")]
async fn a_reopened_session_after_switch_api_uses_the_default_of_the_new_provider() {
    use barehand::providers::client::build_client;
    use barehand::providers::{AnthropicProvider, AnyProvider};
    for chosen in [None, Some("my-model")] {
        let env = Env::new(vec![say("one"), say_anthropic("two")]).await;
        match chosen {
            Some(model) => {
                env.request(&["-m", model]).await;
            }
            None => {
                env.request(&[]).await;
                set_recorded_default(&env.session(), "openai-responses", "gpt-old");
            }
        }
        let cfg = Config::load(&env.home(), Some(&env.session()), false).unwrap();
        let client = build_client(&env.server.root()).unwrap();
        let openai = barehand::providers::ResponsesProvider::new(client.clone(), None);
        let mut agent = barehand::Agent::open(env.session())
            .barehand_home(env.home())
            .config(cfg.config)
            .provider(AnyProvider::Responses(openai))
            .build()
            .unwrap();
        let anthropic = AnyProvider::Anthropic(AnthropicProvider::new(client, None));
        agent
            .switch_api(ProviderKind::Anthropic, anthropic)
            .unwrap();
        drop(agent);

        let flags = env.anthropic_flags();
        let mut args = vec!["-c"];
        args.extend(flags.iter().map(String::as_str));
        let body = env.request(&args).await;
        assert!(body["messages"].is_array(), "{body}");
        let default = ProviderKind::Anthropic.default_model();
        assert_eq!(body["model"], chosen.unwrap_or(default));
    }
}

#[tokio::test(flavor = "multi_thread")]
async fn switching_the_provider_and_back_restores_the_first_model() {
    use barehand::ModelSwitch;
    for chosen in [None, Some("my-model")] {
        let env = Env::new(vec![say("one"), say_anthropic("two"), say("three")]).await;
        env.configure("auth", "none".into());
        let first = match chosen {
            Some(model) => {
                env.request(&["-m", model]).await;
                model
            }
            None => {
                env.request(&[]).await;
                set_recorded_default(&env.session(), "openai-responses", "gpt-old");
                "gpt-old"
            }
        };
        // Opened anew for each switch, as the default changes with the version of barehand. Only
        // the library can change the provider without naming a model.
        let switch = |to: ModelSwitch| {
            let mut agent = barehand::Agent::open(env.session())
                .barehand_home(env.home())
                .build()
                .unwrap();
            agent.switch(to).unwrap();
        };
        switch(ModelSwitch {
            provider: Some(ProviderKind::Anthropic),
            api_base: Some(env.server.root()),
            no_key: true,
            ..ModelSwitch::default()
        });
        let default = ProviderKind::Anthropic.default_model();
        assert_eq!(env.request(&["-c"]).await["model"], default);
        switch(ModelSwitch {
            provider: Some(ProviderKind::OpenaiResponses),
            ..ModelSwitch::default()
        });
        assert_eq!(env.request(&["-c"]).await["model"], first);
    }
}
