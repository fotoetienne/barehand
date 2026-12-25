//! `barehand bug-report` through the real binary.

use std::path::Path;
use std::process::{Command, Output};

const SECRETS: &[&str] = &[
    "AUTHFILESECRET",
    "ENVKEYSECRET",
    "URLPASSWORD",
    "QUERYSECRET",
    "HEADERSECRET",
    "TRANSCRIPTSECRET",
    "PROMPTSECRET",
    "SUMMARYSECRET",
    "CACHEKEYSECRET",
    "PATHSECRET",
    "AUTHMODESECRET",
];

fn write(path: &Path, text: &str) {
    std::fs::create_dir_all(path.parent().unwrap()).unwrap();
    std::fs::write(path, text).unwrap();
}

/// A home whose files hold every secret, with one session that ran in `workdir`.
fn home(workdir: &Path) -> tempfile::TempDir {
    let home = tempfile::tempdir().unwrap();
    let h = home.path();
    write(
        &h.join("config.json"),
        &serde_json::json!({
            "provider": "anthropic",
            "model": "claude-test",
            "api_base": "https://user:URLPASSWORD@api.example.com/PATHSECRET/v1?token=QUERYSECRET",
            "api_key_env": "BUG_REPORT_TEST_KEY",
            "extra_headers": {"X-Secret": "HEADERSECRET"},
        })
        .to_string(),
    );
    write(
        &h.join("auth.json"),
        r#"{"keys":{"anthropic":"AUTHFILESECRET"}}"#,
    );
    let s = h.join("sessions").join("20261201-000000-abcdef");
    write(
        &s.join("config.json"),
        &serde_json::json!({"workdir": workdir, "model": "claude-session"}).to_string(),
    );
    write(&s.join("transcript.json"), r#"["TRANSCRIPTSECRET"]"#);
    write(&s.join("prompt.md"), "PROMPTSECRET");
    write(
        &s.join(".state").join("meta.json"),
        &serde_json::json!({
            "session_id": "20261201-000000-abcdef",
            "status": "done",
            "turn": 7,
            "crashes": 1,
            "finish_summary": "SUMMARYSECRET",
            "cache_key": "CACHEKEYSECRET",
            "auth": "AUTHMODESECRET",
            "save_id": "SAVEID",
            "prompt_override": {"Replace": "PROMPTSECRET"},
            "prompt_transcript_path": "/TRANSCRIPTSECRET/transcript.json",
        })
        .to_string(),
    );
    home
}

fn bug_report(home: &Path, cwd: &Path, args: &[&str], key: Option<&str>) -> Output {
    let mut cmd = Command::new(env!("CARGO_BIN_EXE_barehand"));
    cmd.arg("bug-report")
        .args(args)
        .current_dir(cwd)
        .env("BAREHAND_HOME", home)
        .env_remove("BUG_REPORT_TEST_KEY");
    if let Some(key) = key {
        cmd.env("BUG_REPORT_TEST_KEY", key);
    }
    cmd.output().unwrap()
}

fn assert_clean(text: &str) {
    for secret in SECRETS {
        assert!(!text.contains(secret), "{secret} leaked:\n{text}");
    }
}

#[test]
fn the_report_describes_the_setup_and_leaks_nothing() {
    let work = tempfile::tempdir().unwrap();
    let home = home(work.path());
    let out = bug_report(
        home.path(),
        work.path(),
        &["--session", "20261201"],
        Some("ENVKEYSECRET"),
    );
    assert!(out.status.success(), "{out:?}");
    let text = String::from_utf8(out.stdout).unwrap();
    let all = format!("{text}{}", String::from_utf8_lossy(&out.stderr));
    assert_clean(&all);

    let version = env!("CARGO_PKG_VERSION");
    assert!(
        text.starts_with("```\n") && text.ends_with("```\n"),
        "{text}"
    );
    assert!(text.contains(&format!("barehand: {version}")), "{text}");
    assert!(
        text.contains(&format!("os: {} ", std::env::consts::OS)),
        "{text}"
    );
    assert!(text.contains("($BAREHAND_HOME)"), "{text}");
    assert!(text.contains("provider: anthropic\n"), "{text}");
    assert!(text.contains("model: claude-test\n"), "{text}");
    assert!(
        text.contains("api_base: https://api.example.com/ (rest hidden)\n"),
        "{text}"
    );
    assert!(
        text.contains("api_key: found (env BUG_REPORT_TEST_KEY)\n"),
        "{text}"
    );
    assert!(
        text.contains("latest_session: 20261201-000000-abcdef (done, turn 7)\n"),
        "{text}"
    );
    assert!(text.contains("terminal: TERM="), "{text}");
    assert!(text.contains("session_model: claude-session\n"), "{text}");
    assert!(text.contains(r#""crashes":1"#), "{text}");
    assert!(text.contains(r#""auth":"hidden""#), "{text}");
    assert!(!text.contains("SAVEID"), "{text}");
    assert!(text.contains("session_inflight: false\n"), "{text}");
}

#[test]
fn a_key_only_in_auth_json_is_found_but_not_printed() {
    let work = tempfile::tempdir().unwrap();
    let home = home(work.path());
    let report = || {
        let out = bug_report(home.path(), work.path(), &[], None);
        assert!(out.status.success(), "{out:?}");
        let text = String::from_utf8(out.stdout).unwrap();
        assert_clean(&text);
        text
    };
    // The gateway and the key variable are both custom, so a run does not send the provider's
    // stored key there, and the report must not claim that there is one.
    let text = report();
    assert!(text.contains("api_key: missing"), "{text}");
    // Session details only come with --session.
    assert!(!text.contains("session_meta"), "{text}");

    // A key stored under the variable's name is meant for the gateway.
    write(
        &home.path().join("auth.json"),
        r#"{"keys":{"BUG_REPORT_TEST_KEY":"AUTHFILESECRET"}}"#,
    );
    let text = report();
    assert!(text.contains("api_key: found"), "{text}");

    // At the provider's own address, its stored key is used.
    write(
        &home.path().join("auth.json"),
        r#"{"keys":{"anthropic":"AUTHFILESECRET"}}"#,
    );
    set_config(home.path(), "api_base", serde_json::Value::Null);
    let text = report();
    assert!(text.contains("api_key: found"), "{text}");
}

#[test]
fn another_directory_has_no_latest_session() {
    let work = tempfile::tempdir().unwrap();
    let elsewhere = tempfile::tempdir().unwrap();
    let home = home(work.path());
    std::fs::remove_file(home.path().join("auth.json")).unwrap();
    let out = bug_report(home.path(), elsewhere.path(), &[], None);
    assert!(out.status.success(), "{out:?}");
    let text = String::from_utf8(out.stdout).unwrap();
    assert!(
        text.contains("latest_session: none in this workdir\n"),
        "{text}"
    );
    assert!(text.contains("api_key: missing"), "{text}");
}

#[test]
fn an_unknown_session_fails_without_output() {
    let work = tempfile::tempdir().unwrap();
    let home = home(work.path());
    let out = bug_report(home.path(), work.path(), &["--session", "nope"], None);
    assert_eq!(out.status.code(), Some(1));
    assert!(out.stdout.is_empty());
    assert!(String::from_utf8_lossy(&out.stderr).contains("no session starts with"));
}

/// Replaces `key` in `$BAREHAND_HOME/config.json`.
fn set_config(home: &Path, key: &str, value: serde_json::Value) {
    let path = home.join("config.json");
    let mut cfg: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(&path).unwrap()).unwrap();
    cfg[key] = value;
    write(&path, &cfg.to_string());
}

#[test]
fn a_broken_config_is_reported_without_its_values() {
    let work = tempfile::tempdir().unwrap();
    let home = home(work.path());
    // serde quotes a string found where a boolean belongs.
    set_config(home.path(), "stream", "AUTHFILESECRET".into());
    write(
        &home
            .path()
            .join("sessions/20261201-000000-abcdef/config.json"),
        r#"{"no_tools": "PROMPTSECRET"}"#,
    );
    let out = bug_report(home.path(), work.path(), &["--session", "2026"], None);
    assert!(out.status.success(), "{out:?}");
    let text = String::from_utf8(out.stdout).unwrap();
    assert_clean(&text);
    assert!(
        text.contains("config: error: config.json invalid (wrong type or value at line"),
        "{text}"
    );
    assert!(
        text.contains("session_config: error: config.json invalid"),
        "{text}"
    );
    assert!(text.contains("session_meta: {"), "{text}");
}

#[test]
fn a_key_pasted_as_the_variable_name_is_hidden() {
    let work = tempfile::tempdir().unwrap();
    let home = home(work.path());
    // The second looks like a variable name: a Groq-style key.
    for key in [
        "sk-ant-ENVKEYSECRET",
        "gsk_ENVKEYSECRETabcdefghijklmnopqrstuvwxyz0123456789",
    ] {
        set_config(home.path(), "api_key_env", key.into());
        let out = bug_report(home.path(), work.path(), &[], None);
        let text = String::from_utf8(out.stdout).unwrap();
        assert_clean(&text);
        assert!(
            text.contains("(env custom name, not set, hidden)"),
            "{text}"
        );
    }
}

#[test]
fn the_default_variable_name_is_printed_set_or_not() {
    let work = tempfile::tempdir().unwrap();
    let home = home(work.path());
    set_config(home.path(), "api_key_env", "ANTHROPIC_API_KEY".into());
    let out = Command::new(env!("CARGO_BIN_EXE_barehand"))
        .arg("bug-report")
        .current_dir(work.path())
        .env("BAREHAND_HOME", home.path())
        .env_remove("ANTHROPIC_API_KEY")
        .output()
        .unwrap();
    let text = String::from_utf8(out.stdout).unwrap();
    assert!(text.contains("(env ANTHROPIC_API_KEY)\n"), "{text}");
}

#[test]
fn the_default_api_base_is_printed_whole() {
    let work = tempfile::tempdir().unwrap();
    let home = home(work.path());
    let path = home.path().join("config.json");
    write(&path, r#"{"provider": "openai-responses"}"#);
    let out = bug_report(home.path(), work.path(), &[], None);
    let text = String::from_utf8(out.stdout).unwrap();
    assert!(
        text.contains("api_base: https://api.openai.com/v1\n"),
        "{text}"
    );
}

#[test]
fn a_closed_pipe_is_not_an_error() {
    let work = tempfile::tempdir().unwrap();
    let home = home(work.path());
    let (reader, writer) = std::io::pipe().unwrap();
    drop(reader);
    let status = Command::new(env!("CARGO_BIN_EXE_barehand"))
        .arg("bug-report")
        .current_dir(work.path())
        .env("BAREHAND_HOME", home.path())
        .stdout(writer)
        .status()
        .unwrap();
    assert_eq!(status.code(), Some(0));
}

#[test]
fn a_corrupt_auth_json_is_named_but_not_quoted() {
    let work = tempfile::tempdir().unwrap();
    let home = home(work.path());
    write(
        &home.path().join("auth.json"),
        r#"{"keys": {"anthropic": ["AUTHFILESECRET"]}}"#,
    );
    let out = bug_report(home.path(), work.path(), &[], None);
    let text = String::from_utf8(out.stdout).unwrap();
    assert_clean(&text);
    assert!(
        text.contains("api_key: auth.json invalid (wrong type or value"),
        "{text}"
    );
}

#[test]
fn a_meta_that_is_not_an_object_is_reported() {
    let work = tempfile::tempdir().unwrap();
    let home = home(work.path());
    let meta = home
        .path()
        .join("sessions/20261201-000000-abcdef/.state/meta.json");
    write(&meta, r#"["TRANSCRIPTSECRET"]"#);
    let out = bug_report(home.path(), work.path(), &["--session", "2026"], None);
    assert!(out.status.success(), "{out:?}");
    let text = String::from_utf8(out.stdout).unwrap();
    assert_clean(&text);
    assert!(
        text.contains("session_meta: error: not a JSON object"),
        "{text}"
    );
}

#[test]
fn a_session_with_a_truncated_meta_can_still_be_reported() {
    let work = tempfile::tempdir().unwrap();
    let home = home(work.path());
    let meta = home
        .path()
        .join("sessions/20261201-000000-abcdef/.state/meta.json");
    write(&meta, r#"{"status": "ru"#);
    let out = bug_report(home.path(), work.path(), &["--session", "20261201"], None);
    assert!(out.status.success(), "{out:?}");
    let text = String::from_utf8(out.stdout).unwrap();
    assert_clean(&text);
    assert!(
        text.contains("session: 20261201-000000-abcdef (meta.json missing or invalid)\n"),
        "{text}"
    );
    assert!(
        text.contains("session_meta: error: invalid (unexpected end"),
        "{text}"
    );
    // Loading the session's configuration reads its transcript format from meta.json too.
    assert!(
        text.contains("session_config: error: cannot read config.json or meta.json"),
        "{text}"
    );
    // Without --session the report says that a session was left out.
    let out = bug_report(home.path(), work.path(), &[], None);
    let text = String::from_utf8(out.stdout).unwrap();
    assert!(text.contains("unreadable_sessions: 1 "), "{text}");
}

#[test]
fn malformed_meta_values_are_hidden() {
    let work = tempfile::tempdir().unwrap();
    let home = home(work.path());
    let dir = home.path().join("sessions/20261201-000000-abcdef");
    write(
        &dir.join(".state/meta.json"),
        &serde_json::json!({
            "session_id": "SUMMARYSECRET",
            "version": "CACHEKEYSECRET",
            "status": "sk-ant-AUTHMODESECRET",
            "turn": {"api_key": "ENVKEYSECRET"},
            "cost_known": "PROMPTSECRET",
            "transcript_format": "TRANSCRIPTSECRET",
            "crashes": 2,
        })
        .to_string(),
    );
    write(
        &dir.join("session.json"),
        r#"{"continued_in": "QUERYSECRET"}"#,
    );
    let out = bug_report(home.path(), work.path(), &["--session", "2026"], None);
    assert!(out.status.success(), "{out:?}");
    let text = String::from_utf8(out.stdout).unwrap();
    assert_clean(&text);
    assert!(
        text.contains(
            "latest_session: 20261201-000000-abcdef (hidden, turn 0), continued in hidden\n"
        ),
        "{text}"
    );
    for field in [
        "session_id",
        "version",
        "status",
        "turn",
        "cost_known",
        "transcript_format",
    ] {
        assert!(
            text.contains(&format!(r#""{field}":"hidden""#)),
            "{field}: {text}"
        );
    }
    assert!(text.contains(r#""crashes":2"#), "{text}");
}

#[test]
fn a_broken_config_leaves_the_workdir_unknown() {
    let work = tempfile::tempdir().unwrap();
    let home = home(work.path());
    write(&home.path().join("config.json"), "{");
    let out = bug_report(home.path(), work.path(), &[], None);
    assert!(out.status.success(), "{out:?}");
    let text = String::from_utf8(out.stdout).unwrap();
    assert!(text.contains("workdir: unknown\n"), "{text}");
    assert!(!text.contains("latest_session"), "{text}");
}

#[test]
fn a_line_break_in_a_value_cannot_end_the_block() {
    let work = tempfile::tempdir().unwrap();
    let home = home(work.path());
    let model = "m\r\n```\n# injected";
    set_config(home.path(), "model", model.into());
    write(
        &home
            .path()
            .join("sessions/20261201-000000-abcdef/config.json"),
        &serde_json::json!({"workdir": work.path(), "model": model}).to_string(),
    );
    let out = Command::new(env!("CARGO_BIN_EXE_barehand"))
        .args(["bug-report", "--session", "2026"])
        .current_dir(work.path())
        .env("BAREHAND_HOME", home.path())
        .env("TERM", "x\n```\ny")
        .output()
        .unwrap();
    assert!(out.status.success(), "{out:?}");
    let text = String::from_utf8(out.stdout).unwrap();
    let fences = text.lines().filter(|l| l.starts_with("```")).count();
    assert_eq!(fences, 2, "{text}");
    let escaped = r"model: m\r\n```\n# injected";
    assert!(text.contains(&format!("\n{escaped}\n")), "{text}");
    assert!(text.contains(&format!("\nsession_{escaped}\n")), "{text}");
    assert!(text.contains(r"TERM=x\n```\ny "), "{text}");
}

#[test]
fn google_credentials_are_found_but_not_printed() {
    let work = tempfile::tempdir().unwrap();
    let home = tempfile::tempdir().unwrap();
    write(
        &home.path().join("config.json"),
        r#"{"provider": "anthropic", "auth": "google_adc",
            "vertex": {"project": "secret-project", "location": "eu"}}"#,
    );
    let key = home.path().join("AUTHFILESECRET.json");
    let report = || {
        let out = Command::new(env!("CARGO_BIN_EXE_barehand"))
            .arg("bug-report")
            .current_dir(work.path())
            .env("BAREHAND_HOME", home.path())
            .env("GOOGLE_APPLICATION_CREDENTIALS", &key)
            .output()
            .unwrap();
        let all = [out.stdout, out.stderr].concat();
        let text = String::from_utf8(all).unwrap();
        assert_clean(&text);
        assert!(!text.contains("secret-project"), "{text}");
        text
    };
    let text = report();
    assert!(
        text.contains("api_base: https://aiplatform.eu.rep.googleapis.com\n"),
        "{text}"
    );
    assert!(
        text.contains("google_credentials: missing or not usable"),
        "{text}"
    );
    write(
        &key,
        r#"{"type": "authorized_user", "client_id": "ENVKEYSECRET", "client_secret": "ENVKEYSECRET",
            "refresh_token": "ENVKEYSECRET"}"#,
    );
    let text = report();
    assert!(text.contains("google_credentials: found\n"), "{text}");
}
