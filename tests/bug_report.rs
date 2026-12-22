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
            "api_base": "https://user:URLPASSWORD@api.example.com/v1?token=QUERYSECRET",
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
        text.contains("api_base: https://api.example.com/v1 (credentials, query hidden)\n"),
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
    assert!(text.contains("session_inflight: false\n"), "{text}");
}

#[test]
fn a_key_only_in_auth_json_is_found_but_not_printed() {
    let work = tempfile::tempdir().unwrap();
    let home = home(work.path());
    let out = bug_report(home.path(), work.path(), &[], None);
    assert!(out.status.success(), "{out:?}");
    let text = String::from_utf8(out.stdout).unwrap();
    assert_clean(&text);
    assert!(text.contains("api_key: found"), "{text}");
    // Session details only come with --session.
    assert!(!text.contains("session_meta"), "{text}");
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
        text.contains("latest_session: none in this directory\n"),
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
