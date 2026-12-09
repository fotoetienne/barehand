use std::path::Path;

use barehand::auth::{auth_file_path, resolve_api_key, save_api_key};
use barehand::config::{
    BASE_PROMPT_TEMPLATE, CacheTtl, Config, ConfigError, InterruptSignal, PricingRate,
    ProviderKind, SessionStatus, base_model, builtin_pricing, estimate_call_cost, min_cache_tokens,
    render_prompt,
};
use barehand::core::pricing::UsageTokens;
use barehand::session::{
    Session, SessionError, SessionLock, build_context_block, sha256_hex, write_bytes_atomic,
    write_json_atomic,
};
use serde_json::json;
use tempfile::TempDir;

#[test]
fn atomic_write_preserves_prior_file_on_failure_and_auth_is_0600() {
    let dir = TempDir::new().expect("tempdir");
    let target = dir.path().join("state.json");
    write_json_atomic(&target, &json!({"ok": 1})).expect("initial write");
    let before = std::fs::read(&target).expect("read before");

    // Replacing a directory path fails on rename, leaving the existing file untouched
    // when writing to an uncreatable sibling path; verify non-empty overwrite succeeds too.
    let bad_dir = dir.path().join("readonly_parent");
    std::fs::create_dir(&bad_dir).expect("mkdir");
    let bad_target = bad_dir.join("file.json");
    write_bytes_atomic(&bad_target, b"original").expect("seed bad_target");

    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        // Make parent read-only so creating a sibling temp file fails before touching target.
        std::fs::set_permissions(&bad_dir, std::fs::Permissions::from_mode(0o555))
            .expect("chmod 555");
        let err = write_bytes_atomic(&bad_target, b"corrupted");
        std::fs::set_permissions(&bad_dir, std::fs::Permissions::from_mode(0o755))
            .expect("chmod 755");
        assert!(err.is_err());
        assert_eq!(
            std::fs::read(&bad_target).expect("read intact"),
            b"original"
        );
    }

    assert_eq!(std::fs::read(&target).expect("still intact"), before);

    // auth.json created atomically with 0600 permissions on Unix
    let home = dir.path().join("barehand_home");
    let saved = save_api_key(&home, "anthropic", "sk-test-secret").expect("save_api_key");
    assert_eq!(saved, auth_file_path(&home));
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let mode = std::fs::metadata(&saved)
            .expect("metadata")
            .permissions()
            .mode()
            & 0o777;
        assert_eq!(mode, 0o600, "auth.json must have 0600 mode");
    }

    let mut cfg = Config::defaults(false);
    cfg.provider = ProviderKind::Anthropic;
    cfg.api_key_env = Some("BAREHAND_UNSET_TEST_KEY_PHASE0".to_string());
    let resolved = resolve_api_key(&cfg, &home).expect("resolve from auth.json");
    assert_eq!(resolved.as_deref(), Some("sk-test-secret"));

    // A corrupt auth.json is an error and is left untouched, so other keys aren't lost.
    std::fs::write(&saved, b"{not json").expect("corrupt auth.json");
    assert!(save_api_key(&home, "openai", "sk-other").is_err());
    assert_eq!(std::fs::read(&saved).expect("read auth.json"), b"{not json");
}

#[test]
fn headless_exit_codes_follow_spec() {
    use SessionStatus as S;
    assert_eq!(S::Done.headless_exit_code(None), 0);
    assert_eq!(S::Running.headless_exit_code(None), 1);
    assert_eq!(S::Error.headless_exit_code(None), 1);
    assert_eq!(S::StoppedMaxCost.headless_exit_code(None), 2);
    assert_eq!(
        S::Interrupted.headless_exit_code(Some(InterruptSignal::Int)),
        130
    );
    assert_eq!(
        S::Interrupted.headless_exit_code(Some(InterruptSignal::Term)),
        143
    );
    assert_eq!(S::Interrupted.headless_exit_code(None), 130);
}

#[test]
fn session_lock_returns_busy_and_does_not_unlink_on_drop() {
    let dir = TempDir::new().expect("tempdir");
    let lock_path = dir.path().join(".state").join("session.lock");

    let lock1 = SessionLock::acquire(dir.path()).expect("first lock succeeds");
    assert!(lock_path.exists());

    let err = SessionLock::acquire(dir.path()).expect_err("second lock must fail");
    assert!(matches!(err, SessionError::SessionBusy));

    drop(lock1);
    assert!(
        lock_path.exists(),
        ".state/session.lock must not be unlinked on drop"
    );

    // A child process forked by a concurrent test (the context-block test runs `git`)
    // holds a copy of every open fd until it execs, which keeps the flock held for a
    // moment after `drop`. Retry briefly so that race doesn't fail this test.
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(5);
    loop {
        match SessionLock::acquire(dir.path()) {
            Ok(_lock2) => break,
            Err(SessionError::SessionBusy) if std::time::Instant::now() < deadline => {
                std::thread::sleep(std::time::Duration::from_millis(10));
            }
            Err(err) => panic!("lock reacquirable after drop: {err:?}"),
        }
    }
}

#[test]
fn fork_creates_new_session_id_inherits_cache_key_and_copies_images() {
    let dir = TempDir::new().expect("tempdir");
    let sessions_root = dir.path().join("sessions");
    let cfg = Config::defaults(false);

    let parent = Session::create(&sessions_root, &cfg, false).expect("create parent");
    assert_ne!(parent.session_id.as_str(), parent.cache_key.as_str());
    assert_eq!(parent.cache_key.as_str().len(), 32);

    // Seed an immutable image snapshot in parent/.state/images/
    let img_bytes = b"\x89PNG\r\n\x1a\nfake";
    let img_name = format!("{}.png", sha256_hex(img_bytes));
    write_bytes_atomic(&parent.images_dir().join(&img_name), img_bytes).expect("seed image");

    // Seed a pending rollback tail; the child inherits meta.json, so it needs this too.
    let tail = br#"[{"role":"user","content":"pending"}]"#;
    write_bytes_atomic(&parent.pending_tail_path(), tail).expect("seed pending tail");

    let child = Session::fork(&parent.dir, &sessions_root).expect("fork child");
    assert_ne!(child.session_id, parent.session_id);
    assert_eq!(child.cache_key, parent.cache_key);
    assert_eq!(child.meta.cache_key, parent.meta.cache_key);
    assert_eq!(child.meta.session_id, child.session_id.as_str());
    assert_eq!(
        std::fs::read(child.images_dir().join(&img_name)).expect("copied image"),
        img_bytes
    );
    assert_eq!(
        std::fs::read(child.pending_tail_path()).expect("copied pending tail"),
        tail
    );

    // The child's prompt must point the model at the child's transcript, not the parent's.
    let child_prompt = std::fs::read_to_string(child.dir.join("prompt.md")).expect("child prompt");
    let child_tr = child.transcript_path().to_string_lossy().to_string();
    let parent_tr = parent.transcript_path().to_string_lossy().to_string();
    assert!(
        child_prompt.contains(&child_tr),
        "child prompt.md must reference the child's transcript.json"
    );
    assert!(
        !child_prompt.contains(&parent_tr),
        "child prompt.md must not reference the parent's transcript.json"
    );
}

/// A session created through a symlinked root and forked through its canonical path
/// must still have its rendered transcript path rewritten.
#[cfg(unix)]
#[test]
fn fork_through_canonical_path_rewrites_symlinked_prompt_path() {
    let dir = TempDir::new().expect("tempdir");
    let real_root = dir.path().join("real");
    std::fs::create_dir_all(&real_root).expect("real root");
    let link_root = dir.path().join("link");
    std::os::unix::fs::symlink(&real_root, &link_root).expect("symlink");

    let cfg = Config::defaults(false);
    let parent = Session::create(&link_root, &cfg, false).expect("create through symlink");
    let canonical_parent = std::fs::canonicalize(&parent.dir).expect("canonical parent");
    let canonical_root = std::fs::canonicalize(&real_root).expect("canonical root");

    let child = Session::fork(&canonical_parent, &canonical_root).expect("fork via canonical");
    let child_prompt = std::fs::read_to_string(child.dir.join("prompt.md")).expect("child prompt");
    assert!(child_prompt.contains(&child.transcript_path().to_string_lossy().to_string()));
    assert!(
        !child_prompt.contains(parent.session_id.as_str()),
        "child prompt.md must not mention the parent session directory"
    );
    assert_eq!(
        child.meta.prompt_transcript_path.as_deref(),
        Some(child.transcript_path().to_string_lossy().as_ref())
    );
}

#[test]
fn sync_under_lock_reloads_other_process_commit_cleanly() {
    let dir = TempDir::new().expect("tempdir");
    let sessions_root = dir.path().join("sessions");
    let cfg = Config::defaults(false);

    let proc_a = Session::create(&sessions_root, &cfg, true).expect("create session");
    let mut proc_b = proc_a.clone();

    // Process A writes a new turn to transcript.json and updates meta.json
    let new_tr = b"{\n \"items\": [{\"role\": \"user\", \"content\": \"hi\"}]\n}\n";
    write_bytes_atomic(&proc_a.transcript_path(), new_tr).expect("write transcript");
    let mut updated_meta = proc_a.meta.clone();
    updated_meta.turn = 1;
    updated_meta.transcript_sha = sha256_hex(new_tr);
    write_json_atomic(&proc_a.meta_path(), &updated_meta).expect("write meta");

    // Process B acquires SessionLock and syncs
    let lock = SessionLock::acquire(&proc_b.dir).expect("acquire lock");
    let reloaded = proc_b.sync(&lock).expect("sync");
    assert!(reloaded);
    assert_eq!(proc_b.meta.turn, 1);
    assert_eq!(proc_b.meta.transcript_edits, 0);
    assert!(!proc_b.meta.transcript_edit_pending);
}

#[test]
fn context_block_respects_trust_boundary_and_outermost_first_order() {
    let dir = TempDir::new().expect("tempdir");
    let repo = dir.path().join("repo");
    let sub = repo.join("crates").join("sub");
    std::fs::create_dir_all(&sub).expect("mkdir sub");

    // Initialize a real git repo so git_root walk is exercised (with -c core.fsmonitor=false)
    let status = std::process::Command::new("git")
        .args(["init", "-q"])
        .env("GIT_CONFIG_NOSYSTEM", "1")
        .env("GIT_CONFIG_GLOBAL", "/dev/null")
        .current_dir(&repo)
        .status()
        .expect("git init");
    assert!(status.success());

    std::fs::write(repo.join("AGENTS.md"), "ROOT_INSTR").expect("root AGENTS");
    std::fs::write(sub.join("CLAUDE.md"), "SUB_INSTR").expect("sub CLAUDE");

    let home = dir.path().join("barehand_home");
    std::fs::create_dir_all(home.join("skills").join("shared")).expect("user skill dir");
    std::fs::write(home.join("AGENTS.md"), "USER_GLOBAL_INSTR").expect("user AGENTS");
    std::fs::write(
        home.join("skills").join("shared").join("SKILL.md"),
        "---\nname: shared\ndescription: user version\n---\nbody\n",
    )
    .expect("user skill");

    std::fs::create_dir_all(repo.join(".agents").join("skills").join("shared"))
        .expect("proj skill dir");
    std::fs::write(
        repo.join(".agents")
            .join("skills")
            .join("shared")
            .join("SKILL.md"),
        "---\nname: shared\ndescription: project override\n---\nbody\n",
    )
    .expect("proj skill");

    std::fs::create_dir_all(repo.join(".agents").join("skills").join("hidden"))
        .expect("hidden skill dir");
    std::fs::write(
        repo.join(".agents")
            .join("skills")
            .join("hidden")
            .join("SKILL.md"),
        "---\nname: hidden\ndescription: disabled\ndisable-model-invocation: true\n---\nbody\n",
    )
    .expect("hidden skill");

    let cfg = Config::defaults(true);

    // Untrusted: omits project instructions & project skills, keeps user instructions & user skill
    let untrusted = build_context_block(&sub, &home, false, &cfg);
    assert!(untrusted.contains("USER_GLOBAL_INSTR"));
    assert!(untrusted.contains("user version"));
    assert!(!untrusted.contains("ROOT_INSTR"));
    assert!(!untrusted.contains("SUB_INSTR"));
    assert!(!untrusted.contains("project override"));

    // Trusted: includes root before sub (outermost-first), project overrides user skill, hides disabled
    let trusted = build_context_block(&sub, &home, true, &cfg);
    let root_pos = trusted.find("ROOT_INSTR").expect("root instr present");
    let sub_pos = trusted.find("SUB_INSTR").expect("sub instr present");
    assert!(root_pos < sub_pos, "must load outermost-first");
    assert!(trusted.contains("project override"));
    assert!(!trusted.contains("user version"));
    assert!(!trusted.contains("disabled"));
}

#[test]
fn pricing_min_cache_tokens_config_overlay_and_prompt_rendering() {
    assert_eq!(
        base_model("openrouter/anthropic/claude-opus-4-6:beta"),
        "claude-opus-4-6"
    );
    assert_eq!(base_model("us.claude-sonnet-5"), "claude-sonnet-5");

    let cfg = Config::defaults(false);
    assert_eq!(cfg.cache_stride, 20);
    assert!(!cfg.prompt_cache_hint);
    assert!(Config::defaults(true).prompt_cache_hint);

    // Per-model min_cache_tokens table
    assert_eq!(min_cache_tokens(&cfg, "claude-opus-4-6"), 4096);
    assert_eq!(min_cache_tokens(&cfg, "claude-opus-4-5"), 4096);
    assert_eq!(min_cache_tokens(&cfg, "claude-haiku-4-5"), 4096);
    assert_eq!(min_cache_tokens(&cfg, "claude-opus-4-7"), 2048);
    assert_eq!(min_cache_tokens(&cfg, "claude-sonnet-5"), 1024);
    assert_eq!(min_cache_tokens(&cfg, "claude-opus-4-8"), 1024);
    assert_eq!(min_cache_tokens(&cfg, "claude-sonnet-4-6"), 1024);
    assert_eq!(min_cache_tokens(&cfg, "claude-opus-5-5"), 512);
    assert_eq!(min_cache_tokens(&cfg, "claude-fable"), 512);
    assert_eq!(min_cache_tokens(&cfg, "claude-mythos"), 512);

    // Anthropic long_above = 200_000, OpenAI = 272_000
    assert_eq!(
        builtin_pricing("claude-sonnet-4-6")
            .expect("sonnet")
            .long_above,
        Some(200_000)
    );
    assert_eq!(
        builtin_pricing("gpt-5.4").expect("gpt-5").long_above,
        Some(272_000)
    );
    // Smaller gpt-5 variants aren't in the table, so their cost is unknown rather than
    // billed at full gpt-5 rates.
    assert!(builtin_pricing("gpt-5").is_some());
    assert!(builtin_pricing("gpt-5-mini").is_none());
    assert!(builtin_pricing("gpt-5.4-nano").is_none());
    assert!(builtin_pricing("openai/gpt-5-mini").is_none());

    // Unrounded f64 cost accumulation with separate 5m and 1h write counts
    let mut anth_cfg = Config::defaults(false);
    anth_cfg.cache_ttl = CacheTtl::FiveMin;
    let usage = UsageTokens {
        input_tokens: 10_000,
        cached_tokens: 2_000,
        cache_write_tokens: 3_000,
        cache_write_5m_tokens: 1_000,
        cache_write_1h_tokens: 2_000,
        output_tokens: 500,
    };
    let cost = estimate_call_cost(&anth_cfg, "claude-sonnet-4-6", &usage).expect("cost");
    let expected = (5_000.0 * 3.0 + 2_000.0 * 0.30 + 1_000.0 * 3.75 + 2_000.0 * 6.0 + 500.0 * 15.0)
        / 1_000_000.0;
    assert!((cost - expected).abs() < 1e-12);

    // Partial overlay preserves defaults & validates bounds
    let overlaid = Config::from_json_overlay(r#"{"provider":"anthropic","cache_ttl":"1h"}"#, false)
        .expect("overlay");
    assert_eq!(overlaid.provider, ProviderKind::Anthropic);
    assert_eq!(overlaid.cache_ttl, CacheTtl::OneHour);
    assert_eq!(overlaid.cache_stride, 20);
    assert_eq!(overlaid.bash_timeout_s, 120);
    assert!(Config::from_json_overlay(r#"{"cache_stride":0}"#, false).is_err());
    assert!(Config::from_json_overlay(r#"{"bash_timeout_s":0}"#, false).is_err());

    // Exact per-provider {image_part} and single-pass substitution when path contains {image_part}
    let tricky_path = Path::new("/tmp/{image_part}/transcript.json")
        .to_string_lossy()
        .to_string();
    let rendered_resp = render_prompt(
        BASE_PROMPT_TEMPLATE,
        &tricky_path,
        ProviderKind::OpenaiResponses,
        false,
        false,
    );
    assert!(rendered_resp.contains("/tmp/{image_part}/transcript.json"));
    assert!(rendered_resp.contains("native input_image parts"));
    assert!(!rendered_resp.contains("Prompt caching matches"));

    let rendered_anth = render_prompt(
        BASE_PROMPT_TEMPLATE,
        "/sess/transcript.json",
        ProviderKind::Anthropic,
        true,
        true,
    );
    assert!(rendered_anth.contains("native image blocks"));
    assert!(
        rendered_anth.contains("Prompt caching matches from the start of /sess/transcript.json")
    );
    assert!(rendered_anth.contains("hands control back to the user"));

    let rendered_chat = render_prompt(
        BASE_PROMPT_TEMPLATE,
        "/sess/transcript.json",
        ProviderKind::OpenaiChat,
        false,
        false,
    );
    assert!(rendered_chat.contains("native image_url parts"));
}

fn rate_with_input(input: f64) -> PricingRate {
    PricingRate {
        input,
        cached_input: input * 0.1,
        cache_write: None,
        cache_write_1h: None,
        output: input * 4.0,
        long: None,
        long_above: None,
    }
}

#[test]
fn pricing_per_token_overlay_parsing_and_model_isolation() {
    let default_cfg = Config::defaults(false);
    assert!(default_cfg.pricing_per_token.is_empty());

    let omitted = Config::from_json_overlay(r#"{"provider":"anthropic"}"#, false).expect("omitted");
    assert!(omitted.pricing_per_token.is_empty());

    let raw = r#"{
        "pricing_per_token": {
            "gpt-5-mini": {
                "input": 0.00000025,
                "cached_input": 0.000000025,
                "output": 0.000002,
                "long_above": 128000,
                "long": {
                    "input": 0.0000005,
                    "cached_input": 0.00000005,
                    "output": 0.000004
                }
            }
        }
    }"#;
    let cfg = Config::from_json_overlay(raw, false).expect("overlay pricing map");
    assert_eq!(cfg.pricing_per_token.len(), 1);
    assert!(cfg.pricing_per_token.contains_key("gpt-5-mini"));

    let usage = UsageTokens {
        input_tokens: 1_000_000,
        cached_tokens: 0,
        cache_write_tokens: 0,
        cache_write_5m_tokens: 0,
        cache_write_1h_tokens: 0,
        output_tokens: 1_000_000,
    };

    // Configured model uses its override (here exceeding long_above = 128_000 -> long tier).
    let mini_cost = estimate_call_cost(&cfg, "gpt-5-mini", &usage).expect("mini cost");
    assert!((mini_cost - (0.5 + 4.0)).abs() < 1e-12);

    // Another model in the same config falls back to builtin_pricing (sonnet long tier: $6 + $22.5).
    let sonnet_cost = estimate_call_cost(&cfg, "claude-sonnet-4-6", &usage).expect("sonnet cost");
    assert!((sonnet_cost - (6.0 + 22.5)).abs() < 1e-12);

    // Unconfigured model with no builtin pricing stays unknown.
    assert!(estimate_call_cost(&cfg, "gpt-5.4-nano", &usage).is_none());

    // Null or legacy single-object pricing_per_token is rejected.
    assert!(Config::from_json_overlay(r#"{"pricing_per_token":null}"#, false).is_err());
    assert!(
        Config::from_json_overlay(
            r#"{"pricing_per_token":{"input":0.001,"cached_input":0.0001,"output":0.002}}"#,
            false
        )
        .is_err()
    );
}

#[test]
fn pricing_per_token_lookup_precedence_and_case_insensitivity() {
    let usage = UsageTokens {
        input_tokens: 1_000_000,
        cached_tokens: 0,
        cache_write_tokens: 0,
        cache_write_5m_tokens: 0,
        cache_write_1h_tokens: 0,
        output_tokens: 0,
    };
    let model = "openrouter/anthropic/claude-sonnet-4-6";

    let mut cfg = Config::defaults(false);
    cfg.pricing_per_token
        .insert(model.to_string(), rate_with_input(100.0 / 1_000_000.0));
    cfg.pricing_per_token.insert(
        "OpenRouter/Anthropic/Claude-Sonnet-4-6".to_string(),
        rate_with_input(80.0 / 1_000_000.0),
    );
    cfg.pricing_per_token.insert(
        "claude-sonnet-4-6".to_string(),
        rate_with_input(60.0 / 1_000_000.0),
    );
    cfg.pricing_per_token.insert(
        "Claude-Sonnet-4-6".to_string(),
        rate_with_input(40.0 / 1_000_000.0),
    );
    cfg.pricing_per_token
        .insert("*".to_string(), rate_with_input(20.0 / 1_000_000.0));

    // 1. Exact key match on model.trim() (including surrounding whitespace).
    let c1 = estimate_call_cost(&cfg, "  openrouter/anthropic/claude-sonnet-4-6  ", &usage)
        .expect("exact full");
    assert!((c1 - 100.0).abs() < 1e-12);

    // 2. Case-insensitive match on model.trim() beats exact base_model.
    cfg.pricing_per_token.remove(model);
    let c2 = estimate_call_cost(&cfg, model, &usage).expect("ci full");
    assert!((c2 - 80.0).abs() < 1e-12);

    // 3. Exact key match on base_model(model) beats case-insensitive base_model and "*".
    cfg.pricing_per_token
        .remove("OpenRouter/Anthropic/Claude-Sonnet-4-6");
    let c3 = estimate_call_cost(&cfg, model, &usage).expect("exact base");
    assert!((c3 - 60.0).abs() < 1e-12);

    // 4. Case-insensitive match on base_model(model) beats "*".
    cfg.pricing_per_token.remove("claude-sonnet-4-6");
    let c4 = estimate_call_cost(&cfg, model, &usage).expect("ci base");
    assert!((c4 - 40.0).abs() < 1e-12);

    // 5. Wildcard "*" beats builtin_pricing.
    cfg.pricing_per_token.remove("Claude-Sonnet-4-6");
    let c5 = estimate_call_cost(&cfg, model, &usage).expect("wildcard");
    assert!((c5 - 20.0).abs() < 1e-12);

    // 6. Falls back to builtin_pricing (sonnet long tier > 200k input => $6/M).
    cfg.pricing_per_token.remove("*");
    let c6 = estimate_call_cost(&cfg, model, &usage).expect("builtin");
    assert!((c6 - 6.0).abs() < 1e-12);

    // Case-insensitive matching on both full model string and base_model(model) with gateway/variant suffixes.
    let mut ci_cfg = Config::defaults(false);
    ci_cfg.pricing_per_token.insert(
        "MyGateway/Custom-Model:v1".to_string(),
        rate_with_input(12.0 / 1_000_000.0),
    );
    ci_cfg
        .pricing_per_token
        .insert("GPT-5-MINI".to_string(), rate_with_input(7.0 / 1_000_000.0));
    let full_ci = estimate_call_cost(&ci_cfg, "mygateway/custom-model:v1", &usage)
        .expect("full case-insensitive");
    assert!((full_ci - 12.0).abs() < 1e-12);
    let base_ci = estimate_call_cost(&ci_cfg, "openai/us.gpt-5-mini:free", &usage)
        .expect("base case-insensitive");
    assert!((base_ci - 7.0).abs() < 1e-12);
}

#[test]
fn pricing_per_token_validation_rejects_negative_and_non_finite_rates() {
    let valid_rate = PricingRate {
        input: 0.0,
        cached_input: 0.0,
        cache_write: Some(0.0),
        cache_write_1h: Some(0.0),
        output: 0.0,
        long: Some(Box::new(PricingRate {
            input: 1e-6,
            cached_input: 1e-7,
            cache_write: Some(2e-6),
            cache_write_1h: Some(3e-6),
            output: 5e-6,
            long: None,
            long_above: None,
        })),
        long_above: Some(200_000),
    };
    let mut ok_cfg = Config::defaults(false);
    ok_cfg
        .pricing_per_token
        .insert("free-model".to_string(), valid_rate.clone());
    ok_cfg.validate().expect("zero and positive rates valid");

    type RateMutator = fn(&mut PricingRate, f64);
    let bad_values = [-1e-9, f64::NAN, f64::INFINITY, f64::NEG_INFINITY];
    let mutators: [(&str, RateMutator); 5] = [
        ("input", |r, v| r.input = v),
        ("cached_input", |r, v| r.cached_input = v),
        ("output", |r, v| r.output = v),
        ("cache_write", |r, v| r.cache_write = Some(v)),
        ("cache_write_1h", |r, v| r.cache_write_1h = Some(v)),
    ];

    for (field, mutate) in mutators {
        for bad in bad_values {
            // Top-level rejection
            let mut top = valid_rate.clone();
            mutate(&mut top, bad);
            let mut cfg = Config::defaults(false);
            cfg.pricing_per_token.insert("test-model".to_string(), top);
            assert!(
                matches!(cfg.validate(), Err(ConfigError::Validation(_))),
                "expected top-level {field}={bad} to fail validation"
            );

            // Nested `long` tier rejection
            let mut nested = valid_rate.clone();
            mutate(nested.long.as_deref_mut().expect("long tier"), bad);
            let mut cfg_long = Config::defaults(false);
            cfg_long
                .pricing_per_token
                .insert("test-model".to_string(), nested);
            assert!(
                matches!(cfg_long.validate(), Err(ConfigError::Validation(_))),
                "expected long.{field}={bad} to fail validation"
            );
        }
    }

    // Negative rates are also rejected through Config::from_json_overlay.
    assert!(matches!(
        Config::from_json_overlay(
            r#"{"pricing_per_token":{"m":{"input":-0.01,"cached_input":0.0,"output":0.0}}}"#,
            false
        ),
        Err(ConfigError::Validation(_))
    ));
    assert!(matches!(
        Config::from_json_overlay(
            r#"{"pricing_per_token":{"m":{"input":0.01,"cached_input":0.0,"output":0.0,"long":{"input":0.01,"cached_input":0.0,"output":0.0,"cache_write_1h":-0.001}}}}"#,
            false
        ),
        Err(ConfigError::Validation(_))
    ));
}
