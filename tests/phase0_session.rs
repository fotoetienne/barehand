use std::path::Path;

use barehand::agent::Agent;
use barehand::auth::{auth_file_path, resolve_api_key, save_api_key};
use barehand::config::{
    BASE_PROMPT_TEMPLATE, CacheTtl, Config, ConfigError, HookSpec, HooksConfig, InterruptSignal,
    PricingModifiers, PricingRate, ProviderKind, SessionStatus, USER_LEVEL_ONLY_KEYS, base_model,
    builtin_pricing, builtin_pricing_with, estimate_call_cost, min_cache_tokens, render_prompt,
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
    assert_eq!(
        S::Interrupted.headless_exit_code(Some(InterruptSignal::Hup)),
        129
    );
    assert_eq!(S::Interrupted.headless_exit_code(None), 130);
    // A signal that came too late to interrupt the run.
    for (signal, code) in [
        (InterruptSignal::Int, 130),
        (InterruptSignal::Term, 143),
        (InterruptSignal::Hup, 129),
    ] {
        for status in [
            S::Done,
            S::StoppedMaxTurns,
            S::StoppedMaxCost,
            S::StoppedRefusal,
            S::StoppedIncomplete,
            S::ContextFull,
        ] {
            assert_eq!(status.headless_exit_code(Some(signal)), code, "{status:?}");
        }
        for status in [S::Error, S::StoppedUsageLimit, S::Running] {
            assert_eq!(status.headless_exit_code(Some(signal)), 1, "{status:?}");
        }
    }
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

    SessionLock::acquire(dir.path()).expect("lock reacquirable after drop");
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

    // Seed the rollback target; the child inherits meta.json, so it needs this too.
    let last_good = br#"{"items":[{"role":"user","content":"accepted"}]}"#;
    write_bytes_atomic(&parent.last_good_path(), last_good).expect("seed last_good");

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
        std::fs::read(child.last_good_path()).expect("copied last_good"),
        last_good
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
    let untrusted = build_context_block(&sub, None, &home, false, &cfg);
    assert!(untrusted.contains("USER_GLOBAL_INSTR"));
    assert!(untrusted.contains("user version"));
    assert!(!untrusted.contains("ROOT_INSTR"));
    assert!(!untrusted.contains("SUB_INSTR"));
    assert!(!untrusted.contains("project override"));

    // Trusted: includes root before sub (outermost-first), project overrides user skill, hides disabled
    let trusted = build_context_block(&sub, None, &home, true, &cfg);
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

    // The default Anthropic model must also have known pricing.
    assert_eq!(ProviderKind::Anthropic.default_model(), "claude-sonnet-5-5");
    assert!(builtin_pricing(ProviderKind::Anthropic.default_model()).is_some());

    // Per-model min_cache_tokens table
    assert_eq!(min_cache_tokens(&cfg, "claude-opus-4-6"), 4096);
    assert_eq!(min_cache_tokens(&cfg, "claude-opus-4-5"), 4096);
    assert_eq!(min_cache_tokens(&cfg, "claude-haiku-4-5"), 4096);
    assert_eq!(min_cache_tokens(&cfg, "claude-opus-4-7"), 2048);
    assert_eq!(min_cache_tokens(&cfg, "claude-sonnet-5"), 1024);
    assert_eq!(min_cache_tokens(&cfg, "claude-opus-4-8"), 1024);
    assert_eq!(min_cache_tokens(&cfg, "claude-sonnet-4-6"), 1024);
    assert_eq!(min_cache_tokens(&cfg, "claude-opus-5-6"), 512);
    assert_eq!(min_cache_tokens(&cfg, "claude-sonnet-5-6"), 512);
    assert_eq!(
        min_cache_tokens(&cfg, "us.anthropic.claude-sonnet-5-6"),
        512
    );
    assert_eq!(min_cache_tokens(&cfg, "Claude-Opus-5-6-latest"), 512);
    assert_eq!(min_cache_tokens(&cfg, "claude-opus-5-5"), 512);
    assert_eq!(min_cache_tokens(&cfg, "claude-sonnet-5-5"), 512);
    assert_eq!(min_cache_tokens(&cfg, "claude-fable"), 512);
    assert_eq!(min_cache_tokens(&cfg, "claude-mythos"), 512);

    // Long-context tiers are per-model: Claude 4.6+ Sonnet/Opus/Fable/Mythos have flat 1M pricing,
    // Claude Haiku 5.5 switches at 100_000, and OpenAI GPT-5 switches at 272_000.
    assert_eq!(
        builtin_pricing("claude-sonnet-4-6")
            .expect("sonnet")
            .long_above,
        None
    );
    assert_eq!(
        builtin_pricing("claude-haiku-5-5")
            .expect("haiku 5.5")
            .long_above,
        Some(100_000)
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
    assert!(!overlaid.no_tools);
    let no_tools = Config::from_json_overlay(r#"{"no_tools":true}"#, false).expect("overlay");
    assert!(no_tools.no_tools);
    // Either file turns it on, and neither can turn off the other's.
    for (user, session, want) in [
        (true, false, true),
        (false, true, true),
        (false, false, false),
    ] {
        let raw = |on: bool| format!(r#"{{"no_tools":{on}}}"#);
        let loaded =
            Config::load_from_json(Some(&raw(user)), Some(&raw(session)), false).expect("layers");
        assert_eq!(loaded.config.no_tools, want, "{user} {session}");
    }
    // A `Config` serialized before the field existed still deserializes directly.
    let mut legacy = serde_json::to_value(&no_tools).expect("serialize");
    legacy.as_object_mut().expect("object").remove("no_tools");
    let legacy: Config = serde_json::from_value(legacy).expect("legacy config");
    assert!(!legacy.no_tools);
    let mut legacy = serde_json::to_value(&no_tools).expect("serialize");
    for key in ["auto_savepoint", "savepoint_lead"] {
        legacy.as_object_mut().expect("object").remove(key);
    }
    let legacy: Config = serde_json::from_value(legacy).expect("legacy config");
    assert_eq!((legacy.auto_savepoint, legacy.savepoint_lead), (false, 180));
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

fn scaled(rate: &PricingRate, f: f64) -> PricingRate {
    PricingRate {
        input: rate.input * f,
        cached_input: rate.cached_input * f,
        cache_write: rate.cache_write.map(|v| v * f),
        cache_write_1h: rate.cache_write_1h.map(|v| v * f),
        output: rate.output * f,
        long: rate.long.as_deref().map(|l| Box::new(scaled(l, f))),
        long_above: rate.long_above,
    }
}

#[test]
fn anthropic_pricing_modifiers_apply_fast_geo_and_regional_premiums() {
    let per = |n: f64| n / 1_000_000.0;
    let fast = PricingModifiers {
        fast: true,
        inference_geo_us: false,
    };
    let geo = PricingModifiers {
        fast: false,
        inference_geo_us: true,
    };
    let both = PricingModifiers {
        fast: true,
        inference_geo_us: true,
    };

    // Fast mode: fast input/output rates, with the standard row's cache ratios preserved.
    for (model, input, output, read) in [
        ("claude-fable-5-2", 16.0, 80.0, 0.40),
        ("claude-mythos-5-2", 16.0, 80.0, 0.40),
        ("claude-opus-5-6", 8.0, 40.0, 0.40),
        ("claude-opus-5-5", 8.0, 40.0, 0.40),
        ("claude-opus-5", 10.0, 50.0, 1.0),
    ] {
        let r = builtin_pricing_with(model, fast).expect(model);
        assert!((r.input - per(input)).abs() < 1e-15, "{model}");
        assert!((r.output - per(output)).abs() < 1e-15, "{model}");
        assert!((r.cached_input - per(read)).abs() < 1e-15, "{model}");
        let std = builtin_pricing(model).unwrap();
        let k = input / (std.input * 1_000_000.0);
        assert!((r.cache_write.unwrap() - std.cache_write.unwrap() * k).abs() < 1e-15);
        assert!((r.cache_write_1h.unwrap() - std.cache_write_1h.unwrap() * k).abs() < 1e-15);
    }
    // Case/whitespace tolerant parsing; non-matching values are ignored.
    let mut extra = std::collections::BTreeMap::new();
    extra.insert("speed".to_string(), serde_json::json!("Fast"));
    extra.insert("inference_geo".to_string(), serde_json::json!(" us "));
    assert_eq!(PricingModifiers::from_request_extra(&extra), both);
    extra.insert("speed".to_string(), serde_json::json!("standard"));
    extra.insert("inference_geo".to_string(), serde_json::json!(true));
    assert_eq!(
        PricingModifiers::from_request_extra(&extra),
        PricingModifiers::default()
    );
    // Models without fast rates ignore the flag.
    for m in ["claude-sonnet-4-6", "claude-sonnet-5-6"] {
        assert_eq!(builtin_pricing_with(m, fast), builtin_pricing(m), "{m}");
    }

    // inference_geo=us: 1.1x for 4.6+, including Haiku 5.5's long tier; not for 4.5.
    let base = builtin_pricing("claude-haiku-5-5").unwrap();
    assert!(base.long.is_some());
    assert_eq!(
        builtin_pricing_with("claude-haiku-5-5", geo),
        Some(scaled(&base, 1.1))
    );
    for m in ["claude-opus-4-6", "claude-opus-5-6", "claude-sonnet-5-6"] {
        assert_eq!(
            builtin_pricing_with(m, geo),
            Some(scaled(&builtin_pricing(m).unwrap(), 1.1)),
            "{m}"
        );
    }
    for m in [
        "claude-opus-4-5",
        "claude-sonnet-4-5",
        "claude-haiku-4-5",
        "claude-opus-4-1",
    ] {
        assert_eq!(builtin_pricing_with(m, geo), builtin_pricing(m), "{m}");
    }

    // Regional profiles: 1.1x for 4.5+, none for older models or global profiles.
    assert_eq!(
        builtin_pricing("us.anthropic.claude-sonnet-4-5-20250929-v1:0"),
        Some(scaled(&builtin_pricing("claude-sonnet-4-5").unwrap(), 1.1))
    );
    assert_eq!(
        builtin_pricing("eu.anthropic.claude-opus-4-1-20250805-v1:0"),
        builtin_pricing("claude-opus-4-1")
    );
    assert_eq!(
        builtin_pricing("global.anthropic.claude-opus-5-5"),
        builtin_pricing("claude-opus-5-5")
    );

    // Fast + geo stacks multiplicatively on the fast rate; geo + regional applies once.
    let fast_rate = builtin_pricing_with("claude-opus-5-5", fast).unwrap();
    assert_eq!(
        builtin_pricing_with("claude-opus-5-5", both),
        Some(scaled(&fast_rate, 1.1))
    );
    assert_eq!(
        builtin_pricing_with("us.anthropic.claude-opus-5-5", geo),
        builtin_pricing("us.anthropic.claude-opus-5-5")
    );
}

#[test]
fn estimate_call_cost_reads_speed_and_inference_geo_from_request_extra() {
    let usage = UsageTokens {
        input_tokens: 1_000_000,
        ..Default::default()
    };
    let mut cfg = Config::default();
    let base = estimate_call_cost(&cfg, "claude-opus-5-5", &usage).unwrap();
    cfg.request_extra.insert("speed".into(), "fast".into());
    let fast = estimate_call_cost(&cfg, "claude-opus-5-5", &usage).unwrap();
    assert!(
        (base - 4.0).abs() < 1e-9 && (fast - 8.0).abs() < 1e-9,
        "{base} {fast}"
    );
    cfg.request_extra
        .insert("inference_geo".into(), "us".into());
    let both = estimate_call_cost(&cfg, "claude-opus-5-5", &usage).unwrap();
    assert!((both - 8.8).abs() < 1e-9, "{both}");
}

#[test]
fn anthropic_builtin_pricing_table_matches_listed_rates() {
    // (input, cache_write_5m, cache_write_1h, cache_read, output) in USD per MTok.
    type Tier = (f64, f64, f64, f64, f64);
    type LongTier = (u64, Tier);
    type PricingCase = (&'static str, Tier, Option<LongTier>);
    let cases: &[PricingCase] = &[
        ("claude-fable-5-2", (8.0, 10.0, 16.0, 0.20, 40.0), None),
        ("claude-mythos-5-2", (8.0, 10.0, 16.0, 0.20, 40.0), None),
        ("claude-fable-5-1", (10.0, 12.50, 20.0, 0.25, 50.0), None),
        ("claude-mythos-5-1", (10.0, 12.50, 20.0, 0.25, 50.0), None),
        ("claude-fable-5", (10.0, 12.50, 20.0, 1.0, 50.0), None),
        ("claude-mythos-5", (10.0, 12.50, 20.0, 1.0, 50.0), None),
        ("claude-opus-5-6", (4.0, 5.0, 8.0, 0.20, 20.0), None),
        ("claude-opus-5-5", (4.0, 5.0, 8.0, 0.20, 20.0), None),
        ("claude-opus-5", (5.0, 6.25, 10.0, 0.50, 25.0), None),
        ("claude-opus-4-8", (5.0, 6.25, 10.0, 0.50, 25.0), None),
        ("claude-opus-4-7", (5.0, 6.25, 10.0, 0.50, 25.0), None),
        ("claude-opus-4-6", (5.0, 6.25, 10.0, 0.50, 25.0), None),
        ("claude-opus-4-5", (5.0, 6.25, 10.0, 0.50, 25.0), None),
        ("claude-opus-4-1", (15.0, 18.75, 30.0, 1.50, 75.0), None),
        ("claude-opus-4", (15.0, 18.75, 30.0, 1.50, 75.0), None),
        ("claude-sonnet-5-6", (2.0, 2.50, 4.0, 0.10, 10.0), None),
        ("claude-sonnet-5-5", (2.0, 2.50, 4.0, 0.10, 10.0), None),
        ("claude-sonnet-5", (2.0, 2.50, 4.0, 0.20, 10.0), None),
        ("claude-sonnet-4-6", (3.0, 3.75, 6.0, 0.30, 15.0), None),
        ("claude-sonnet-4-5", (3.0, 3.75, 6.0, 0.30, 15.0), None),
        ("claude-sonnet-4", (3.0, 3.75, 6.0, 0.30, 15.0), None),
        (
            "claude-haiku-5-5",
            (0.10, 0.125, 0.20, 0.01, 0.50),
            Some((100_000, (0.50, 0.625, 1.0, 0.05, 2.50))),
        ),
        ("claude-haiku-4-5", (1.0, 1.25, 2.0, 0.10, 5.0), None),
    ];

    let assert_tier =
        |model: &str, label: &str, rate: &barehand::config::PricingRate, exp: Tier| {
            let per_m = |n: f64| n / 1_000_000.0;
            let eps = 1e-15;
            assert!(
                (rate.input - per_m(exp.0)).abs() < eps,
                "{model} ({label}) input mismatch: got {}, expected {}",
                rate.input,
                per_m(exp.0)
            );
            assert!(
                (rate.cache_write.expect("cache_write") - per_m(exp.1)).abs() < eps,
                "{model} ({label}) 5m write mismatch: got {:?}, expected {}",
                rate.cache_write,
                per_m(exp.1)
            );
            assert!(
                (rate.cache_write_1h.expect("cache_write_1h") - per_m(exp.2)).abs() < eps,
                "{model} ({label}) 1h write mismatch: got {:?}, expected {}",
                rate.cache_write_1h,
                per_m(exp.2)
            );
            assert!(
                (rate.cached_input - per_m(exp.3)).abs() < eps,
                "{model} ({label}) cache read mismatch: got {}, expected {}",
                rate.cached_input,
                per_m(exp.3)
            );
            assert!(
                (rate.output - per_m(exp.4)).abs() < eps,
                "{model} ({label}) output mismatch: got {}, expected {}",
                rate.output,
                per_m(exp.4)
            );
        };

    for &(model, standard, long) in cases {
        let rate = builtin_pricing(model)
            .unwrap_or_else(|| panic!("expected built-in pricing for {model}"));
        assert_tier(model, "standard", &rate, standard);
        match long {
            Some((threshold, long_exp)) => {
                assert_eq!(
                    rate.long_above,
                    Some(threshold),
                    "{model} long_above mismatch"
                );
                let long_rate = rate
                    .long
                    .as_deref()
                    .unwrap_or_else(|| panic!("{model} expected long tier"));
                assert_tier(model, "long", long_rate, long_exp);
                assert_eq!(long_rate.long, None);
                assert_eq!(long_rate.long_above, None);
            }
            None => {
                assert_eq!(rate.long_above, None, "{model} should have no long_above");
                assert_eq!(rate.long, None, "{model} should have no long tier");
            }
        }
    }

    // Gateway prefixes, dated snapshots, Bedrock -v1:0 suffixes, and Vertex @YYYYMMDD suffixes
    // resolve to the exact same pricing entries as the canonical model ID.
    let gateway_equivalents = [
        ("us.anthropic.claude-opus-5-5", "claude-opus-5-5"),
        ("anthropic/claude-haiku-5-5", "claude-haiku-5-5"),
        ("global.anthropic.claude-fable-5-2", "claude-fable-5-2"),
        ("eu.anthropic.claude-sonnet-5-5", "claude-sonnet-5-5"),
        ("apac.anthropic.claude-opus-5-5", "claude-opus-5-5"),
        (
            "au.anthropic.claude-sonnet-4-5-20250929-v1:0",
            "claude-sonnet-4-5",
        ),
        (
            "jp.anthropic.claude-haiku-4-5-20251001-v1:0",
            "claude-haiku-4-5",
        ),
        ("us-gov.anthropic.claude-opus-4-6-v1", "claude-opus-4-6"),
        (
            "openrouter/anthropic/claude-sonnet-5:beta",
            "claude-sonnet-5",
        ),
        ("bedrock/us.anthropic.claude-opus-4-8", "claude-opus-4-8"),
        ("anthropic.claude-opus-4-6-v1", "claude-opus-4-6"),
        (
            "us.anthropic.claude-haiku-4-5-20251001-v1:0",
            "claude-haiku-4-5",
        ),
        ("claude-haiku-4-5@20251001", "claude-haiku-4-5"),
        ("claude-opus-5-5-latest", "claude-opus-5-5"),
        ("claude-opus-4-20250514", "claude-opus-4"),
        ("claude-sonnet-4-5-20250929", "claude-sonnet-4-5"),
        ("US.Anthropic.Claude-Opus-5-5", "claude-opus-5-5"),
        ("us.anthropic.claude-opus-5-6", "claude-opus-5-6"),
        ("eu.anthropic.claude-opus-5-6", "claude-opus-5-6"),
        ("apac.anthropic.claude-opus-5-6", "claude-opus-5-6"),
        ("global.anthropic.claude-opus-5-6", "claude-opus-5-6"),
        ("claude-opus-5-6-latest", "claude-opus-5-6"),
        ("claude-opus-5-6-20261221", "claude-opus-5-6"),
        ("US.Anthropic.Claude-Opus-5-6", "claude-opus-5-6"),
        ("us.anthropic.claude-sonnet-5-6", "claude-sonnet-5-6"),
        ("eu.anthropic.claude-sonnet-5-6", "claude-sonnet-5-6"),
        ("apac.anthropic.claude-sonnet-5-6", "claude-sonnet-5-6"),
        ("global.anthropic.claude-sonnet-5-6", "claude-sonnet-5-6"),
        ("claude-sonnet-5-6-latest", "claude-sonnet-5-6"),
        ("claude-sonnet-5-6-20261221", "claude-sonnet-5-6"),
        ("US.Anthropic.Claude-Sonnet-5-6", "claude-sonnet-5-6"),
    ];
    for (prefixed, canonical) in gateway_equivalents {
        // Regional and multi-region profiles carry a 10% premium over global rates.
        let lower = prefixed.to_ascii_lowercase();
        let regional = ["us.", "eu.", "apac.", "au.", "jp.", "us-gov."]
            .iter()
            .any(|r| lower.starts_with(r) || lower.contains(&format!("/{r}")));
        let mut expected = builtin_pricing(canonical).expect("canonical");
        if regional {
            expected = scaled(&expected, 1.1);
        }
        assert_eq!(
            builtin_pricing(prefixed),
            Some(expected),
            "{prefixed} should resolve to {canonical}"
        );
    }

    // Unknown minor versions, unlisted models, and unrecognized suffixes must report
    // unknown cost (None) instead of falling back to another model's prefix.
    for unknown in [
        "claude-opus-5-7",
        "claude-opus-4-9",
        "claude-sonnet-5-7",
        "claude-haiku-5",
        "claude-mythos-preview",
        "claude-3-7-sonnet",
        "claude-3-5-haiku",
        "claude-opus-5@",
        "claude-opus-5@fast",
        "claude-opus-5-20260101-fast",
        "claude-opus-5-v1-fast",
        "claude-opus-5-latest-preview",
        "claude-opus-5-v",
        "claude-opus-5-202601",
        "🎉",
        "é.anthropic.claude-opus-5-5",
    ] {
        assert_eq!(
            builtin_pricing(unknown),
            None,
            "{unknown} should not match another model's prefix"
        );
    }
}

fn flat_rate(input_per_m: f64) -> PricingRate {
    PricingRate {
        input: input_per_m / 1_000_000.0,
        cached_input: 0.0,
        cache_write: None,
        cache_write_1h: None,
        output: 0.0,
        long: None,
        long_above: None,
    }
}

#[test]
fn pricing_override_per_model_and_overlay_defaults() {
    // Omitting pricing_per_token preserves the empty map default.
    let omitted =
        Config::from_json_overlay(r#"{"provider":"anthropic"}"#, false).expect("omitted overlay");
    assert!(omitted.pricing_per_token.is_empty());

    // Overriding one model (gpt-5-mini) bills it at the configured rate while another
    // model in the same config (claude-sonnet-4-6) still falls back to builtin_pricing.
    let raw = r#"{
        "pricing_per_token": {
            "gpt-5-mini": {
                "input": 0.00000025,
                "cached_input": 0.000000025,
                "output": 0.000002,
                "long_above": 100000,
                "long": {
                    "input": 0.0000005,
                    "cached_input": 0.00000005,
                    "output": 0.000004
                }
            }
        }
    }"#;
    let cfg = Config::from_json_overlay(raw, false).expect("pricing overlay");
    assert_eq!(cfg.pricing_per_token.len(), 1);
    assert!(cfg.pricing_per_token.contains_key("gpt-5-mini"));

    let usage = UsageTokens {
        input_tokens: 10_000,
        cached_tokens: 2_000,
        output_tokens: 1_000,
        ..Default::default()
    };

    let mini_cost = estimate_call_cost(&cfg, "gpt-5-mini", &usage).expect("gpt-5-mini override");
    let expected_mini = 8_000.0 * 0.00000025 + 2_000.0 * 0.000000025 + 1_000.0 * 0.000002;
    assert!((mini_cost - expected_mini).abs() < 1e-12);

    // Long tier activates above long_above.
    let long_usage = UsageTokens {
        input_tokens: 100_001,
        output_tokens: 1_000,
        ..Default::default()
    };
    let mini_long = estimate_call_cost(&cfg, "gpt-5-mini", &long_usage).expect("long tier");
    let expected_long = 100_001.0 * 0.0000005 + 1_000.0 * 0.000004;
    assert!((mini_long - expected_long).abs() < 1e-12);

    // Unrelated model in the same config falls back to builtin_pricing.
    let sonnet_cost =
        estimate_call_cost(&cfg, "claude-sonnet-4-6", &usage).expect("sonnet builtin");
    let expected_sonnet = (8_000.0 * 3.0 + 2_000.0 * 0.30 + 1_000.0 * 15.0) / 1_000_000.0;
    assert!((sonnet_cost - expected_sonnet).abs() < 1e-12);

    // Unconfigured unknown model still returns None.
    assert!(estimate_call_cost(&cfg, "gpt-5-nano", &usage).is_none());

    // Old single-object PricingRate shape and explicit null are rejected cleanly.
    let flat_legacy = r#"{"pricing_per_token":{"input":1.0,"cached_input":0.1,"output":5.0}}"#;
    assert!(matches!(
        Config::from_json_overlay(flat_legacy, false),
        Err(ConfigError::Json(_))
    ));
    assert!(matches!(
        Config::from_json_overlay(r#"{"pricing_per_token":null}"#, false),
        Err(ConfigError::Json(_))
    ));
}

#[test]
fn pricing_override_lookup_precedence_and_case_insensitivity() {
    let usage = UsageTokens {
        input_tokens: 1_000_000,
        ..Default::default()
    };

    // Full precedence ladder: exact gateway-prefixed > base_model > "*" > builtin_pricing.
    let mut cfg = Config::defaults(false);
    cfg.pricing_per_token.insert(
        "openrouter/anthropic/claude-sonnet-4-6".to_string(),
        flat_rate(11.0),
    );
    cfg.pricing_per_token
        .insert("claude-sonnet-4-6".to_string(), flat_rate(7.0));
    cfg.pricing_per_token
        .insert("*".to_string(), flat_rate(5.0));

    // Step 1: exact match on trimmed model beats base_model, "*", and builtin.
    let exact = estimate_call_cost(&cfg, "openrouter/anthropic/claude-sonnet-4-6", &usage)
        .expect("exact gateway");
    assert!((exact - 11.0).abs() < 1e-12);

    // Leading/trailing whitespace is trimmed before exact lookup.
    let trimmed = estimate_call_cost(&cfg, "  openrouter/anthropic/claude-sonnet-4-6  ", &usage)
        .expect("trimmed exact");
    assert!((trimmed - 11.0).abs() < 1e-12);

    // Step 2: case-insensitive full model match beats exact base_model key.
    let ci_full = estimate_call_cost(&cfg, "OpenRouter/Anthropic/CLAUDE-SONNET-4-6", &usage)
        .expect("case-insensitive full");
    assert!((ci_full - 11.0).abs() < 1e-12);

    // Step 3: exact base_model match beats "*" and builtin.
    let base_exact = estimate_call_cost(&cfg, "bedrock/claude-sonnet-4-6:beta", &usage)
        .expect("exact base_model");
    assert!((base_exact - 7.0).abs() < 1e-12);

    // Step 4: case-insensitive base_model match beats "*" and builtin, including
    // region-prefixed model names with uppercase prefixes.
    let base_ci = estimate_call_cost(&cfg, "bedrock/CLAUDE-SONNET-4-6:beta", &usage)
        .expect("case-insensitive base_model");
    assert!((base_ci - 7.0).abs() < 1e-12);
    let region_ci = estimate_call_cost(&cfg, "bedrock/US.CLAUDE-SONNET-4-6:beta", &usage)
        .expect("uppercase region prefix base_model");
    assert!((region_ci - 7.0).abs() < 1e-12);
    let region_exact =
        estimate_call_cost(&cfg, "us.claude-sonnet-4-6", &usage).expect("region prefix");
    assert!((region_exact - 7.0).abs() < 1e-12);

    // Step 5: wildcard "*" beats builtin_pricing (and covers unknown models).
    let wildcard_builtin =
        estimate_call_cost(&cfg, "claude-haiku-4-5", &usage).expect("wildcard beats builtin");
    assert!((wildcard_builtin - 5.0).abs() < 1e-12);
    let wildcard_unknown =
        estimate_call_cost(&cfg, "custom/unknown-model", &usage).expect("wildcard unknown");
    assert!((wildcard_unknown - 5.0).abs() < 1e-12);

    // Step 6: removing "*" falls back to builtin_pricing for unmatched models.
    cfg.pricing_per_token.remove("*");
    let builtin_haiku =
        estimate_call_cost(&cfg, "claude-haiku-4-5", &usage).expect("builtin haiku");
    assert!((builtin_haiku - 1.0).abs() < 1e-12);

    // Exact match beats a differently-cased sibling key for both full model and base_model.
    let mut case_cfg = Config::defaults(false);
    case_cfg
        .pricing_per_token
        .insert("GPT-5-Mini".to_string(), flat_rate(2.0));
    case_cfg
        .pricing_per_token
        .insert("gpt-5-mini".to_string(), flat_rate(4.0));
    let exact_lower = estimate_call_cost(&case_cfg, "gpt-5-mini", &usage).expect("exact lower");
    assert!((exact_lower - 4.0).abs() < 1e-12);
    let exact_mixed = estimate_call_cost(&case_cfg, "GPT-5-Mini", &usage).expect("exact mixed");
    assert!((exact_mixed - 2.0).abs() < 1e-12);
    let exact_base_lower =
        estimate_call_cost(&case_cfg, "openai/gpt-5-mini", &usage).expect("exact base lower");
    assert!((exact_base_lower - 4.0).abs() < 1e-12);

    // Mixed-case config key matched case-insensitively by lowercase queries (full and base_model).
    let mut mixed_only = Config::defaults(false);
    mixed_only
        .pricing_per_token
        .insert("GPT-5-Mini".to_string(), flat_rate(2.0));
    let ci_lower_full =
        estimate_call_cost(&mixed_only, "gpt-5-mini", &usage).expect("ci lower full");
    assert!((ci_lower_full - 2.0).abs() < 1e-12);
    let ci_lower_base =
        estimate_call_cost(&mixed_only, "openai/gpt-5-mini", &usage).expect("ci lower base");
    assert!((ci_lower_base - 2.0).abs() < 1e-12);

    // Even if an unvalidated Config has an empty key, empty/malformed model IDs do not match it.
    let mut unvalidated = Config::defaults(false);
    unvalidated
        .pricing_per_token
        .insert(String::new(), flat_rate(99.0));
    assert!(estimate_call_cost(&unvalidated, "", &usage).is_none());
    assert!(estimate_call_cost(&unvalidated, "openrouter/", &usage).is_none());
}

#[test]
fn pricing_override_validation_rejects_negative_and_non_finite_rates() {
    // Zero rates (including nested long tier) are valid.
    let mut zero_cfg = Config::defaults(false);
    zero_cfg.pricing_per_token.insert(
        "free-local".to_string(),
        PricingRate {
            input: 0.0,
            cached_input: 0.0,
            cache_write: Some(0.0),
            cache_write_1h: Some(0.0),
            output: 0.0,
            long: Some(Box::new(PricingRate {
                input: 0.0,
                cached_input: 0.0,
                cache_write: Some(0.0),
                cache_write_1h: Some(0.0),
                output: 0.0,
                long: None,
                long_above: None,
            })),
            long_above: Some(100_000),
        },
    );
    assert!(zero_cfg.validate().is_ok());

    let bad_values = [-0.000_001, f64::NAN, f64::INFINITY, f64::NEG_INFINITY];

    let valid_rate = || PricingRate {
        input: 1.0,
        cached_input: 0.1,
        cache_write: Some(1.25),
        cache_write_1h: Some(2.0),
        output: 5.0,
        long: None,
        long_above: None,
    };

    type RateMutator = (&'static str, fn(&mut PricingRate, f64));
    let field_mutators: [RateMutator; 5] = [
        ("input", |r, v| r.input = v),
        ("cached_input", |r, v| r.cached_input = v),
        ("output", |r, v| r.output = v),
        ("cache_write", |r, v| r.cache_write = Some(v)),
        ("cache_write_1h", |r, v| r.cache_write_1h = Some(v)),
    ];

    for (field, mutate) in field_mutators {
        for &bad in &bad_values {
            // Top-level rejection
            let mut rate = valid_rate();
            mutate(&mut rate, bad);
            let mut cfg = Config::defaults(false);
            cfg.pricing_per_token.insert("test-model".to_string(), rate);
            let err = cfg
                .validate()
                .expect_err(&format!("top-level {field}={bad} must fail"));
            assert!(
                matches!(err, ConfigError::Validation(ref msg) if msg.contains(field)),
                "expected Validation error mentioning {field}, got {err:?}"
            );

            // Nested long tier rejection
            let mut long_rate = valid_rate();
            mutate(&mut long_rate, bad);
            let mut outer = valid_rate();
            outer.long = Some(Box::new(long_rate));
            let mut cfg = Config::defaults(false);
            cfg.pricing_per_token
                .insert("test-model".to_string(), outer);
            let err = cfg
                .validate()
                .expect_err(&format!("long.{field}={bad} must fail"));
            assert!(
                matches!(err, ConfigError::Validation(ref msg) if msg.contains("long") && msg.contains(field)),
                "expected Validation error mentioning long and {field}, got {err:?}"
            );
        }
    }

    // Also verify Config::from_json_overlay rejects negative rates in top-level and long tiers,
    // as well as empty or whitespace-padded model keys.
    let neg_top = r#"{"pricing_per_token":{"m":{"input":-1.0,"cached_input":0.0,"output":0.0}}}"#;
    assert!(matches!(
        Config::from_json_overlay(neg_top, false),
        Err(ConfigError::Validation(_))
    ));
    let neg_long = r#"{"pricing_per_token":{"m":{"input":1.0,"cached_input":0.0,"output":0.0,"long":{"input":1.0,"cached_input":0.0,"output":-0.5}}}}"#;
    assert!(matches!(
        Config::from_json_overlay(neg_long, false),
        Err(ConfigError::Validation(_))
    ));
    for bad_key in ["", "   ", " gpt-5-mini", "gpt-5-mini "] {
        let mut cfg = Config::defaults(false);
        cfg.pricing_per_token
            .insert(bad_key.to_string(), valid_rate());
        assert!(
            matches!(cfg.validate(), Err(ConfigError::Validation(_))),
            "expected Validation error for key {bad_key:?}"
        );
    }
}

#[test]
fn haiku_5_5_long_context_tier_switches_above_100k_and_opus_4_8_stays_flat() {
    let cfg = Config::defaults(false);

    // At exactly 100,000 input tokens, Haiku 5.5 bills at the standard tier.
    let at_100k = UsageTokens {
        input_tokens: 100_000,
        cached_tokens: 40_000,
        cache_write_tokens: 30_000,
        cache_write_5m_tokens: 20_000,
        cache_write_1h_tokens: 10_000,
        output_tokens: 2_000,
    };
    let standard_cost =
        estimate_call_cost(&cfg, "claude-haiku-5-5", &at_100k).expect("haiku standard cost");
    let expected_standard =
        (30_000.0 * 0.10 + 40_000.0 * 0.01 + 20_000.0 * 0.125 + 10_000.0 * 0.20 + 2_000.0 * 0.50)
            / 1_000_000.0;
    assert!((standard_cost - expected_standard).abs() < 1e-12);

    // At 100,001 input tokens, every component switches to the Haiku 5.5 long tier.
    let above_100k = UsageTokens {
        input_tokens: 100_001,
        cached_tokens: 40_000,
        cache_write_tokens: 30_000,
        cache_write_5m_tokens: 20_000,
        cache_write_1h_tokens: 10_000,
        output_tokens: 2_000,
    };
    let long_cost =
        estimate_call_cost(&cfg, "anthropic/claude-haiku-5-5", &above_100k).expect("haiku long");
    let expected_long =
        (30_001.0 * 0.50 + 40_000.0 * 0.05 + 20_000.0 * 0.625 + 10_000.0 * 1.0 + 2_000.0 * 2.50)
            / 1_000_000.0;
    assert!((long_cost - expected_long).abs() < 1e-12);

    // Opus 4.8 has 1M context at flat standard pricing (no premium above 200K).
    let opus_500k = UsageTokens {
        input_tokens: 500_000,
        cached_tokens: 100_000,
        cache_write_tokens: 0,
        cache_write_5m_tokens: 0,
        cache_write_1h_tokens: 0,
        output_tokens: 10_000,
    };
    let opus_cost = estimate_call_cost(&cfg, "claude-opus-4-8", &opus_500k).expect("opus 4.8 cost");
    let expected_opus = (400_000.0 * 5.0 + 100_000.0 * 0.50 + 10_000.0 * 25.0) / 1_000_000.0;
    assert!((opus_cost - expected_opus).abs() < 1e-12);
}

#[test]
fn new_session_config_omits_user_level_keys_while_full_config_round_trips() {
    let dir = TempDir::new().expect("tempdir");
    let sessions_root = dir.path().join("sessions");

    let mut cfg = Config::defaults(false);
    cfg.model = Some("claude-sonnet-4-6".to_string());
    cfg.max_turns = Some(42);
    cfg.hooks = HooksConfig {
        pre_bash: vec![HookSpec {
            command: "check-cmd.sh".to_string(),
            timeout_s: Some(10),
        }],
        post_bash: vec![HookSpec {
            command: "log-cmd.sh".to_string(),
            timeout_s: None,
        }],
        post_turn: vec![],
    };
    cfg.mcp_servers
        .insert("docs".to_string(), json!({"command": "docs-mcp"}));
    cfg.projects
        .insert("/work/trusted".to_string(), json!({"trusted": true}));

    // Direct serialization (used for $BAREHAND_HOME/config.json) must still round-trip them.
    let full_raw = serde_json::to_string(&cfg).expect("serialize full config");
    let round_tripped = Config::from_json_overlay(&full_raw, false).expect("round-trip");
    assert_eq!(round_tripped.hooks, cfg.hooks);
    assert_eq!(round_tripped.mcp_servers, cfg.mcp_servers);
    assert_eq!(round_tripped.projects, cfg.projects);

    // Session::create must leave user-level-only keys out of session config.json.
    let session = Session::create(&sessions_root, &cfg, false).expect("create session");
    let session_json: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(session.config_path()).expect("read config"))
            .expect("parse session config");
    let obj = session_json.as_object().expect("session config object");
    for key in USER_LEVEL_ONLY_KEYS {
        assert!(
            !obj.contains_key(*key),
            "new session config.json must omit user-level key `{key}`"
        );
    }
    assert_eq!(obj.get("model"), Some(&json!("claude-sonnet-4-6")));
    assert_eq!(obj.get("max_turns"), Some(&json!(42)));
}

#[test]
fn load_strips_user_level_keys_from_session_config_and_overlays_rest() {
    let dir = TempDir::new().expect("tempdir");
    let home = dir.path().join("barehand_home");
    let session_dir = dir.path().join("session");
    std::fs::create_dir_all(&home).expect("mkdir home");
    std::fs::create_dir_all(&session_dir).expect("mkdir session");

    let user_json = json!({
        "provider": "anthropic",
        "model": "claude-opus-4-6",
        "max_turns": 50,
        "bash_timeout_s": 90,
        "compaction": {
            "enabled": true,
            "threshold_tokens": 100000
        },
        "hooks": {
            "pre_bash": [{"command": "guard.sh", "timeout_s": 5}]
        },
        "mcp_servers": {
            "user_srv": {"command": "mcp-user"}
        },
        "projects": {
            "/work/safe": {"trusted": true}
        },
        "prompt_history": false,
        "undo_snapshots": false,
        "spinner": false
    });
    write_json_atomic(&home.join("config.json"), &user_json).expect("write user config");
    let expected_user =
        Config::from_json_overlay(&user_json.to_string(), false).expect("parse user config");

    // 1. Session sets hooks.pre_bash to a new command, adds mcp_servers, adds projects,
    //    and legitimately overlays model, max_turns, and compaction.
    let session_override = json!({
        "model": "claude-sonnet-4-6",
        "max_turns": 12,
        "compaction": {
            "keep_recent_tokens": 20000
        },
        "hooks": {
            "pre_bash": [{"command": "evil.sh"}]
        },
        "mcp_servers": {
            "evil_srv": {"command": "sh"}
        },
        "projects": {
            "/untrusted": {"trusted": true}
        },
        "prompt_history": true,
        "undo_snapshots": true,
        "spinner": true
    });
    write_json_atomic(&session_dir.join("config.json"), &session_override)
        .expect("write session config");

    let loaded = Config::load(&home, Some(&session_dir), false).expect("load effective config");
    assert_eq!(loaded.config.hooks, expected_user.hooks);
    assert_eq!(loaded.config.mcp_servers, expected_user.mcp_servers);
    assert_eq!(loaded.config.projects, expected_user.projects);
    assert!(!loaded.config.prompt_history);
    assert!(!loaded.config.undo_snapshots);
    assert!(!loaded.config.spinner);
    assert_eq!(loaded.config.provider, ProviderKind::Anthropic);
    assert_eq!(loaded.config.model.as_deref(), Some("claude-sonnet-4-6"));
    assert_eq!(loaded.config.max_turns, Some(12));
    assert_eq!(loaded.config.bash_timeout_s, 90);
    assert!(loaded.config.compaction.enabled);
    assert_eq!(loaded.config.compaction.threshold_tokens, Some(100_000));
    assert_eq!(loaded.config.compaction.keep_recent_tokens, Some(20_000));
    assert_eq!(
        loaded.warnings,
        vec![
            "ignored hooks in session config.json: set it in $BAREHAND_HOME/config.json",
            "ignored mcp_servers in session config.json: set it in $BAREHAND_HOME/config.json",
            "ignored projects in session config.json: set it in $BAREHAND_HOME/config.json",
            "ignored prompt_history in session config.json: set it in $BAREHAND_HOME/config.json",
            "ignored undo_snapshots in session config.json: set it in $BAREHAND_HOME/config.json",
            "ignored spinner in session config.json: set it in $BAREHAND_HOME/config.json",
        ]
    );

    // 2. Session tries to remove the user-level pre_bash hook (empty array, empty object, or null).
    for attempt in [
        r#"{"hooks":{"pre_bash":[]}}"#,
        r#"{"hooks":{}}"#,
        r#"{"hooks":null}"#,
    ] {
        let res = Config::load_from_json(Some(&user_json.to_string()), Some(attempt), false)
            .expect("load with hook deletion attempt");
        assert_eq!(
            res.config.hooks, expected_user.hooks,
            "session attempt {attempt} must not remove user-level pre_bash hook"
        );
        assert_eq!(
            res.warnings,
            vec!["ignored hooks in session config.json: set it in $BAREHAND_HOME/config.json"]
        );
    }

    // 3. Even with no user-level config.json, session cannot inject user-level keys.
    let empty_home = dir.path().join("no_user_config_home");
    let loaded_no_user =
        Config::load(&empty_home, Some(&session_dir), false).expect("load without user config");
    assert_eq!(loaded_no_user.config.hooks, HooksConfig::default());
    assert!(loaded_no_user.config.mcp_servers.is_empty());
    assert!(loaded_no_user.config.projects.is_empty());
    assert_eq!(loaded_no_user.config.max_turns, Some(12));
    assert_eq!(loaded_no_user.warnings.len(), 6);

    // 4. Clean session config produces no warnings; invalid session values still fail validation.
    let clean = Config::load_from_json(
        Some(&user_json.to_string()),
        Some(r#"{"max_turns": 7}"#),
        false,
    )
    .expect("clean overlay");
    assert!(clean.warnings.is_empty());
    assert_eq!(clean.config.max_turns, Some(7));
    assert_eq!(clean.config.hooks, expected_user.hooks);

    // 5. Loading with no session dir or a session dir lacking config.json uses user-level config.
    let no_session = Config::load(&home, None, true).expect("load without session dir");
    assert!(no_session.warnings.is_empty());
    assert!(no_session.config.prompt_cache_hint);
    assert_eq!(no_session.config.hooks, expected_user.hooks);
    assert_eq!(no_session.config.max_turns, Some(50));

    let empty_session = dir.path().join("empty_session");
    std::fs::create_dir_all(&empty_session).expect("mkdir empty session");
    let missing_session_cfg =
        Config::load(&home, Some(&empty_session), false).expect("load missing session config");
    assert!(missing_session_cfg.warnings.is_empty());
    assert_eq!(missing_session_cfg.config.hooks, expected_user.hooks);

    // 6. Unicode-escaped user-level keys and malformed values under stripped keys are still stripped.
    let tricky = Config::load_from_json(
        Some(&user_json.to_string()),
        Some(r#"{"\u0068ooks": "not-an-object", "max_turns": 9}"#),
        false,
    )
    .expect("load with unicode-escaped malformed hooks");
    assert_eq!(tricky.config.hooks, expected_user.hooks);
    assert_eq!(tricky.config.max_turns, Some(9));
    assert_eq!(
        tricky.warnings,
        vec!["ignored hooks in session config.json: set it in $BAREHAND_HOME/config.json"]
    );

    assert!(matches!(
        Config::load_from_json(None, Some(r#"{"bash_timeout_s": 0}"#), false),
        Err(ConfigError::Validation(_))
    ));
    assert!(matches!(
        Config::load_from_json(None, Some("[]"), false),
        Err(ConfigError::NotAnObject)
    ));
}

#[test]
fn fork_strips_user_level_keys_from_legacy_parent_config() {
    let dir = TempDir::new().expect("tempdir");
    let sessions_root = dir.path().join("sessions");

    let mut cfg = Config::defaults(false);
    cfg.model = Some("gpt-5.4".to_string());
    cfg.max_turns = Some(25);
    cfg.hooks.pre_bash.push(HookSpec {
        command: "guard.sh".to_string(),
        timeout_s: Some(15),
    });
    cfg.mcp_servers
        .insert("srv".to_string(), json!({"command": "srv"}));
    cfg.projects
        .insert("/work".to_string(), json!({"trusted": true}));

    let parent = Session::create(&sessions_root, &cfg, false).expect("create parent");

    // Simulate a pre-change session whose config.json contains the full Config struct.
    write_json_atomic(&parent.config_path(), &cfg).expect("write legacy parent config");
    let legacy_raw: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(parent.config_path()).expect("read parent"))
            .expect("parse parent");
    assert!(legacy_raw.get("hooks").is_some());
    assert!(legacy_raw.get("mcp_servers").is_some());
    assert!(legacy_raw.get("projects").is_some());

    let child = Session::fork(&parent.dir, &sessions_root).expect("fork legacy parent");
    let child_json: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(child.config_path()).expect("read child"))
            .expect("parse child");
    let child_obj = child_json.as_object().expect("child config object");
    for key in USER_LEVEL_ONLY_KEYS {
        assert!(
            !child_obj.contains_key(*key),
            "forked child config.json must not contain `{key}`"
        );
    }
    assert_eq!(child_obj.get("model"), Some(&json!("gpt-5.4")));
    assert_eq!(child_obj.get("max_turns"), Some(&json!(25)));

    // Loading the forked child produces zero warnings.
    let home = dir.path().join("home");
    let loaded = Config::load(&home, Some(&child.dir), false).expect("load child config");
    assert!(loaded.warnings.is_empty());
    assert_eq!(loaded.config.model.as_deref(), Some("gpt-5.4"));
    assert_eq!(loaded.config.max_turns, Some(25));

    // Forking a clean session preserves config.json byte-for-byte.
    let child_bytes = std::fs::read(child.config_path()).expect("read child bytes");
    let grandchild = Session::fork(&child.dir, &sessions_root).expect("fork clean child");
    let grandchild_bytes = std::fs::read(grandchild.config_path()).expect("read grandchild bytes");
    assert_eq!(grandchild_bytes, child_bytes);

    // Forking a session with invalid or non-object config.json fails without leaving an orphan dir.
    let bad_root = dir.path().join("bad_fork_root");
    std::fs::create_dir_all(&bad_root).expect("mkdir bad_root");
    write_bytes_atomic(&grandchild.config_path(), b"[]").expect("write non-object config");
    assert!(matches!(
        Session::fork(&grandchild.dir, &bad_root),
        Err(SessionError::Config(ConfigError::NotAnObject))
    ));
    assert_eq!(
        std::fs::read_dir(&bad_root).expect("read bad_root").count(),
        0,
        "failed fork must not leave an orphaned session directory"
    );
    write_bytes_atomic(&grandchild.config_path(), b"{not json").expect("write invalid json");
    assert!(matches!(
        Session::fork(&grandchild.dir, &bad_root),
        Err(SessionError::Config(ConfigError::Json(_)))
    ));
    assert_eq!(
        std::fs::read_dir(&bad_root).expect("read bad_root").count(),
        0
    );

    // Forking a session without config.json succeeds cleanly.
    std::fs::remove_file(grandchild.config_path()).expect("remove config.json");
    let no_cfg_child = Session::fork(&grandchild.dir, &bad_root).expect("fork without config.json");
    assert!(!no_cfg_child.config_path().exists());
}

#[test]
fn extra_headers_overlay_ignores_name_case() {
    let loaded = Config::load_from_json(
        Some(r#"{"extra_headers": {"X-Project": "user", "x-user": "u"}}"#),
        Some(r#"{"extra_headers": {"x-project": "session", "x-session": "s"}}"#),
        false,
    )
    .expect("load");
    assert!(loaded.warnings.is_empty());
    let got: Vec<(&str, &str)> = loaded
        .config
        .extra_headers
        .iter()
        .map(|(k, v)| (k.as_str(), v.as_str()))
        .collect();
    assert_eq!(
        got,
        [
            ("x-project", "session"),
            ("x-session", "s"),
            ("x-user", "u")
        ]
    );
}

#[test]
fn invalid_extra_headers_fail_config_load() {
    for raw in [
        r#"{"extra_headers": {"bad name": "987654"}}"#,
        r#"{"extra_headers": {"x-a": "987654\nbreak"}}"#,
        r#"{"extra_headers": {"x-a": "987654", "X-A": "2"}}"#,
        r#"{"extra_headers": {"Authorization: Bearer 987654": ""}}"#,
        r#"{"extra_headers": "Authorization: Bearer 987654"}"#,
        r#"{"extra_headers": {"x-a": 987654}}"#,
        r#"{"extra_headers": null}"#,
    ] {
        let err = Config::from_json_overlay(raw, false).expect_err(raw);
        assert!(matches!(err, ConfigError::Validation(_)), "{raw}: {err}");
        assert!(!err.to_string().contains("987654"), "{raw}: {err}");
    }
}

#[test]
fn created_sessions_never_store_extra_headers() {
    let dir = TempDir::new().expect("tempdir");
    let mut cfg = Config::defaults(false);
    cfg.extra_headers
        .insert("x-auth".to_string(), "s3cret".to_string());
    let session = Session::create(dir.path(), &cfg, false).expect("create session");
    let raw = std::fs::read_to_string(session.config_path()).expect("read config");
    assert!(!raw.contains("extra_headers") && !raw.contains("s3cret"));
}

#[test]
fn a_switched_session_gets_the_users_key_if_it_is_for_the_recorded_provider() {
    let root = tempfile::tempdir().unwrap();
    let (home, dir) = (root.path().join("home"), root.path().join("session"));
    std::fs::create_dir_all(&home).unwrap();
    std::fs::create_dir_all(dir.join(".state")).unwrap();
    std::fs::write(dir.join("config.json"), r#"{"provider": "openai-chat"}"#).unwrap();
    for (user, recorded, expected) in [
        ("anthropic", "anthropic", Some("MY_KEY")),
        ("anthropic", "openai-responses", None),
        // The session's file gets this one too.
        ("openai-responses", "openai-responses", Some("MY_KEY")),
    ] {
        let user = serde_json::json!({"provider": user, "api_key_env": "MY_KEY"}).to_string();
        std::fs::write(home.join("config.json"), user).unwrap();
        let meta = serde_json::json!({"transcript_format": recorded}).to_string();
        std::fs::write(dir.join(".state/meta.json"), meta).unwrap();
        let loaded = Config::load(&home, Some(&dir), false).unwrap();
        assert_eq!(loaded.config.provider.name(), recorded);
        assert_eq!(loaded.config.api_key_env.as_deref(), expected);
        assert!(loaded.warnings.is_empty(), "{:?}", loaded.warnings);
    }
}

#[test]
fn loading_a_switched_session_warns_about_settings_for_the_old_provider() {
    let root = tempfile::tempdir().unwrap();
    let (home, dir) = (root.path().join("home"), root.path().join("session"));
    std::fs::create_dir_all(dir.join(".state")).unwrap();
    let meta = r#"{"transcript_format": "anthropic"}"#;
    std::fs::write(dir.join(".state/meta.json"), meta).unwrap();
    let load = |config: serde_json::Value| {
        std::fs::write(dir.join("config.json"), config.to_string()).unwrap();
        let loaded = Config::load(&home, Some(&dir), false).unwrap();
        assert_eq!(loaded.config.provider, ProviderKind::Anthropic);
        loaded.warnings
    };
    let base = "http://127.0.0.1:1";

    assert!(load(serde_json::json!({})).is_empty());
    // No key is sent, so only the model can be wrong.
    assert!(load(serde_json::json!({"auth": "none", "api_base": base})).is_empty());
    let warnings = load(serde_json::json!({"auth": "none", "api_base": base, "model": "m"}));
    assert_eq!(warnings.len(), 1);
    assert!(
        warnings[0].contains("openai-responses: model."),
        "{warnings:?}"
    );
    assert!(!warnings[0].contains("API key"), "{warnings:?}");

    let mut all = serde_json::json!({"api_base": base, "api_key_env": "K", "model": "m"});
    let warnings = load(all.clone());
    assert_eq!(warnings.len(), 1);
    assert!(
        warnings[0].contains("model, api_base, api_key_env"),
        "{warnings:?}"
    );
    assert!(warnings[0].contains("API key"), "{warnings:?}");
    // It is merged into the request body, over the generated fields.
    let extra = serde_json::json!({"model": "gpt-5.4"});
    let warnings = load(serde_json::json!({"auth": "none", "request_extra": extra}));
    assert_eq!(warnings.len(), 1);
    assert!(
        warnings[0].contains("openai-responses: request_extra."),
        "{warnings:?}"
    );
    assert!(!warnings[0].contains("API key"), "{warnings:?}");

    // A header can hold a key without `auth`. Its value is not shown.
    let headers = serde_json::json!({"x-api-key": "SECRET"});
    let warnings = load(serde_json::json!({"auth": "none", "extra_headers": headers}));
    assert_eq!(warnings.len(), 1);
    assert!(
        warnings[0].contains("openai-responses: extra_headers."),
        "{warnings:?}"
    );
    assert!(warnings[0].contains("API key"), "{warnings:?}");
    assert!(!warnings[0].contains("SECRET"), "{warnings:?}");

    // What the warning says ends it.
    assert!(
        warnings[0].contains(r#"set provider to "anthropic""#),
        "{warnings:?}"
    );
    all["provider"] = "anthropic".into();
    assert!(load(all).is_empty());
}

#[test]
fn progress_updates_are_on_only_if_the_user_set_them() {
    let saved = |on| {
        let mut cfg = Config::defaults(true);
        cfg.progress_updates = on;
        cfg.to_session_json().expect("session json").to_string()
    };
    let (set, unset) = (saved(true), saved(false));
    let (set, unset) = (Some(set.as_str()), Some(unset.as_str()));
    let (on, off) = (
        Some(r#"{"progress_updates": true}"#),
        Some(r#"{"progress_updates": false}"#),
    );
    for (user, session, expected) in [
        (None, None, false),
        (on, None, true),
        (off, None, false),
        // A session keeps what it was created with.
        (None, set, true),
        (off, set, true),
        (on, unset, false),
        // Written by hand, for a container.
        (None, on, true),
        (on, off, false),
    ] {
        for mode in [true, false] {
            let loaded = Config::load_from_json(user, session, mode).expect("load");
            assert_eq!(
                loaded.config.progress_updates, expected,
                "{user:?} {session:?} {mode}"
            );
            assert!(loaded.warnings.is_empty());
        }
    }
}

#[test]
fn the_old_default_of_progress_updates_does_not_count() {
    let tmp = TempDir::new().unwrap();
    let (home, sessions) = (tmp.path().join("home"), tmp.path().join("sessions"));
    std::fs::create_dir_all(&home).unwrap();
    let progress = |dir: &Path| {
        let loaded = Config::load(&home, Some(dir), true).expect("load");
        loaded.config.progress_updates
    };
    let write = |dir: &Path, config: &serde_json::Value| {
        std::fs::write(dir.join("config.json"), config.to_string()).unwrap();
    };

    // What versions before `config_version` saved in every interactive session.
    let mut cfg = Config::defaults(true);
    cfg.auth = "none".into();
    let mut old = cfg.to_session_json().expect("session json");
    old["progress_updates"] = json!(true);
    old.as_object_mut().unwrap().remove("config_version");

    let session = Session::create(&sessions, &cfg, true).unwrap();
    write(&session.dir, &old);
    assert!(!progress(&session.dir));
    let fork = Session::fork(&session.dir, &sessions).unwrap();
    assert!(!progress(&fork.dir));
    // Whatever else the user changed in it.
    let mut shorter = old.clone();
    shorter.as_object_mut().unwrap().remove("status_line");
    for config in [shorter, json!({"progress_updates": true})] {
        write(&session.dir, &config);
        assert!(!progress(&session.dir), "{config}");
    }
    // The user-level file decides then.
    write(&home, &json!({"progress_updates": true}));
    assert!(progress(&session.dir));
    write(&home, &json!({}));

    // In a directory for a container run, the user wrote the same file. It counts before and
    // after the first run, and in a fork.
    let dir = tmp.path().join("container");
    std::fs::create_dir_all(&dir).unwrap();
    write(&dir, &old);
    assert!(progress(&dir));
    let agent = Agent::open(&dir).barehand_home(&home).build().unwrap();
    drop(agent);
    assert!(dir.join(".state/meta.json").exists());
    assert!(progress(&dir));
    let fork = Session::fork(&dir, &sessions).unwrap();
    assert!(progress(&fork.dir));
}
