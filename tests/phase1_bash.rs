use std::collections::BTreeMap;
use std::ffi::{OsStr, OsString};
use std::io::Write;
use std::path::Path;
use std::time::{Duration, Instant};

use barehand::bash::{
    BashError, BashExecutor, bash_tool_schema, find_in_path_with_cwd, read_and_truncate_output,
};
use barehand::config::{Config, HookSpec, ShellEnvironmentPolicy};
use barehand::session::{SessionLock, write_bytes_atomic};
use barehand::shellenv::{filter_env, filter_env_os};
use proptest::prelude::*;
use serde_json::json;
use tempfile::TempDir;
use tokio_util::sync::CancellationToken;

#[cfg(unix)]
fn pid_alive(pid: i32) -> bool {
    // SAFETY: kill(pid, 0) checks process existence without sending a signal.
    unsafe { libc::kill(pid, 0) == 0 }
}

#[tokio::test]
async fn timeout_kills_shell_and_grandchild() {
    let dir = TempDir::new().expect("tempdir");
    let session_dir = dir.path().join("session");
    let workdir = dir.path().join("work");
    let pid_file = workdir.join("grandchild.pid");

    let mut cfg = Config::defaults(false);
    cfg.workdir = workdir.clone();
    cfg.shell_environment_policy = Some(ShellEnvironmentPolicy {
        inherit: Some("all".to_string()),
        ignore_default_excludes: true,
        exclude: vec![],
        include_only: vec![],
        set: BTreeMap::from([("HOME".to_string(), dir.path().to_string_lossy().to_string())]),
    });
    let exec = BashExecutor::new(&session_dir, &cfg);
    let cancel = CancellationToken::new();

    let cmd = format!("sleep 30 & echo $! > {} && wait", pid_file.display());
    let start = Instant::now();
    let out = exec
        .run(&json!({"command": cmd, "timeout_s": 1}), 1, 1, &cancel)
        .await
        .expect("run");

    assert!(out.killed);
    assert!(out.text.contains("[killed after 1s timeout]"));
    assert!(start.elapsed() < Duration::from_secs(5));

    #[cfg(unix)]
    if let Ok(raw) = std::fs::read_to_string(&pid_file)
        && let Ok(pid) = raw.trim().parse::<i32>()
    {
        tokio::time::sleep(Duration::from_millis(100)).await;
        assert!(!pid_alive(pid), "grandchild pid {pid} should be dead");
    }
}

#[tokio::test]
async fn dropping_future_kills_process_group_via_guard() {
    let dir = TempDir::new().expect("tempdir");
    let session_dir = dir.path().join("session");
    let workdir = dir.path().join("work");
    let pid_file = workdir.join("drop_child.pid");

    let mut cfg = Config::defaults(false);
    cfg.workdir = workdir.clone();
    cfg.shell_environment_policy = Some(ShellEnvironmentPolicy {
        inherit: Some("all".to_string()),
        ignore_default_excludes: true,
        exclude: vec![],
        include_only: vec![],
        set: BTreeMap::from([("HOME".to_string(), dir.path().to_string_lossy().to_string())]),
    });
    let exec = BashExecutor::new(&session_dir, &cfg);
    let cancel = CancellationToken::new();

    let cmd = format!("sleep 30 & echo $! > {} && wait", pid_file.display());
    let args = json!({"command": cmd, "timeout_s": 30});

    // Poll future in a nested scope until pid_file appears, then exit the scope to
    // drop the pinned future mid-flight and trigger ProcessGroupGuard::drop.
    let mut observed_pid: Option<i32> = None;
    {
        let fut = exec.run(&args, 1, 1, &cancel);
        tokio::pin!(fut);
        let deadline = Instant::now() + Duration::from_secs(3);
        while Instant::now() < deadline {
            tokio::select! {
                _ = &mut fut => panic!("sleep 30 should not finish early"),
                () = tokio::time::sleep(Duration::from_millis(50)) => {
                    if let Ok(raw) = std::fs::read_to_string(&pid_file)
                        && let Ok(pid) = raw.trim().parse::<i32>()
                    {
                        observed_pid = Some(pid);
                        break;
                    }
                }
            }
        }
    }

    let pid = observed_pid.expect("grandchild pid should have been written");
    #[cfg(unix)]
    {
        tokio::time::sleep(Duration::from_millis(150)).await;
        assert!(
            !pid_alive(pid),
            "ProcessGroupGuard must kill grandchild pid {pid} on future drop"
        );
    }
}

#[tokio::test]
async fn detached_background_job_returns_promptly_and_does_not_hold_session_lock() {
    let dir = TempDir::new().expect("tempdir");
    let session_dir = dir.path().join("session");
    let workdir = dir.path().join("work");
    let pid_file = workdir.join("bg.pid");

    let mut cfg = Config::defaults(false);
    cfg.workdir = workdir.clone();
    cfg.shell_environment_policy = Some(ShellEnvironmentPolicy {
        inherit: Some("all".to_string()),
        ignore_default_excludes: true,
        exclude: vec![],
        include_only: vec![],
        set: BTreeMap::from([("HOME".to_string(), dir.path().to_string_lossy().to_string())]),
    });
    let exec = BashExecutor::new(&session_dir, &cfg);
    let cancel = CancellationToken::new();

    let lock = SessionLock::acquire(&session_dir).expect("acquire lock");

    let cmd = format!(
        "nohup sleep 15 > bg.log 2>&1 & echo $! > {}",
        pid_file.display()
    );
    let start = Instant::now();
    let out = exec
        .run(&json!({"command": cmd, "timeout_s": 10}), 1, 1, &cancel)
        .await
        .expect("run");

    assert!(!out.killed);
    assert_eq!(out.exit_code, Some(0));
    assert!(
        start.elapsed() < Duration::from_secs(2),
        "detached job should return promptly, took {:?}",
        start.elapsed()
    );

    // Dropping SessionLock must free the lock even while the detached child is alive.
    drop(lock);
    let _reacquired = SessionLock::acquire(&session_dir).expect("lock is free after drop");

    // Confirm the detached background job is still alive after reacquiring the lock, then clean up.
    #[cfg(unix)]
    if let Ok(raw) = std::fs::read_to_string(&pid_file)
        && let Ok(pid) = raw.trim().parse::<i32>()
        && pid > 1
    {
        assert!(
            pid_alive(pid),
            "detached background job (pid {pid}) should still be alive after lock reacquire"
        );
        unsafe {
            libc::kill(pid, libc::SIGKILL);
        }
    }
}

#[tokio::test]
async fn multiline_and_oversized_headers_seek_cleanly_and_truncate_utf8_and_4mb() {
    let dir = TempDir::new().expect("tempdir");
    let session_dir = dir.path().join("session");
    let workdir = dir.path().join("work");

    let mut cfg = Config::defaults(false);
    cfg.workdir = workdir.clone();
    cfg.shell_environment_policy = Some(ShellEnvironmentPolicy {
        inherit: Some("all".to_string()),
        ignore_default_excludes: true,
        exclude: vec![],
        include_only: vec![],
        set: BTreeMap::from([("HOME".to_string(), dir.path().to_string_lossy().to_string())]),
    });
    let exec = BashExecutor::new(&session_dir, &cfg);
    let cancel = CancellationToken::new();

    // Multi-line command strips exact `$ cmd\n` header without clipping line2
    let out = exec
        .run(
            &json!({"command": "echo line1\necho line2", "timeout_s": 10}),
            1,
            1,
            &cancel,
        )
        .await
        .expect("multiline");
    assert_eq!(out.exit_code, Some(0));
    assert!(out.text.starts_with("line1\nline2\n[exit 0,"));

    // Oversized >2 MB header + >4 MB multi-byte UTF-8 body
    let big_file = dir.path().join("big_output.txt");
    let header_len = 2_100_000u64;
    let mut raw = vec![b'H'; header_len as usize];
    // Append >4.2 MB of multi-byte UTF-8 (CJK + emoji)
    let chunk = "🦀世界こんにちは".as_bytes();
    let target_body_len = 4_200_000usize;
    while raw.len() < header_len as usize + target_body_len {
        raw.extend_from_slice(chunk);
    }
    write_bytes_atomic(&big_file, &raw).expect("write big_file");

    let truncated = read_and_truncate_output(&big_file, header_len, 40_000).expect("read");
    assert!(truncated.contains("chars truncated"));
    assert!(truncated.contains("bytes skipped on read"));
    assert!(truncated.contains(&big_file.display().to_string()));
    assert!(truncated.starts_with("🦀世界"));
}

#[tokio::test]
async fn invalid_timeout_does_not_spawn_shell_and_tool_schema_respects_headless_flag() {
    let dir = TempDir::new().expect("tempdir");
    let session_dir = dir.path().join("session");
    let workdir = dir.path().join("work");
    let marker = workdir.join("should_not_exist");

    let mut cfg = Config::defaults(false);
    cfg.workdir = workdir.clone();
    cfg.shell_environment_policy = Some(ShellEnvironmentPolicy {
        inherit: Some("all".to_string()),
        ignore_default_excludes: true,
        exclude: vec![],
        include_only: vec![],
        set: BTreeMap::from([("HOME".to_string(), dir.path().to_string_lossy().to_string())]),
    });
    let exec = BashExecutor::new(&session_dir, &cfg);
    let cancel = CancellationToken::new();

    for bad_timeout in [json!(0), json!(86_401), json!("10")] {
        let out = exec
            .run(
                &json!({
                    "command": format!("touch {}", marker.display()),
                    "timeout_s": bad_timeout
                }),
                1,
                1,
                &cancel,
            )
            .await
            .expect("returns error text without crashing");
        assert!(out.text.contains("invalid arguments"));
        assert!(!marker.exists());
    }

    // Tool schema headless toggle omits `description` from properties and required
    let headless_schema = bash_tool_schema("root", false);
    assert!(headless_schema["parameters"]["properties"]["description"].is_null());
    assert_eq!(
        headless_schema["parameters"]["required"],
        json!(["command"])
    );

    let interactive_schema = bash_tool_schema("alice", true);
    assert!(interactive_schema["parameters"]["properties"]["description"].is_object());
    assert_eq!(
        interactive_schema["parameters"]["required"],
        json!(["command", "description"])
    );
}

#[tokio::test]
async fn pre_bash_hook_blocks_times_out_handles_1mb_stdin_and_detached_bg() {
    let dir = TempDir::new().expect("tempdir");
    let session_dir = dir.path().join("session");
    let workdir = dir.path().join("work");
    std::fs::create_dir_all(&workdir).expect("mkdir work");
    let cancel = CancellationToken::new();

    // On a busy machine a hook can take seconds to start, so only the hook that is meant to time
    // out has a short timeout.

    // 1. Blocks with stderr (preferring stderr over stdout)
    let mut cfg = Config::defaults(false);
    cfg.workdir = workdir.clone();
    cfg.shell_environment_policy = Some(ShellEnvironmentPolicy {
        inherit: Some("all".to_string()),
        ignore_default_excludes: true,
        exclude: vec![],
        include_only: vec![],
        set: BTreeMap::from([("HOME".to_string(), dir.path().to_string_lossy().to_string())]),
    });
    cfg.hooks.pre_bash = vec![HookSpec {
        command: "echo out_msg; echo err_msg >&2; exit 1".to_string(),
        timeout_s: Some(120),
    }];
    let out = BashExecutor::new(&session_dir, &cfg)
        .run(&json!({"command": "echo ran"}), 1, 1, &cancel)
        .await
        .expect("blocked");
    assert_eq!(out.text, "bash: blocked by hook: err_msg");

    // 2. Falls back to stdout when stderr is empty
    cfg.hooks.pre_bash = vec![HookSpec {
        command: "echo stdout_reason; exit 2".to_string(),
        timeout_s: Some(120),
    }];
    let out = BashExecutor::new(&session_dir, &cfg)
        .run(&json!({"command": "echo ran"}), 1, 2, &cancel)
        .await
        .expect("blocked stdout");
    assert_eq!(out.text, "bash: blocked by hook: stdout_reason");

    // 3. Kills hung hook on timeout_s = 1
    cfg.hooks.pre_bash = vec![HookSpec {
        command: "sleep 120".to_string(),
        timeout_s: Some(1),
    }];
    let start = Instant::now();
    let out = BashExecutor::new(&session_dir, &cfg)
        .run(&json!({"command": "echo ran"}), 1, 3, &cancel)
        .await
        .expect("timeout");
    assert!(out.text.contains("timed out after 1s"));
    assert!(start.elapsed() < Duration::from_secs(60));

    // 4. Handles 1 MB unread stdin cleanly and does not wait for a background process,
    // which outlives the hook and its timeout
    let bg_pid = workdir.join("hook_bg.pid");
    let big_hook = vec![HookSpec {
        command: format!(
            "nohup sleep 300 >/dev/null 2>&1 & echo $! > {}; exit 0",
            bg_pid.display()
        ),
        timeout_s: Some(120),
    }];
    let huge_event = json!({
        "event": "pre_bash",
        "session": session_dir.to_string_lossy(),
        "cwd": workdir.to_string_lossy(),
        "command": "echo ok",
        "payload": "x".repeat(1_050_000),
    });
    let start = Instant::now();
    barehand::hooks::HookRunner::run_blocking(&big_hook, &huge_event, &workdir, &cancel)
        .await
        .expect("1mb unread stdin hook must succeed without deadlock or BrokenPipe");
    let elapsed = start.elapsed();

    #[cfg(unix)]
    {
        let raw = std::fs::read_to_string(&bg_pid).expect("pid of the background process");
        let pid: i32 = raw.trim().parse().expect("pid");
        assert!(pid > 1);
        let alive = pid_alive(pid);
        unsafe {
            libc::kill(pid, libc::SIGKILL);
        }
        assert!(alive, "the hook must not wait for its background process");
    }
    assert!(elapsed < Duration::from_secs(60));

    // 5. Failing hook emitting megabytes of stderr is capped at 1,000 chars without unbounded reads
    let noisy_hook = vec![HookSpec {
        command: "yes 'diagnostic-line-payload' | head -c 2000000 >&2; exit 1".to_string(),
        timeout_s: Some(120),
    }];
    let blocked = barehand::hooks::HookRunner::run_blocking(
        &noisy_hook,
        &json!({"event": "pre_bash"}),
        &workdir,
        &cancel,
    )
    .await
    .expect_err("noisy hook must fail");
    assert_eq!(blocked.message.chars().count(), 1_000);
    assert!(blocked.message.starts_with("diagnostic-line-payload"));
}

#[tokio::test]
async fn pre_bash_hook_succeeds_with_nonexistent_workdir_and_restricted_child_path() {
    let dir = TempDir::new().expect("tempdir");
    let session_dir = dir.path().join("sess");
    let fresh_workdir = dir.path().join("nested").join("new_workdir");
    let empty_bin = dir.path().join("empty_bin");
    std::fs::create_dir_all(&empty_bin).expect("create empty_bin");
    assert!(!fresh_workdir.exists());

    let mut cfg = Config::defaults(false);
    cfg.workdir = fresh_workdir.clone();
    cfg.hooks.pre_bash = vec![HookSpec {
        command: "true".to_string(),
        timeout_s: Some(5),
    }];
    cfg.shell_environment_policy = Some(ShellEnvironmentPolicy {
        inherit: Some("none".to_string()),
        ignore_default_excludes: false,
        exclude: vec![],
        include_only: vec![],
        set: BTreeMap::from([
            (
                "HOME".to_string(),
                dir.path().to_string_lossy().into_owned(),
            ),
            ("PATH".to_string(), empty_bin.to_string_lossy().into_owned()),
        ]),
    });

    let cancel = CancellationToken::new();
    let out = BashExecutor::new(&session_dir, &cfg)
        .run(&json!({"command": "echo builtin-ok"}), 1, 1, &cancel)
        .await
        .expect("bash with nonexistent workdir and restricted child PATH must succeed");
    assert_eq!(out.exit_code, Some(0));
    assert!(fresh_workdir.is_dir());
    assert!(out.text.contains("builtin-ok"));
}

#[test]
fn byte_capped_output_places_omission_marker_at_split_point_even_when_chars_fit() {
    let dir = TempDir::new().expect("tempdir");
    let outfile = dir.path().join("big_ascii.txt");
    let header = "$ big\n";
    {
        let mut f = std::fs::File::create(&outfile).expect("create");
        f.write_all(header.as_bytes()).expect("header");
        f.write_all(&vec![b'A'; 2_000_000]).expect("head");
        f.write_all(&vec![b'M'; 1_000_000]).expect("mid");
        f.write_all(&vec![b'Z'; 2_000_000]).expect("tail");
    }

    // max_chars exceeds the 4,000,000 decoded bytes read, so removed_chars == 0,
    // yet the omission marker must sit strictly between the 'A' head and 'Z' tail.
    let rendered =
        read_and_truncate_output(&outfile, header.len() as u64, 4_500_000).expect("read");
    let expected_marker = format!(
        "\n…[0 chars truncated, 1000000 bytes skipped on read; full output: {}]…\n",
        outfile.display()
    );
    let (head, tail) = rendered
        .split_once(&expected_marker)
        .expect("must contain exact byte-skip marker");
    assert_eq!(
        head.len(),
        2_000_000,
        "head before marker must keep all 'A' bytes"
    );
    assert!(
        head.bytes().all(|b| b == b'A'),
        "head before marker must consist solely of 'A'"
    );
    assert_eq!(
        tail.len(),
        2_000_000,
        "tail after marker must keep all 'Z' bytes"
    );
    assert!(
        tail.bytes().all(|b| b == b'Z'),
        "tail after marker must consist solely of 'Z'"
    );
}

#[cfg(unix)]
#[tokio::test]
async fn bash_output_logs_enforce_0600_on_create_and_reuse() {
    use std::os::unix::fs::PermissionsExt;

    let dir = TempDir::new().expect("tempdir");
    let session_dir = dir.path().join("sess");
    let workdir = dir.path().join("work");
    let mut cfg = Config::defaults(false);
    cfg.workdir = workdir;
    cfg.shell_environment_policy = Some(ShellEnvironmentPolicy {
        inherit: Some("all".to_string()),
        ignore_default_excludes: true,
        exclude: vec![],
        include_only: vec![],
        set: BTreeMap::from([(
            "HOME".to_string(),
            dir.path().to_string_lossy().into_owned(),
        )]),
    });

    let cancel = CancellationToken::new();
    let out = BashExecutor::new(&session_dir, &cfg)
        .run(&json!({"command": "echo first"}), 1, 1, &cancel)
        .await
        .expect("first run");
    let mode = std::fs::metadata(&out.output_path)
        .expect("meta")
        .permissions()
        .mode()
        & 0o777;
    assert_eq!(mode, 0o600, "newly created output log must be mode 0600");

    // Loosen permissions to 0644 and reuse the same turn/call output log path
    std::fs::set_permissions(&out.output_path, std::fs::Permissions::from_mode(0o644))
        .expect("chmod 0644");
    let out2 = BashExecutor::new(&session_dir, &cfg)
        .run(&json!({"command": "echo second"}), 1, 1, &cancel)
        .await
        .expect("reused run");
    let mode2 = std::fs::metadata(&out2.output_path)
        .expect("meta2")
        .permissions()
        .mode()
        & 0o777;
    assert_eq!(mode2, 0o600, "reused output log must be tightened to 0600");
}

#[cfg(unix)]
#[test]
fn find_in_path_resolves_relative_and_empty_entries_against_parent_cwd() {
    use std::os::unix::fs::PermissionsExt;

    let dir = TempDir::new().expect("tempdir");
    let rel_bin = dir.path().join("bin");
    std::fs::create_dir_all(&rel_bin).expect("mkdir bin");
    let rel_bash = rel_bin.join("fake_bash");
    std::fs::write(&rel_bash, "#!/bin/sh\n").expect("write");
    std::fs::set_permissions(&rel_bash, std::fs::Permissions::from_mode(0o755)).expect("chmod");

    let resolved = find_in_path_with_cwd("fake_bash", OsStr::new("bin:/usr/bin"), Some(dir.path()))
        .expect("must resolve relative PATH entry");
    assert!(resolved.is_absolute());
    assert_eq!(resolved, rel_bash);

    // Empty PATH entry resolves against parent cwd (POSIX '.')
    let cwd_bash = dir.path().join("cwd_bash");
    std::fs::write(&cwd_bash, "#!/bin/sh\n").expect("write");
    std::fs::set_permissions(&cwd_bash, std::fs::Permissions::from_mode(0o755)).expect("chmod");
    let resolved_empty =
        find_in_path_with_cwd("cwd_bash", OsStr::new(":/usr/bin"), Some(dir.path()))
            .expect("must resolve empty PATH entry against parent cwd");
    assert!(resolved_empty.is_absolute());
    assert_eq!(resolved_empty, cwd_bash);

    // Without parent cwd, relative entries are skipped instead of returning a relative path
    assert!(find_in_path_with_cwd("fake_bash", OsStr::new("bin"), None).is_none());
}

#[cfg(unix)]
#[test]
fn filter_env_os_handles_non_utf8_values_and_scrubs_non_utf8_secrets() {
    use std::os::unix::ffi::OsStringExt;

    let non_utf8_val = OsString::from_vec(vec![b'o', b'k', 0xff, 0xfe]);
    let non_utf8_secret_key = OsString::from_vec(vec![
        b'M', b'Y', b'_', 0xff, b'_', b'S', b'E', b'C', b'R', b'E', b'T',
    ]);
    let base = vec![
        (OsString::from("RAW_DATA"), non_utf8_val.clone()),
        (non_utf8_secret_key.clone(), OsString::from("top-secret")),
    ];
    let policy = ShellEnvironmentPolicy {
        inherit: Some("all".to_string()),
        ignore_default_excludes: false,
        exclude: vec![],
        include_only: vec![],
        set: BTreeMap::new(),
    };

    let env = filter_env_os(base, Some(&policy), Path::new("/sess/dir"));
    assert_eq!(env.get(OsStr::new("RAW_DATA")), Some(&non_utf8_val));
    assert!(!env.contains_key(&non_utf8_secret_key));
    assert_eq!(
        env.get(OsStr::new("BAREHAND_SESSION")),
        Some(&OsString::from("/sess/dir"))
    );
}

#[tokio::test]
async fn cancellation_during_post_bash_hook_keeps_the_output_and_skips_remaining_hooks() {
    let dir = TempDir::new().expect("tempdir");
    let session_dir = dir.path().join("sess");
    let workdir = dir.path().join("work");
    let first_marker = dir.path().join("first_hook_started");
    let second_marker = dir.path().join("second_hook_ran");

    let mut cfg = Config::defaults(false);
    cfg.workdir = workdir;
    cfg.shell_environment_policy = Some(ShellEnvironmentPolicy {
        inherit: Some("all".to_string()),
        ignore_default_excludes: true,
        exclude: vec![],
        include_only: vec![],
        set: BTreeMap::from([(
            "HOME".to_string(),
            dir.path().to_string_lossy().into_owned(),
        )]),
    });
    cfg.hooks.post_bash = vec![
        HookSpec {
            command: format!("touch {}; sleep 120", first_marker.display()),
            timeout_s: Some(120),
        },
        HookSpec {
            command: format!("touch {}", second_marker.display()),
            timeout_s: Some(120),
        },
    ];

    let cancel = CancellationToken::new();
    let cancel_trigger = cancel.clone();
    let trigger = tokio::spawn(async move {
        // The hook is running, so the command has finished.
        while !first_marker.exists() {
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
        cancel_trigger.cancel();
        Instant::now()
    });

    let res = BashExecutor::new(&session_dir, &cfg)
        .run(&json!({"command": "echo done"}), 1, 1, &cancel)
        .await;
    let returned = Instant::now();
    assert!(cancel.is_cancelled(), "the first hook must have started");
    let cancelled = trigger.await.expect("trigger");
    let out = res.expect("the command finished before the cancellation");
    assert_eq!(out.exit_code, Some(0));
    assert!(out.text.contains("done"), "{}", out.text);
    assert!(returned.saturating_duration_since(cancelled) < Duration::from_secs(60));
    assert!(
        !second_marker.exists(),
        "subsequent post_bash hook must not run after cancellation"
    );
}

#[tokio::test]
async fn precancelled_token_skips_file_creation_hooks_and_command_spawn() {
    let dir = TempDir::new().expect("tempdir");
    let session_dir = dir.path().join("sess");
    let workdir = dir.path().join("never_created_work");
    let hook_marker = dir.path().join("hook_ran");
    let cmd_marker = dir.path().join("cmd_ran");

    let mut cfg = Config::defaults(false);
    cfg.workdir = workdir.clone();
    cfg.hooks.pre_bash = vec![HookSpec {
        command: format!("touch {}", hook_marker.display()),
        timeout_s: Some(5),
    }];

    let cancel = CancellationToken::new();
    cancel.cancel();

    let res = BashExecutor::new(&session_dir, &cfg)
        .run(
            &json!({"command": format!("touch {}", cmd_marker.display())}),
            1,
            1,
            &cancel,
        )
        .await;
    assert!(matches!(res, Err(BashError::Cancelled)));
    assert!(!workdir.exists());
    assert!(!session_dir.exists());
    assert!(!hook_marker.exists());
    assert!(!cmd_marker.exists());

    // Direct HookRunner::run_blocking also respects pre-cancellation without spawning
    let err = barehand::hooks::HookRunner::run_blocking(
        &cfg.hooks.pre_bash,
        &json!({"event": "pre_bash"}),
        dir.path(),
        &cancel,
    )
    .await
    .expect_err("pre-cancelled hook must fail as cancelled");
    assert!(err.cancelled);
    assert!(!hook_marker.exists());
}

#[test]
fn shellenv_scrubs_secrets_and_preserves_barehand_session() {
    let base = vec![
        ("PATH".to_string(), "/usr/bin".to_string()),
        ("OPENAI_API_KEY".to_string(), "sk-1".to_string()),
        ("my_secret_val".to_string(), "s2".to_string()),
        ("auth_token".to_string(), "t3".to_string()),
        ("SAFE_VAR".to_string(), "ok".to_string()),
    ];
    let policy = ShellEnvironmentPolicy {
        inherit: Some("all".to_string()),
        ignore_default_excludes: false,
        exclude: vec!["SAFE_*".to_string()],
        include_only: vec![],
        set: BTreeMap::from([("EXPLICIT_KEY".to_string(), "allowed".to_string())]),
    };

    let env = filter_env(base, Some(&policy), Path::new("/sess/dir"));
    assert!(!env.contains_key("OPENAI_API_KEY"));
    assert!(!env.contains_key("my_secret_val"));
    assert!(!env.contains_key("auth_token"));
    assert!(!env.contains_key("SAFE_VAR"));
    assert_eq!(env.get("PATH").map(String::as_str), Some("/usr/bin"));
    assert_eq!(env.get("EXPLICIT_KEY").map(String::as_str), Some("allowed"));
    assert_eq!(
        env.get("BAREHAND_SESSION").map(String::as_str),
        Some("/sess/dir")
    );
}

#[test]
fn the_core_variables_include_the_folder_of_the_settings() {
    let kept = |inherit: &str, exclude: &[&str]| {
        let policy = ShellEnvironmentPolicy {
            inherit: Some(inherit.to_string()),
            ignore_default_excludes: false,
            exclude: exclude.iter().map(ToString::to_string).collect(),
            include_only: vec![],
            set: BTreeMap::new(),
        };
        let base = ["HOME", "BAREHAND_HOME", "OTHER"].map(|k| (k.to_string(), "/x".to_string()));
        let env = filter_env(base, Some(&policy), Path::new("/sess/dir"));
        env.into_keys().collect::<Vec<_>>()
    };
    assert_eq!(
        kept("core", &[]),
        ["BAREHAND_HOME", "BAREHAND_SESSION", "HOME"]
    );
    assert_eq!(kept("core", &["BAREHAND_*"]), ["BAREHAND_SESSION", "HOME"]);
    assert_eq!(kept("none", &[]), ["BAREHAND_SESSION"]);
}

proptest! {
    #[test]
    fn prop_filter_env_never_leaks_default_secrets_and_always_sets_session(
        extra in proptest::collection::btree_map("[A-Za-z0-9_]{1,20}", "[a-z0-9]{0,10}", 0..20),
        secret_prefix in "[A-Za-z_]{0,6}",
        secret_suffix in "[A-Za-z_]{0,6}",
        secret_kind in prop_oneof![Just("key"), Just("KEY"), Just("Secret"), Just("ToKeN")],
        inherit_mode in prop_oneof![Just("all"), Just("core"), Just("none")],
    ) {
        let mut base = extra;
        let secret_name = format!("{secret_prefix}{secret_kind}{secret_suffix}");
        base.insert(secret_name.clone(), "supersecret".to_string());

        let policy = ShellEnvironmentPolicy {
            inherit: Some(inherit_mode.to_string()),
            ignore_default_excludes: false,
            exclude: vec!["*".to_string()],
            include_only: vec![],
            set: BTreeMap::new(),
        };
        let sess = Path::new("/tmp/barehand-prop-session");
        let filtered = filter_env(base.clone(), Some(&policy), sess);
        prop_assert_eq!(
            filtered.get("BAREHAND_SESSION").map(String::as_str),
            Some("/tmp/barehand-prop-session")
        );

        let policy_default_only = ShellEnvironmentPolicy {
            inherit: Some(inherit_mode.to_string()),
            ignore_default_excludes: false,
            exclude: vec![],
            include_only: vec![],
            set: BTreeMap::new(),
        };
        let filtered2 = filter_env(base, Some(&policy_default_only), sess);
        for key in filtered2.keys() {
            if key == "BAREHAND_SESSION" {
                continue;
            }
            let u = key.to_ascii_uppercase();
            prop_assert!(!u.contains("KEY") && !u.contains("SECRET") && !u.contains("TOKEN"));
            prop_assert!(!u.contains("CUSTOM_HEADERS"));
        }
        prop_assert_eq!(
            filtered2.get("BAREHAND_SESSION").map(String::as_str),
            Some("/tmp/barehand-prop-session")
        );
    }
}
