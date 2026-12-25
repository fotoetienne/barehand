//! User hook execution (`pre_bash`, `post_bash`, `post_turn`) using seeked temporary
//! files for stdin/stdout/stderr (never pipes) and bounded process-group timeouts.

use std::io::{Read, Seek, SeekFrom, Write};
use std::path::Path;
use std::process::Stdio;
use std::time::Duration;

use serde_json::Value;
use tempfile::tempfile;
use tokio::process::Command;
use tokio_util::sync::CancellationToken;

#[cfg(unix)]
use crate::bash::own_group;
use crate::bash::{ProcessGroupGuard, detect_shell_resolved};
use crate::config::HookSpec;

const DEFAULT_HOOK_TIMEOUT_S: u64 = 15;
const MIN_HOOK_TIMEOUT_S: u64 = 1;
const MAX_HOOK_TIMEOUT_S: u64 = 120;
const MAX_HOOK_MESSAGE_CHARS: usize = 1_000;
/// Cap diagnostic file reads so a failing hook emitting megabytes of output
/// cannot exhaust memory before the 1,000-character message limit is applied.
const MAX_HOOK_DIAGNOSTIC_READ_BYTES: u64 = 64 * 1024;

#[derive(Debug, Clone)]
pub struct HookBlocked {
    pub message: String,
    pub cancelled: bool,
}

pub struct HookRunner;

impl HookRunner {
    /// Runs blocking hooks (`pre_bash`) sequentially; aborts on timeout, cancellation,
    /// or non-zero exit status, returning stderr (or stdout fallback) capped at 1,000 chars.
    pub async fn run_blocking(
        hooks: &[HookSpec],
        event: &Value,
        workdir: &Path,
        cancel: &CancellationToken,
    ) -> Result<(), HookBlocked> {
        for hook in hooks {
            Self::run_one(hook, event, workdir, cancel).await?;
        }
        Ok(())
    }

    /// Runs observational hooks (`post_bash`, `post_turn`) sequentially, ignoring
    /// non-zero exits and timeouts so hooks never fail a turn, while stopping early
    /// if the cancellation token fires.
    pub async fn run_observational(
        hooks: &[HookSpec],
        event: &Value,
        workdir: &Path,
        cancel: &CancellationToken,
    ) {
        for hook in hooks {
            if cancel.is_cancelled() {
                break;
            }
            if let Err(blocked) = Self::run_one(hook, event, workdir, cancel).await
                && blocked.cancelled
            {
                break;
            }
        }
    }

    async fn run_one(
        hook: &HookSpec,
        event: &Value,
        workdir: &Path,
        cancel: &CancellationToken,
    ) -> Result<(), HookBlocked> {
        if cancel.is_cancelled() {
            return Err(HookBlocked {
                message: "cancelled".to_string(),
                cancelled: true,
            });
        }

        let timeout_s = hook
            .timeout_s
            .unwrap_or(DEFAULT_HOOK_TIMEOUT_S)
            .clamp(MIN_HOOK_TIMEOUT_S, MAX_HOOK_TIMEOUT_S);

        let payload = serde_json::to_vec(event).map_err(|e| HookBlocked {
            message: format!("failed to serialize hook event: {e}"),
            cancelled: false,
        })?;

        let mut stdin_file = tempfile().map_err(io_blocked)?;
        stdin_file.write_all(&payload).map_err(io_blocked)?;
        stdin_file.flush().map_err(io_blocked)?;
        stdin_file.seek(SeekFrom::Start(0)).map_err(io_blocked)?;

        let stdout_file = tempfile().map_err(io_blocked)?;
        let stdout_read = stdout_file.try_clone().map_err(io_blocked)?;
        let stderr_file = tempfile().map_err(io_blocked)?;
        let stderr_read = stderr_file.try_clone().map_err(io_blocked)?;

        let (_, shell_path, _) = detect_shell_resolved();
        let mut cmd = Command::new(&shell_path);
        cmd.arg("-c")
            .arg(&hook.command)
            .current_dir(workdir)
            .stdin(Stdio::from(stdin_file))
            .stdout(Stdio::from(stdout_file))
            .stderr(Stdio::from(stderr_file));
        #[cfg(unix)]
        own_group(cmd.as_std_mut());

        let mut child = cmd.spawn().map_err(io_blocked)?;
        let mut pg_guard = ProcessGroupGuard::new(child.id());

        let (exit_code, timed_out) = tokio::select! {
            biased;
            () = cancel.cancelled() => {
                pg_guard.kill_group();
                let _ = child.wait().await;
                pg_guard.disarm();
                return Err(HookBlocked {
                    message: "cancelled".to_string(),
                    cancelled: true,
                });
            }
            status_res = child.wait() => {
                pg_guard.disarm();
                let status = status_res.map_err(io_blocked)?;
                (status.code(), false)
            }
            () = tokio::time::sleep(Duration::from_secs(timeout_s)) => {
                pg_guard.kill_group();
                let _ = child.wait().await;
                pg_guard.disarm();
                (None, true)
            }
        };

        if timed_out {
            return Err(HookBlocked {
                message: format!("hook timed out after {timeout_s}s"),
                cancelled: false,
            });
        }

        if exit_code == Some(0) {
            return Ok(());
        }

        let stderr_text = read_temp_text_capped(stderr_read);
        let chosen = if !stderr_text.trim().is_empty() {
            stderr_text
        } else {
            let stdout_text = read_temp_text_capped(stdout_read);
            if !stdout_text.trim().is_empty() {
                stdout_text
            } else {
                return Err(HookBlocked {
                    message: format!("hook exited with code {}", exit_code.unwrap_or(-1)),
                    cancelled: false,
                });
            }
        };

        let capped: String = chosen.trim().chars().take(MAX_HOOK_MESSAGE_CHARS).collect();
        Err(HookBlocked {
            message: capped,
            cancelled: false,
        })
    }
}

fn io_blocked(err: std::io::Error) -> HookBlocked {
    HookBlocked {
        message: format!("hook I/O error: {err}"),
        cancelled: false,
    }
}

fn read_temp_text_capped(mut file: std::fs::File) -> String {
    let _ = file.seek(SeekFrom::Start(0));
    let mut buf = Vec::new();
    let _ = file
        .take(MAX_HOOK_DIAGNOSTIC_READ_BYTES)
        .read_to_end(&mut buf);
    String::from_utf8_lossy(&buf).into_owned()
}
