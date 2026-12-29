//! `log/journal.jsonl` (append-only event log) and `log/result.md` (headless final status).

use std::fs::{File, OpenOptions};
use std::io::Write;
use std::path::{Path, PathBuf};

use serde_json::{Map, Value, json};

use crate::config::SessionStatus;
use crate::session::{SessionError, write_bytes_atomic};

/// Seconds since the Unix epoch as `f64` (millisecond resolution).
pub fn now_ts() -> f64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0.0, |d| d.as_millis() as f64 / 1000.0)
}

/// The snake_case name `SessionStatus` serializes to.
pub fn status_name(status: SessionStatus) -> String {
    serde_json::to_value(status)
        .ok()
        .and_then(|v| v.as_str().map(str::to_string))
        .unwrap_or_else(|| format!("{status:?}").to_ascii_lowercase())
}

/// Appends one JSON object per line. A write failure never fails the session.
#[derive(Debug)]
pub struct Journal {
    path: PathBuf,
    file: Option<File>,
}

impl Journal {
    pub fn open(session_dir: &Path) -> Self {
        let dir = session_dir.join("log");
        let _ = std::fs::create_dir_all(&dir);
        let path = dir.join("journal.jsonl");
        let mut opts = OpenOptions::new();
        opts.create(true).append(true);
        #[cfg(unix)]
        {
            use std::os::unix::fs::OpenOptionsExt;
            opts.mode(0o600);
        }
        let mut file = opts.open(&path).ok();
        #[cfg(unix)]
        if let Some(f) = &file {
            use std::os::unix::fs::PermissionsExt;
            // An existing journal may have been created with looser permissions. If it cannot
            // be made private (another owner), journaling stays off rather than leaking
            // prompts and tool arguments.
            if f.set_permissions(std::fs::Permissions::from_mode(0o600))
                .is_err()
            {
                file = None;
            }
        }
        Self { path, file }
    }

    /// The journal of a session that is not on disk yet. It writes nothing.
    pub(crate) fn off(session_dir: &Path) -> Self {
        Self {
            path: session_dir.join("log").join("journal.jsonl"),
            file: None,
        }
    }

    pub fn path(&self) -> &Path {
        &self.path
    }

    /// Whether [`Self::emit`] writes anything.
    pub fn is_on(&self) -> bool {
        self.file.is_some()
    }

    /// Writes `{"ts", "turn", "kind", ...fields}`. `fields` must be a JSON object.
    pub fn emit(&mut self, turn: u64, kind: &str, fields: Value) {
        let mut obj = Map::new();
        obj.insert("ts".into(), json!(now_ts()));
        obj.insert("turn".into(), json!(turn));
        obj.insert("kind".into(), json!(kind));
        if let Value::Object(extra) = fields {
            obj.extend(extra);
        }
        let Some(file) = self.file.as_mut() else {
            return;
        };
        if let Ok(mut line) = serde_json::to_vec(&Value::Object(obj)) {
            line.push(b'\n');
            let _ = file.write_all(&line);
        }
    }
}

/// Writes `log/result.md` as `# <status>\n\n<summary>\n`.
pub fn write_result(
    session_dir: &Path,
    status: SessionStatus,
    summary: &str,
) -> Result<(), SessionError> {
    let dir = session_dir.join("log");
    std::fs::create_dir_all(&dir)?;
    let body = format!("# {}\n\n{}\n", status_name(status), summary.trim_end());
    write_bytes_atomic(&dir.join("result.md"), body.as_bytes())
}
