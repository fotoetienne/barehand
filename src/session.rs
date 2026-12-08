//! Session directory layout, crash-safe atomic JSON writes, `SessionLock`,
//! cross-process sync, `/fork`, and first-message `<context>` assembly.

use std::collections::BTreeMap;
use std::fs::{File, OpenOptions, TryLockError};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::Command;

use barehand_core::types::{CacheKey, SessionId};
use chrono::Utc;
use rand::Rng;
use serde::Serialize;
use sha2::{Digest, Sha256};
use thiserror::Error;
use uuid::Uuid;

use crate::config::{BASE_PROMPT_TEMPLATE, Config, Meta, render_prompt};

const MAX_USER_INSTRUCTIONS_CHARS: usize = 40_000;

#[derive(Debug, Error)]
pub enum SessionError {
    #[error("session is currently locked by another barehand process")]
    SessionBusy,
    #[error("I/O error in session storage: {0}")]
    Io(#[from] std::io::Error),
    #[error("JSON serialization error: {0}")]
    Json(#[from] serde_json::Error),
}

/// Writes `bytes` to a sibling temporary file in the same directory, calls `sync_all()`,
/// and atomically replaces `target` via rename.
pub fn write_bytes_atomic(target: &Path, bytes: &[u8]) -> Result<(), SessionError> {
    let parent = target.parent().unwrap_or_else(|| Path::new("."));
    std::fs::create_dir_all(parent)?;
    let mut tmp = tempfile::Builder::new()
        .prefix(".barehand.")
        .suffix(".tmp")
        .tempfile_in(parent)?;
    tmp.write_all(bytes)?;
    tmp.as_file().sync_all()?;
    tmp.persist(target).map_err(|e| e.error)?;
    Ok(())
}

/// Serializes `value` as pretty JSON with trailing newline and writes it atomically.
pub fn write_json_atomic<T: Serialize>(target: &Path, value: &T) -> Result<Vec<u8>, SessionError> {
    let mut bytes = serde_json::to_vec_pretty(value)?;
    bytes.push(b'\n');
    write_bytes_atomic(target, &bytes)?;
    Ok(bytes)
}

/// Computes lowercase hex SHA-256 of `bytes`.
pub fn sha256_hex(bytes: &[u8]) -> String {
    let mut hasher = Sha256::new();
    hasher.update(bytes);
    hex::encode(hasher.finalize())
}

/// Non-blocking exclusive advisory file lock on `.state/session.lock` backed by
/// `std::fs::File::try_lock()` (stable in Rust 1.89).
///
/// Never unlinks `.state/session.lock` on `Drop`, preserving POSIX inode locking semantics
/// across concurrent processes.
#[derive(Debug)]
pub struct SessionLock {
    _file: File,
    pub path: PathBuf,
}

impl SessionLock {
    pub fn acquire(session_dir: &Path) -> Result<Self, SessionError> {
        let state_dir = session_dir.join(".state");
        std::fs::create_dir_all(&state_dir)?;
        let lock_path = state_dir.join("session.lock");
        let file = OpenOptions::new()
            .create(true)
            .read(true)
            .write(true)
            .truncate(false)
            .open(&lock_path)?;
        match file.try_lock() {
            Ok(()) => Ok(Self {
                _file: file,
                path: lock_path,
            }),
            Err(TryLockError::WouldBlock) => Err(SessionError::SessionBusy),
            Err(TryLockError::Error(err)) => Err(SessionError::Io(err)),
        }
    }
}

/// Generates a directory slug `YYYYMMDD-HHMMSS-<6hex>`.
pub fn generate_session_id() -> SessionId {
    let ts = Utc::now().format("%Y%m%d-%H%M%S");
    let mut rng = rand::rng();
    let suffix: u32 = rng.random_range(0..=0xFF_FFFF);
    SessionId(format!("{ts}-{suffix:06x}"))
}

/// Generates a 32-hex UUID v4 cache routing key.
pub fn generate_cache_key() -> CacheKey {
    CacheKey(Uuid::new_v4().simple().to_string())
}

#[derive(Debug, Clone)]
pub struct Session {
    pub dir: PathBuf,
    pub session_id: SessionId,
    pub cache_key: CacheKey,
    pub meta: Meta,
}

impl Session {
    pub fn state_dir(&self) -> PathBuf {
        self.dir.join(".state")
    }

    pub fn transcript_path(&self) -> PathBuf {
        self.dir.join("transcript.json")
    }

    pub fn last_good_path(&self) -> PathBuf {
        self.state_dir().join("transcript.last_good.json")
    }

    pub fn pending_tail_path(&self) -> PathBuf {
        self.state_dir().join("pending_tail.json")
    }

    pub fn inflight_path(&self) -> PathBuf {
        self.state_dir().join("inflight.json")
    }

    pub fn images_dir(&self) -> PathBuf {
        self.state_dir().join("images")
    }

    pub fn meta_path(&self) -> PathBuf {
        self.state_dir().join("meta.json")
    }

    /// Creates a new session directory with distinct `session_id` and `cache_key`,
    /// writing `config.json`, `prompt.md`, initial `transcript.json`, atomic
    /// `.state/transcript.last_good.json`, and `.state/meta.json`.
    pub fn create(
        sessions_root: &Path,
        cfg: &Config,
        interactive: bool,
    ) -> Result<Self, SessionError> {
        let session_id = generate_session_id();
        let cache_key = generate_cache_key();
        let dir = sessions_root.join(session_id.as_str());
        std::fs::create_dir_all(dir.join("log").join("outputs"))?;
        std::fs::create_dir_all(dir.join(".state").join("images"))?;

        let now_ts = Utc::now().timestamp_millis() as f64 / 1000.0;
        let mut meta = Meta::new(
            session_id.as_str().to_string(),
            cache_key.as_str().to_string(),
            now_ts,
            Some(cfg.auth.clone()),
        );

        let transcript_path = dir.join("transcript.json");
        let rendered_prompt = render_prompt(
            BASE_PROMPT_TEMPLATE,
            &transcript_path.to_string_lossy(),
            cfg.provider,
            interactive,
            cfg.prompt_cache_hint,
        );
        write_bytes_atomic(&dir.join("prompt.md"), rendered_prompt.as_bytes())?;
        write_json_atomic(&dir.join("config.json"), cfg)?;

        let initial_transcript = b"{\n \"items\": []\n}\n";
        write_bytes_atomic(&transcript_path, initial_transcript)?;
        write_bytes_atomic(
            &dir.join(".state").join("transcript.last_good.json"),
            initial_transcript,
        )?;
        meta.transcript_sha = sha256_hex(initial_transcript);
        write_json_atomic(&dir.join(".state").join("meta.json"), &meta)?;

        Ok(Self {
            dir,
            session_id,
            cache_key,
            meta,
        })
    }

    /// Forks an existing session into a fresh `session_id` directory while inheriting
    /// the parent's `cache_key` and copying `.state/images/` for immediate cache warmth.
    pub fn fork(parent_dir: &Path, sessions_root: &Path) -> Result<Self, SessionError> {
        let parent_meta_raw = std::fs::read_to_string(parent_dir.join(".state").join("meta.json"))?;
        let mut meta: Meta = serde_json::from_str(&parent_meta_raw)?;

        let new_session_id = generate_session_id();
        let inherited_cache_key = CacheKey(meta.cache_key.clone());
        let new_dir = sessions_root.join(new_session_id.as_str());
        std::fs::create_dir_all(new_dir.join("log").join("outputs"))?;
        std::fs::create_dir_all(new_dir.join(".state").join("images"))?;

        for rel in ["config.json", "transcript.json"] {
            let src = parent_dir.join(rel);
            if src.exists() {
                let bytes = std::fs::read(&src)?;
                write_bytes_atomic(&new_dir.join(rel), &bytes)?;
            }
        }

        // `prompt.md` is rendered at creation with the absolute `transcript.json` path
        // baked in. Copying it verbatim would point the child's model at the parent's
        // transcript, so rewrite the parent path to the child's path.
        let parent_prompt = parent_dir.join("prompt.md");
        if parent_prompt.exists() {
            let prompt = std::fs::read_to_string(&parent_prompt)?;
            let prompt =
                retarget_transcript_path(&prompt, parent_dir, &new_dir.join("transcript.json"));
            write_bytes_atomic(&new_dir.join("prompt.md"), prompt.as_bytes())?;
        }

        // The child inherits the parent's `meta.json`, including `transcript_edit_pending`
        // and the rollback flags, so it needs the rollback files those flags refer to.
        // Without `pending_tail.json`, a Stage 1 rollback in the child would fall through
        // to Stage 2 and drop the pending turn's tail.
        for rel in ["transcript.last_good.json", "pending_tail.json"] {
            let src = parent_dir.join(".state").join(rel);
            if src.exists() {
                let bytes = std::fs::read(&src)?;
                write_bytes_atomic(&new_dir.join(".state").join(rel), &bytes)?;
            }
        }

        let parent_images = parent_dir.join(".state").join("images");
        if parent_images.is_dir() {
            for entry in std::fs::read_dir(&parent_images)? {
                let entry = entry?;
                if entry.file_type()?.is_file() {
                    let bytes = std::fs::read(entry.path())?;
                    write_bytes_atomic(
                        &new_dir
                            .join(".state")
                            .join("images")
                            .join(entry.file_name()),
                        &bytes,
                    )?;
                }
            }
        }

        meta.session_id = new_session_id.as_str().to_string();
        write_json_atomic(&new_dir.join(".state").join("meta.json"), &meta)?;

        Ok(Self {
            dir: new_dir,
            session_id: new_session_id,
            cache_key: inherited_cache_key,
            meta,
        })
    }

    /// Synchronizes state written by another process while holding `SessionLock`.
    ///
    /// Returns `Ok(true)` if another process committed a newer turn and `self.meta`
    /// was reloaded cleanly without counting as a manual edit.
    pub fn sync(&mut self, _lock: &SessionLock) -> Result<bool, SessionError> {
        let meta_path = self.meta_path();
        let transcript_path = self.transcript_path();
        if !meta_path.exists() || !transcript_path.exists() {
            return Ok(false);
        }
        let disk_meta: Meta = serde_json::from_str(&std::fs::read_to_string(&meta_path)?)?;
        let disk_transcript_bytes = std::fs::read(&transcript_path)?;
        let disk_sha = sha256_hex(&disk_transcript_bytes);

        if disk_meta.transcript_sha != self.meta.transcript_sha
            && disk_meta.transcript_sha == disk_sha
        {
            self.meta = disk_meta;
            return Ok(true);
        }
        Ok(false)
    }
}

/// Replaces every spelling of `parent_dir/transcript.json` in `prompt` (as given and
/// canonicalized, since `/tmp` and `/private/tmp` differ on macOS) with `child_transcript`.
fn retarget_transcript_path(prompt: &str, parent_dir: &Path, child_transcript: &Path) -> String {
    let child = child_transcript.to_string_lossy();
    let mut candidates = vec![parent_dir.join("transcript.json")];
    if let Ok(canonical) = std::fs::canonicalize(parent_dir) {
        candidates.push(canonical.join("transcript.json"));
    }
    let mut out = prompt.to_string();
    for candidate in candidates {
        let parent = candidate.to_string_lossy();
        if parent != child {
            out = out.replace(parent.as_ref(), child.as_ref());
        }
    }
    out
}

#[derive(Debug, Clone)]
struct SkillSummary {
    name: String,
    description: String,
    path: PathBuf,
}

/// Builds the first-message `<context>` block once at session creation.
///
/// Project instructions (`AGENTS.md` / `CLAUDE.md`) and project skills load only when
/// `trusted` is true. Git is always invoked with `-c core.fsmonitor=false`.
pub fn build_context_block(
    workdir: &Path,
    barehand_home: &Path,
    trusted: bool,
    cfg: &Config,
) -> String {
    let mut sections = Vec::new();

    // <environment>
    let os = std::env::consts::OS;
    let arch = std::env::consts::ARCH;
    let shell = std::env::var("SHELL").unwrap_or_else(|_| "/bin/sh".to_string());
    let today = Utc::now().format("%Y-%m-%d");
    let git_root = detect_git_root(workdir);

    let mut env_lines = vec![
        format!("cwd: {}", workdir.display()),
        format!("os: {os} ({arch})"),
        format!("shell: {shell} (commands run in bash -lc)"),
        format!("date: {today}"),
    ];
    if let Some(root) = &git_root {
        env_lines.push(format!("git_root: {}", root.display()));
    }
    sections.push(format!(
        "<environment>\n{}\n</environment>",
        env_lines.join("\n")
    ));

    // <user_instructions>
    let user_agents = barehand_home.join("AGENTS.md");
    if let Ok(content) = std::fs::read_to_string(&user_agents)
        && !content.trim().is_empty()
    {
        let body = truncate_instruction(&content, &user_agents);
        sections.push(format!(
            "<user_instructions path=\"{}\">\n{}\n</user_instructions>",
            user_agents.display(),
            body.trim_end()
        ));
    }

    // <project_instructions> (only if trusted, outermost first from git root to cwd)
    if trusted {
        let dirs = project_walk_dirs(workdir, git_root.as_deref());
        for dir in dirs {
            let candidate = ["AGENTS.md", "CLAUDE.md"]
                .into_iter()
                .map(|name| dir.join(name))
                .find(|p| p.is_file());
            if let Some(path) = candidate
                && let Ok(content) = std::fs::read_to_string(&path)
                && !content.trim().is_empty()
            {
                let body = truncate_instruction(&content, &path);
                sections.push(format!(
                    "<project_instructions path=\"{}\">\n{}\n</project_instructions>",
                    path.display(),
                    body.trim_end()
                ));
            }
        }
    }

    // <skills> (user skills always; project skills only if trusted, project overrides user)
    let mut skills: BTreeMap<String, SkillSummary> = BTreeMap::new();
    for s in scan_skills_dir(&barehand_home.join("skills")) {
        skills.insert(s.name.clone(), s);
    }
    if trusted {
        let project_root = git_root.as_deref().unwrap_or(workdir);
        for rel in [".agents/skills", ".barehand/skills"] {
            for s in scan_skills_dir(&project_root.join(rel)) {
                skills.insert(s.name.clone(), s);
            }
        }
    }
    if !skills.is_empty() {
        let lines: Vec<String> = skills
            .values()
            .map(|s| format!("- {} ({}): {}", s.name, s.path.display(), s.description))
            .collect();
        sections.push(format!("<skills>\n{}\n</skills>", lines.join("\n")));
    }

    // <mcp_servers> (user-level config only)
    if !cfg.mcp_servers.is_empty() {
        let names: Vec<String> = cfg.mcp_servers.keys().cloned().collect();
        sections.push(format!(
            "<mcp_servers>\nConfigured servers: {}\nInvoke via: `barehand mcp tools <server>`, `barehand mcp tools <server> <tool>`, `barehand mcp call <server> <tool> '<json>'`\n</mcp_servers>",
            names.join(", ")
        ));
    }

    format!("<context>\n{}\n</context>", sections.join("\n\n"))
}

fn detect_git_root(workdir: &Path) -> Option<PathBuf> {
    let output = Command::new("git")
        .args(["-c", "core.fsmonitor=false", "rev-parse", "--show-toplevel"])
        .env("GIT_CONFIG_NOSYSTEM", "1")
        .env("GIT_CONFIG_GLOBAL", "/dev/null")
        .current_dir(workdir)
        .output()
        .ok()?;
    if !output.status.success() {
        return None;
    }
    let s = String::from_utf8(output.stdout).ok()?;
    let trimmed = s.trim();
    if trimmed.is_empty() {
        None
    } else {
        Some(PathBuf::from(trimmed))
    }
}

fn project_walk_dirs(workdir: &Path, git_root: Option<&Path>) -> Vec<PathBuf> {
    let canonical_wd = std::fs::canonicalize(workdir).unwrap_or_else(|_| workdir.to_path_buf());
    let Some(root) = git_root else {
        return vec![canonical_wd];
    };
    let canonical_root = std::fs::canonicalize(root).unwrap_or_else(|_| root.to_path_buf());
    let Ok(rel) = canonical_wd.strip_prefix(&canonical_root) else {
        return vec![canonical_wd];
    };
    let mut dirs = vec![canonical_root.clone()];
    let mut cur = canonical_root;
    for comp in rel.components() {
        cur = cur.join(comp);
        dirs.push(cur.clone());
    }
    dirs
}

fn truncate_instruction(content: &str, path: &Path) -> String {
    if content.chars().count() <= MAX_USER_INSTRUCTIONS_CHARS {
        return content.to_string();
    }
    let truncated: String = content.chars().take(MAX_USER_INSTRUCTIONS_CHARS).collect();
    format!(
        "{truncated}\n...[truncated at {MAX_USER_INSTRUCTIONS_CHARS} chars; full file: {}]",
        path.display()
    )
}

fn scan_skills_dir(dir: &Path) -> Vec<SkillSummary> {
    let Ok(entries) = std::fs::read_dir(dir) else {
        return Vec::new();
    };
    let mut out = Vec::new();
    for entry in entries.flatten() {
        let skill_md = entry.path().join("SKILL.md");
        if !skill_md.is_file() {
            continue;
        }
        let Ok(raw) = std::fs::read_to_string(&skill_md) else {
            continue;
        };
        if let Some(summary) = parse_skill_frontmatter(&raw, &skill_md) {
            out.push(summary);
        }
    }
    out
}

fn parse_skill_frontmatter(raw: &str, path: &Path) -> Option<SkillSummary> {
    let rest = raw
        .strip_prefix("---\n")
        .or_else(|| raw.strip_prefix("---\r\n"))?;
    let end = rest.find("\n---").or_else(|| rest.find("\r\n---"))?;
    let fm = &rest[..end];

    let mut name = None;
    let mut description = None;
    let mut disabled = false;

    for line in fm.lines() {
        let line = line.trim();
        if let Some(v) = line.strip_prefix("name:") {
            name = Some(unquote_yaml_scalar(v.trim()));
        } else if let Some(v) = line.strip_prefix("description:") {
            description = Some(unquote_yaml_scalar(v.trim()));
        } else if let Some(v) = line.strip_prefix("disable-model-invocation:") {
            disabled = v.trim().eq_ignore_ascii_case("true");
        }
    }

    if disabled {
        return None;
    }
    let name = name.filter(|s| !s.is_empty())?;
    let description = description.unwrap_or_default();
    Some(SkillSummary {
        name,
        description,
        path: path.to_path_buf(),
    })
}

fn unquote_yaml_scalar(s: &str) -> String {
    if ((s.starts_with('"') && s.ends_with('"')) || (s.starts_with('\'') && s.ends_with('\'')))
        && s.len() >= 2
    {
        s[1..s.len() - 1].to_string()
    } else {
        s.to_string()
    }
}
