//! Sets `BAREHAND_VERSION`, the text `barehand --version` prints after the name: `0.1.0 (d68f734
//! 2026-12-20)` from a git checkout, `-dirty` after the hash if there are uncommitted changes,
//! and `0.1.0` alone from a source tree that is not a checkout.

use std::path::{Path, PathBuf};
use std::process::Command;

/// What the binary is built from. Any of these may be missing from a packaged source tree.
const SOURCES: [&str; 5] = ["build.rs", "Cargo.toml", "Cargo.lock", "src", "crates"];

fn main() {
    let root = PathBuf::from(std::env::var_os("CARGO_MANIFEST_DIR").unwrap());
    let version = std::env::var("CARGO_PKG_VERSION").unwrap();
    println!(
        "cargo:rustc-env=BAREHAND_VERSION={}",
        version_text(&root, &version)
    );
    for path in watched(&root) {
        println!("cargo:rerun-if-changed={}", path.display());
    }
}

pub fn version_text(root: &Path, version: &str) -> String {
    match commit(root) {
        Some(commit) => format!("{version} ({commit})"),
        None => version.to_string(),
    }
}

/// The checked-out commit, as `<hash>[-dirty] <commit date>`.
fn commit(root: &Path) -> Option<String> {
    let head = git(
        root,
        &[
            "-c",
            "log.showSignature=false",
            "log",
            "-1",
            "--format=%h %cs",
        ],
    )?;
    let (hash, date) = head.split_once(' ')?;
    let dirty = match git(root, &["status", "--porcelain", "--untracked-files=normal"])?.as_str() {
        "" => "",
        _ => "-dirty",
    };
    Some(format!("{hash}{dirty} {date}"))
}

/// The paths whose changes can change the version text or the binary. Cargo reruns the build
/// script every time if one of them does not exist, so only existing paths are listed.
///
/// Other files, such as the README, also count for `-dirty` but do not cause a rebuild. The mark
/// says whether they had changes when the binary was last built.
pub fn watched(root: &Path) -> Vec<PathBuf> {
    let mut paths: Vec<PathBuf> = SOURCES.iter().map(|p| root.join(p)).collect();
    let git_path = |name: &str| {
        let path = git(root, &["rev-parse", "--git-path", name])?;
        Some(root.join(path))
    };
    paths.extend(git_path("HEAD"));
    // Reftable repositories keep HEAD and the branches here. A linked worktree has its own table
    // for HEAD, and shares the one for branches.
    paths.extend(git_path("reftable/tables.list"));
    if let Some(shared) = git(root, &["rev-parse", "--git-common-dir"]) {
        paths.push(root.join(shared).join("reftable/tables.list"));
    }
    // Fails on a detached HEAD, which holds the commit itself.
    if let Some(branch) = git(root, &["symbolic-ref", "--quiet", "HEAD"])
        && let Some(file) = git_path(&branch)
    {
        if !file.exists() {
            // The ref is packed. The next commit creates its file, which changes the directory.
            paths.extend(git_path("packed-refs"));
            paths.extend(file.ancestors().find(|p| p.exists()).map(Path::to_path_buf));
        }
        paths.push(file);
    }
    paths.retain(|p| p.exists());
    paths
}

/// Runs git in `root` and returns its trimmed output, or `None` if it fails or `root` is not the
/// top of a checkout. Without that check, a copy vendored into another repository would report
/// that repository's commit.
fn git(root: &Path, args: &[&str]) -> Option<String> {
    if !root.join(".git").exists() {
        return None;
    }
    let out = Command::new("git")
        .arg("--no-optional-locks")
        .args(args)
        .current_dir(root)
        // Set inside git hooks, and can point at another repository.
        .env_remove("GIT_DIR")
        .env_remove("GIT_WORK_TREE")
        .env_remove("GIT_INDEX_FILE")
        .output()
        .ok()?;
    let text = String::from_utf8(out.stdout).ok()?;
    out.status.success().then(|| text.trim().to_string())
}
