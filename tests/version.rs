//! `barehand --version`, and the build script that writes its text.

#[allow(dead_code)]
#[path = "../build.rs"]
mod build_script;

use std::fs;
use std::path::Path;
use std::process::Command;

use build_script::{version_text, watched};
use regex::Regex;
use tempfile::TempDir;

fn git(dir: &Path, args: &[&str]) -> String {
    let out = Command::new("git")
        .args(args)
        .current_dir(dir)
        .env_remove("GIT_DIR")
        .env_remove("GIT_WORK_TREE")
        .env_remove("GIT_INDEX_FILE")
        .env("GIT_CONFIG_GLOBAL", "/dev/null")
        .env("GIT_CONFIG_NOSYSTEM", "1")
        .env("GIT_DEFAULT_REF_FORMAT", "files")
        .env("GIT_AUTHOR_NAME", "t")
        .env("GIT_AUTHOR_EMAIL", "t@example.com")
        .env("GIT_COMMITTER_NAME", "t")
        .env("GIT_COMMITTER_EMAIL", "t@example.com")
        .env("GIT_COMMITTER_DATE", "2026-12-20T12:00:00+0000")
        .output()
        .unwrap();
    assert!(out.status.success(), "git {args:?}: {out:?}");
    String::from_utf8(out.stdout).unwrap().trim().to_string()
}

/// A repository with one commit, on branch `main`.
fn repo() -> TempDir {
    let dir = tempfile::tempdir().unwrap();
    git(dir.path(), &["init", "-q", "-b", "main"]);
    // The build script reads the developer's configuration, and this overrides it.
    git(dir.path(), &["config", "core.abbrev", "7"]);
    fs::write(dir.path().join("Cargo.toml"), "a").unwrap();
    git(dir.path(), &["add", "Cargo.toml"]);
    git(dir.path(), &["commit", "-q", "-m", "one"]);
    dir
}

#[test]
fn the_binary_prints_its_version() {
    let out = Command::new(env!("CARGO_BIN_EXE_barehand"))
        .arg("--version")
        .output()
        .unwrap();
    assert!(out.status.success());
    let text = String::from_utf8(out.stdout).unwrap();
    // The commit is absent when the tests run from a packaged source tree, or git cannot read
    // the checkout.
    let root = Path::new(env!("CARGO_MANIFEST_DIR"));
    let commit = if version_text(root, "").contains('(') {
        r" \([0-9a-f]{4,40}(-dirty)? \d{4}-\d{2}-\d{2}\)"
    } else {
        ""
    };
    let version = regex::escape(env!("CARGO_PKG_VERSION"));
    let format = Regex::new(&format!("^barehand {version}{commit}\n$")).unwrap();
    assert!(format.is_match(&text), "{text:?}");
}

#[test]
fn a_checkout_names_its_commit_and_marks_changes() {
    let dir = repo();
    let hash = git(dir.path(), &["rev-parse", "--short", "HEAD"]);
    let clean = format!("0.1.0 ({hash} 2026-12-20)");
    let dirty = format!("0.1.0 ({hash}-dirty 2026-12-20)");
    assert_eq!(version_text(dir.path(), "0.1.0"), clean);

    fs::write(dir.path().join("Cargo.toml"), "changed").unwrap();
    assert_eq!(version_text(dir.path(), "0.1.0"), dirty);
    git(dir.path(), &["checkout", "-q", "Cargo.toml"]);
    assert_eq!(version_text(dir.path(), "0.1.0"), clean);

    fs::write(dir.path().join("untracked"), "").unwrap();
    assert_eq!(version_text(dir.path(), "0.1.0"), dirty);
}

#[test]
fn a_tree_that_is_not_a_checkout_has_the_plain_version() {
    let dir = tempfile::tempdir().unwrap();
    assert_eq!(version_text(dir.path(), "0.1.0"), "0.1.0");

    // Vendored into another repository, whose commit says nothing about this source.
    let outer = repo();
    let vendored = outer.path().join("vendor/barehand");
    fs::create_dir_all(&vendored).unwrap();
    fs::write(vendored.join("Cargo.toml"), "").unwrap();
    assert_eq!(version_text(&vendored, "0.1.0"), "0.1.0");
    assert_eq!(watched(&vendored), [vendored.join("Cargo.toml")]);

    // A repository without a commit.
    git(dir.path(), &["init", "-q"]);
    assert_eq!(version_text(dir.path(), "0.1.0"), "0.1.0");
}

#[test]
fn the_build_script_watches_where_the_commit_is_recorded() {
    let dir = repo();
    let root = dir.path();
    let manifest = root.join("Cargo.toml");
    let head = root.join(".git/HEAD");
    let main = root.join(".git/refs/heads/main");
    assert_eq!(watched(root), [manifest.clone(), head.clone(), main]);

    git(root, &["pack-refs", "--all"]);
    assert_eq!(
        watched(root),
        [
            manifest.clone(),
            head.clone(),
            root.join(".git/packed-refs"),
            root.join(".git/refs/heads"),
        ]
    );

    git(root, &["checkout", "-q", "--detach"]);
    assert_eq!(watched(root), [manifest, head]);

    // A linked worktree has its own HEAD, and its branch is in the main repository.
    let linked = tempfile::tempdir().unwrap();
    let linked = linked.path().canonicalize().unwrap().join("wt");
    git(
        root,
        &[
            "worktree",
            "add",
            "-q",
            "-b",
            "wt",
            linked.to_str().unwrap(),
        ],
    );
    let git_dir = root.canonicalize().unwrap().join(".git");
    let watched: Vec<_> = watched(&linked)
        .iter()
        .map(|p| p.canonicalize().unwrap())
        .collect();
    assert_eq!(
        watched,
        [
            linked.join("Cargo.toml"),
            git_dir.join("worktrees/wt/HEAD"),
            git_dir.join("refs/heads/wt"),
        ]
    );
}
