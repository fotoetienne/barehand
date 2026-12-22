//! `barehand skill install` through the real binary.

use std::path::{Path, PathBuf};
use std::process::{Command, Output};

/// Runs the command with `home` as the home directory and `cwd` as the current one.
fn install(home: &Path, cwd: &Path, args: &[&str]) -> Output {
    Command::new(env!("CARGO_BIN_EXE_barehand"))
        .args(["skill", "install"])
        .args(args)
        .env("HOME", home)
        .current_dir(cwd)
        .output()
        .unwrap()
}

fn source() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("contrib/skills/barehand")
}

/// The relative path and contents of every file below `dir`, sorted. Skips strays such as
/// `.DS_Store`.
fn files(dir: &Path) -> Vec<(PathBuf, Vec<u8>)> {
    fn walk(root: &Path, dir: &Path, found: &mut Vec<(PathBuf, Vec<u8>)>) {
        for entry in std::fs::read_dir(dir).unwrap() {
            let path = entry.unwrap().path();
            if path.is_dir() {
                walk(root, &path, found);
            } else if !path.file_name().unwrap().to_string_lossy().starts_with('.') {
                let text = std::fs::read(&path).unwrap();
                found.push((path.strip_prefix(root).unwrap().to_path_buf(), text));
            }
        }
    }
    let mut found = Vec::new();
    walk(dir, dir, &mut found);
    found.sort();
    found
}

fn stdout(out: &Output) -> String {
    assert!(out.status.success(), "{out:?}");
    String::from_utf8(out.stdout.clone()).unwrap()
}

#[test]
fn installs_every_file_of_the_skill_into_the_home_directory() {
    let (home, cwd) = (tempfile::tempdir().unwrap(), tempfile::tempdir().unwrap());
    // The temporary directory can be behind a link, which the report would mention.
    let home = home.path().canonicalize().unwrap();
    let report = stdout(&install(&home, cwd.path(), &[]));

    let target = home.join(".agents/skills/barehand");
    let installed = files(&target);
    assert!(
        installed == files(&source()),
        "add new skill files to FILES in src/skill.rs"
    );
    let expected: Vec<_> = installed
        .iter()
        .map(|(path, _)| format!("wrote {}", target.join(path).display()))
        .collect();
    let mut lines: Vec<_> = report.lines().collect();
    lines.sort_unstable();
    assert_eq!(lines, expected);
    assert!(files(cwd.path()).is_empty());
}

#[test]
fn project_and_dir_select_another_skills_directory() {
    let (home, cwd) = (tempfile::tempdir().unwrap(), tempfile::tempdir().unwrap());
    stdout(&install(home.path(), cwd.path(), &["--project"]));
    stdout(&install(
        home.path(),
        cwd.path(),
        &["--dir", "other/skills"],
    ));
    for dir in [".agents/skills/barehand", "other/skills/barehand"] {
        assert!(files(&cwd.path().join(dir)) == files(&source()), "{dir}");
    }
    assert!(files(home.path()).is_empty());

    let both = install(home.path(), cwd.path(), &["--project", "--dir", "x"]);
    assert_eq!(both.status.code(), Some(1));
}

#[test]
fn a_modified_install_is_only_replaced_with_force() {
    let home = tempfile::tempdir().unwrap();
    let run = |args: &[&str]| install(home.path(), home.path(), args);
    stdout(&run(&[]));
    assert!(stdout(&run(&[])).contains("already up to date"));

    let target = home.path().join(".agents/skills/barehand");
    let skill = target.join("SKILL.md");
    std::fs::write(&skill, "mine").unwrap();
    std::fs::write(target.join("notes.md"), "also mine").unwrap();
    let refused = run(&[]);
    assert_eq!(refused.status.code(), Some(1));
    assert!(refused.stdout.is_empty());
    let err = String::from_utf8_lossy(&refused.stderr);
    assert!(
        err.contains("--force") && err.contains(skill.to_str().unwrap()),
        "{err}"
    );
    assert_eq!(std::fs::read(&skill).unwrap(), b"mine");

    assert!(stdout(&run(&["--force"])).contains("wrote "));
    assert!(std::fs::read(&skill).unwrap() == std::fs::read(source().join("SKILL.md")).unwrap());
    // Files that are not part of the skill stay.
    assert_eq!(
        std::fs::read(target.join("notes.md")).unwrap(),
        b"also mine"
    );
}

#[test]
fn without_a_home_directory_it_asks_for_dir() {
    let cwd = tempfile::tempdir().unwrap();
    let out = install(Path::new(""), cwd.path(), &[]);
    assert_eq!(out.status.code(), Some(1));
    assert!(String::from_utf8_lossy(&out.stderr).contains("--dir"));
    assert!(files(cwd.path()).is_empty());
}

#[cfg(unix)]
#[test]
fn a_broken_link_in_place_of_the_folder_is_named() {
    let dir = tempfile::tempdir().unwrap();
    let link = dir.path().join("barehand");
    std::os::unix::fs::symlink(dir.path().join("gone"), &link).unwrap();
    let out = install(
        dir.path(),
        dir.path(),
        &["--force", "--dir", dir.path().to_str().unwrap()],
    );
    assert_eq!(out.status.code(), Some(1));
    let err = String::from_utf8_lossy(&out.stderr);
    let expected = format!("cannot create the folder {}:", link.display());
    assert!(err.contains(&expected), "{err}");
}

#[cfg(unix)]
#[test]
fn a_file_written_through_a_link_is_reported_where_it_is() {
    let dir = tempfile::tempdir().unwrap();
    let root = dir.path().canonicalize().unwrap();
    let checkout = root.join("checkout");
    std::fs::create_dir(&checkout).unwrap();
    std::fs::write(checkout.join("SKILL.md"), "newer").unwrap();
    let link = root.join("barehand");
    std::os::unix::fs::symlink(&checkout, &link).unwrap();

    let args = ["--force", "--dir", root.to_str().unwrap()];
    let report = stdout(&install(&root, &root, &args));
    let expected = format!(
        "wrote {} (really {})\n",
        link.join("SKILL.md").display(),
        checkout.join("SKILL.md").display()
    );
    assert_eq!(report, expected);
    assert!(link.is_symlink());
    assert!(files(&checkout) == files(&source()));
}

#[test]
fn a_tilde_the_shell_left_in_dir_is_rejected() {
    let cwd = tempfile::tempdir().unwrap();
    let out = install(cwd.path(), cwd.path(), &["--dir=~/.claude/skills"]);
    assert_eq!(out.status.code(), Some(1));
    let err = String::from_utf8_lossy(&out.stderr);
    assert!(err.contains("--dir ~/.claude/skills"), "{err}");
    assert!(!cwd.path().join("~").exists());

    // A folder that really has that name can still be used.
    stdout(&install(cwd.path(), cwd.path(), &["--dir", "./~"]));
    assert!(files(&cwd.path().join("~/barehand")) == files(&source()));
}

#[cfg(unix)]
#[test]
fn force_leaves_a_file_that_the_skill_links_to_alone() {
    use std::os::unix::fs::{PermissionsExt, symlink};
    let home = tempfile::tempdir().unwrap();
    let run = |args: &[&str]| install(home.path(), home.path(), args);
    let target = home.path().join(".agents/skills/barehand");
    std::fs::create_dir_all(&target).unwrap();
    let (skill, notes) = (target.join("SKILL.md"), target.join("notes.md"));
    std::fs::write(&notes, "mine").unwrap();
    let link_symbolically = || symlink("notes.md", &skill).unwrap();
    let link_hard = || std::fs::hard_link(&notes, &skill).unwrap();

    for link in [&link_symbolically as &dyn Fn(), &link_hard] {
        link();
        assert_eq!(run(&[]).status.code(), Some(1));
        stdout(&run(&["--force"]));
        assert_eq!(std::fs::read(&notes).unwrap(), b"mine");
        assert!(!skill.is_symlink());
        assert!(
            std::fs::read(&skill).unwrap() == std::fs::read(source().join("SKILL.md")).unwrap()
        );
        // As readable as any other new file, not private like a temporary one.
        let mode = |path: &Path| std::fs::metadata(path).unwrap().permissions().mode();
        assert_eq!(mode(&skill), mode(&notes));
        // Nothing temporary is left.
        assert_eq!(std::fs::read_dir(&target).unwrap().count(), 2);
        std::fs::remove_file(&skill).unwrap();
    }

    symlink("gone.md", &skill).unwrap();
    let refused = run(&[]);
    assert_eq!(refused.status.code(), Some(1));
    assert!(String::from_utf8_lossy(&refused.stderr).contains("broken link"));
    stdout(&run(&["--force"]));
    assert!(!skill.is_symlink() && !target.join("gone.md").exists());
}
