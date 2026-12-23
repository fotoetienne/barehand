//! `barehand skill install` and `barehand skill list` through the real binary.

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

/// Has the folders `user` (`~`), `home` (`$BAREHAND_HOME`), and `work/sub`.
struct Skills {
    _dir: tempfile::TempDir,
    root: PathBuf,
}

impl Skills {
    fn new() -> Self {
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path().canonicalize().unwrap();
        for folder in ["user", "home", "work/sub"] {
            std::fs::create_dir_all(root.join(folder)).unwrap();
        }
        Self { _dir: dir, root }
    }

    /// Writes a skill to the skills directory `dir` and returns the path of its `SKILL.md`.
    fn add(&self, dir: &str, name: &str, frontmatter: &str) -> String {
        let folder = self.root.join(dir).join(name);
        std::fs::create_dir_all(&folder).unwrap();
        let path = folder.join("SKILL.md");
        std::fs::write(&path, format!("---\nname: {name}\n{frontmatter}\n---\n")).unwrap();
        path.to_str().unwrap().to_string()
    }

    fn trust_work(&self) {
        let config =
            serde_json::json!({"projects": {self.root.join("work").to_str().unwrap(): true}});
        std::fs::write(self.root.join("home/config.json"), config.to_string()).unwrap();
    }

    fn list(&self, names: &[&str]) -> Command {
        let mut cmd = Command::new(env!("CARGO_BIN_EXE_barehand"));
        cmd.args(["skill", "list"])
            .args(names)
            .env("HOME", self.root.join("user"))
            .env("BAREHAND_HOME", self.root.join("home"))
            .env_remove("BAREHAND_SESSION")
            .current_dir(self.root.join("work"));
        cmd
    }
}

#[test]
fn list_prints_paths_and_full_descriptions() {
    let env = Skills::new();
    let out = env.list(&[]).output().unwrap();
    assert_eq!(stdout(&out), "");
    assert!(String::from_utf8_lossy(&out.stderr).contains("no skills"));

    let long = "é".repeat(2_000);
    let a = env.add("user/.agents/skills", "a", &format!("description: {long}"));
    let b = env.add("home/skills", "b", "description: >\n  two\n  lines");
    let p = env.add("work/.agents/skills", "p", "description: project");
    let hidden = "disable-model-invocation: true";
    env.add("home/skills", "hidden", hidden);
    let [a, b, p] = [
        format!("- a ({a}): {long}\n"),
        format!("- b ({b}): two lines\n"),
        format!("- p ({p}): project\n"),
    ];
    let list = |names: &[&str]| stdout(&env.list(names).output().unwrap());
    assert_eq!(list(&[]), format!("{a}{b}"));
    env.trust_work();
    assert_eq!(list(&[]), format!("{p}{a}{b}"));
    assert_eq!(list(&["a"]), a);
    assert_eq!(list(&["b", "p"]), format!("{p}{b}"));

    // The one of the project counts, although the model may not start it.
    env.add("work/.agents/skills", "a", hidden);
    assert_eq!(list(&[]), format!("{p}{b}"));
}

#[test]
fn list_fails_for_a_skill_the_model_is_not_told_about() {
    let env = Skills::new();
    env.add("home/skills", "known", "");
    env.add("home/skills", "hidden", "disable-model-invocation: true");
    env.add("work/.agents/skills", "untrusted", "");
    for name in ["gone", "hidden", "untrusted"] {
        let out = env.list(&["known", name]).output().unwrap();
        assert_eq!(out.status.code(), Some(1), "{name}");
        assert!(out.stdout.is_empty(), "{name}");
        let err = String::from_utf8_lossy(&out.stderr);
        assert!(
            err.contains(&format!("no skill named \"{name}\";")),
            "{err}"
        );
    }
}

#[test]
fn list_inside_a_session_shows_the_skills_of_its_folder() {
    let env = Skills::new();
    env.trust_work();
    env.add("work/.agents/skills", "p", "description: project");
    let session = env.root.join("session");
    std::fs::create_dir(&session).unwrap();
    let config = serde_json::json!({"workdir": env.root.join("work")});
    std::fs::write(session.join("config.json"), config.to_string()).unwrap();

    let elsewhere = env.root.join("user");
    let out = env.list(&[]).current_dir(&elsewhere).output().unwrap();
    assert_eq!(stdout(&out), "");
    let out = env
        .list(&["p"])
        .current_dir(&elsewhere)
        .env("BAREHAND_SESSION", &session)
        .output()
        .unwrap();
    assert!(stdout(&out).starts_with("- p ("));

    // A relative folder is where the command starts, not one below it.
    std::fs::write(session.join("config.json"), r#"{"workdir": "work"}"#).unwrap();
    let out = env
        .list(&["p"])
        .env("BAREHAND_SESSION", &session)
        .output()
        .unwrap();
    assert!(stdout(&out).starts_with("- p ("));
}

#[test]
fn list_shows_the_skills_of_the_configured_workdir() {
    let env = Skills::new();
    let here = env.root.join("work");
    let configured = env.root.join("configured");
    env.add("work/.agents/skills", "here", "");
    let path = env.add("configured/.agents/skills", "there", "description: x");
    let config = serde_json::json!({
        "workdir": configured,
        "projects": {here.to_str().unwrap(): true, configured.to_str().unwrap(): true},
    });
    std::fs::write(env.root.join("home/config.json"), config.to_string()).unwrap();
    let out = env.list(&[]).current_dir(&here).output().unwrap();
    assert_eq!(stdout(&out), format!("- there ({path}): x\n"));
}

#[test]
fn list_prints_no_control_sequences() {
    let env = Skills::new();
    let path = env.add("home/skills", "s", "description: a\x1b[2Jb");
    let out = env.list(&[]).output().unwrap();
    assert_eq!(stdout(&out), format!("- s ({path}): ab\n"));
}
