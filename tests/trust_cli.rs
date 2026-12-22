//! `barehand trust` through the real binary.

use std::path::{Path, PathBuf};
use std::process::{Command, Output, Stdio};

use serde_json::{Value, json};
use tempfile::TempDir;

struct Env {
    _dir: TempDir,
    /// Without links.
    root: PathBuf,
}

impl Env {
    /// Has the folders `work/sub`, and no `$BAREHAND_HOME` yet.
    fn new() -> Self {
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path().canonicalize().unwrap();
        std::fs::create_dir_all(root.join("work/sub")).unwrap();
        Self { _dir: dir, root }
    }

    fn work(&self) -> PathBuf {
        self.root.join("work")
    }

    fn config(&self) -> PathBuf {
        self.root.join("home/config.json")
    }

    fn write_config(&self, config: &Value) {
        std::fs::create_dir_all(self.root.join("home")).unwrap();
        std::fs::write(self.config(), config.to_string()).unwrap();
    }

    fn read_config(&self) -> Value {
        serde_json::from_slice(&std::fs::read(self.config()).unwrap()).unwrap()
    }

    fn projects(&self) -> Value {
        self.read_config()["projects"].clone()
    }

    fn command(&self, args: &[&str]) -> Command {
        let mut cmd = Command::new(env!("CARGO_BIN_EXE_barehand"));
        cmd.arg("trust")
            .args(args)
            .current_dir(self.work())
            .env("BAREHAND_HOME", self.root.join("home"))
            .env_remove("BAREHAND_SESSION")
            .stdin(Stdio::null());
        cmd
    }

    /// Runs the command, which must succeed, and returns its output.
    fn trust(&self, args: &[&str]) -> String {
        let out = self.command(args).output().unwrap();
        assert!(out.status.success(), "{out:?}");
        assert!(out.stderr.is_empty(), "{out:?}");
        String::from_utf8(out.stdout).unwrap()
    }

    /// Runs the command, which must fail, and returns the error.
    fn refused(&self, args: &[&str]) -> String {
        failed(&self.command(args).output().unwrap())
    }
}

fn failed(out: &Output) -> String {
    assert_eq!(out.status.code(), Some(1), "{out:?}");
    assert!(out.stdout.is_empty(), "{out:?}");
    String::from_utf8(out.stderr.clone()).unwrap()
}

fn key(path: &Path) -> &str {
    path.to_str().unwrap()
}

#[test]
fn a_decision_is_recorded_changed_and_removed() {
    let env = Env::new();
    let (work, sub) = (env.work(), env.work().join("sub"));

    // Without a home folder or a configuration.
    let out = env.trust(&[]);
    assert_eq!(out, format!("trusted {work:?} and the folders below it\n"));
    assert_eq!(env.read_config(), json!({"projects": {key(&work): true}}));

    let out = env.trust(&["--decline", "sub"]);
    assert_eq!(
        out,
        format!("not trusting {sub:?} and the folders below it\n")
    );
    assert_eq!(env.projects(), json!({key(&work): true, key(&sub): false}));

    env.trust(&["sub/../sub"]);
    assert_eq!(env.projects(), json!({key(&work): true, key(&sub): true}));

    let still = format!("it is still trusted, because of the decision for {work:?}\n");
    let out = env.trust(&["--remove", "sub"]);
    assert_eq!(
        out,
        format!("removed the trust decision for {sub:?}\n{still}")
    );
    assert_eq!(env.projects(), json!({key(&work): true}));

    // Nothing is left to remove, so nothing is written.
    let before = std::fs::read(env.config()).unwrap();
    let out = env.trust(&["--remove", "sub"]);
    assert_eq!(
        out,
        format!("no trust decision is recorded for {sub:?}\n{still}")
    );
    assert_eq!(std::fs::read(env.config()).unwrap(), before);

    let out = env.trust(&["--remove"]);
    assert_eq!(out, format!("removed the trust decision for {work:?}\n"));
    assert_eq!(env.projects(), json!({}));
}

#[test]
fn folders_below_with_the_opposite_decision_are_named() {
    let env = Env::new();
    let (work, sub) = (env.work(), env.work().join("sub"));
    std::fs::create_dir(env.work().join("same")).unwrap();
    std::fs::create_dir(env.root.join("work2")).unwrap();
    let except =
        format!("and the folders below it, except those with their own decision: {sub:?}\n");

    env.trust(&["sub"]);
    env.trust(&["../work2"]);
    env.trust(&["--decline", "same"]);
    let out = env.trust(&["--decline"]);
    assert_eq!(out, format!("not trusting {work:?} {except}"));
    assert_eq!(env.projects()[key(&sub)], true);

    env.trust(&["--decline", "sub"]);
    env.trust(&["same"]);
    let out = env.trust(&[]);
    assert_eq!(out, format!("trusted {work:?} {except}"));

    env.trust(&["--remove", "sub"]);
    let out = env.trust(&[]);
    assert_eq!(out, format!("trusted {work:?} and the folders below it\n"));
}

#[test]
fn removing_without_a_configuration_creates_nothing() {
    let env = Env::new();
    let out = env.trust(&["--remove"]);
    let work = env.work();
    assert_eq!(out, format!("no trust decision is recorded for {work:?}\n"));
    assert!(!env.root.join("home").exists());
}

#[test]
fn a_parent_component_after_a_missing_folder_is_resolved() {
    let env = Env::new();
    env.trust(&["sub"]);
    env.trust(&["--remove", "gone/../sub"]);
    assert_eq!(env.projects(), json!({}));

    env.trust(&["sub/../sub"]);
    std::fs::remove_dir(env.work().join("sub")).unwrap();
    env.trust(&["--remove", "sub/../sub"]);
    assert_eq!(env.projects(), json!({}));
}

#[test]
fn the_decision_that_is_left_can_be_for_a_deleted_folder() {
    let env = Env::new();
    let (work, a) = (env.work(), env.work().join("a"));
    let b = a.join("b");
    env.write_config(&json!({"projects": {key(&work): false, key(&a): true, key(&b): false}}));
    let out = env.trust(&["--remove", "a/b"]);
    let still = format!("it is still trusted, because of the decision for {a:?}\n");
    assert_eq!(
        out,
        format!("removed the trust decision for {b:?}\n{still}")
    );
}

#[test]
fn a_relative_entry_is_no_decision() {
    let env = Env::new();
    env.write_config(&json!({"projects": {".": true}}));
    let out = env.trust(&["--remove"]);
    let work = env.work();
    assert_eq!(out, format!("no trust decision is recorded for {work:?}\n"));
    env.trust(&["--decline"]);
    assert_eq!(env.projects(), json!({".": true, key(&work): false}));
}

#[test]
fn every_other_key_is_kept() {
    let env = Env::new();
    let config = |projects: Value| {
        json!({
            "model": "m",
            "not_a_known_key": {"b": [1, null]},
            "projects": projects,
        })
    };
    env.write_config(&config(json!({"/elsewhere": {"trusted": true}})));
    env.trust(&[]);
    let both = json!({"/elsewhere": {"trusted": true}, key(&env.work()): true});
    assert_eq!(env.read_config(), config(both));
    env.trust(&["--remove"]);
    let one = json!({"/elsewhere": {"trusted": true}});
    assert_eq!(env.read_config(), config(one));
}

#[test]
fn it_refuses_to_run_inside_a_session() {
    let env = Env::new();
    let config = json!({"projects": {key(&env.work()): false}});
    env.write_config(&config);
    for args in [&[][..], &["--decline", "sub"], &["--remove"]] {
        let out = env
            .command(args)
            .env("BAREHAND_SESSION", env.root.join("session"))
            .output()
            .unwrap();
        let err = failed(&out);
        assert!(err.contains("BAREHAND_SESSION is set"), "{err}");
        assert_eq!(env.read_config(), config);
    }
}

#[test]
fn what_cannot_be_recorded_is_an_error() {
    let env = Env::new();
    std::fs::write(env.work().join("file"), "").unwrap();
    for (args, reason) in [
        (&["gone"][..], "cannot find the folder \"gone\""),
        // An unset variable in a script.
        (&[""], "a value is required"),
        (&["--remove", ""], "a value is required"),
        (&["file"], "is not a folder"),
        (&["--decline", "--remove"], "cannot be used with"),
    ] {
        let err = env.refused(args);
        assert!(err.contains(reason), "{args:?}: {err}");
        assert!(!env.config().exists(), "{args:?}");
    }

    env.write_config(&json!({}));
    std::fs::write(env.config(), "{broken").unwrap();
    for args in [&[][..], &["--remove"]] {
        let err = env.refused(args);
        assert!(err.contains("is not valid JSON"), "{err}");
        assert_eq!(std::fs::read(env.config()).unwrap(), b"{broken");
    }
}

#[cfg(unix)]
#[test]
fn an_entry_for_a_link_to_the_folder_is_the_same_decision() {
    let env = Env::new();
    // Sorts after `work`, so it would win over the new entry.
    let link = env.root.join("zlink");
    std::os::unix::fs::symlink(env.work(), &link).unwrap();
    let by_link = json!({"projects": {key(&link): true}});

    env.write_config(&by_link);
    env.trust(&["--decline"]);
    assert_eq!(env.projects(), json!({key(&env.work()): false}));

    env.write_config(&by_link);
    env.trust(&["--remove"]);
    assert_eq!(env.projects(), json!({}));
}

#[cfg(unix)]
#[test]
fn the_decision_for_a_deleted_folder_can_be_removed() {
    let env = Env::new();
    let link = env.root.join("link");
    std::os::unix::fs::symlink(env.work(), &link).unwrap();
    let sub = link.join("sub");
    env.trust(&[key(&sub)]);
    std::fs::remove_dir(&sub).unwrap();
    env.trust(&["--remove", key(&sub)]);
    assert_eq!(env.projects(), json!({}));

    // Written by hand, with the link in it.
    env.write_config(&json!({"projects": {key(&env.work()): true, key(&sub): false}}));
    let out = env.trust(&["--remove", key(&sub)]);
    let still = format!("because of the decision for {:?}\n", env.work());
    assert!(
        out.starts_with("removed ") && out.ends_with(&still),
        "{out}"
    );
    assert_eq!(env.projects(), json!({key(&env.work()): true}));
}

#[test]
fn concurrent_runs_keep_each_others_decisions() {
    let env = Env::new();
    let names: Vec<String> = (0..8).map(|i| format!("p{i}")).collect();
    for name in &names {
        std::fs::create_dir(env.work().join(name)).unwrap();
    }
    let runs: Vec<_> = names
        .iter()
        .map(|name| env.command(&[name]).stdout(Stdio::null()).spawn().unwrap())
        .collect();
    for mut run in runs {
        assert!(run.wait().unwrap().success());
    }
    assert_eq!(env.projects().as_object().unwrap().len(), names.len());
}
