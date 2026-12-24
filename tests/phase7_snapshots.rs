//! Phase 7: `/undo`, which restores the files of the working directory from the snapshots before
//! and after each turn, against the mock Responses server. How the interactive CLI uses it is in
//! `phase6_interactive.rs`.
#![cfg(unix)]

#[path = "support/mock_server.rs"]
mod mock_server;

use std::collections::BTreeMap;
use std::fs::{File, OpenOptions};
use std::os::unix::fs::{PermissionsExt, symlink};
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use barehand::agent::{Agent, AgentBuilder, AgentError, TurnOutcome};
use barehand::config::{Config, HookSpec, SessionStatus};
use barehand::events::AgentEvent;
use barehand::extensions::snapshots::{Restored, UndoOutcome, Undone};
use barehand::resume::ColdPolicy;
use barehand::session::sha256_hex;
use mock_server::{MockServer, Reply};
use serde_json::{Value, json};
use tempfile::TempDir;

const NOTE: &str = "[harness] the user ran /undo";

fn completed(output: Value) -> Reply {
    let data = json!({"type": "response.completed", "response": {
        "id": "r", "status": "completed", "model": "gpt-5.4", "output": output,
        "usage": {"input_tokens": 100, "output_tokens": 10},
    }});
    Reply::sse_bytes(format!("event: response.completed\ndata: {data}\n\n").as_bytes())
}

fn say(text: &str) -> Reply {
    completed(
        json!([{"type": "message", "role": "assistant", "status": "completed",
                      "content": [{"type": "output_text", "text": text}]}]),
    )
}

fn call(command: &str) -> Reply {
    let id = format!("call_{}", &sha256_hex(command.as_bytes())[..8]);
    completed(
        json!([{"type": "function_call", "status": "completed", "call_id": id,
                      "name": "bash", "arguments": json!({"command": command}).to_string()}]),
    )
}

/// The replies for one turn for each of `commands`.
fn turns(commands: &[&str]) -> Vec<Reply> {
    let turn = |command: &&str| [call(command), say("done")];
    commands.iter().flat_map(turn).collect()
}

struct Env {
    root: TempDir,
    server: MockServer,
    events: Arc<Mutex<Vec<AgentEvent>>>,
}

impl Env {
    async fn new(replies: Vec<Reply>) -> Self {
        let env = Self {
            root: TempDir::new().unwrap(),
            server: MockServer::start(replies).await,
            events: Arc::default(),
        };
        std::fs::create_dir_all(env.work()).unwrap();
        env
    }

    fn work(&self) -> PathBuf {
        self.root.path().join("work")
    }

    fn home(&self) -> PathBuf {
        self.root.path().join("home")
    }

    fn cfg(&self) -> Config {
        let mut c = Config::defaults(false);
        c.api_base = Some(self.server.api_base());
        c.auth = "none".into();
        c.workdir = self.work();
        c.request_max_retries = 0;
        c.stream_max_retries = 0;
        c.unbounded_connection_retries = false;
        c
    }

    fn customize(&self, builder: AgentBuilder) -> AgentBuilder {
        let events = self.events.clone();
        builder
            .barehand_home(self.home())
            .user_home(Some(self.root.path().join("user")))
            .on_event(move |event| events.lock().unwrap().push(event))
            .undo_snapshots()
    }

    fn agent_with(&self, cfg: Config) -> Agent {
        let builder = Agent::create(self.root.path().join("sessions"), cfg);
        self.customize(builder).build().unwrap()
    }

    fn agent(&self) -> Agent {
        self.agent_with(self.cfg())
    }

    /// The store of the snapshots of `workdir`.
    fn store_of(&self, workdir: &Path) -> PathBuf {
        let workdir = std::fs::canonicalize(workdir).unwrap();
        let key = sha256_hex(workdir.to_str().unwrap().as_bytes());
        self.home().join("snapshots").join(&key[..32])
    }

    fn store(&self) -> PathBuf {
        self.store_of(&self.work())
    }

    /// While this is held, no snapshot can be taken.
    fn hold_store(&self) -> File {
        std::fs::create_dir_all(self.home().join("snapshots")).unwrap();
        let mut options = OpenOptions::new();
        let options = options.create(true).truncate(false).write(true);
        let file = options.open(self.store().with_extension("lock")).unwrap();
        file.lock().unwrap();
        file
    }

    /// The names of the steps in the store, oldest first.
    fn steps(&self) -> Vec<String> {
        names(&self.store().join("turns"))
    }

    /// The messages about snapshots that failed.
    fn failures(&self) -> Vec<String> {
        let events = self.events.lock().unwrap();
        let message = |event: &AgentEvent| match event {
            AgentEvent::Recovery {
                action: "snapshot_failed",
                message,
                ..
            } => Some(message.clone()),
            _ => None,
        };
        events.iter().filter_map(message).collect()
    }

    fn input(&self, request: usize) -> Vec<Value> {
        let requests = self.server.requests();
        requests[request].json()["input"]
            .as_array()
            .unwrap()
            .clone()
    }
}

fn names(dir: &Path) -> Vec<String> {
    let entries = std::fs::read_dir(dir).into_iter().flatten().flatten();
    let mut names: Vec<String> = entries
        .map(|e| e.file_name().into_string().unwrap())
        .collect();
    names.sort();
    names
}

fn write(dir: &Path, path: &str, contents: impl AsRef<[u8]>) {
    let path = dir.join(path);
    std::fs::create_dir_all(path.parent().unwrap()).unwrap();
    std::fs::write(path, contents).unwrap();
}

fn read(dir: &Path, path: &str) -> String {
    std::fs::read_to_string(dir.join(path)).unwrap_or_else(|e| panic!("{path}: {e}"))
}

fn mode(dir: &Path, path: &str) -> u32 {
    let meta = std::fs::symlink_metadata(dir.join(path)).unwrap();
    meta.permissions().mode() & 0o777
}

/// Every file and link below `dir`, with its contents or target, and every folder.
fn tree(dir: &Path) -> BTreeMap<PathBuf, Vec<u8>> {
    let mut all = BTreeMap::new();
    let mut open = vec![dir.to_path_buf()];
    while let Some(folder) = open.pop() {
        for entry in std::fs::read_dir(folder).unwrap() {
            let path = entry.unwrap().path();
            let contents = if path.is_symlink() {
                let target = std::fs::read_link(&path).unwrap();
                target.into_os_string().into_encoded_bytes()
            } else if path.is_dir() {
                open.push(path.clone());
                Vec::new()
            } else {
                std::fs::read(&path).unwrap()
            };
            all.insert(path, contents);
        }
    }
    all
}

/// git without the configuration of whoever runs the tests.
fn git(dir: &Path, args: &[&str]) -> String {
    let output = Command::new("git")
        .args(["-c", "user.name=t", "-c", "user.email=t@example.com"])
        .args(args)
        .current_dir(dir)
        .env("GIT_CONFIG_GLOBAL", "/dev/null")
        .env("GIT_CONFIG_NOSYSTEM", "1")
        .output()
        .unwrap();
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(output.status.success(), "git {args:?}: {stderr}");
    String::from_utf8(output.stdout).unwrap()
}

fn commit_all(dir: &Path) {
    git(dir, &["init", "--quiet"]);
    git(dir, &["add", "."]);
    git(dir, &["commit", "--quiet", "-m", "first"]);
}

async fn prompt(agent: &mut Agent, text: &str) -> Result<TurnOutcome, AgentError> {
    agent.submit_user_message(text).unwrap();
    agent.run_turn(true).await
}

async fn turn(agent: &mut Agent) {
    let outcome = prompt(agent, "go on").await.unwrap();
    assert_eq!(outcome.status, SessionStatus::Replied);
}

async fn undo(agent: &mut Agent) -> UndoOutcome {
    agent.undo(false).await.unwrap()
}

fn undone(outcome: UndoOutcome) -> Undone {
    match outcome {
        UndoOutcome::Undone(done) => done,
        other => panic!("{other:?}"),
    }
}

fn restored(done: &Undone) -> Vec<(&str, Restored)> {
    let files = done.files.iter();
    files.map(|f| (f.path.as_str(), f.change)).collect()
}

fn unavailable(outcome: UndoOutcome) -> String {
    match outcome {
        UndoOutcome::Unavailable(why) => why,
        other => panic!("{other:?}"),
    }
}

fn changed(outcome: UndoOutcome) -> (Vec<String>, bool) {
    match outcome {
        UndoOutcome::Changed(changed) => (changed.files, changed.end_unknown),
        other => panic!("{other:?}"),
    }
}

// ----- what is restored -----

const CHANGES: &str = "echo new > changed.txt; rm gone.txt; rm -r folder; mkdir -p deep/er; \
                       echo x > deep/er/added.txt; echo y > folder";

fn write_files(work: &Path) {
    write(work, "changed.txt", "old\n");
    write(work, "gone.txt", "here\n");
    write(work, "folder/a.txt", "a\n");
    write(work, "same.txt", "same\n");
}

async fn restores_all_changes(env: &Env) {
    let work = env.work();
    let before = tree(&work);
    let mut agent = env.agent();
    turn(&mut agent).await;
    assert_eq!(read(&work, "changed.txt"), "new\n");
    assert_eq!(read(&work, "folder"), "y\n");

    let done = undone(undo(&mut agent).await);
    let expected = [
        ("changed.txt", Restored::Reset),
        ("deep/er/added.txt", Restored::Removed),
        ("folder", Restored::Removed),
        ("folder/a.txt", Restored::Recreated),
        ("gone.txt", Restored::Recreated),
    ];
    assert_eq!(restored(&done), expected);
    assert_eq!(done.failed, []);
    assert_eq!(tree(&work), before);
    assert_eq!(env.failures(), [""; 0]);
}

#[tokio::test]
async fn undo_restores_changed_new_and_deleted_files_without_a_git_repository() {
    let env = Env::new(turns(&[CHANGES])).await;
    write_files(&env.work());
    restores_all_changes(&env).await;
}

#[tokio::test]
async fn undo_leaves_the_projects_repository_alone() {
    let env = Env::new(turns(&[CHANGES])).await;
    let work = env.work();
    write_files(&work);
    write(&work, "staged.txt", "1\n");
    commit_all(&work);
    // Not all of it is what git would write.
    write(&work, "staged.txt", "2\n");
    git(&work, &["add", "staged.txt"]);
    write(&work, "staged.txt", "3\n");
    write(&work, "untracked.txt", "u\n");
    // Compares the whole of `.git` too: the index, refs, and objects.
    restores_all_changes(&env).await;
    git(&work, &["fsck", "--strict"]);

    // Committed contents are borrowed, others are not.
    let alternates = read(&env.store(), "git/objects/info/alternates");
    let objects = std::fs::canonicalize(work.join(".git/objects")).unwrap();
    assert_eq!(
        std::fs::canonicalize(alternates.trim_end()).unwrap(),
        objects
    );
    let own = |contents: &str| {
        let sha = git(&work, &["hash-object", contents]);
        let (folder, name) = sha.trim_end().split_at(2);
        let object = env.store().join("git/objects").join(folder).join(name);
        object.exists()
    };
    assert!(!own("same.txt"));
    assert!(own("untracked.txt"));
}

#[tokio::test]
async fn undo_works_in_a_folder_of_a_repository() {
    let command = "echo 2 > sub/f.txt; echo 2 > sub/log; echo 2 > other.txt";
    let env = Env::new(turns(&[&format!("cd ..; {command}")])).await;
    let top = env.work();
    write(&top, ".gitignore", "log\n");
    write(&top, "sub/f.txt", "1\n");
    write(&top, "other.txt", "1\n");
    commit_all(&top);
    write(&top, "sub/log", "1\n");
    let mut cfg = env.cfg();
    cfg.workdir = top.join("sub");
    let mut agent = env.agent_with(cfg);
    turn(&mut agent).await;

    let done = undone(undo(&mut agent).await);
    assert_eq!(restored(&done), [("f.txt", Restored::Reset)]);
    assert_eq!(read(&top, "sub/f.txt"), "1\n");
    // Ignored by the rules of the project, and outside the working directory.
    assert_eq!(read(&top, "sub/log"), "2\n");
    assert_eq!(read(&top, "other.txt"), "2\n");
}

#[tokio::test]
async fn a_relative_excludes_file_belongs_to_the_top_of_the_project() {
    let command = "for f in a.rel a.not; do echo 2 > $f; done";
    let env = Env::new(turns(&[command])).await;
    let work = env.work();
    write(&work, "rules", "*.rel\n");
    write(&work, "sub/rules", "*.not\n");
    for name in ["sub/a.rel", "sub/a.not"] {
        write(&work, name, "1\n");
    }
    git(&work, &["init", "--quiet"]);
    git(&work, &["config", "core.excludesFile", "rules"]);
    let mut cfg = env.cfg();
    cfg.workdir = work.join("sub");
    let mut agent = env.agent_with(cfg);
    turn(&mut agent).await;
    let done = undone(undo(&mut agent).await);
    assert_eq!(restored(&done), [("a.not", Restored::Reset)]);
    assert_eq!(read(&work, "sub/a.rel"), "2\n");
}

#[tokio::test]
async fn undo_works_in_a_folder_that_its_project_ignores() {
    let env = Env::new(turns(&["echo 2 > f.txt"])).await;
    let top = env.work();
    write(&top, ".gitignore", "scratch/\n");
    commit_all(&top);
    write(&top, "scratch/f.txt", "1\n");
    let mut cfg = env.cfg();
    cfg.workdir = top.join("scratch");
    let mut agent = env.agent_with(cfg);
    turn(&mut agent).await;
    undone(undo(&mut agent).await);
    assert_eq!(read(&top, "scratch/f.txt"), "1\n");
}

#[tokio::test]
async fn undo_brings_contents_back_byte_for_byte() {
    let command = "for f in crlf.txt id.txt filtered.txt bytes.bin; do echo x > $f; done";
    let env = Env::new(turns(&[command])).await;
    let work = env.work();
    // Git would change all of these on their way in or out.
    let attributes = "* text=auto eol=lf\nid.txt ident\nfiltered.txt filter=shout\n";
    write(&work, ".gitattributes", attributes);
    write(&work, "crlf.txt", "a\r\nb\r\n");
    write(&work, "id.txt", "$Id: mine $\n");
    write(&work, "filtered.txt", "quiet\n");
    write(&work, "bytes.bin", [0u8, 255, 10, 13, 10]);
    git(&work, &["init", "--quiet"]);
    git(&work, &["config", "filter.shout.clean", "tr a-z A-Z"]);
    git(&work, &["config", "core.autocrlf", "true"]);
    let before = tree(&work);
    let mut agent = env.agent();
    turn(&mut agent).await;
    let done = undone(undo(&mut agent).await);
    assert_eq!(done.files.len(), 4);
    assert_eq!(tree(&work), before);
}

#[tokio::test]
async fn undo_restores_links_and_the_executable_bit() {
    let command = "ln -sf b link; rm turned; ln -s a turned; chmod +x plain; rm script; \
                   echo x > private; chmod 644 private";
    let env = Env::new(turns(&[command])).await;
    let work = env.work();
    symlink("a", work.join("link")).unwrap();
    for path in ["turned", "plain", "script", "private"] {
        write(&work, path, path);
    }
    let set_mode = |path: &str, mode| {
        std::fs::set_permissions(work.join(path), PermissionsExt::from_mode(mode)).unwrap();
    };
    set_mode("script", 0o755);
    set_mode("private", 0o600);
    let mut agent = env.agent();
    turn(&mut agent).await;
    // Which a snapshot does not know. A restored file is as open as it is now, not more.
    set_mode("private", 0o600);
    undone(undo(&mut agent).await);
    assert_eq!(
        std::fs::read_link(work.join("link")).unwrap(),
        Path::new("a")
    );
    assert!(!work.join("turned").is_symlink());
    assert_eq!(read(&work, "turned"), "turned");
    assert_eq!(mode(&work, "plain") & 0o111, 0);
    assert_ne!(mode(&work, "script") & 0o100, 0);
    assert_eq!(read(&work, "private"), "private");
    assert_eq!(mode(&work, "private"), 0o600);
}

#[tokio::test]
async fn a_restored_file_is_as_private_as_before_the_turn() {
    let command = "rm gone; rm -r secret; rm made_new; echo 2 > made_new; chmod 666 made_new; \
                   rm plain; chmod 700 fixed; rm -r fixed";
    let env = Env::new(turns(&[command])).await;
    let work = env.work();
    for path in ["gone", "secret/deep/f", "made_new", "plain", "fixed/f"] {
        write(&work, path, "1\n");
    }
    let set_mode = |path: &str, mode| {
        std::fs::set_permissions(work.join(path), PermissionsExt::from_mode(mode)).unwrap();
    };
    let plain = mode(&work, "plain");
    set_mode("gone", 0o600);
    set_mode("made_new", 0o600);
    set_mode("secret", 0o700);
    set_mode("fixed", 0o500);
    let mut agent = env.agent();
    turn(&mut agent).await;
    let done = undone(undo(&mut agent).await);
    assert_eq!(done.files.len(), 5, "{done:?}");
    let modes = ["gone", "made_new", "secret", "fixed", "plain"].map(|path| mode(&work, path));
    assert_eq!(modes, [0o600, 0o600, 0o700, 0o700, plain]);
}

#[tokio::test]
async fn undo_does_not_write_through_a_link_to_another_folder() {
    let env = Env::new(turns(&["rm -r d; ln -s ../outside d; echo x > d/f"])).await;
    let work = env.work();
    write(&work, "d/f", "inside\n");
    let outside = env.root.path().join("outside");
    std::fs::create_dir_all(&outside).unwrap();
    let mut agent = env.agent();
    turn(&mut agent).await;
    let done = undone(undo(&mut agent).await);
    let expected = [("d", Restored::Removed), ("d/f", Restored::Recreated)];
    assert_eq!(restored(&done), expected);
    assert!(!work.join("d").is_symlink());
    assert_eq!(read(&work, "d/f"), "inside\n");
    assert_eq!(read(&outside, "f"), "x\n");
}

#[tokio::test]
async fn undo_does_not_follow_a_link_that_was_made_after_the_turn() {
    let env = Env::new(turns(&["rm d/f d/deep/f"])).await;
    let work = env.work();
    write(&work, "d/f", "1\n");
    write(&work, "d/deep/f", "1\n");
    let outside = env.root.path().join("outside");
    std::fs::create_dir_all(&outside).unwrap();
    let mut agent = env.agent();
    turn(&mut agent).await;
    std::fs::remove_dir_all(work.join("d")).unwrap();
    symlink(&outside, work.join("d")).unwrap();
    let done = undone(agent.undo(true).await.unwrap());
    assert_eq!(done.files, []);
    let failed: Vec<&str> = done.failed.iter().map(|(path, _)| path.as_str()).collect();
    assert_eq!(failed, ["d/deep/f", "d/f"]);
    assert_eq!(names(&outside), [""; 0]);
}

// ----- what is left out -----

#[tokio::test]
async fn undo_says_what_it_does_not_cover() {
    let command = "for f in ignored.log node_modules/m .venv/v sub/__pycache__/p big was_big f; \
                   do echo 2 > $f; done; head -c 1100000 /dev/zero > new_big; \
                   git init --quiet repo; echo 2 > repo/f";
    let env = Env::new(turns(&[command])).await;
    let work = env.work();
    write(&work, ".gitignore", "*.log\n!node_modules/\n");
    let left_out = [
        "ignored.log",
        "node_modules/m",
        ".venv/v",
        "sub/__pycache__/p",
    ];
    for path in left_out.iter().chain(&["f"]) {
        write(&work, path, "1\n");
    }
    write(&work, "big", vec![b'x'; 1024 * 1024 + 1]);
    write(&work, "same_big", vec![b'x'; 1024 * 1024 + 1]);
    write(&work, "was_big", vec![b'x'; 1024 * 1024 + 1]);
    write(&work, "limit", vec![b'x'; 1024 * 1024]);
    let mut agent = env.agent();
    turn(&mut agent).await;
    std::fs::remove_file(work.join("new_big")).unwrap();

    let outcome = undo(&mut agent).await;
    let report = outcome.report();
    let done = undone(outcome);
    assert_eq!(restored(&done), [("f", Restored::Reset)]);
    for path in left_out.iter().chain(&["big", "was_big", "repo/f"]) {
        // Not removed either, although no snapshot from before the turn has it.
        assert_eq!(read(&work, path), "2\n", "{path}");
    }
    let large = [
        ("big", true),
        ("new_big", true),
        ("was_big", true),
        ("same_big", false),
    ];
    let large: Vec<(String, bool)> = large.map(|(p, c)| (p.to_string(), c)).to_vec();
    assert_eq!(done.not_covered.large, large);
    assert_eq!(done.not_covered.repositories, ["repo/"]);
    assert_eq!(
        done.not_covered.without_earlier_contents,
        ["big", "was_big"]
    );
    for text in [
        "1 file is as before it:\n  f\n",
        "does not have them:\n  big\n  was_big\n",
        "files over 1 MB (big (changed), new_big (changed), was_big (changed), same_big)",
        ".gitignore names, node_modules/, .venv/, and __pycache__/ folders",
        "other git repositories in this folder (repo/)",
        "anything outside this folder",
    ] {
        assert!(report.contains(text), "{text:?} is not in:\n{report}");
    }
}

#[tokio::test]
async fn a_file_that_the_turn_stops_ignoring_is_not_taken_for_a_new_one() {
    let env = Env::new(turns(&["echo > .gitignore; echo 2 >> out/log"])).await;
    let work = env.work();
    write(&work, ".gitignore", "out/\n");
    write(&work, "out/log", "1\n");
    let mut agent = env.agent();
    turn(&mut agent).await;
    let done = undone(undo(&mut agent).await);
    assert_eq!(restored(&done), [(".gitignore", Restored::Reset)]);
    assert_eq!(done.not_covered.without_earlier_contents, ["out/log"]);
    assert_eq!(read(&work, "out/log"), "1\n2\n");
}

#[tokio::test]
async fn a_file_that_the_turn_starts_to_ignore_is_restored() {
    let env = Env::new(turns(&["echo f > .gitignore; echo 2 > f"])).await;
    let work = env.work();
    write(&work, "f", "1\n");
    let mut agent = env.agent();
    turn(&mut agent).await;
    let done = undone(undo(&mut agent).await);
    let expected = [(".gitignore", Restored::Removed), ("f", Restored::Reset)];
    assert_eq!(restored(&done), expected);
    assert_eq!(read(&work, "f"), "1\n");
}

#[tokio::test]
async fn the_files_of_barehand_itself_are_never_in_a_snapshot() {
    let env = Env::new(turns(&["echo 2 > f"])).await;
    let work = env.work();
    write(&work, "f", "1\n");
    let builder = Agent::create(work.join("runs/[a]"), env.cfg());
    let builder = env.customize(builder).barehand_home(work.join("bare hand"));
    let mut agent = builder.build().unwrap();
    turn(&mut agent).await;
    let done = undone(undo(&mut agent).await);
    assert_eq!(restored(&done), [("f", Restored::Reset)]);
    // The step after this one would see them too.
    assert!(agent.session().dir.join("transcript.json").exists());
    let UndoOutcome::Unavailable(_) = undo(&mut agent).await else {
        panic!("there is no other turn");
    };
}

#[tokio::test]
async fn the_files_of_other_sessions_are_never_in_a_snapshot() {
    let env = Env::new(turns(&["echo 2 > f", "echo 2 > g"])).await;
    let work = env.work();
    write(&work, "f", "1\n");
    let in_work = |dir: &str| {
        let builder = Agent::create(work.join(dir), env.cfg());
        env.customize(builder).build().unwrap()
    };
    let mut first = in_work("sessions");
    let old = in_work("a/b");
    // Starts while the turn of the first one runs, and is still open.
    let second = async {
        after_request(&env, 1).await;
        in_work("sessions")
    };
    let held = env.hold_store();
    let turns = async {
        let ((), second) = tokio::join!(turn(&mut first), async {
            let second = second.await;
            drop(held);
            second
        });
        second
    };
    let mut second = turns.await;
    let before = [tree(&second.session().dir), tree(&old.session().dir)];
    assert_eq!(
        restored(&undone(undo(&mut first).await)),
        [("f", Restored::Reset)]
    );
    assert_eq!(
        [tree(&second.session().dir), tree(&old.session().dir)],
        before
    );
    assert!(Agent::open(&second.session().dir).build().is_err());

    // Neither does another folder with such names count as one.
    write(&work, "x/transcript.json", "1\n");
    write(&work, "x/.state/y", "1\n");
    turn(&mut second).await;
    let index = ["ls-files", "--cached"];
    let store = env.store().join("git");
    let index = {
        let name = names(&store).into_iter().find(|n| n.starts_with("index."));
        let mut git = Command::new("git");
        git.args(index)
            .env("GIT_DIR", &store)
            .env("GIT_INDEX_FILE", store.join(name.unwrap()));
        String::from_utf8(git.output().unwrap().stdout).unwrap()
    };
    assert_eq!(index, "f\ng\nx/.state/y\nx/transcript.json\n");
}

#[tokio::test]
async fn there_are_no_snapshots_of_the_folder_of_a_session() {
    let env = Env::new(turns(&["true"; 2])).await;
    let dir = env.agent().session().dir.clone();
    for workdir in [dir.clone(), dir.join("log")] {
        let mut cfg = env.cfg();
        cfg.workdir = workdir;
        let mut agent = env
            .customize(Agent::open(&dir).config(cfg))
            .build()
            .unwrap();
        turn(&mut agent).await;
        let said = unavailable(undo(&mut agent).await);
        assert!(said.contains("the folder of a session"), "{said}");
    }
    assert!(!env.home().join("snapshots").exists());
}

#[tokio::test]
async fn there_are_no_snapshots_where_they_make_no_sense() {
    let env = Env::new(turns(&["true"; 4])).await;
    let mut no_setting = env.cfg();
    no_setting.undo_snapshots = false;
    let mut home = env.cfg();
    home.workdir = env.root.path().join("user");
    std::fs::create_dir_all(&home.workdir).unwrap();
    let mut above_home = env.cfg();
    above_home.workdir = env.root.path().to_path_buf();
    for (cfg, why) in [
        (no_setting, "undo_snapshots is false"),
        (home, "home folder"),
        (above_home, "home folder"),
    ] {
        let mut agent = env.agent_with(cfg);
        turn(&mut agent).await;
        let said = unavailable(undo(&mut agent).await);
        assert!(said.contains(why), "{said}");
    }
    // Only if asked for.
    let builder = Agent::create(env.root.path().join("sessions"), env.cfg());
    let mut agent = builder.barehand_home(env.home()).build().unwrap();
    turn(&mut agent).await;
    assert!(unavailable(undo(&mut agent).await).contains("not turned on"));
    assert!(!env.home().join("snapshots").exists());
    assert_eq!(env.failures(), [""; 0]);
}

// ----- the tools gate -----

/// Waits until `n` requests were made, and then a while longer.
async fn after_request(env: &Env, n: usize) {
    while env.server.request_count() < n {
        tokio::time::sleep(Duration::from_millis(5)).await;
    }
    tokio::time::sleep(Duration::from_millis(300)).await;
}

#[tokio::test]
async fn the_first_request_goes_out_at_once_and_the_first_command_waits() {
    let env = Env::new(vec![call("echo 2 > f"), call("echo 3 > g"), say("done")]).await;
    let work = env.work();
    write(&work, "f", "1\n");
    let mut agent = env.agent();
    let held = env.hold_store();
    let watch = async {
        after_request(&env, 1).await;
        assert_eq!(read(&work, "f"), "1\n");
        assert_eq!(env.server.request_count(), 1);
        drop(held);
    };
    tokio::join!(turn(&mut agent), watch);
    assert_eq!(read(&work, "f"), "2\n");
    let done = undone(undo(&mut agent).await);
    let expected = [("f", Restored::Reset), ("g", Restored::Removed)];
    assert_eq!(restored(&done), expected);
}

#[tokio::test]
async fn cancelling_works_while_a_command_waits_for_the_snapshot() {
    let env = Env::new([turns(&["echo 2 > f"]), turns(&["echo 3 > f"])].concat()).await;
    let work = env.work();
    write(&work, "f", "1\n");
    let mut agent = env.agent();
    let cancel = agent.cancel_token();
    let held = env.hold_store();
    let watch = async {
        after_request(&env, 1).await;
        cancel.cancel();
    };
    let (outcome, ()) = tokio::join!(prompt(&mut agent, "go on"), watch);
    assert_eq!(outcome.unwrap().status, SessionStatus::Interrupted);
    assert_eq!(read(&work, "f"), "1\n");
    assert_eq!(env.failures(), [""; 0]);
    drop(held);

    // The next turn has its snapshot. The reply the first one did not get comes first.
    agent.rearm();
    turn(&mut agent).await;
    turn(&mut agent).await;
    assert_eq!(read(&work, "f"), "3\n");
    undone(undo(&mut agent).await);
    assert_eq!(read(&work, "f"), "1\n");
}

#[tokio::test]
async fn a_failed_snapshot_is_reported_and_the_turn_goes_on() {
    let env = Env::new(turns(&["echo 2 > f", "echo 3 > f", "echo 4 > f"])).await;
    let work = env.work();
    write(&work, "f", "1\n");
    let stores = env.home().join("snapshots");
    std::fs::create_dir_all(env.home()).unwrap();
    std::fs::write(&stores, "in the way").unwrap();
    let mut agent = env.agent();
    turn(&mut agent).await;
    turn(&mut agent).await;
    assert_eq!(read(&work, "f"), "3\n");
    // Once, although both failed.
    let [failure] = &env.failures()[..] else {
        panic!("{:?}", env.failures());
    };
    assert!(failure.contains("/undo will not work for this turn"));
    let said = unavailable(undo(&mut agent).await);
    assert!(said.contains("has no snapshot from before it"), "{said}");
    assert_eq!(read(&work, "f"), "3\n");

    std::fs::remove_file(&stores).unwrap();
    turn(&mut agent).await;
    undone(undo(&mut agent).await);
    assert_eq!(read(&work, "f"), "3\n");
    // Commands ran before that, and nobody knows what they did.
    let said = unavailable(undo(&mut agent).await);
    assert!(said.contains("no snapshot from before"), "{said}");
    assert_eq!(read(&work, "f"), "3\n");
}

/// An agent whose clock jumps ahead while a command waits for the snapshot, when the flag is set.
fn agent_that_skips_time(env: &Env) -> (Agent, Arc<AtomicBool>) {
    let builder = Agent::create(env.root.path().join("sessions"), env.cfg());
    let events = env.events.clone();
    let is_slow = Arc::new(AtomicBool::new(false));
    let flag = is_slow.clone();
    let on_event = move |event| {
        match &event {
            AgentEvent::ToolCall { .. } if flag.load(Ordering::Relaxed) => tokio::time::pause(),
            AgentEvent::Recovery { .. } => tokio::time::resume(),
            _ => {}
        }
        events.lock().unwrap().push(event);
    };
    let builder = env.customize(builder).on_event(on_event);
    (builder.build().unwrap(), is_slow)
}

/// Makes every git that lists the files of `work` wait forever, until the file that this returns
/// is removed: nobody writes to that pipe.
fn make_git_hang(work: &Path) -> PathBuf {
    let rules = work.join(".gitignore");
    let status = Command::new("mkfifo").arg(&rules).status().unwrap();
    assert!(status.success());
    rules
}

#[tokio::test]
async fn a_snapshot_that_takes_too_long_is_given_up_with_all_later_ones() {
    let env = Env::new(turns(&["echo 2 > f", "echo 3 > f"])).await;
    let work = env.work();
    let (mut agent, is_slow) = agent_that_skips_time(&env);
    let slow = make_git_hang(&work);
    is_slow.store(true, Ordering::Relaxed);
    turn(&mut agent).await;
    assert_eq!(read(&work, "f"), "2\n");
    let [failure] = &env.failures()[..] else {
        panic!("{:?}", env.failures());
    };
    assert!(failure.contains("more than 30 seconds"), "{failure}");
    assert!(failure.contains("no more are taken"), "{failure}");
    // Does not wait again.
    is_slow.store(false, Ordering::Relaxed);
    turn(&mut agent).await;
    assert_eq!(read(&work, "f"), "3\n");
    assert_eq!(env.failures().len(), 1);
    std::fs::remove_file(slow).unwrap();
    let said = unavailable(undo(&mut agent).await);
    assert!(said.contains("more than 30 seconds"), "{said}");
}

#[tokio::test]
async fn a_wait_for_another_session_does_not_stop_later_snapshots() {
    let commands = ["echo 2 > f", "echo 3 > f", "echo 4 > f"];
    let env = Env::new(turns(&commands)).await;
    let work = env.work();
    let (mut agent, is_slow) = agent_that_skips_time(&env);
    let held = env.hold_store();
    is_slow.store(true, Ordering::Relaxed);
    turn(&mut agent).await;
    assert_eq!(read(&work, "f"), "2\n");
    let [failure] = &env.failures()[..] else {
        panic!("{:?}", env.failures());
    };
    assert!(failure.contains("were in use"), "{failure}");
    assert!(!failure.contains("no more are taken"), "{failure}");
    drop(held);

    is_slow.store(false, Ordering::Relaxed);
    turn(&mut agent).await;
    assert_eq!(env.failures().len(), 1);
    undone(undo(&mut agent).await);
    assert_eq!(read(&work, "f"), "2\n");

    // Is reported again, since there was a snapshot in between.
    let held = env.hold_store();
    is_slow.store(true, Ordering::Relaxed);
    turn(&mut agent).await;
    assert_eq!(read(&work, "f"), "4\n");
    assert_eq!(env.failures().len(), 2);
    drop(held);
}

#[tokio::test]
async fn turns_from_before_a_slow_snapshot_can_be_undone() {
    let slow = say("ok").delay(Duration::from_secs(32));
    let env = Env::new([turns(&["echo 2 > f"]), vec![slow]].concat()).await;
    let work = env.work();
    write(&work, "f", "1\n");
    let mut agent = env.agent();
    turn(&mut agent).await;
    let slow = make_git_hang(&work);
    let watch = async {
        after_request(&env, 3).await;
        // Jumps past the limit, and then waits for the reply.
        tokio::time::pause();
        tokio::time::sleep(Duration::from_secs(31)).await;
        tokio::time::resume();
    };
    tokio::join!(turn(&mut agent), watch);
    let [failure] = &env.failures()[..] else {
        panic!("{:?}", env.failures());
    };
    assert!(failure.contains("no more are taken"), "{failure}");
    std::fs::remove_file(slow).unwrap();
    // The last turn ran no command.
    undone(undo(&mut agent).await);
    assert_eq!(read(&work, "f"), "1\n");
}

// ----- files changed after the turn -----

#[tokio::test]
async fn a_file_that_changed_after_the_turn_stops_undo_before_it_changes_anything() {
    let env = Env::new(turns(&[
        "echo 2 > a; echo 2 > b; rm c; echo 2 > d; echo 2 > e",
    ]))
    .await;
    let work = env.work();
    for path in ["a", "b", "c", "e", "other"] {
        write(&work, path, "1\n");
    }
    let mut agent = env.agent();
    turn(&mut agent).await;
    write(&work, "b", "mine\n");
    write(&work, "c", "mine\n");
    std::fs::remove_file(work.join("d")).unwrap();
    // As before the turn again, and not a file of the turn: neither is in the way.
    write(&work, "e", "1\n");
    write(&work, "other", "mine\n");
    let now = tree(&work);

    let outcome = undo(&mut agent).await;
    let report = outcome.report();
    assert_eq!(changed(outcome), (vec!["b".to_string(), "c".into()], false));
    assert!(report.contains("changed since the turn ended:\n  b\n  c\n"));
    assert!(report.contains("/undo --force"));
    assert_eq!(tree(&work), now);
    assert!(
        !agent
            .items()
            .iter()
            .any(|item| item.to_string().contains(NOTE))
    );

    let done = undone(agent.undo(true).await.unwrap());
    assert!(done.forced);
    let expected = ["a", "b", "c"].map(|path| (path, Restored::Reset));
    assert_eq!(restored(&done), expected);
    for path in ["a", "b", "c", "e"] {
        assert_eq!(read(&work, path), "1\n");
    }
    assert!(!work.join("d").exists());
    assert_eq!(read(&work, "other"), "mine\n");

    // What was there before can be had back.
    let done = undone(undo(&mut agent).await);
    assert!(done.took_back);
    assert_eq!(tree(&work), now);
    // And the turn undone again.
    assert_eq!(changed(undo(&mut agent).await).0, ["b", "c"]);
}

#[tokio::test]
async fn a_large_file_that_was_replaced_is_not_taken_for_the_one_of_the_turn() {
    let command = "head -c 1100000 /dev/zero > f; echo 2 > g";
    let env = Env::new(turns(&[command])).await;
    let work = env.work();
    write(&work, "f", "1\n");
    let mut agent = env.agent();
    turn(&mut agent).await;
    // As `cp -p` does it: with the same size and time.
    let time = std::fs::metadata(work.join("f")).unwrap().modified();
    write(&work, "f", vec![b'x'; 1_100_000]);
    let file = File::options().write(true).open(work.join("f")).unwrap();
    file.set_modified(time.unwrap()).unwrap();
    assert_eq!(
        changed(undo(&mut agent).await),
        (vec!["f".to_string()], false)
    );
    assert_eq!(read(&work, "f").len(), 1_100_000);
    assert_eq!(read(&work, "g"), "2\n");
}

#[tokio::test]
async fn a_new_file_that_no_snapshot_can_have_any_more_stops_undo() {
    let env = Env::new(turns(&[
        "echo 2 > big; echo 2 > dir; echo 2 > gone; echo 2 > f",
    ]))
    .await;
    let work = env.work();
    let mut agent = env.agent();
    turn(&mut agent).await;
    write(&work, "big", vec![b'x'; 1_100_000]);
    for path in ["dir", "gone"] {
        std::fs::remove_file(work.join(path)).unwrap();
    }
    write(&work, "dir/mine", "mine\n");
    let files = vec!["big".to_string(), "dir".into()];
    assert_eq!(changed(undo(&mut agent).await), (files, false));
    assert!(work.join("f").exists());

    let done = undone(agent.undo(true).await.unwrap());
    assert_eq!(restored(&done), [("f", Restored::Removed)]);
    let failed: Vec<&str> = done.failed.iter().map(|(path, _)| path.as_str()).collect();
    assert_eq!(failed, ["big", "dir"]);
    assert_eq!(read(&work, "big").len(), 1_100_000);
    assert_eq!(read(&work, "dir/mine"), "mine\n");
}

#[tokio::test]
async fn an_undo_that_nobody_waits_for_is_finished() {
    let command = "for i in $(seq 100 599); do echo 2 > f$i; done";
    let env = Env::new([turns(&[command, command]), vec![say("ok"); 2]].concat()).await;
    let work = env.work();
    let mut agent = env.agent();
    for next_is_undo in [true, false] {
        turn(&mut agent).await;
        assert_eq!(names(&work).len(), 500);
        let started = async {
            while names(&work).len() == 500 {
                tokio::time::sleep(Duration::from_millis(1)).await;
            }
        };
        let is_over = tokio::select! {
            biased;
            _ = agent.undo(false) => true,
            () = started => false,
        };
        if is_over {
            continue;
        }
        if next_is_undo {
            // Not about an earlier turn.
            assert_eq!(undone(undo(&mut agent).await).files.len(), 500);
        } else {
            turn(&mut agent).await;
        }
        assert_eq!(names(&work), [""; 0]);
    }
    turn(&mut agent).await;
    let last = env.server.requests().last().unwrap().json()["input"].to_string();
    assert_eq!(last.matches(NOTE).count(), 2);
}

#[tokio::test]
async fn force_leaves_a_file_alone_that_cannot_be_saved_first() {
    let env = Env::new(turns(&["echo 2 > a; echo 2 > b; echo 2 > c"])).await;
    let work = env.work();
    for path in ["a", "b", "c"] {
        write(&work, path, "1\n");
    }
    let mut agent = env.agent();
    turn(&mut agent).await;
    let big = "x".repeat(1024 * 1024 + 1);
    write(&work, "b", &big);
    write(&work, "c", "mine\n");
    let done = undone(agent.undo(true).await.unwrap());
    let expected = [("a", Restored::Reset), ("c", Restored::Reset)];
    assert_eq!(restored(&done), expected);
    let [(path, why)] = &done.failed[..] else {
        panic!("{done:?}");
    };
    assert_eq!(path, "b");
    assert!(why.contains("cannot be saved first"), "{why}");
    assert_eq!(read(&work, "b"), big);

    undone(undo(&mut agent).await);
    assert_eq!(read(&work, "c"), "mine\n");
    assert_eq!(read(&work, "b"), big);
}

#[tokio::test]
async fn a_turn_whose_process_died_can_be_undone_with_force() {
    let env = Env::new(turns(&["echo 2 > f; echo 2 > g; sleep 60"])).await;
    let work = env.work();
    write(&work, "f", "1\n");
    let mut agent = env.agent();
    let dir = agent.session().dir.clone();
    let died = async {
        while !work.join("g").exists() {
            tokio::time::sleep(Duration::from_millis(5)).await;
        }
    };
    tokio::select! {
        _ = prompt(&mut agent, "go on") => panic!("the command sleeps"),
        () = died => {}
    }
    drop(agent);
    let mut agent = env.customize(Agent::open(&dir)).build().unwrap();
    let outcome = undo(&mut agent).await;
    assert!(outcome.report().contains("not known how the turn left"));
    let files = vec!["f".to_string(), "g".into()];
    assert_eq!(changed(outcome), (files, true));
    undone(agent.undo(true).await.unwrap());
    assert_eq!(read(&work, "f"), "1\n");
    assert!(!work.join("g").exists());
}

#[tokio::test]
async fn the_changes_of_a_cancelled_and_of_a_failed_turn_can_be_undone() {
    let failed = vec![call("echo 3 > f"), Reply::status(400, "{}")];
    let env = Env::new([vec![call("echo 2 > f; sleep 60")], failed].concat()).await;
    let work = env.work();
    write(&work, "f", "1\n");
    let mut agent = env.agent();
    let cancel = agent.cancel_token();
    let watch = async {
        while read(&work, "f") != "2\n" {
            tokio::time::sleep(Duration::from_millis(5)).await;
        }
        cancel.cancel();
    };
    let (outcome, ()) = tokio::join!(prompt(&mut agent, "go on"), watch);
    assert_eq!(outcome.unwrap().status, SessionStatus::Interrupted);
    agent.rearm();
    let outcome = prompt(&mut agent, "go on").await;
    assert!(!matches!(&outcome, Ok(o) if o.status == SessionStatus::Replied));
    assert_eq!(read(&work, "f"), "3\n");

    undone(undo(&mut agent).await);
    assert_eq!(read(&work, "f"), "2\n");
    undone(undo(&mut agent).await);
    assert_eq!(read(&work, "f"), "1\n");
    assert_eq!(env.failures(), [""; 0]);
}

// ----- nothing is lost -----

/// Runs the command that brings back what an undo has replaced, and returns the folder it wrote to.
fn get_back(command: &str) -> TempDir {
    let folder = TempDir::new().unwrap();
    let command = command.replace("<folder>", folder.path().to_str().unwrap());
    let output = Command::new("sh").arg("-c").arg(&command).output().unwrap();
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(output.status.success(), "{command}: {stderr}");
    folder
}

#[tokio::test]
async fn what_an_undo_replaces_can_be_had_back() {
    let command = "echo 2 > f; echo 2 > new; ln -s f link; printf 'a\\r\\n' > crlf";
    let env = Env::new(turns(&[command])).await;
    let work = env.work();
    write(&work, "f", "1\n");
    write(&work, ".gitattributes", "* text=auto export-ignore\n");
    let mut agent = env.agent();
    turn(&mut agent).await;
    let after: Vec<_> = tree(&work).into_values().collect();
    let outcome = undo(&mut agent).await;
    let report = outcome.report();
    let done = undone(outcome);
    assert!(report.contains(&done.get_back), "{report}");
    let folder = get_back(&done.get_back);
    assert_eq!(tree(folder.path()).into_values().collect::<Vec<_>>(), after);
    assert_eq!(done.not_saved, [""; 0]);
}

#[tokio::test]
async fn a_file_that_was_ignored_for_a_while_is_not_taken_for_a_new_one() {
    let commands = ["echo env.local > .gitignore", "echo '*.log' > .gitignore"];
    let env = Env::new(turns(&commands)).await;
    let work = env.work();
    write(&work, "env.local", "1\n");
    let mut agent = env.agent();
    turn(&mut agent).await;
    write(&work, "env.local", "mine\n");
    turn(&mut agent).await;
    let done = undone(undo(&mut agent).await);
    assert_eq!(restored(&done), [(".gitignore", Restored::Reset)]);
    assert_eq!(done.not_covered.without_earlier_contents, ["env.local"]);
    assert_eq!(read(&work, "env.local"), "mine\n");
}

#[tokio::test]
async fn undo_works_in_an_ignored_folder_with_a_tracked_file() {
    let env = Env::new(turns(&[
        "echo > ../.gitignore; echo 2 > f.txt; echo 2 > keep",
    ]))
    .await;
    let top = env.work();
    write(&top, ".gitignore", "scratch/\n");
    for path in ["scratch/keep", "scratch/f.txt", "scratch/precious.txt"] {
        write(&top, path, "1\n");
    }
    git(&top, &["init", "--quiet"]);
    git(&top, &["add", ".gitignore"]);
    git(&top, &["add", "-f", "scratch/keep"]);
    git(&top, &["commit", "--quiet", "-m", "first"]);
    let mut cfg = env.cfg();
    cfg.workdir = top.join("scratch");
    let before = tree(&cfg.workdir);
    let mut agent = env.agent_with(cfg);
    turn(&mut agent).await;
    let done = undone(undo(&mut agent).await);
    let expected = ["f.txt", "keep"].map(|path| (path, Restored::Reset));
    assert_eq!(restored(&done), expected);
    assert_eq!(tree(&top.join("scratch")), before);
}

#[tokio::test]
async fn undo_names_what_the_turn_moved_away_from_where_it_was_left_out() {
    let command = "mv secrets.local secrets.json; mv big part; echo 2 > part; rm -r repo";
    let env = Env::new(turns(&[command])).await;
    let work = env.work();
    write(&work, ".gitignore", "*.local\nout/\n");
    write(&work, "secrets.local", "my only copy\n");
    write(&work, "out/still.here", "1\n");
    write(&work, "big", vec![b'x'; 1024 * 1024 + 1]);
    write(&work, "repo/f", "1\n");
    git(&work.join("repo"), &["init", "--quiet"]);
    let mut agent = env.agent();
    turn(&mut agent).await;
    let outcome = undo(&mut agent).await;
    let report = outcome.report();
    let done = undone(outcome);
    assert_eq!(done.not_covered.gone, ["big", "repo/", "secrets.local"]);
    assert!(
        report.contains("in no snapshot: big, repo/, secrets.local\n"),
        "{report}"
    );
    assert!(!work.join("secrets.json").exists());
    let folder = get_back(&done.get_back);
    assert_eq!(read(folder.path(), "secrets.json"), "my only copy\n");
}

/// Not every file system can have such a name.
#[cfg(target_os = "linux")]
#[tokio::test]
async fn a_file_whose_name_is_not_utf_8_is_named_when_it_is_gone() {
    use std::os::unix::ffi::OsStrExt;
    let env = Env::new(turns(&["mv caf* cafe"])).await;
    let work = env.work();
    let name = std::ffi::OsStr::from_bytes(b"caf\xe9");
    std::fs::write(work.join(name), "my only copy\n").unwrap();
    let mut agent = env.agent();
    turn(&mut agent).await;
    let done = undone(undo(&mut agent).await);
    assert_eq!(restored(&done), [("cafe", Restored::Removed)]);
    assert_eq!(done.not_covered.gone, ["caf\u{fffd}"]);
    let folder = get_back(&done.get_back);
    assert_eq!(read(folder.path(), "cafe"), "my only copy\n");
}

/// `$BAREHAND_HOME` can be on a file system that treats case in another way than the folder.
#[tokio::test]
async fn a_rename_that_only_changes_the_case_loses_nothing() {
    let env = Env::new(turns(&["true", "mv File.txt file.txt"])).await;
    let work = env.work();
    write(&work, "File.txt", "my only copy\n");
    let ignores_case = work.join("fILE.TXT").exists();
    let mut agent = env.agent();
    turn(&mut agent).await;
    let wrong = (!ignores_case).to_string();
    let git_dir = env.store().join("git");
    git(&git_dir, &["config", "core.ignorecase", &wrong]);
    turn(&mut agent).await;
    let _ = undo(&mut agent).await;
    assert_eq!(read(&work, "File.txt"), "my only copy\n");
}

#[tokio::test]
async fn force_does_not_overwrite_what_the_turn_has_made_too_large_to_save() {
    let command = "head -c 1100000 /dev/zero > data; echo 2 > f";
    let env = Env::new(turns(&[command, command])).await;
    let work = env.work();
    write(&work, "data", "small\n");
    write(&work, "f", "1\n");
    let mut agent = env.agent();
    turn(&mut agent).await;
    write(&work, "f", "mine\n");
    let outcome = undo(&mut agent).await;
    assert!(
        outcome
            .report()
            .contains("restores all but these:\n  data: it is over 1 MB")
    );
    assert_eq!(changed(outcome).0, ["f"]);
    let done = undone(agent.undo(true).await.unwrap());
    assert_eq!(restored(&done), [("f", Restored::Reset)]);
    assert_eq!(done.failed[0].0, "data");
    assert_eq!(
        std::fs::metadata(work.join("data")).unwrap().len(),
        1_100_000
    );

    // Without a change since the turn, it is what the user wants undone. The report names it.
    write(&work, "data", "small\n");
    turn(&mut agent).await;
    let outcome = undo(&mut agent).await;
    assert!(outcome.report().contains("or unreadable): data\n"));
    assert_eq!(undone(outcome).not_saved, ["data"]);
    assert_eq!(read(&work, "data"), "small\n");
}

#[tokio::test]
async fn undo_changes_nothing_if_something_else_is_in_the_way() {
    let env = Env::new(turns(&["rm x y/f z; echo 2 > f"])).await;
    let work = env.work();
    for path in ["x", "y/f", "z", "f"] {
        write(&work, path, "1\n");
    }
    let mut agent = env.agent();
    turn(&mut agent).await;
    // A repository without a commit, a file where a folder was, and a folder without files.
    std::fs::create_dir(work.join("x")).unwrap();
    git(&work.join("x"), &["init", "--quiet"]);
    let _ = std::fs::remove_dir_all(work.join("y"));
    write(&work, "y", "mine\n");
    std::fs::create_dir_all(work.join("z/empty")).unwrap();
    let now = tree(&work);
    let outcome = undo(&mut agent).await;
    let report = outcome.report();
    // They have not changed: something else is there.
    assert_eq!(changed(outcome).0, [""; 0]);
    assert!(report.contains("something else is in the place of a file"));
    assert!(
        report.contains("all but these:\n  x: a folder with other files is in its place\n  y/f: "),
        "{report}"
    );
    assert_eq!(tree(&work), now);

    let done = undone(agent.undo(true).await.unwrap());
    let expected = [("f", Restored::Reset), ("z", Restored::Recreated)];
    assert_eq!(restored(&done), expected);
    let failed: Vec<&str> = done.failed.iter().map(|(path, _)| path.as_str()).collect();
    assert_eq!(failed, ["x", "y/f"]);
    assert!(work.join("x/.git/objects").exists());
    assert_eq!(read(&work, "y"), "mine\n");
}

#[tokio::test]
async fn a_kept_file_does_not_keep_force_from_going_further_back() {
    let commands = ["echo 2 > g", "head -c 1100000 /dev/zero > data; echo 3 > g"];
    let env = Env::new(turns(&commands)).await;
    let work = env.work();
    write(&work, "data", "small\n");
    write(&work, "g", "1\n");
    let mut agent = env.agent();
    turn(&mut agent).await;
    turn(&mut agent).await;
    write(&work, "g", "mine\n");
    let outcome = agent.undo(true).await.unwrap();
    assert!(
        outcome
            .report()
            .contains("to restore these too, run /undo,")
    );
    assert_eq!(undone(outcome).failed[0].0, "data");
    assert_eq!(read(&work, "g"), "2\n");
    undone(agent.undo(true).await.unwrap());
    assert_eq!(read(&work, "g"), "1\n");
}

#[tokio::test]
async fn taking_back_a_forced_undo_removes_what_that_has_brought_back() {
    let command = "rm out/f; echo 2 > out/x; echo out/ > .gitignore; echo 2 > g";
    let env = Env::new(turns(&[command])).await;
    let work = env.work();
    write(&work, "out/f", "1\n");
    write(&work, "g", "1\n");
    let mut agent = env.agent();
    turn(&mut agent).await;
    write(&work, "g", "mine\n");
    let now = tree(&work);
    undone(agent.undo(true).await.unwrap());
    assert_eq!(read(&work, "out/f"), "1\n");
    undone(undo(&mut agent).await);
    assert_eq!(tree(&work), now);
}

#[tokio::test]
async fn a_file_that_a_dead_turn_has_ignored_can_be_saved_and_restored() {
    let env = Env::new(
        [
            turns(&["echo f > .gitignore; echo 2 > f; sleep 60"]),
            turns(&["true"]),
        ]
        .concat(),
    )
    .await;
    let work = env.work();
    write(&work, "f", "1\n");
    let mut agent = env.agent();
    let dir = agent.session().dir.clone();
    let died = wait_for(|| read(&work, "f") == "2\n");
    tokio::select! {
        _ = prompt(&mut agent, "go on") => panic!("the command sleeps"),
        () = died => {}
    }
    drop(agent);
    let mut agent = env.customize(Agent::open(&dir)).build().unwrap();
    // Answered with what was left for the turn that died.
    turn(&mut agent).await;
    turn(&mut agent).await;
    for _ in 0..2 {
        let outcome = undo(&mut agent).await;
        assert!(matches!(outcome, UndoOutcome::NothingToUndo(_)));
    }
    let done = undone(agent.undo(true).await.unwrap());
    assert_eq!(done.failed, []);
    assert_eq!(read(&work, "f"), "1\n");
    undone(undo(&mut agent).await);
    assert_eq!(read(&work, "f"), "2\n");
}

/// The snapshot after the turn has to read all files again, and then has the new name.
#[tokio::test]
async fn a_rename_that_only_changes_the_case_is_undone_after_the_index_was_lost() {
    let command = "rm -rf .git; mv File.txt file.txt; mv Dir dir; echo 2 > g";
    let env = Env::new(turns(&[command])).await;
    let work = env.work();
    write(&work, "c", "1\n");
    commit_all(&work);
    write(&work, "File.txt", "my only copy\n");
    write(&work, "Dir/f", "1\n");
    let mut agent = env.agent();
    turn(&mut agent).await;
    undone(undo(&mut agent).await);
    assert_eq!(names(&work), ["Dir", "File.txt", "c"]);
    assert_eq!(read(&work, "File.txt"), "my only copy\n");
    assert_eq!(names(&work.join("Dir")), ["f"]);
}

#[tokio::test]
async fn a_file_that_is_ignored_by_now_can_be_undone_and_saved() {
    let env = Env::new(turns(&["echo 2 > out/f; echo 2 > out/new", "true"])).await;
    let work = env.work();
    write(&work, "out/f", "1\n");
    write(&work, "out/other", "1\n");
    let mut agent = env.agent();
    turn(&mut agent).await;
    write(&work, ".gitignore", "out/\n");
    turn(&mut agent).await;
    assert!(matches!(
        undo(&mut agent).await,
        UndoOutcome::NothingToUndo(_)
    ));
    write(&work, "out/f", "mine\n");
    assert_eq!(changed(undo(&mut agent).await).0, ["out/f"]);
    let done = undone(agent.undo(true).await.unwrap());
    assert_eq!(done.failed, []);
    assert_eq!(read(&work, "out/f"), "1\n");
    assert!(!work.join("out/new").exists());
    undone(undo(&mut agent).await);
    assert_eq!(read(&work, "out/f"), "mine\n");
    assert_eq!(read(&work, "out/new"), "2\n");
}

#[tokio::test]
async fn a_new_repository_in_the_folder_does_not_break_later_or_earlier_snapshots() {
    // Its objects are gone, and so are those that the snapshots had borrowed.
    let commands = ["rm -rf .git; git init --quiet", "echo 2 > src/f"];
    let env = Env::new(turns(&commands)).await;
    let work = env.work();
    write(&work, "src/f", "1\n");
    commit_all(&work);
    write(&work, "src/untracked", "1\n");
    let mut agent = env.agent();
    turn(&mut agent).await;
    turn(&mut agent).await;
    assert_eq!(env.failures(), [""; 0]);
    undone(undo(&mut agent).await);
    assert_eq!(read(&work, "src/f"), "1\n");

    // Here they are still in the repository of the folder above.
    let env = Env::new(turns(&["echo 2 > f", "git init --quiet", "echo 2 > g"])).await;
    let top = env.work();
    write(&top, "sub/f", "1\n");
    commit_all(&top);
    let mut cfg = env.cfg();
    cfg.workdir = top.join("sub");
    let mut agent = env.agent_with(cfg);
    for _ in 0..3 {
        turn(&mut agent).await;
    }
    undone(undo(&mut agent).await);
    assert!(matches!(
        undo(&mut agent).await,
        UndoOutcome::NothingToUndo(_)
    ));
    undone(undo(&mut agent).await);
    assert_eq!(read(&top, "sub/f"), "1\n");
}

#[tokio::test]
async fn force_saves_contents_that_the_project_has_no_longer() {
    let env = Env::new(turns(&["echo 2 > src/f"])).await;
    let work = env.work();
    write(&work, "src/f", "1\n");
    git(&work, &["init", "--quiet"]);
    let mut agent = env.agent();
    turn(&mut agent).await;
    write(&work, "src/f", "mine\n");
    git(&work, &["add", "."]);
    // Borrows what was staged.
    assert_eq!(changed(undo(&mut agent).await).0, ["src/f"]);
    std::fs::remove_dir_all(work.join(".git")).unwrap();
    undone(agent.undo(true).await.unwrap());
    assert_eq!(read(&work, "src/f"), "1\n");
    undone(undo(&mut agent).await);
    assert_eq!(read(&work, "src/f"), "mine\n");
}

// ----- one turn after the other -----

#[tokio::test]
async fn force_goes_further_back_each_time_and_undo_takes_that_back() {
    let env = Env::new(turns(&["echo 2 > f", "echo 3 > f"])).await;
    let work = env.work();
    write(&work, "f", "1\n");
    let mut agent = env.agent();
    turn(&mut agent).await;
    turn(&mut agent).await;
    write(&work, "f", "mine\n");
    for contents in ["2\n", "1\n"] {
        undone(agent.undo(true).await.unwrap());
        assert_eq!(read(&work, "f"), contents);
    }
    assert!(unavailable(agent.undo(true).await.unwrap()).contains("no earlier turn"));
    for contents in ["2\n", "mine\n"] {
        assert!(undone(undo(&mut agent).await).took_back);
        assert_eq!(read(&work, "f"), contents);
    }

    // What was saved stays within reach if a file has changed since.
    undone(agent.undo(true).await.unwrap());
    write(&work, "f", "mine too\n");
    let outcome = undo(&mut agent).await;
    let report = outcome.report();
    let UndoOutcome::Changed(changed) = outcome else {
        panic!("{outcome:?}");
    };
    assert!(report.contains("have changed since /undo --force:\n  f\n"));
    let folder = get_back(&changed.saved_by_force.unwrap());
    assert_eq!(read(folder.path(), "f"), "mine\n");
}

#[tokio::test]
async fn each_undo_goes_one_turn_further_back() {
    let replies = [
        turns(&["echo 2 > f", "echo 3 > f; echo 3 > g"]),
        vec![say("no command")],
        turns(&["true"]),
    ];
    let env = Env::new(replies.concat()).await;
    let work = env.work();
    write(&work, "f", "1\n");
    let mut agent = env.agent();
    for _ in 0..4 {
        turn(&mut agent).await;
    }
    for _ in 0..2 {
        let outcome = undo(&mut agent).await;
        assert!(outcome.report().contains("one turn further back"));
        assert!(matches!(outcome, UndoOutcome::NothingToUndo(_)));
    }
    let done = undone(undo(&mut agent).await);
    assert_eq!(done.turns_before, 2);
    assert_eq!(read(&work, "f"), "2\n");
    assert!(!work.join("g").exists());

    // Also after the session was opened again.
    let dir = agent.session().dir.clone();
    drop(agent);
    let mut agent = env.customize(Agent::open(&dir)).build().unwrap();
    undone(undo(&mut agent).await);
    assert_eq!(read(&work, "f"), "1\n");
    assert!(unavailable(undo(&mut agent).await).contains("no earlier turn"));
}

/// Runs a turn until `file` is there, and then ends it as if its process had been killed.
async fn die_in_turn(agent: &mut Agent, file: &Path) {
    let died = async {
        while !file.exists() {
            tokio::time::sleep(Duration::from_millis(5)).await;
        }
    };
    tokio::select! {
        _ = prompt(agent, "go on") => panic!("the command sleeps"),
        () = died => {}
    }
}

#[tokio::test]
async fn undo_does_not_go_back_past_a_killed_run_without_snapshots() {
    let commands = ["echo 2 > f; sleep 60", "echo 3 > f; echo > g; sleep 60"];
    let env = Env::new(turns(&commands).into_iter().step_by(2).collect()).await;
    let work = env.work();
    let mut agent = env.agent();
    let dir = agent.session().dir.clone();
    die_in_turn(&mut agent, &work.join("f")).await;
    drop(agent);
    // The run before it has not saved how many commands it had run, and neither has this one.
    let mut headless = Agent::open(&dir).barehand_home(env.home()).build().unwrap();
    die_in_turn(&mut headless, &work.join("g")).await;
    assert_eq!(headless.meta().bash_calls, 1);
    drop(headless);
    let mut agent = env.customize(Agent::open(&dir)).build().unwrap();
    for force in [false, true] {
        let said = unavailable(agent.undo(force).await.unwrap());
        assert!(said.contains("no snapshot from before the last commands"));
    }
    assert_eq!(read(&work, "f"), "3\n");
}

#[tokio::test]
async fn a_run_without_snapshots_that_only_talks_does_not_stop_undo() {
    let env = Env::new([turns(&["echo 2 > f"]), vec![say("hi")]].concat()).await;
    let mut agent = env.agent();
    turn(&mut agent).await;
    let dir = agent.session().dir.clone();
    drop(agent);
    let mut headless = Agent::open(&dir).barehand_home(env.home()).build().unwrap();
    turn(&mut headless).await;
    drop(headless);
    let mut agent = env.customize(Agent::open(&dir)).build().unwrap();
    undone(undo(&mut agent).await);
    assert!(!env.work().join("f").exists());
}

#[tokio::test]
async fn undo_does_not_skip_the_commands_of_a_run_without_snapshots() {
    let env = Env::new(turns(&["echo 2 > f", "echo 3 > f"])).await;
    let work = env.work();
    write(&work, "f", "1\n");
    let mut agent = env.agent();
    turn(&mut agent).await;
    let dir = agent.session().dir.clone();
    drop(agent);
    let mut headless = Agent::open(&dir).barehand_home(env.home()).build().unwrap();
    turn(&mut headless).await;
    drop(headless);
    let mut agent = env.customize(Agent::open(&dir)).build().unwrap();
    let said = unavailable(undo(&mut agent).await);
    assert!(said.contains("no snapshot from before the last commands"));
    assert_eq!(read(&work, "f"), "3\n");
}

#[tokio::test]
async fn undo_is_about_the_turns_of_its_own_session() {
    let env = Env::new(turns(&["echo 2 > f", "echo 2 > g"])).await;
    let work = env.work();
    let (mut first, mut second) = (env.agent(), env.agent());
    turn(&mut first).await;
    turn(&mut second).await;
    let done = undone(undo(&mut first).await);
    assert_eq!(restored(&done), [("f", Restored::Removed)]);
    assert!(work.join("g").exists());
}

// ----- what the model is told -----

#[tokio::test]
async fn a_fresh_session_says_where_the_earlier_turns_can_be_undone() {
    let replies = [turns(&["echo 2 > f", "true"]), vec![say("hi")]].concat();
    let env = Env::new(replies).await;
    write(&env.work(), "f", "1\n");
    let mut agent = env.agent();
    turn(&mut agent).await;
    let fresh = |agent: &mut Agent| {
        let fresh = agent.continue_if_cold(ColdPolicy::Fresh, |b| env.customize(b));
        fresh.unwrap().unwrap().0
    };
    let mut second = fresh(&mut agent);
    turn(&mut second).await;
    turn(&mut second).await;
    let mut third = fresh(&mut second);
    let id = agent.session().dir.file_name().unwrap().to_str().unwrap();
    // The one in between has changed nothing: one command did not, and then it only talked.
    let outcome = undo(&mut third).await;
    let said = outcome.report();
    assert_eq!(outcome, UndoOutcome::InEarlierSession(id.to_string()));
    assert!(said.contains("no earlier turn in this session"), "{said}");
    assert!(said.contains(&format!("--resume {id} --full")), "{said}");
    for _ in 0..2 {
        let outcome = undo(&mut second).await;
        assert!(matches!(outcome, UndoOutcome::NothingToUndo(_)));
    }
    let outcome = undo(&mut second).await;
    assert_eq!(outcome, UndoOutcome::InEarlierSession(id.to_string()));
    assert_eq!(read(&env.work(), "f"), "2\n");
    undone(undo(&mut agent).await);
    // There is nothing left.
    let said = unavailable(undo(&mut third).await);
    assert!(said.contains("no earlier turn in this session"), "{said}");
}

#[tokio::test]
async fn the_next_request_ends_with_a_note_and_is_otherwise_the_same() {
    let env = Env::new([turns(&["echo 2 > f; echo 2 > g"]), vec![say("ok"); 2]].concat()).await;
    write(&env.work(), "f", "1\n");
    let mut agent = env.agent();
    turn(&mut agent).await;
    undone(undo(&mut agent).await);
    // Saved, so that it is also there after a restart.
    let dir = agent.session().dir.clone();
    drop(agent);
    let mut agent = env.customize(Agent::open(&dir)).build().unwrap();
    prompt(&mut agent, "what now?").await.unwrap();
    prompt(&mut agent, "and now?").await.unwrap();

    let (before, after, later) = (env.input(1), env.input(2), env.input(3));
    assert_eq!(after[..before.len()], before[..]);
    assert_eq!(later[..after.len()], after[..]);
    // The reply, its status line, the note, and the message.
    let new = &after[before.len()..];
    assert_eq!(new.len(), 4, "{new:?}");
    let note = new[2]["content"][0]["text"].as_str().unwrap();
    assert_eq!(new[2]["role"], "user");
    assert!(note.starts_with(NOTE), "{note}");
    assert!(note.ends_with("\n  f\n  g (removed: it was not there before)"));
    assert!(new[3].to_string().contains("what now?"));
    let input = Value::from(later).to_string();
    assert_eq!(input.matches(NOTE).count(), 1);
}

#[tokio::test]
async fn the_note_says_where_a_long_list_is() {
    let command = "for i in $(seq 100 159); do echo 2 > f$i; done";
    let env = Env::new([turns(&[command]), vec![say("ok")]].concat()).await;
    let mut agent = env.agent();
    turn(&mut agent).await;
    undone(undo(&mut agent).await);
    prompt(&mut agent, "what now?").await.unwrap();
    let input = env.input(2);
    let texts = input.iter().map(|item| item["content"][0]["text"].as_str());
    let note = texts.flatten().find(|text| text.starts_with(NOTE)).unwrap();
    assert!(note.contains("f149 ") && !note.contains("f150 "), "{note}");
    let (_, place) = note.split_once("in the line with \"").unwrap();
    let (id, journal) = place.split_once("\" of ").unwrap();
    let journal = std::fs::read_to_string(journal).unwrap();
    let mut lines = journal.lines().filter(|line| line.contains(id));
    let line: Value = serde_json::from_str(lines.next().unwrap()).unwrap();
    assert!(lines.next().is_none());
    let files: Vec<String> = (100..160).map(|i| format!("f{i}")).collect();
    assert_eq!(line["files"], json!(files));
}

#[tokio::test]
async fn what_a_hook_changes_after_a_reply_without_commands_can_be_undone() {
    let env = Env::new(vec![say("hi"), say("hi")]).await;
    let work = env.work();
    write(&work, "f", "1\n");
    let mut cfg = env.cfg();
    cfg.hooks.post_turn = vec![HookSpec {
        command: "echo 2 > f".into(),
        timeout_s: None,
    }];
    let mut agent = env.agent_with(cfg);
    // The hook waits for the snapshot too.
    let held = env.hold_store();
    let watch = async {
        after_request(&env, 1).await;
        assert_eq!(read(&work, "f"), "1\n");
        drop(held);
    };
    tokio::join!(turn(&mut agent), watch);
    assert_eq!(read(&work, "f"), "2\n");
    let done = undone(undo(&mut agent).await);
    assert_eq!(restored(&done), [("f", Restored::Reset)]);
    assert_eq!(read(&work, "f"), "1\n");
}

#[tokio::test]
async fn a_fresh_session_gets_the_note_too() {
    let env = Env::new([turns(&["echo 2 > f", "echo 3 > f"]), vec![say("ok")]].concat()).await;
    write(&env.work(), "f", "1\n");
    let mut agent = env.agent();
    turn(&mut agent).await;
    turn(&mut agent).await;
    undone(undo(&mut agent).await);
    undone(undo(&mut agent).await);
    let (mut fresh, _) = agent
        .continue_if_cold(ColdPolicy::Fresh, |b| env.customize(b))
        .unwrap()
        .unwrap();
    prompt(&mut fresh, "what now?").await.unwrap();
    let input = Value::from(env.input(4)).to_string();
    assert_eq!(input.matches(NOTE).count(), 2, "{input}");
    assert!(input.contains("before your last turn"));
    assert!(input.contains("before your last 2 turns"));
    let digest = barehand::digest::digest(agent.items(), 0);
    assert_eq!(digest.matches("undo: [harness]").count(), 2, "{digest}");
}

#[tokio::test]
async fn a_note_that_cannot_be_saved_is_in_the_next_request_nevertheless() {
    let env = Env::new([turns(&["echo 2 > f"]), vec![say("ok")]].concat()).await;
    write(&env.work(), "f", "1\n");
    let mut agent = env.agent();
    turn(&mut agent).await;
    let dir = agent.session().dir.clone();
    let set_mode = |mode| {
        std::fs::set_permissions(&dir, PermissionsExt::from_mode(mode)).unwrap();
    };
    set_mode(0o500);
    let outcome = undo(&mut agent).await;
    set_mode(0o700);
    assert!(outcome.report().contains("the note could not be saved: "));
    let done = undone(outcome);
    assert!(done.note_error.is_some());
    assert_eq!(restored(&done), [("f", Restored::Reset)]);
    prompt(&mut agent, "what now?").await.unwrap();
    let input = Value::from(env.input(2)).to_string();
    assert_eq!(input.matches(NOTE).count(), 1);
}

#[tokio::test]
async fn the_note_does_not_replace_an_edit_of_the_transcript() {
    let env = Env::new([turns(&["echo 2 > f", "echo 3 > f"]), vec![say("ok"); 2]].concat()).await;
    write(&env.work(), "f", "1\n");
    let mut agent = env.agent();
    turn(&mut agent).await;
    turn(&mut agent).await;
    let path = agent.session().dir.join("transcript.json");
    let edited = std::fs::read_to_string(&path).unwrap();
    std::fs::write(&path, edited.replacen("done", "EDITED", 1)).unwrap();
    undone(undo(&mut agent).await);
    prompt(&mut agent, "what now?").await.unwrap();
    let input = Value::from(env.input(4)).to_string();
    assert!(input.contains("EDITED"));
    assert_eq!(input.matches(NOTE).count(), 1);

    // One that cannot be read stays for the user to repair, and the model still gets the note.
    std::fs::write(&path, "{broken").unwrap();
    let last = undo(&mut agent).await;
    assert!(matches!(last, UndoOutcome::NothingToUndo(_)));
    let done = undone(undo(&mut agent).await);
    assert_eq!(std::fs::read_to_string(&path).unwrap(), "{broken");
    // It is only in memory until then.
    let why = done.note_error.as_deref().unwrap();
    assert!(why.contains("cannot be read; repair it first"), "{why}");
    assert!(done.files.len() == 1 && done.failed.is_empty());
    prompt(&mut agent, "and now?").await.unwrap();
    assert_eq!(std::fs::read_to_string(&path).unwrap(), "{broken");
    let input = Value::from(env.input(5)).to_string();
    assert_eq!(input.matches(NOTE).count(), 2);
}

#[tokio::test]
async fn a_fresh_session_gets_the_notes_from_before_and_after_an_edit() {
    let env = Env::new([turns(&["echo 2 > f", "echo 3 > f"]), vec![say("ok")]].concat()).await;
    write(&env.work(), "f", "1\n");
    let mut agent = env.agent();
    turn(&mut agent).await;
    turn(&mut agent).await;
    undone(undo(&mut agent).await);
    let path = agent.session().dir.join("transcript.json");
    let edited = std::fs::read_to_string(&path).unwrap();
    std::fs::write(&path, edited.replacen("done", "EDITED", 1)).unwrap();
    undone(undo(&mut agent).await);
    let (mut fresh, _) = agent
        .continue_if_cold(ColdPolicy::Fresh, |b| env.customize(b))
        .unwrap()
        .unwrap();
    prompt(&mut fresh, "what now?").await.unwrap();
    let input = Value::from(env.input(4)).to_string();
    assert_eq!(input.matches(NOTE).count(), 2, "{input}");
}

#[tokio::test]
async fn a_fresh_session_gets_no_note_that_commands_have_overtaken() {
    let stopped = vec![call("echo 3 > f; sleep 60"), say("ok")];
    let env = Env::new([turns(&["echo 2 > f"]), stopped].concat()).await;
    let work = env.work();
    write(&work, "f", "1\n");
    let mut agent = env.agent();
    turn(&mut agent).await;
    undone(undo(&mut agent).await);
    let cancel = agent.cancel_token();
    let watch = async {
        wait_for(|| read(&work, "f") == "3\n").await;
        cancel.cancel();
    };
    let (outcome, ()) = tokio::join!(prompt(&mut agent, "go on"), watch);
    assert_eq!(outcome.unwrap().status, SessionStatus::Interrupted);
    let (mut fresh, _) = agent
        .continue_if_cold(ColdPolicy::Fresh, |b| env.customize(b))
        .unwrap()
        .unwrap();
    prompt(&mut fresh, "what now?").await.unwrap();
    let input = Value::from(env.input(3)).to_string();
    assert!(!input.contains(NOTE), "{input}");
}

// ----- limits -----

fn ms_ago(days: u64) -> u128 {
    let now = SystemTime::now().duration_since(UNIX_EPOCH).unwrap();
    (now - Duration::from_secs(days * 24 * 60 * 60)).as_millis()
}

/// Makes the only step of `store` this old, and its index.
fn make_older(store: &Path, days: u64) {
    let steps = store.join("turns");
    let [name] = &names(&steps)[..] else {
        panic!("{:?}", names(&steps));
    };
    let new = format!("{:015}-00000000.json", ms_ago(days));
    std::fs::rename(steps.join(name), steps.join(new)).unwrap();
    let git = store.join("git");
    for index in names(&git).iter().filter(|n| n.starts_with("index.")) {
        let index = File::options().write(true).open(git.join(index)).unwrap();
        let age = Duration::from_secs(days * 24 * 60 * 60);
        index.set_modified(SystemTime::now() - age).unwrap();
    }
}

/// Waits until the task that cleans up is over. It holds the lock of the store.
async fn wait_for(what: impl Fn() -> bool) {
    for _ in 0..2_000 {
        if what() {
            return;
        }
        tokio::time::sleep(Duration::from_millis(5)).await;
    }
    panic!("nothing happened");
}

#[tokio::test]
async fn only_the_last_20_turns_of_a_folder_are_kept() {
    let env = Env::new(turns(&["true", "echo 1 > f", "echo 2 > f", "echo 3 > f"])).await;
    let work = env.work();
    // Another folder, which has its own limit.
    let mut cfg = env.cfg();
    cfg.workdir = env.root.path().join("work2");
    write(&cfg.workdir, "g", "g\n");
    let other = env.store_of(&cfg.workdir);
    turn(&mut env.agent_with(cfg)).await;

    // Cleaning up must not reach the project, where nothing refers to this object.
    write(&work, "f", "in no commit\n");
    git(&work, &["init", "--quiet"]);
    git(&work, &["hash-object", "-w", "f"]);
    let project = tree(&work.join(".git"));
    write(&work, "f", "only in the first snapshot\n");
    let sha = git(&work, &["hash-object", "f"]);
    let has = |sha: &str| {
        let mut cat = Command::new("git");
        cat.args(["cat-file", "-e", sha.trim_end()])
            .env("GIT_DIR", env.store().join("git"));
        cat.output().unwrap().status.success()
    };
    let mut agent = env.agent();
    turn(&mut agent).await;
    turn(&mut agent).await;
    assert!(has(&sha));
    let [first, second] = &env.steps()[..] else {
        panic!("{:?}", env.steps());
    };
    // Between the two, as if there had been 21 turns.
    let steps = env.store().join("turns");
    let (ms, _) = second.split_once('-').unwrap();
    let copies: Vec<String> = (0..19).map(|n| format!("{ms}-{n:08x}.json")).collect();
    for copy in &copies {
        std::fs::copy(steps.join(second), steps.join(copy)).unwrap();
    }
    assert_eq!(env.steps().len(), 21);
    assert_eq!(&env.steps()[20], second);

    turn(&mut agent).await;
    wait_for(|| env.steps().len() == 20 && !has(&sha)).await;
    assert!(!env.steps().contains(first));
    assert_eq!(env.steps()[..18], copies[1..]);
    assert_eq!(names(&other.join("turns")).len(), 1);
    assert_eq!(tree(&work.join(".git")), project);

    // What is left still works.
    for contents in ["2\n", "1\n"] {
        undone(undo(&mut agent).await);
        assert_eq!(read(&work, "f"), contents);
    }
    assert!(unavailable(undo(&mut agent).await).contains("20 turns"));
}

#[tokio::test]
async fn snapshots_are_kept_for_7_days() {
    let env = Env::new(turns(&["echo 2 > f"; 5])).await;
    let in_folder = |name: &str| {
        let mut cfg = env.cfg();
        cfg.workdir = env.root.path().join(name);
        std::fs::create_dir_all(&cfg.workdir).unwrap();
        (env.store_of(&cfg.workdir), cfg)
    };
    let (old, cfg) = in_folder("old");
    turn(&mut env.agent_with(cfg)).await;
    make_older(&old, 8);
    let (recent, cfg) = in_folder("recent");
    turn(&mut env.agent_with(cfg)).await;
    make_older(&recent, 6);
    let mut agent = env.agent();
    turn(&mut agent).await;
    make_older(&env.store(), 8);
    // Not removed yet, but too old already.
    assert!(matches!(
        undo(&mut agent).await,
        UndoOutcome::Unavailable(_)
    ));

    turn(&mut agent).await;
    wait_for(|| !old.exists() && env.steps().len() == 1).await;
    assert_eq!(names(&recent.join("turns")).len(), 1);
    // Has no old step.
    assert!(!env.steps()[0].ends_with("-00000000.json"));
}

#[tokio::test]
async fn what_an_undo_has_replaced_outlives_the_turn() {
    let env = Env::new(turns(&["echo 2 > f", "true", "true"])).await;
    let mut agent = env.agent();
    turn(&mut agent).await;
    // The undo comes just before its limit.
    make_older(&env.store(), 6);
    let done = undone(undo(&mut agent).await);
    let turns = env.store().join("turns");
    let [old, _] = &env.steps()[..] else {
        panic!("{:?}", env.steps());
    };
    let older = format!("{:015}-00000000.json", ms_ago(8));
    std::fs::rename(turns.join(old), turns.join(&older)).unwrap();
    turn(&mut agent).await;
    wait_for(|| !env.steps().contains(&older)).await;
    // By now, all turns that are left are younger than the undo.
    turn(&mut agent).await;
    // The lock is free once the clean-up is over.
    drop(env.hold_store());
    let folder = get_back(&done.get_back);
    assert_eq!(read(folder.path(), "f"), "2\n");
}

#[tokio::test]
async fn borrowed_contents_that_are_gone_are_reported_before_anything_is_changed() {
    let env = Env::new(turns(&["echo 2 > f; echo 2 > g"])).await;
    let work = env.work();
    write(&work, "f", "1\n");
    commit_all(&work);
    let mut agent = env.agent();
    turn(&mut agent).await;
    std::fs::remove_dir_all(work.join(".git")).unwrap();
    let said = unavailable(undo(&mut agent).await);
    assert!(said.contains("may be gone"), "{said}");
    assert_eq!(read(&work, "f"), "2\n");
    assert!(work.join("g").exists());
}
