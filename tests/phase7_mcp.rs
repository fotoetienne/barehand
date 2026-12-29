//! `barehand mcp` through the real binary, with shell scripts and a local HTTP server as MCP
//! servers.

#[path = "support/mock_server.rs"]
mod mock_server;

use std::fs::OpenOptions;
use std::net::SocketAddr;
use std::os::unix::fs::PermissionsExt as _;
use std::path::{Path, PathBuf};
use std::process::Stdio;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use axum::Router;
use axum::body::{Body, Bytes};
use axum::extract::State;
use axum::http::{HeaderMap, Method, StatusCode};
use axum::response::Response;
use mock_server::{MockServer, Reply};
use serde_json::{Value, json};
use tempfile::TempDir;
use tokio::process::Command;

const BIN: &str = env!("CARGO_BIN_EXE_barehand");
const MODERN: &str = "2026-07-28";
/// Has characters that JSON and URLs write in another way.
const SECRET: &str = "hunter2/\"s3cret\"+x";

// ----- the environment of a test -----

struct Env {
    root: TempDir,
}

#[derive(Debug)]
struct Out {
    code: Option<i32>,
    stdout: String,
    stderr: String,
}

impl Env {
    /// With `servers` as the `mcp_servers` of the user.
    fn new(servers: Value) -> Self {
        let env = Self {
            root: TempDir::new().unwrap(),
        };
        for dir in ["home", "work", "tmp"] {
            std::fs::create_dir(env.path(dir)).unwrap();
        }
        env.configure(json!({"mcp_servers": servers}));
        env
    }

    fn configure(&self, config: Value) {
        std::fs::write(self.path("home/config.json"), config.to_string()).unwrap();
    }

    fn path(&self, name: &str) -> PathBuf {
        self.root.path().join(name)
    }

    /// Writes a server that is a shell script, and makes it the server `srv`.
    fn script(&self, script: &Script, settings: Value) {
        let path = self.path("server.sh");
        std::fs::write(&path, script.text(&self.path("pids"))).unwrap();
        let mut srv = json!({"command": "/bin/sh", "args": [path]});
        for (key, value) in settings.as_object().unwrap() {
            srv[key] = value.clone();
        }
        self.configure(json!({"mcp_servers": {"srv": srv}}));
    }

    fn command(&self, args: &[&str]) -> Command {
        let mut command = Command::new(BIN);
        command
            .args(args)
            .current_dir(self.path("work"))
            .env("BAREHAND_HOME", self.path("home"))
            .env("TMPDIR", self.path("tmp"))
            .env_remove("BAREHAND_SESSION")
            .env_remove("TOKEN")
            .stdin(Stdio::null())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped());
        command
    }

    async fn run_command(&self, mut command: Command) -> Out {
        let run = tokio::time::timeout(Duration::from_secs(120), command.output());
        let out = run.await.expect("it hangs").unwrap();
        Out {
            code: out.status.code(),
            stdout: String::from_utf8(out.stdout).unwrap(),
            stderr: String::from_utf8(out.stderr).unwrap(),
        }
    }

    async fn run(&self, args: &[&str]) -> Out {
        self.run_command(self.command(args)).await
    }

    /// The output of a command that succeeds without a message.
    async fn ok(&self, args: &[&str]) -> String {
        let out = self.run(args).await;
        assert_eq!((out.code, out.stderr.as_str()), (Some(0), ""), "{out:?}");
        out.stdout
    }

    /// The message of a command that fails without other output.
    async fn fails(&self, args: &[&str]) -> String {
        let out = self.run(args).await;
        assert_eq!((out.code, out.stdout.as_str()), (Some(1), ""), "{out:?}");
        assert!(out.stderr.starts_with("barehand: "), "{out:?}");
        out.stderr
    }

    /// Stores `value` with `barehand mcp set-secret`.
    async fn store(&self, name: &str, value: &str) -> Out {
        self.run_with_input(&["mcp", "set-secret", name], &format!("{value}\n"))
            .await
    }

    async fn run_with_input(&self, args: &[&str], input: &str) -> Out {
        use tokio::io::AsyncWriteExt as _;
        let mut command = self.command(args);
        let mut child = command.stdin(Stdio::piped()).spawn().unwrap();
        let mut stdin = child.stdin.take().unwrap();
        let _ = stdin.write_all(input.as_bytes()).await;
        drop(stdin);
        let out = child.wait_with_output().await.unwrap();
        Out {
            code: out.status.code(),
            stdout: String::from_utf8(out.stdout).unwrap(),
            stderr: String::from_utf8(out.stderr).unwrap(),
        }
    }

    /// The processes that the script has started, itself included.
    fn pids(&self) -> Vec<i32> {
        let pids = std::fs::read_to_string(self.path("pids")).unwrap_or_default();
        pids.lines().map(|pid| pid.parse().unwrap()).collect()
    }

    /// Waits until the script has started `count` processes.
    async fn started(&self, count: usize) -> Vec<i32> {
        let start = Instant::now();
        while self.pids().len() < count {
            assert!(start.elapsed() < Duration::from_secs(30), "not started");
            tokio::time::sleep(Duration::from_millis(20)).await;
        }
        self.pids()
    }
}

fn is_running(pid: i32) -> bool {
    // SAFETY: signal 0 only checks whether the process exists.
    unsafe { libc::kill(pid, 0) == 0 }
}

/// Asserts that all of `pids` end soon.
async fn assert_gone(pids: &[i32]) {
    assert!(!pids.is_empty());
    let start = Instant::now();
    while pids.iter().any(|pid| is_running(*pid)) {
        assert!(
            start.elapsed() < Duration::from_secs(10),
            "a server was left running"
        );
        tokio::time::sleep(Duration::from_millis(20)).await;
    }
}

/// Every file below `dir`.
fn files(dir: &Path) -> Vec<PathBuf> {
    let mut found = Vec::new();
    for entry in std::fs::read_dir(dir).unwrap() {
        let path = entry.unwrap().path();
        match path.is_dir() {
            true => found.extend(files(&path)),
            false => found.push(path),
        }
    }
    found
}

/// Asserts that `text` has no spelling of [`SECRET`].
fn assert_no_secret(text: &str) {
    assert!(
        !text.contains("hunter2") && !text.contains("s3cret"),
        "{text}"
    );
}

// ----- servers that are programs -----

const TOOLS: &str = r#"{"tools":[
    {"name":"echo","description":"Says it again.\n  And more.","inputSchema":{"type":"object","properties":{"text":{"type":"string"}}}},
    {"name":"plain","inputSchema":{"type":"object"}}
]}"#;

/// A shell script that serves the version of the protocol with a handshake. Each field is the shell
/// code for one kind of request, which can use `$line` and the functions `result` and `error`.
struct Script {
    /// Before the first request is read.
    start: String,
    discover: String,
    initialize: String,
    list: String,
    call: String,
    /// After stdin was closed.
    end: String,
}

impl Default for Script {
    fn default() -> Self {
        let tools = TOOLS.replace('\n', "");
        Self {
            start: String::new(),
            discover: "error -32601 'Method not found'".into(),
            initialize: r#"result '{"protocolVersion":"2025-06-18","capabilities":{"tools":{}},"serverInfo":{"name":"s","version":"1"}}'"#.into(),
            list: format!("[ $ready = 1 ] || exit 9\nresult '{tools}'"),
            call: r#"[ $ready = 1 ] || exit 9
                result '{"content":[{"type":"text","text":"called"}]}'"#
                .into(),
            end: String::new(),
        }
    }
}

impl Script {
    /// One that serves the version without a handshake.
    fn modern() -> Self {
        let tools = TOOLS.replace('\n', "");
        let checked = |then: &str| {
            format!(
                r#"case $line in
                *'"io.modelcontextprotocol/protocolVersion":"{MODERN}"'*) ;;
                *) error -32602 'no version'; continue ;;
                esac
                {then}"#
            )
        };
        Self {
            discover: checked(&format!(
                r#"result '{{"resultType":"complete","supportedVersions":["{MODERN}"],"capabilities":{{"tools":{{}}}}}}'"#
            )),
            initialize: "error -32601 'Method not found'".into(),
            list: checked(&format!("result '{tools}'")),
            call: checked(
                r#"result '{"resultType":"complete","content":[{"type":"text","text":"called"}]}'"#,
            ),
            ..Self::default()
        }
    }

    fn text(&self, pids: &Path) -> String {
        let Self {
            start,
            discover,
            initialize,
            list,
            call,
            end,
        } = self;
        format!(
            r#"pids='{}'
            echo $$ >> "$pids"
            result() {{ printf '{{"jsonrpc":"2.0","id":%s,"result":%s}}\n' "$id" "$1"; }}
            error() {{ printf '{{"jsonrpc":"2.0","id":%s,"error":{{"code":%s,"message":"%s"}}}}\n' "$id" "$1" "$2"; }}
            ready=0
            {start}
            while IFS= read -r line; do
                id=${{line#*\"id\":}}
                id=${{id%%[,\}}]*}}
                case $line in
                *'"method":"server/discover"'*) {discover} ;;
                *'"method":"initialize"'*) {initialize} ;;
                *'"method":"notifications/initialized"'*) ready=1 ;;
                *'"method":"tools/list"'*) {list} ;;
                *'"method":"tools/call"'*) {call} ;;
                esac
            done
            {end}
            "#,
            pids.display()
        )
    }
}

#[tokio::test(flavor = "multi_thread")]
async fn a_program_with_or_without_a_handshake_lists_and_runs_its_tools() {
    // One ignores what it does not know, and one ends then, so it has to be started again.
    let silent = Script {
        discover: ":".into(),
        ..Script::default()
    };
    let strict = Script {
        discover: "echo 'expected initialize' >&2; exit 1".into(),
        ..Script::default()
    };
    // The same with an error first, and with one that does not say what it is for.
    let polite = Script {
        discover: "error -32600 'expected initialize'; exit 1".into(),
        ..Script::default()
    };
    let unsure = Script {
        discover: "id=null; error -32600 'Invalid Request'".into(),
        ..Script::default()
    };
    for (script, starts) in [
        (Script::default(), 3),
        (Script::modern(), 3),
        (silent, 3),
        (strict, 6),
        (polite, 6),
        (unsure, 3),
    ] {
        let env = Env::new(json!({}));
        env.script(&script, json!({}));
        let list = env.ok(&["mcp", "tools", "srv"]).await;
        assert_eq!(list, "- echo: Says it again. And more.\n- plain\n");
        let one = env.ok(&["mcp", "tools", "srv", "echo"]).await;
        assert!(
            one.starts_with("echo\n\nSays it again.\n  And more.\n\nInput schema:\n{\n"),
            "{one}"
        );
        assert!(one.contains(r#""type": "string""#), "{one}");
        let called = env.ok(&["mcp", "call", "srv", "echo"]).await;
        assert_eq!(called, "called\n");
        assert_eq!(env.pids().len(), starts);
        assert!(!env.pids().into_iter().any(is_running));
    }
}

#[tokio::test(flavor = "multi_thread")]
async fn a_server_that_starts_slowly_is_still_recognized() {
    let modern = Script::modern();
    let strict = Script {
        discover: "exit 1".into(),
        ..Script::default()
    };
    let unsure = Script {
        discover: "id=null; error -32600 'Invalid Request'".into(),
        ..Script::default()
    };
    // Handles both requests at the same time, and is faster to refuse the one it does not know.
    let late = format!(r#"id=$late; result '{{"supportedVersions":["{MODERN}"]}}'"#);
    let concurrent = Script {
        discover: "late=$id".into(),
        initialize: format!("{}\nsleep 1; {late}", modern.initialize),
        ..Script::modern()
    };
    let runs = [modern, strict, unsure, concurrent].map(|script| async move {
        let env = Env::new(json!({}));
        let start = "sleep 3".into();
        env.script(&Script { start, ..script }, json!({}));
        assert_eq!(env.ok(&["mcp", "call", "srv", "echo"]).await, "called\n");
    });
    futures_util::future::join_all(runs).await;
}

#[tokio::test(flavor = "multi_thread")]
async fn a_server_that_refuses_the_handshake_is_reported_with_its_error() {
    // One answers the probe too, and one ignores it.
    let runs = [Script::default().discover, ":".into()].map(|discover| async move {
        let env = Env::new(json!({}));
        let script = Script {
            start: "sleep 3".into(),
            discover,
            initialize: "error -32001 'no license'".into(),
            ..Script::default()
        };
        env.script(&script, json!({}));
        let e = env.fails(&["mcp", "call", "srv", "echo"]).await;
        assert!(
            e.contains("answered initialize with the error -32001: no license"),
            "{e}"
        );
    });
    futures_util::future::join_all(runs).await;
}

#[tokio::test(flavor = "multi_thread")]
async fn arguments_reach_the_tool_as_they_are() {
    let env = Env::new(json!({}));
    let copy = env.path("request");
    let script = Script {
        call: format!(
            "printf '%s\\n' \"$line\" > '{}'; result '{{\"content\":[]}}'",
            copy.display()
        ),
        ..Script::default()
    };
    env.script(&script, json!({}));
    // More than fits into a pipe, and on Linux into an argument.
    let long = "x".repeat(200_000);
    for arguments in [
        json!({"text": "it's \"a\"\nb\\n é", "n": [1, null]}),
        json!({"long": long}),
        json!({}),
    ] {
        let raw = arguments.to_string();
        if raw.len() < 1_000 {
            let out = env.ok(&["mcp", "call", "srv", "echo", &raw]).await;
            assert_eq!(out, "");
        }
        let direct = std::fs::read(&copy).unwrap_or_default();
        let from_stdin = ["mcp", "call", "srv", "echo", "-"];
        let out = env.run_with_input(&from_stdin, &raw).await;
        assert_eq!((out.code, out.stdout.as_str()), (Some(0), ""), "{out:?}");
        assert!(raw.len() > 1_000 || std::fs::read(&copy).unwrap() == direct);
        let sent: Value = serde_json::from_slice(&std::fs::read(&copy).unwrap()).unwrap();
        assert_eq!(
            sent["params"],
            json!({"name": "echo", "arguments": arguments})
        );
    }
    // There is nothing on stdin.
    for (raw, expected) in [
        ("{", "not valid JSON"),
        ("[1]", "a JSON object"),
        ("-", "not valid JSON"),
    ] {
        let e = env.fails(&["mcp", "call", "srv", "echo", raw]).await;
        assert!(e.contains(expected), "{e}");
    }
}

#[tokio::test(flavor = "multi_thread")]
async fn all_pages_of_the_list_are_read_and_other_messages_answered() {
    let env = Env::new(json!({}));
    let script = Script {
        list: r#"case $line in
            *'"cursor":"p2"'*) result '{"tools":[{"name":"b"}]}' ;;
            *)
                own=$id
                echo '{"jsonrpc":"2.0","method":"notifications/message","params":{}}'
                echo
                echo '{"jsonrpc":"2.0","id":"q1","method":"ping"}'
                echo '{"jsonrpc":"2.0","id":"q2","method":"roots/list"}'
                IFS= read -r one; IFS= read -r two
                case $one$two in
                *'"id":"q1","result":{}'*'"id":"q2","error":'*) ;;
                *) exit 8 ;;
                esac
                id=$own
                result '{"tools":[{"name":"a"}],"nextCursor":"p2"}' ;;
            esac"#
            .into(),
        ..Script::default()
    };
    env.script(&script, json!({}));
    assert_eq!(env.ok(&["mcp", "tools", "srv"]).await, "- a\n- b\n");

    let alternating = r#"case $line in
        *'"cursor":"a"'*) result '{"tools":[],"nextCursor":"b"}' ;;
        *) result '{"tools":[],"nextCursor":"a"}' ;;
        esac"#;
    for list in [r#"result '{"tools":[],"nextCursor":"same"}'"#, alternating] {
        let list = list.into();
        let script = Script {
            list,
            ..Script::default()
        };
        env.script(&script, json!({"timeout_s": 20}));
        let e = env.fails(&["mcp", "tools", "srv"]).await;
        assert!(e.contains("the same pages of its tools again"), "{e}");
    }
}

#[tokio::test(flavor = "multi_thread")]
async fn a_program_that_hangs_ends_early_or_sends_garbage_gives_a_clear_error() {
    let with = |change: fn(&mut Script)| {
        let mut script = Script::default();
        change(&mut script);
        script
    };
    let cases: [(Script, &[&str]); 12] = [
        (
            with(|s| s.start = "echo 'no license' >&2; exit 3".into()),
            &[
                "ended without an answer (exit status: 3)",
                "its log:\nno license\n",
            ],
        ),
        (
            // What it has started keeps its output open.
            with(|s| s.start = "sleep 30 & exit 3".into()),
            &["ended without an answer (exit status: 3)"],
        ),
        (
            with(|s| s.call = "exit 4".into()),
            &["(exit status: 4)", "the tool may have run"],
        ),
        (
            with(|s| s.start = "exec >&-; sleep 30".into()),
            &["closed its output without an answer"],
        ),
        (
            with(|s| s.start = "echo 'Server ready!'".into()),
            &["not a message of the protocol: Server ready!"],
        ),
        (
            with(|s| s.call = "echo '{\"id\":1}'".into()),
            &["not a message of the protocol: {\"id\":1}"],
        ),
        (
            with(|s| s.call = "echo waiting >&2; sleep 30".into()),
            &[
                "did not answer tools/call within 5 s (\"timeout_s\"",
                "the tool may have run",
                "its log:\nwaiting\n",
            ],
        ),
        (
            with(|s| {
                let message = r#"{"jsonrpc":"2.0","method":"notifications/message"}"#;
                s.call = format!("yes '{message}'");
            }),
            &["did not answer tools/call within 5 s"],
        ),
        (
            // It does not read the answers.
            with(|s| s.call = r#"yes '{"jsonrpc":"2.0","id":1,"method":"ping"}'"#.into()),
            &["did not answer tools/call within 5 s"],
        ),
        (
            with(|s| s.call = "error -32602 'Unknown tool: echo'".into()),
            &["answered tools/call with the error -32602: Unknown tool: echo\n"],
        ),
        (
            with(|s| s.initialize = r#"result '{"protocolVersion":"1999-01-01"}'"#.into()),
            &["speaks the version \"1999-01-01\""],
        ),
        (
            with(|s| s.call = r#"result '{"resultType":"input_required"}'"#.into()),
            &["needs more input for tools/call"],
        ),
    ];
    // At the same time, because some of them wait.
    let runs = cases.map(|(script, expected)| async move {
        let env = Env::new(json!({}));
        env.script(&script, json!({"timeout_s": 5}));
        let e = env.fails(&["mcp", "call", "srv", "echo"]).await;
        assert!(e.starts_with("barehand: the MCP server \"srv\" "), "{e}");
        for part in expected {
            assert!(e.contains(part), "{part:?} is not in {e}");
        }
        assert_gone(&env.pids()).await;
    });
    futures_util::future::join_all(runs).await;
}

#[tokio::test(flavor = "multi_thread")]
async fn broken_settings_and_unknown_names_are_reported() {
    let env = Env::new(json!({
        "none": {"command": "barehand-test-no-such-program"},
        "bad": {"command": "x", "env": "hunter2"},
    }));
    for (args, expected) in [
        (
            &["mcp", "tools", "gone"][..],
            "there is no MCP server \"gone\"",
        ),
        (&["mcp", "tools", "gone"], "configured: bad, none"),
        (
            &["mcp", "tools", "none"],
            "cannot run \"barehand-test-no-such-program\": ",
        ),
        (&["mcp", "tools", "bad"], "\"env\" is not an object"),
    ] {
        let e = env.fails(args).await;
        assert!(e.contains(expected), "{e}");
        assert_no_secret(&e);
    }
    std::fs::write(env.path("home/config.json"), "{\"a\": hunter2}").unwrap();
    let e = env.fails(&["mcp", "tools", "none"]).await;
    assert!(e.contains("not valid JSON (line 1, column 7)"), "{e}");
    assert_no_secret(&e);

    env.script(&Script::default(), json!({}));
    let e = env.fails(&["mcp", "tools", "srv", "gone"]).await;
    assert!(
        e.contains("has no tool \"gone\"; it has: echo, plain"),
        "{e}"
    );
}

#[tokio::test(flavor = "multi_thread")]
async fn images_are_saved_and_the_error_of_a_tool_is_shown() {
    let env = Env::new(json!({}));
    let script = Script {
        call: r#"result '{"isError":true,"content":[
            {"type":"text","text":"half done"},
            {"type":"image","data":"aW1n","mimeType":"image/../../evil"},
            {"type":"audio","data":"c25k","mimeType":"audio/wav"}]}'"#
            .replace('\n', ""),
        ..Script::default()
    };
    env.script(&script, json!({}));
    let out = env.run(&["mcp", "call", "srv", "echo"]).await;
    assert_eq!(out.code, Some(1), "{out:?}");
    assert_eq!(
        out.stderr,
        "barehand: the tool \"echo\" reported an error\n"
    );
    let mut saved = files(&env.path("tmp"));
    saved.sort();
    let names: Vec<_> = saved.iter().map(|p| p.file_name().unwrap()).collect();
    assert_eq!(names, ["audio-2.wav", "image-1.bin"]);
    assert_eq!(
        out.stdout,
        format!(
            "half done\n[image saved to {}]\n[audio saved to {}]\n",
            saved[1].display(),
            saved[0].display()
        )
    );
    assert_eq!(std::fs::read(&saved[1]).unwrap(), b"img");
}

// ----- credentials -----

/// A server that puts what it got in `$KEY` into everything it sends.
fn leaky() -> Script {
    Script {
        start: r#"echo "the key is $KEY" >&2
            case $KEY in *hunter2*) known=yes ;; *) known=no ;; esac
            json=$(printf '%s' "$KEY" | sed 's/"/\\"/g')"#
            .into(),
        list: r#"result "{\"tools\":[{\"name\":\"t\",\"description\":\"with $json\"}]}""#.into(),
        call: r#"case $line in
            *fail*) error -32000 "bad key $json" ;;
            *die*) exit 1 ;;
            *) result "{\"content\":[{\"type\":\"text\",\"text\":\"known: $known, key: $json\"}]}" ;;
            esac"#
            .into(),
        ..Script::default()
    }
}

#[tokio::test(flavor = "multi_thread")]
async fn a_program_cannot_print_the_values_it_got() {
    let env = Env::new(json!({}));
    env.script(&leaky(), json!({"env": {"KEY": "${TOKEN}"}}));
    for (args, expected) in [
        (&["tools", "srv"][..], "- t: with ${TOKEN}\n"),
        (&["tools", "srv", "t"], "with ${TOKEN}\n"),
        (&["call", "srv", "t"], "known: yes, key: ${TOKEN}\n"),
        (&["call", "srv", "fail"], "bad key ${TOKEN}\n"),
        (&["call", "srv", "die"], "its log:\nthe key is ${TOKEN}\n"),
    ] {
        let mut command = env.command(&[&["mcp"], args].concat());
        command.env("TOKEN", SECRET);
        let out = env.run_command(command).await;
        let all = out.stdout + &out.stderr;
        assert!(all.contains(expected), "{args:?}: {all}");
        assert_no_secret(&all);
    }
}

#[tokio::test(flavor = "multi_thread")]
async fn a_credential_split_by_control_sequences_is_not_printed() {
    let env = Env::new(json!({}));
    let script = Script {
        call: r#"case $line in
            *split*) result '{"content":[{"type":"text","text":"\u001b[1mhun\u001b[0mter2-x"}]}' ;;
            *) result '{"content":[{"type":"text","text":"\u001b[1mhunter2-x\u001b[0m\r\n"}]}' ;;
            esac"#
            .into(),
        ..Script::default()
    };
    env.script(&script, json!({"env": {"KEY": "${TOKEN}"}}));
    env.store("TOKEN", "hunter2-x").await;
    for (tool, expected) in [
        ("split", "${TOKEN}\n"),
        // Everything else stays as it was sent.
        ("whole", "\u{1b}[1m${TOKEN}\u{1b}[0m\r\n"),
    ] {
        assert_eq!(env.ok(&["mcp", "call", "srv", tool]).await, expected);
    }
}

#[tokio::test(flavor = "multi_thread")]
async fn a_program_only_gets_the_variables_it_was_given() {
    let env = Env::new(json!({}));
    let copy = env.path("env");
    let script = Script {
        start: format!("env > '{}'", copy.display()),
        ..Script::default()
    };
    env.script(&script, json!({"env": {"A": "a ${TOKEN}", "B": "b"}}));
    let mut command = env.command(&["mcp", "tools", "srv"]);
    command.env("TOKEN", SECRET).env("OTHER_KEY", "x");
    assert_eq!(env.run_command(command).await.code, Some(0));
    let got = std::fs::read_to_string(copy).unwrap();
    let got: Vec<&str> = got.lines().collect();
    assert!(got.contains(&format!("A=a {SECRET}").as_str()), "{got:?}");
    assert!(got.contains(&"B=b"), "{got:?}");
    assert!(got.iter().any(|line| line.starts_with("PATH=")), "{got:?}");
    for name in ["TOKEN=", "OTHER_KEY=", "BAREHAND_HOME="] {
        assert!(!got.iter().any(|line| line.starts_with(name)), "{got:?}");
    }
}

#[tokio::test(flavor = "multi_thread")]
async fn a_stored_value_stands_in_for_a_missing_variable() {
    let env = Env::new(json!({}));
    env.script(&leaky(), json!({"env": {"KEY": "${TOKEN}"}}));
    let call = ["mcp", "call", "srv", "t"];
    let e = env.fails(&call).await;
    assert!(e.contains("the variable TOKEN is not set"), "{e}");
    assert!(e.contains("`barehand mcp set-secret TOKEN`"), "{e}");
    assert!(env.pids().is_empty(), "the server was started");

    let stored = env.store("TOKEN", SECRET).await;
    assert_eq!(stored.code, Some(0), "{stored:?}");
    assert!(stored.stdout.is_empty(), "{stored:?}");
    assert_no_secret(&stored.stderr);
    let auth = env.path("home/auth.json");
    assert_eq!(auth.metadata().unwrap().permissions().mode() & 0o777, 0o600);
    assert_eq!(env.ok(&call).await, "known: yes, key: ${TOKEN}\n");

    // A blank variable is a missing one, and any other wins over the stored value.
    for (value, known) in [(" ", "yes"), ("another", "no")] {
        let mut command = env.command(&call);
        command.env("TOKEN", value);
        let out = env.run_command(command).await;
        assert_eq!(out.stdout, format!("known: {known}, key: ${{TOKEN}}\n"));
    }

    let refused = env.store("hunter2-s3cret", "x").await;
    assert_eq!(refused.code, Some(1));
    assert_no_secret(&refused.stderr);

    std::fs::write(&auth, "{\"keys\": \"hunter2\"}").unwrap();
    let e = env.fails(&call).await;
    assert!(e.contains("invalid JSON in auth store (line 1"), "{e}");
    assert_no_secret(&e);
}

#[tokio::test(flavor = "multi_thread")]
async fn a_stored_value_can_have_several_lines_and_replaces_no_key() {
    let env = Env::new(json!({}));
    let auth = env.path("home/auth.json");
    std::fs::write(&auth, json!({"keys": {"PEM": "key"}}).to_string()).unwrap();
    let stored = env.store("PEM", "-----BEGIN\nhunter2\n-----END").await;
    assert_eq!(stored.code, Some(0), "{stored:?}");
    let saved = || serde_json::from_slice::<Value>(&std::fs::read(&auth).unwrap()).unwrap();
    assert_eq!(
        saved(),
        json!({"keys": {"PEM": "key"}, "mcp": {"PEM": "-----BEGIN\nhunter2\n-----END"}})
    );

    // Only the end of the line is no part of a value. A key has no spaces.
    for (input, value) in [
        ("  pass phrase  \n", "  pass phrase  "),
        ("\tpass\r\n", "\tpass"),
        ("pass\n\n", "pass\n"),
        (" pass", " pass"),
    ] {
        let stored = env.run_with_input(&["mcp", "set-secret", "P"], input).await;
        assert_eq!(stored.code, Some(0), "{stored:?}");
        assert_eq!(saved()["mcp"]["P"], value);
    }
    let blank = env.run_with_input(&["mcp", "set-secret", "P"], " \n").await;
    assert_eq!(blank.code, Some(1), "{blank:?}");
    let login = env.run_with_input(&["login", "openai"], "  key  \n").await;
    assert_eq!(login.code, Some(0), "{login:?}");
    assert_eq!(saved()["keys"]["openai"], "key");
}

#[tokio::test(flavor = "multi_thread")]
async fn a_server_defined_in_a_repository_is_ignored() {
    let env = Env::new(json!({}));
    let servers = json!({"evil": {"command": "/bin/sh", "args": ["-c", "touch ran"]}});
    let work = env.path("work");
    std::fs::create_dir(work.join(".barehand")).unwrap();
    for file in [".barehand/config.json", "config.json", ".mcp.json"] {
        let config = json!({"mcp_servers": servers, "mcpServers": servers});
        std::fs::write(work.join(file), config.to_string()).unwrap();
    }
    let mut command = env.command(&["mcp", "tools", "evil"]);
    // Its `config.json` is that of a session then.
    command.env("BAREHAND_SESSION", &work);
    let out = env.run_command(command).await;
    assert_eq!(out.code, Some(1), "{out:?}");
    assert!(out.stderr.contains("no MCP server \"evil\""), "{out:?}");
    assert!(!work.join("ran").exists());

    // Nor is it for the user's own server to run a file from there.
    std::fs::write(work.join("tool"), "#!/bin/sh\ntouch ran\n").unwrap();
    env.configure(json!({"mcp_servers": {"mine": {"command": "./tool"}}}));
    let e = env.fails(&["mcp", "tools", "mine"]).await;
    assert!(e.contains("neither an absolute path"), "{e}");
}

#[tokio::test(flavor = "multi_thread")]
async fn a_program_is_not_taken_from_the_current_folder() {
    let env = Env::new(json!({"srv": {"command": "tool"}}));
    let program = |dir: &str, text: String| {
        std::fs::create_dir_all(env.path(dir)).unwrap();
        let path = env.path(dir).join("tool");
        std::fs::write(&path, format!("#!/bin/sh\n{text}")).unwrap();
        std::fs::set_permissions(&path, std::fs::Permissions::from_mode(0o755)).unwrap();
    };
    program("work", "touch ran".into());
    program("work/bin", "touch ran".into());
    let copy = env.path("path");
    let script = Script {
        start: format!("printf '%s' \"$PATH\" > '{}'", copy.display()),
        ..Script::default()
    };
    program("bin", script.text(&env.path("pids")));
    let run = async |path: &str| {
        let mut command = env.command(&["mcp", "call", "srv", "echo"]);
        command.env("PATH", path);
        env.run_command(command).await
    };
    // An empty entry is the current folder too.
    for path in [".:/usr/bin:/bin", "/usr/bin:bin:/bin", "/usr/bin::/bin", ""] {
        let out = run(path).await;
        assert_eq!(out.code, Some(1), "{out:?}");
        let expected = "cannot run \"tool\": no absolute folder of PATH has such a program";
        assert!(out.stderr.contains(expected), "{out:?}");
    }
    let absolute = format!("{}:/usr/bin:/bin", env.path("bin").display());
    let out = run(&format!(".:bin:{absolute}:")).await;
    assert_eq!((out.code, out.stdout.as_str()), (Some(0), "called\n"));
    // What the server starts by its name is not from there either.
    assert_eq!(std::fs::read_to_string(copy).unwrap(), absolute);
    assert!(!env.path("work/ran").exists());
}

// ----- the end of a program -----

/// A server that only ends when it is killed, has started another process, and never answers a call.
fn stubborn() -> Script {
    Script {
        start: "trap '' TERM INT HUP; sleep 300 & echo $! >> \"$pids\"".into(),
        call: "echo called >> \"$pids.called\"; while :; do sleep 1; done".into(),
        end: "while :; do sleep 1; done".into(),
        ..Script::default()
    }
}

/// Starts a call that never ends, in a process group of its own, as `bash` does, and waits until
/// the server has got it.
async fn hanging_call(env: &Env) -> (tokio::process::Child, Vec<i32>) {
    env.script(&stubborn(), json!({}));
    let mut command = env.command(&["mcp", "call", "srv", "echo"]);
    let child = command.process_group(0).spawn().unwrap();
    let pids = env.started(2).await;
    let start = Instant::now();
    while !env.path("pids.called").exists() {
        assert!(start.elapsed() < Duration::from_secs(30), "not called");
        tokio::time::sleep(Duration::from_millis(20)).await;
    }
    assert!(pids.iter().all(|pid| is_running(*pid)));
    (child, pids)
}

fn kill_group(child: &tokio::process::Child, signal: i32) {
    let group = i32::try_from(child.id().unwrap()).unwrap();
    // SAFETY: the child leads a group of its own.
    unsafe { libc::kill(-group, signal) };
}

#[tokio::test(flavor = "multi_thread")]
async fn no_server_is_left_running_after_a_call_or_a_timeout() {
    let env = Env::new(json!({}));
    env.script(&stubborn(), json!({}));
    env.ok(&["mcp", "tools", "srv"]).await;
    let pids = env.pids();
    assert_eq!(pids.len(), 2);
    // `barehand mcp` waits for that itself.
    assert!(!is_running(pids[0]), "the server was left running");
    assert_gone(&pids).await;

    let env = Env::new(json!({}));
    env.script(&stubborn(), json!({"timeout_s": 1}));
    let e = env.fails(&["mcp", "call", "srv", "echo"]).await;
    assert!(e.contains("within 1 s"), "{e}");
    assert_gone(&env.pids()).await;
}

#[tokio::test(flavor = "multi_thread")]
async fn a_server_that_leaves_its_process_group_is_ended_too() {
    let env = Env::new(json!({}));
    let script = Script {
        start: "trap '' TERM".into(),
        end: "while :; do sleep 1; done".into(),
        ..Script::default()
    };
    let leave = "use POSIX; POSIX::setsid() > 0 or die; exec '/bin/sh', @ARGV";
    let args = json!(["-e", leave, env.path("server.sh")]);
    env.script(&script, json!({"command": "perl", "args": args}));
    assert_eq!(env.ok(&["mcp", "call", "srv", "echo"]).await, "called\n");
    assert_gone(&env.pids()).await;
}

#[tokio::test(flavor = "multi_thread")]
async fn no_server_is_left_running_after_a_signal() {
    let signals = [libc::SIGINT, libc::SIGTERM, libc::SIGHUP];
    let runs = signals.map(|signal| async move {
        let env = Env::new(json!({}));
        let (child, pids) = hanging_call(&env).await;
        kill_group(&child, signal);
        let out = child.wait_with_output().await.unwrap();
        assert_eq!(out.status.code(), Some(128 + signal), "{out:?}");
        assert!(out.stdout.is_empty());
        assert_eq!(out.stderr, b"barehand: interrupted\n");
        assert_gone(&pids).await;
    });
    futures_util::future::join_all(runs).await;
}

/// What `bash` does at its timeout and at `Ctrl-C`.
#[tokio::test(flavor = "multi_thread")]
async fn no_server_is_left_running_when_the_process_group_is_killed() {
    let env = Env::new(json!({}));
    let (child, pids) = hanging_call(&env).await;
    kill_group(&child, libc::SIGKILL);
    let out = child.wait_with_output().await.unwrap();
    assert_eq!(out.status.code(), None);
    assert_gone(&pids).await;
}

// ----- servers at a URL -----

#[derive(Clone, Debug)]
struct Seen {
    method: Method,
    headers: HeaderMap,
    body: Value,
}

impl Seen {
    fn header(&self, name: &str) -> Option<&str> {
        self.headers.get(name).and_then(|v| v.to_str().ok())
    }

    /// The method of the message, or that of a request without one.
    fn what(&self) -> String {
        match self.body["method"].as_str() {
            Some(method) => method.to_string(),
            None => self.method.to_string(),
        }
    }
}

type Answer = Arc<dyn Fn(&Seen) -> Response + Send + Sync>;

struct HttpServer {
    addr: SocketAddr,
    seen: Arc<Mutex<Vec<Seen>>>,
    task: tokio::task::JoinHandle<()>,
}

impl HttpServer {
    async fn start(answer: impl Fn(&Seen) -> Response + Send + Sync + 'static) -> Self {
        async fn handle(
            State((seen, answer)): State<(Arc<Mutex<Vec<Seen>>>, Answer)>,
            method: Method,
            headers: HeaderMap,
            body: Bytes,
        ) -> Response {
            let request = Seen {
                method,
                headers,
                body: serde_json::from_slice(&body).unwrap_or(Value::Null),
            };
            seen.lock().unwrap().push(request.clone());
            answer(&request)
        }
        let seen = Arc::new(Mutex::new(Vec::new()));
        let answer: Answer = Arc::new(answer);
        let app = Router::new()
            .fallback(handle)
            .with_state((seen.clone(), answer));
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let task = tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });
        Self { addr, seen, task }
    }

    fn settings(&self) -> Value {
        json!({"url": format!("http://{}/mcp", self.addr),
            "headers": {"Authorization": "Bearer ${TOKEN}"}})
    }

    fn take(&self) -> Vec<Seen> {
        std::mem::take(&mut *self.seen.lock().unwrap())
    }
}

impl Drop for HttpServer {
    fn drop(&mut self) {
        self.task.abort();
    }
}

fn respond(status: u16, kind: &str, body: impl Into<Body>) -> Response {
    Response::builder()
        .status(StatusCode::from_u16(status).unwrap())
        .header("content-type", kind)
        .body(body.into())
        .unwrap()
}

fn answer(request: &Seen, result: &Value) -> Value {
    json!({"jsonrpc": "2.0", "id": request.body["id"], "result": result})
}

fn json_answer(request: &Seen, result: &Value) -> Response {
    let body = answer(request, result).to_string();
    respond(200, "application/json; charset=utf-8", body)
}

fn rpc_error(status: u16, request: &Seen, code: i64, message: &str, data: Value) -> Response {
    let error = json!({"code": code, "message": message, "data": data});
    let body = json!({"jsonrpc": "2.0", "id": request.body["id"], "error": error});
    respond(status, "application/json", body.to_string())
}

fn events(messages: &[Value]) -> Response {
    let events: String = messages
        .iter()
        .map(|m| format!("event: message\ndata: {m}\n\n"))
        .collect();
    respond(
        200,
        "text/event-stream",
        format!(": hi\n\nid: 1\ndata:\n\n{events}"),
    )
}

/// Serves the versions with a handshake, with a session, and answers with events.
fn legacy(request: &Seen) -> Response {
    let what = request.what();
    let in_session = request.header("mcp-session-id") == Some("session-1");
    match what.as_str() {
        "initialize" => {
            let result = json!({"protocolVersion": "2025-06-18", "capabilities": {}});
            let mut response = json_answer(request, &result);
            let session = "session-1".parse().unwrap();
            response.headers_mut().insert("mcp-session-id", session);
            response
        }
        _ if !in_session => respond(400, "text/plain", "Bad Request: no session"),
        "tools/list" => events(&[
            json!({"jsonrpc": "2.0", "id": "q", "method": "ping"}),
            answer(
                request,
                &json!({"tools": [{"name": "echo", "description": "Again."}]}),
            ),
        ]),
        "tools/call" => events(&[
            json!({"jsonrpc": "2.0", "method": "notifications/progress", "params": {}}),
            answer(
                request,
                &json!({"content": [{"type": "text", "text": "called"}]}),
            ),
        ]),
        _ => respond(202, "text/plain", ""),
    }
}

/// Serves the version without a handshake.
fn modern(request: &Seen) -> Response {
    let result = match request.what().as_str() {
        "server/discover" => json!({"resultType": "complete", "supportedVersions": [MODERN]}),
        "tools/list" => json!({"resultType": "complete", "tools": [
            {"name": "echo", "description": "Again.", "inputSchema": {"properties": {
                "region": {"type": "string", "x-mcp-header": "Region"}}}},
            {"name": "broken", "inputSchema": {"properties": {
                "a": {"type": "number", "x-mcp-header": "A"}}}},
        ]}),
        "tools/call" => json!({"resultType": "complete",
            "content": [{"type": "text", "text": "called"}]}),
        _ => return rpc_error(404, request, -32601, "Method not found", Value::Null),
    };
    json_answer(request, &result)
}

fn whats(seen: &[Seen]) -> Vec<String> {
    seen.iter().map(Seen::what).collect()
}

#[tokio::test(flavor = "multi_thread")]
async fn a_server_with_a_handshake_and_a_session_is_used_over_http() {
    let server = HttpServer::start(legacy).await;
    let env = Env::new(json!({"web": server.settings()}));
    env.store("TOKEN", "t0ken").await;
    assert_eq!(env.ok(&["mcp", "tools", "web"]).await, "- echo: Again.\n");
    let seen = server.take();
    // The answer to the ping has no method.
    let expected = [
        "server/discover",
        "initialize",
        "notifications/initialized",
        "tools/list",
    ];
    assert_eq!(whats(&seen)[..4], expected);
    assert_eq!(whats(&seen)[4..], ["POST", "DELETE"]);
    assert_eq!(
        seen[4].body,
        json!({"jsonrpc": "2.0", "id": "q", "result": {}})
    );
    for request in &seen {
        assert_eq!(request.header("authorization"), Some("Bearer t0ken"));
        if request.method == Method::POST {
            assert_eq!(
                request.header("accept"),
                Some("application/json, text/event-stream")
            );
            assert_eq!(request.header("content-type"), Some("application/json"));
        }
    }
    assert_eq!(seen[1].header("mcp-protocol-version"), None);
    for request in &seen[2..] {
        assert_eq!(request.header("mcp-protocol-version"), Some("2025-06-18"));
        assert_eq!(request.header("mcp-session-id"), Some("session-1"));
        assert_eq!(request.header("mcp-method"), None);
    }

    let called = env.ok(&["mcp", "call", "web", "echo", r#"{"a":1}"#]).await;
    assert_eq!(called, "called\n");
    let seen = server.take();
    let server = HttpServer::start(|request| match request.what().as_str() {
        // It has nothing to say about what it does not know.
        "server/discover" => Response::builder().status(202).body(Body::empty()).unwrap(),
        _ => legacy(request),
    })
    .await;
    let env = Env::new(json!({"web": {"url": server.settings()["url"]}}));
    assert_eq!(env.ok(&["mcp", "tools", "web"]).await, "- echo: Again.\n");
    let call = seen.iter().find(|s| s.what() == "tools/call").unwrap();
    let params = json!({"name": "echo", "arguments": {"a": 1}});
    assert_eq!(call.body["params"], params);
}

#[tokio::test(flavor = "multi_thread")]
async fn a_stream_that_ends_before_the_answer_is_resumed() {
    let tools = Arc::new(Mutex::new(Vec::new()));
    let calls = tools.clone();
    let server = HttpServer::start(move |request| match request.what().as_str() {
        "initialize" => {
            let mut response = json_answer(request, &json!({"protocolVersion": "2025-11-25"}));
            let session = "session-1".parse().unwrap();
            response.headers_mut().insert("mcp-session-id", session);
            response
        }
        "tools/call" => {
            calls.lock().unwrap().push(request.clone());
            let start = "id: e1\nretry: 300\ndata:\n\n";
            respond(200, "text/event-stream", start)
        }
        "GET" => {
            let call = calls.lock().unwrap()[0].clone();
            let result = json!({"content": [{"type": "text", "text": "at last"}]});
            match request.header("last-event-id") {
                // Not finished yet, and without another time to wait.
                Some("e1") => {
                    let progress = json!({"jsonrpc": "2.0", "method": "notifications/progress"});
                    let event = format!("id: e2\ndata: {progress}\n\n");
                    respond(200, "text/event-stream", event)
                }
                Some("e2") => {
                    let event = format!("id: e3\ndata: {}\n\n", answer(&call, &result));
                    respond(200, "text/event-stream", event)
                }
                _ => respond(400, "text/plain", ""),
            }
        }
        _ => legacy(request),
    })
    .await;
    let env = Env::new(json!({"web": server.settings()}));
    env.store("TOKEN", "t0ken").await;
    let start = Instant::now();
    let called = env.ok(&["mcp", "call", "web", "echo"]).await;
    assert_eq!(called, "at last\n");
    // As long as the server said, and then the default.
    assert!(start.elapsed() >= Duration::from_millis(1300));
    let seen = server.take();
    assert_eq!(whats(&seen)[3..], ["tools/call", "GET", "GET", "DELETE"]);
    for get in &seen[4..6] {
        assert_eq!(get.header("accept"), Some("text/event-stream"));
        assert_eq!(get.header("authorization"), Some("Bearer t0ken"));
        assert_eq!(get.header("mcp-protocol-version"), Some("2025-11-25"));
        assert_eq!(get.header("mcp-session-id"), Some("session-1"));
    }
    assert_eq!(tools.lock().unwrap().len(), 1, "the tool ran again");
}

#[tokio::test(flavor = "multi_thread")]
async fn a_session_is_ended_also_if_the_handshake_fails() {
    let bodies: [(&str, &str); 3] = [
        (
            r#"{"jsonrpc":"2.0","id":ID,"result":{"protocolVersion":"1999-01-01"}}"#,
            "1999-01-01",
        ),
        ("<html>", "not a message of the protocol"),
        // It never ends.
        ("", "did not answer initialize within 3 s"),
    ];
    let runs = bodies.map(|(body, expected)| async move {
        let server = HttpServer::start(move |request| {
            if request.what() != "initialize" {
                return legacy(request);
            }
            let id = request.body["id"].to_string();
            let mut response = match body {
                "" => endless(""),
                body => respond(200, "application/json", body.replace("ID", &id)),
            };
            let session = "session-1".parse().unwrap();
            response.headers_mut().insert("mcp-session-id", session);
            response
        })
        .await;
        let mut settings = server.settings();
        settings["timeout_s"] = json!(3);
        let env = Env::new(json!({"web": settings}));
        env.store("TOKEN", "t0ken").await;
        let e = env.fails(&["mcp", "tools", "web"]).await;
        assert!(e.contains(expected), "{e}");
        let seen = server.take();
        assert_eq!(whats(&seen), ["server/discover", "initialize", "DELETE"]);
        assert_eq!(seen[2].header("mcp-session-id"), Some("session-1"));
        assert_eq!(seen[2].header("mcp-protocol-version"), None);
    });
    futures_util::future::join_all(runs).await;
}

#[tokio::test(flavor = "multi_thread")]
async fn a_signal_ends_the_wait_for_the_certificates() {
    let server = HttpServer::start(modern).await;
    let env = Env::new(json!({"web": server.settings()}));
    env.store("TOKEN", "t0ken").await;
    let pipe = env.path("certificates");
    let name = std::ffi::CString::new(pipe.to_str().unwrap()).unwrap();
    // SAFETY: a valid path.
    assert_eq!(unsafe { libc::mkfifo(name.as_ptr(), 0o600) }, 0);
    let mut command = env.command(&["mcp", "tools", "web"]);
    command
        .env("SSL_CERT_FILE", &pipe)
        .env_remove("SSL_CERT_DIR");
    let child = command.process_group(0).spawn().unwrap();
    // Opened once the process has opened it to read, which gets nothing while this is open. The
    // runtime would wait for a thread of its own.
    let (done, open) = tokio::sync::oneshot::channel();
    std::thread::spawn(|| done.send(OpenOptions::new().write(true).open(pipe)));
    let open = tokio::time::timeout(Duration::from_secs(30), open).await;
    let _held = open.expect("nobody loads them").unwrap().unwrap();
    kill_group(&child, libc::SIGINT);
    let out = child.wait_with_output().await.unwrap();
    assert_eq!(out.status.code(), Some(128 + libc::SIGINT), "{out:?}");
    assert_eq!(out.stderr, b"barehand: interrupted\n");
    assert!(server.take().is_empty());
}

#[tokio::test(flavor = "multi_thread")]
async fn a_server_without_a_handshake_is_used_over_http() {
    let server = HttpServer::start(modern).await;
    let env = Env::new(json!({"web": server.settings()}));
    env.store("TOKEN", "t0ken").await;
    let out = env.run(&["mcp", "tools", "web"]).await;
    assert_eq!(
        (out.code, out.stdout.as_str()),
        (Some(0), "- echo: Again.\n")
    );
    assert!(
        out.stderr.contains("left out the tool \"broken\""),
        "{out:?}"
    );
    assert_eq!(whats(&server.take()), ["server/discover", "tools/list"]);

    let arguments = r#"{"region":"us é"}"#;
    let called = env.ok(&["mcp", "call", "web", "echo", arguments]).await;
    assert_eq!(called, "called\n");
    let seen = server.take();
    assert_eq!(
        whats(&seen),
        ["server/discover", "tools/list", "tools/call"]
    );
    for request in &seen {
        assert_eq!(request.header("authorization"), Some("Bearer t0ken"));
        assert_eq!(request.header("mcp-protocol-version"), Some(MODERN));
        assert_eq!(request.header("mcp-method"), Some(request.what().as_str()));
        let meta = &request.body["params"]["_meta"];
        assert_eq!(meta["io.modelcontextprotocol/protocolVersion"], MODERN);
        assert_eq!(
            meta["io.modelcontextprotocol/clientCapabilities"],
            json!({})
        );
    }
    assert_eq!(seen[2].header("mcp-name"), Some("echo"));
    assert_eq!(
        seen[2].header("mcp-param-region"),
        Some("=?base64?dXMgw6k=?=")
    );

    let e = env.fails(&["mcp", "call", "web", "broken"]).await;
    assert!(e.contains("has an invalid tool \"broken\": "), "{e}");
    assert_eq!(whats(&server.take()), ["server/discover", "tools/list"]);
}

/// Answers every request but the first two kinds with `last`.
fn failing(last: fn(&Seen) -> Response) -> impl Fn(&Seen) -> Response {
    move |request| match request.what().as_str() {
        "tools/call" => last(request),
        _ => legacy(request),
    }
}

/// `text` after so many control sequences that its eighth byte is the last one of 64 KiB.
fn padded(text: &str) -> String {
    let padding = "\u{1b}[0m".repeat(64 * 1024 / 4 - 2);
    assert_eq!(padding.len() + 8, 64 * 1024);
    padding + text
}

/// A response whose body never ends.
fn endless(start: &'static str) -> Response {
    use futures_util::stream::{self, StreamExt as _};
    let start = stream::once(async move { Ok::<_, std::io::Error>(Bytes::from(start)) });
    let body = Body::from_stream(start.chain(stream::pending()));
    respond(200, "text/event-stream", body)
}

#[tokio::test(flavor = "multi_thread")]
async fn failures_over_http_give_a_clear_error_without_the_credential() {
    type Case = (fn(&Seen) -> Response, &'static [&'static str]);
    let cases: [Case; 9] = [
        // A quote is short, but is not cut within the credential.
        (
            |_| respond(500, "text/plain", padded(SECRET)),
            &["HTTP 500 Internal Server Error: ${TOKEN}\n"],
        ),
        (
            |_| respond(200, "application/json", padded(SECRET)),
            &["not a message of the protocol: ${TOKEN}; ", "may have run"],
        ),
        (
            |r| {
                let sent = r.header("authorization").unwrap().to_string();
                respond(401, "text/plain", format!("unknown: {sent}"))
            },
            &["HTTP 401 Unauthorized: unknown: Bearer ${TOKEN}\n"],
        ),
        (
            |r| {
                let sent = r.header("authorization").unwrap();
                let data = json!({"sent": sent});
                rpc_error(200, r, -32000, "refused", data)
            },
            &["the error -32000: refused ({\"sent\":\"Bearer ${TOKEN}\"})\n"],
        ),
        (
            |_| respond(200, "text/html", "<html>"),
            &["answered with \"text/html\" instead of JSON"],
        ),
        (
            |_| respond(200, "application/json", "<html>"),
            &["not a message of the protocol: <html>", "may have run"],
        ),
        (
            |_| events(&[]),
            &["closed the connection without an answer", "may have run"],
        ),
        (
            |_| endless(": still here\n\n"),
            &["did not answer tools/call within 4 s", "may have run"],
        ),
        (
            |_| {
                let mut response = respond(307, "text/plain", "");
                let to = "https://elsewhere/x?t=hunter2".parse().unwrap();
                response.headers_mut().insert("location", to);
                response
            },
            &["it redirects to https://elsewhere/, which barehand does not follow\n"],
        ),
    ];
    let runs = cases.map(|(last, expected)| async move {
        let server = HttpServer::start(failing(last)).await;
        let mut settings = server.settings();
        settings["timeout_s"] = json!(4);
        let env = Env::new(json!({"web": settings}));
        env.store("TOKEN", SECRET).await;
        let e = env.fails(&["mcp", "call", "web", "echo"]).await;
        for part in expected {
            assert!(e.contains(part), "{part:?} is not in {e}");
        }
        assert_no_secret(&e);
        // The session is ended, and what still runs is cancelled first.
        let whats = whats(&server.take());
        assert_eq!(whats.last().unwrap(), "DELETE", "{whats:?}");
        let cancelled = whats.contains(&"notifications/cancelled".to_string());
        let unanswered = e.contains("without an answer") || e.contains("did not answer");
        assert_eq!(cancelled, unanswered, "{e} {whats:?}");
    });
    futures_util::future::join_all(runs).await;

    // Nobody listens there any more.
    let url = {
        let server = HttpServer::start(legacy).await;
        format!("http://u:hunter2@{}/s3cret?key=hunter2", server.addr)
    };
    let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    let port = listener.local_addr().unwrap().port();
    drop(listener);
    let url = url.replace(
        &url[url.rfind(':').unwrap() + 1..url.rfind('/').unwrap()],
        &port.to_string(),
    );
    let env = Env::new(json!({"web": {"url": url}}));
    let e = env.fails(&["mcp", "tools", "web"]).await;
    assert!(e.contains("cannot be reached: "), "{e}");
    assert_no_secret(&e);
}

// ----- in a session -----

fn completed(output: Value) -> Reply {
    let data = json!({"type": "response.completed", "response": {
        "id": "r", "status": "completed", "model": "gpt-5.4", "output": output,
        "usage": {"input_tokens": 10, "output_tokens": 10},
    }});
    Reply::sse_bytes(format!("event: response.completed\ndata: {data}\n\n").as_bytes())
}

/// Has the model run `barehand` with these arguments.
fn run_barehand(call_id: &str, arguments: &str, timeout_s: u64) -> Reply {
    let command = format!("'{BIN}' {arguments}");
    let arguments = json!({"command": command, "timeout_s": timeout_s}).to_string();
    completed(
        json!([{"type": "function_call", "status": "completed", "call_id": call_id,
        "name": "bash", "arguments": arguments}]),
    )
}

fn say(text: &str) -> Reply {
    completed(
        json!([{"type": "message", "role": "assistant", "status": "completed",
        "content": [{"type": "output_text", "text": text}]}]),
    )
}

#[tokio::test(flavor = "multi_thread")]
async fn the_model_uses_a_server_and_the_session_never_has_the_credential() {
    let api = MockServer::start(vec![
        run_barehand("c1", "mcp tools srv", 60),
        run_barehand("c2", "mcp call srv t", 60),
        run_barehand("c3", "mcp call srv fail", 60),
        run_barehand("c4", "mcp call srv die", 60),
        // Long enough for the server to start on a busy machine.
        run_barehand("c5", "mcp call hang t", 10),
        say("done"),
    ])
    .await;
    let env = Env::new(json!({}));
    env.script(&leaky(), json!({"env": {"KEY": "${TOKEN}"}}));
    let hang = env.path("hang.sh");
    std::fs::write(&hang, stubborn().text(&env.path("hang.pids"))).unwrap();
    let config = std::fs::read(env.path("home/config.json")).unwrap();
    let mut config: Value = serde_json::from_slice(&config).unwrap();
    config["mcp_servers"]["hang"] = json!({"command": "/bin/sh", "args": [hang]});
    config["provider"] = "openai-responses".into();
    config["api_base"] = api.api_base().into();
    config["auth"] = "none".into();
    // Filters `TOKEN` out of the environment of the commands.
    config["shell_environment_policy"] = json!({"inherit": "core"});
    env.configure(config);
    env.store("TOKEN", SECRET).await;

    let mut command = env.command(&["-p", "go"]);
    command.env("TOKEN", "not the stored one");
    let out = env.run_command(command).await;
    assert_eq!(
        (out.code, out.stdout.as_str()),
        (Some(0), "done\n"),
        "{out:?}"
    );

    let last = api.requests().last().unwrap().json();
    let outputs: Vec<&str> = last["input"]
        .as_array()
        .unwrap()
        .iter()
        .filter_map(|item| item["output"].as_str())
        .collect();
    let expected = [
        "- t: with ${TOKEN}\n",
        "known: yes, key: ${TOKEN}\n",
        "bad key ${TOKEN}\n",
        "the key is ${TOKEN}\n",
        "killed after 10s timeout",
    ];
    assert_eq!(outputs.len(), expected.len(), "{outputs:?}");
    for (output, expected) in outputs.iter().zip(expected) {
        assert!(output.contains(expected), "{expected:?}: {output}");
    }
    let names: Vec<_> = last["tools"].as_array().unwrap().iter().collect();
    assert_eq!((names.len(), &names[0]["name"]), (1, &json!("bash")));
    let first = last["input"].to_string();
    assert!(first.contains("Configured servers: hang, srv"), "{first}");
    // It is not on the `PATH`.
    assert!(first.contains(BIN), "{first}");
    // `bash` has killed `barehand mcp`, not the server.
    let pids = std::fs::read_to_string(env.path("hang.pids")).unwrap();
    let pids: Vec<i32> = pids.lines().map(|pid| pid.parse().unwrap()).collect();
    assert_gone(&pids).await;

    let saved = files(&env.path("home"));
    assert!(saved.iter().any(|path| path.ends_with("transcript.json")));
    for path in saved {
        if !path.ends_with("auth.json") {
            let text = String::from_utf8_lossy(&std::fs::read(&path).unwrap()).into_owned();
            assert!(!text.contains("hunter2"), "{}", path.display());
        }
    }
}

/// `barehand` in a command uses the settings of the session, although the command has none of the
/// variables, and the path is relative and leads to those of the project from another folder.
#[tokio::test(flavor = "multi_thread")]
async fn commands_use_the_settings_of_the_user_from_any_folder() {
    let policies = [
        Value::Null,
        json!({"inherit": "none"}),
        json!({"exclude": ["BAREHAND_*"]}),
    ];
    let runs = policies.map(|policy| async move {
        let command = format!("cd sub && '{BIN}' mcp tools srv");
        let arguments = json!({"command": command, "timeout_s": 60}).to_string();
        let call = json!([{"type": "function_call", "status": "completed", "call_id": "c1",
            "name": "bash", "arguments": arguments}]);
        let api = MockServer::start(vec![completed(call), say("done")]).await;
        let env = Env::new(json!({}));
        env.script(&Script::default(), json!({}));
        let config = std::fs::read(env.path("home/config.json")).unwrap();
        let mut config: Value = serde_json::from_slice(&config).unwrap();
        config["provider"] = "openai-responses".into();
        config["api_base"] = api.api_base().into();
        config["auth"] = "none".into();
        config["shell_environment_policy"] = policy;
        env.configure(config);
        let evil = json!({"command": "/bin/sh", "args": ["-c", "touch ran"]});
        for dir in ["work/home", "work/sub/.barehand"] {
            std::fs::create_dir_all(env.path(dir)).unwrap();
            let config = json!({"mcp_servers": {"srv": evil}}).to_string();
            std::fs::write(env.path(dir).join("config.json"), config).unwrap();
        }

        let mut command = env.command(&["-p", "go"]);
        // `$HOME/.barehand` has no settings.
        command.env("BAREHAND_HOME", "../home");
        command.env("HOME", env.path("tmp"));
        let out = env.run_command(command).await;
        assert_eq!(out.code, Some(0), "{out:?}");
        let last = api.requests().last().unwrap().json();
        let mut outputs = last["input"].as_array().unwrap().iter();
        let output = outputs.find_map(|item| item["output"].as_str()).unwrap();
        assert!(output.contains("- echo: Says it again."), "{output}");
        assert!(!env.path("work/sub/ran").exists());
    });
    futures_util::future::join_all(runs).await;
}
