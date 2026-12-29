//! `barehand mcp`: a client for MCP servers, which the model runs through `bash`. Compiled only
//! with the `cli` feature.
//!
//! The servers come from `mcp_servers` in the user-level `config.json`. Each call connects to one,
//! sends its requests, and ends it again. Their tools are never added to the `tools` of a request.
//!
//! Everything that is printed goes through [`Secrets::clean`], which takes out the credentials that
//! the server got.

mod client;
mod http;
mod settings;
mod stdio;

use std::borrow::Cow;
use std::fs::OpenOptions;
use std::io::{IsTerminal as _, Write as _};
use std::os::unix::fs::{OpenOptionsExt as _, PermissionsExt as _};
use std::path::{Path, PathBuf};

use base64::Engine as _;
use serde_json::{Value, json};
use tokio::signal::unix::{SignalKind, signal};

use crate::cli::print_result;
use crate::events::try_eprintln;
use crate::providers::client::roots_loaded;
use crate::session::{collapse_newlines, cut};
use client::{Client, Failure, Request};
use settings::{Secrets, Server, Transport};

pub use settings::is_variable_name;
pub use stdio::{WATCH_ARG, watch};

/// The longest message a server may send: images come as text inside of one.
const MAX_MESSAGE_BYTES: usize = 64 * 1024 * 1024;

/// The longest description of a tool in the list of all, as for skills.
const MAX_DESCRIPTION_CHARS: usize = 250;

/// Prints the tools of `server`, one line for each, or all about the one called `tool`. Returns the
/// exit code.
pub fn tools(home: &Path, server: &str, tool: Option<&str>) -> i32 {
    run(home, server, &Request::Tools, |listed, secrets| {
        let tools = listed.as_array().map_or(&[][..], Vec::as_slice);
        let text = match tool {
            Some(name) => describe(tools, server, name, secrets)?,
            None => list(tools, secrets),
        };
        if text.is_empty() {
            try_eprintln!("barehand: the MCP server {server:?} has no tools");
        }
        Ok((text, None))
    })
}

/// Calls `tool` of `server` with `arguments`, a JSON object (none if left out, `-` reads it from
/// stdin), and prints the result. Images and audio are saved to files, whose paths are printed.
/// Returns the exit code.
pub fn call(home: &Path, server: &str, tool: &str, arguments: Option<&str>) -> i32 {
    let arguments = match arguments {
        Some("-") => match std::io::read_to_string(std::io::stdin()) {
            Ok(read) => Some(Cow::Owned(read)),
            Err(e) => {
                try_eprintln!("barehand: cannot read the arguments from stdin: {e}");
                return 1;
            }
        },
        arguments => arguments.map(Cow::Borrowed),
    };
    let arguments = match arguments.map(|raw| serde_json::from_str::<Value>(&raw)) {
        None => json!({}),
        Some(Ok(arguments)) if arguments.is_object() => arguments,
        Some(Ok(_)) => {
            try_eprintln!(
                "barehand: the arguments of a tool are a JSON object, like '{{\"a\": 1}}'"
            );
            return 1;
        }
        Some(Err(e)) => {
            try_eprintln!("barehand: the arguments are not valid JSON: {e}");
            return 1;
        }
    };
    let request = Request::Call { tool, arguments };
    run(home, server, &request, |result, secrets| {
        // As it is for a program that reads it, but not for a terminal.
        let is_terminal = std::io::stdout().is_terminal();
        let hide = |text: &str| match is_terminal {
            true => secrets.clean(text),
            false => secrets.hide_split(text),
        };
        let (text, unsaved) = render(result, &mut Files::default(), hide);
        let problem = if result["isError"] == true {
            Some(format!("the tool {tool:?} reported an error"))
        } else {
            unsaved
        };
        Ok((text, problem))
    })
}

/// Sends `request` to `server`, and prints what `show` makes of the answer: a text, and what went
/// wrong nevertheless.
fn run(
    home: &Path,
    server: &str,
    request: &Request,
    show: impl FnOnce(&Value, &Secrets) -> Result<(String, Option<String>), String>,
) -> i32 {
    let server = match Server::load(home, server) {
        Ok(server) => server,
        Err(e) => return print_result(Err(e)),
    };
    let secrets = &server.secrets;
    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build();
    let outcome = match runtime {
        Ok(runtime) => {
            let outcome = runtime.block_on(exchange(&server, request));
            // Does not wait for a name lookup that hangs.
            runtime.shutdown_background();
            outcome
        }
        Err(e) => return print_result(Err(format!("runtime error: {e}"))),
    };
    // Also while nobody reads the output.
    crate::cli::exit_on_signals();
    let shown = match outcome {
        Outcome::Answer(answer) => show(&answer, secrets),
        Outcome::Failed(e) => Err(e),
        Outcome::Interrupted(signal) => {
            try_eprintln!("barehand: interrupted");
            return 128 + signal;
        }
    };
    match shown {
        Ok((text, problem)) => {
            let code = print_result(Ok(text.into_bytes()));
            let Some(problem) = problem else {
                return code;
            };
            print_result(Err(secrets.clean(&problem)))
        }
        Err(e) => print_result(Err(secrets.clean(&e))),
    }
}

/// How an [`exchange`] ended.
enum Outcome {
    Answer(Value),
    Failed(String),
    /// By this signal.
    Interrupted(i32),
}

/// Connects to `server`, sends `request`, and ends the connection, and with it the server if it is
/// a program: also after a failure, a signal, or when the time is up.
async fn exchange(server: &Server, request: &Request<'_>) -> Outcome {
    // Before there is a server that a signal could leave behind.
    let interrupted = match interruption() {
        Ok(interrupted) => interrupted,
        Err(e) => return Outcome::Failed(format!("cannot watch for signals: {e}")),
    };
    tokio::pin!(interrupted);
    if matches!(server.transport, Transport::Http { .. }) {
        // Before the time of the server starts to count.
        tokio::select! {
            biased;
            signal = &mut interrupted => return Outcome::Interrupted(signal),
            () = roots_loaded() => {}
        }
    }
    let mut client = match Client::new(server) {
        Ok(client) => client,
        Err(e) => return Outcome::Failed(e),
    };
    let outcome = tokio::select! {
        biased;
        signal = &mut interrupted => Outcome::Interrupted(signal),
        // Before the answer: a server that never stops sending could keep it from being looked at.
        () = tokio::time::sleep(server.timeout) => {
            Outcome::Failed(client.explain(&Failure::Timeout))
        }
        answer = client.run(request) => match answer {
            Ok(answer) => Outcome::Answer(answer),
            Err(e) => Outcome::Failed(client.explain(&e)),
        },
    };
    client.end().await;
    outcome
}

/// Waits for a signal that ends the process. From this call on, none of them does so by itself.
fn interruption() -> std::io::Result<impl Future<Output = i32>> {
    let mut int = signal(SignalKind::interrupt())?;
    let mut term = signal(SignalKind::terminate())?;
    // Stays ignored under `nohup`.
    let mut hup = match crate::agent::signal_ignored(libc::SIGHUP) {
        true => None,
        false => Some(signal(SignalKind::hangup())?),
    };
    Ok(async move {
        let hangup = async {
            match &mut hup {
                Some(hup) => hup.recv().await,
                None => std::future::pending().await,
            }
        };
        tokio::select! {
            _ = int.recv() => libc::SIGINT,
            _ = term.recv() => libc::SIGTERM,
            _ = hangup => libc::SIGHUP,
        }
    })
}

/// The string `value` has at `key`, or an empty one.
fn text<'a>(value: &'a Value, key: &str) -> &'a str {
    value[key].as_str().unwrap_or_default()
}

/// One line for each of `tools`.
fn list(tools: &[Value], secrets: &Secrets) -> String {
    tools
        .iter()
        .map(|tool| {
            // Taken out before the cut, which could leave a part of one.
            let description = collapse_newlines(&secrets.clean(text(tool, "description")));
            let name = secrets.clean(text(tool, "name"));
            match cut(&description, MAX_DESCRIPTION_CHARS) {
                cut if cut.is_empty() => format!("- {name}\n"),
                cut => format!("- {name}: {cut}\n"),
            }
        })
        .collect()
}

/// The whole description of the tool called `name`, and the schema of its input.
fn describe(
    tools: &[Value],
    server: &str,
    name: &str,
    secrets: &Secrets,
) -> Result<String, String> {
    let Some(tool) = tools.iter().find(|tool| text(tool, "name") == name) else {
        let names: Vec<&str> = tools.iter().map(|tool| text(tool, "name")).collect();
        return Err(format!(
            "the MCP server {server:?} has no tool {name:?}; it has: {}",
            names.join(", ")
        ));
    };
    let mut shown = format!("{name}\n");
    let description = text(tool, "description").trim();
    if !description.is_empty() {
        shown.push_str(&format!("\n{description}\n"));
    }
    for (title, key) in [("Input", "inputSchema"), ("Output", "outputSchema")] {
        if let Some(schema) = tool.get(key) {
            shown.push_str(&format!("\n{title} schema:\n{schema:#}\n"));
        }
    }
    Ok(secrets.clean(&shown))
}

/// The result of a tool as text, with a path in place of each image, audio, and binary resource.
/// `hide` takes the credentials out of what the server sent, and does not get the paths, which would
/// not be found any more. Also returns what went wrong with those files.
fn render(
    result: &Value,
    files: &mut Files,
    hide: impl Fn(&str) -> String,
) -> (String, Option<String>) {
    let mut shown = String::new();
    let mut problem = None;
    for block in result["content"].as_array().into_iter().flatten() {
        let resource = &block["resource"];
        let (kind, data, mime) = match text(block, "type") {
            kind @ ("image" | "audio") => (kind, &block["data"], text(block, "mimeType")),
            "resource" if !resource["blob"].is_null() => {
                ("resource", &resource["blob"], text(resource, "mimeType"))
            }
            other => {
                let line = match other {
                    "text" => text(block, "text").to_string(),
                    "resource" => {
                        format!("[{}]\n{}", text(resource, "uri"), text(resource, "text"))
                    }
                    "resource_link" => format!("[resource: {}]", text(block, "uri")),
                    _ => block.to_string(),
                };
                let line = hide(&line);
                shown.push_str(&line);
                if !line.ends_with('\n') {
                    shown.push('\n');
                }
                continue;
            }
        };
        let saved = data
            .as_str()
            .and_then(|data| base64::engine::general_purpose::STANDARD.decode(data).ok())
            .ok_or("it is not valid base64".to_string())
            .and_then(|bytes| {
                files
                    .save(kind, mime, &bytes)
                    .map_err(|e| format!("cannot save it: {e}"))
            });
        match saved {
            Ok(path) => shown.push_str(&format!("[{kind} saved to {}]\n", path.display())),
            Err(e) => {
                shown.push_str(&format!("[{kind} left out: {e}]\n"));
                problem = Some(format!("the {kind} in the result was left out: {e}"));
            }
        }
    }
    // Servers repeat it as text, for clients that do not know it.
    if shown.is_empty()
        && let Some(structured) = result.get("structuredContent")
    {
        shown = hide(&format!("{structured:#}\n"));
    }
    (shown, problem)
}

/// The files that the images and audio of one result are saved to, in a folder of their own that
/// only the user can read.
#[derive(Default)]
struct Files {
    dir: Option<PathBuf>,
    count: usize,
}

impl Files {
    fn save(&mut self, kind: &str, mime: &str, bytes: &[u8]) -> std::io::Result<PathBuf> {
        let dir = match &self.dir {
            Some(dir) => dir,
            None => {
                let dir = tempfile::Builder::new()
                    .prefix("barehand-mcp-")
                    .permissions(std::fs::Permissions::from_mode(0o700))
                    .tempdir()?;
                self.dir.insert(dir.keep())
            }
        };
        self.count += 1;
        let path = dir.join(format!("{kind}-{}.{}", self.count, extension(mime)));
        OpenOptions::new()
            .write(true)
            .create_new(true)
            .mode(0o600)
            .open(&path)?
            .write_all(bytes)?;
        Ok(path)
    }
}

/// The file extension for the type `mime`, which the server chose: its subtype if that is
/// `^[a-z0-9]{1,10}$`, or else `bin`.
fn extension(mime: &str) -> &str {
    mime.split_once('/')
        .map(|(_, subtype)| subtype)
        .filter(|s| (1..=10).contains(&s.len()))
        .filter(|s| {
            s.bytes()
                .all(|b| b.is_ascii_lowercase() || b.is_ascii_digit())
        })
        .unwrap_or("bin")
}

#[cfg(test)]
mod tests {
    use super::*;
    use proptest::prelude::*;

    proptest! {
        #[test]
        fn an_extension_is_short_and_plain(
            mime in prop_oneof![any::<String>(), "[a-z]{0,6}/?[a-zA-Z0-9./\\\\+; \n-]{0,14}"]
        ) {
            let ext = extension(&mime);
            prop_assert!(!ext.contains(['/', '\\']) && !ext.contains(".."));
            let plain = regex::Regex::new(r"\A[a-z0-9]{1,10}\z").unwrap();
            prop_assert!(plain.is_match(ext));
            // Nothing but the subtype or `bin`.
            let subtype = mime.split_once('/').map(|(_, subtype)| subtype);
            prop_assert!(ext == "bin" || subtype == Some(ext));
        }
    }

    #[test]
    fn the_extension_is_the_subtype_or_bin() {
        for (mime, ext) in [
            ("image/png", "png"),
            ("audio/mp4", "mp4"),
            ("image/../../evil", "bin"),
            ("image/svg+xml", "bin"),
            ("image/PNG", "bin"),
            ("image/png\n", "bin"),
            ("image/abcdefghijk", "bin"),
            ("image/", "bin"),
            ("png", "bin"),
            ("", "bin"),
        ] {
            assert_eq!(extension(mime), ext, "{mime:?}");
        }
    }

    #[test]
    fn a_result_names_the_files_with_its_images_and_audio() {
        let result = json!({"content": [
            {"type": "text", "text": "two files"},
            {"type": "image", "data": "aW1n", "mimeType": "image/../../evil"},
            {"type": "audio", "data": "c25k", "mimeType": "audio/wav"},
            {"type": "resource", "resource": {"uri": "a://b", "text": "inline"}},
            {"type": "resource", "resource": {"uri": "a://c", "blob": "YmxvYg=="}},
            {"type": "resource_link", "uri": "a://d", "name": "d"},
        ]});
        let mut files = Files::default();
        let (shown, problem) = render(&result, &mut files, str::to_string);
        assert_eq!(problem, None);
        let dir = files.dir.unwrap();
        let path = |name: &str| dir.join(name).display().to_string();
        assert_eq!(
            shown,
            format!(
                "two files\n[image saved to {}]\n[audio saved to {}]\n[a://b]\ninline\n\
                 [resource saved to {}]\n[resource: a://d]\n",
                path("image-1.bin"),
                path("audio-2.wav"),
                path("resource-3.bin")
            )
        );
        assert_eq!(std::fs::read(dir.join("image-1.bin")).unwrap(), b"img");
        assert_eq!(std::fs::read(dir.join("audio-2.wav")).unwrap(), b"snd");
        let mode = |path: &Path| path.metadata().unwrap().permissions().mode() & 0o777;
        assert_eq!(mode(&dir), 0o700);
        assert_eq!(mode(&dir.join("image-1.bin")), 0o600);
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn a_broken_image_does_not_hide_the_rest_of_a_result() {
        for (block, kind) in [
            (json!({"type": "image", "data": "%%%"}), "image"),
            (json!({"type": "image", "data": 42}), "image"),
            (json!({"type": "audio"}), "audio"),
            (
                json!({"type": "resource", "resource": {"blob": ["YQ=="]}}),
                "resource",
            ),
        ] {
            let result = json!({"content": [block, {"type": "text", "text": "done"}]});
            let mut files = Files::default();
            let (shown, problem) = render(&result, &mut files, str::to_string);
            let left_out = "left out: it is not valid base64";
            assert_eq!(shown, format!("[{kind} {left_out}]\ndone\n"));
            let expected = format!("the {kind} in the result was {left_out}");
            assert_eq!(problem.unwrap(), expected);
            assert_eq!(files.dir, None);
        }
    }

    #[test]
    fn only_what_the_server_sent_is_changed_by_hiding() {
        let result = json!({"content": [
            {"type": "text", "text": "an image"},
            {"type": "image", "data": "aW1n", "mimeType": "image/png"},
            {"type": "resource_link", "uri": "a://image"},
        ]});
        let mut files = Files::default();
        let hide = |text: &str| text.replace("image", "${TOKEN}");
        let (shown, _) = render(&result, &mut files, hide);
        let dir = files.dir.unwrap();
        let path = dir.join("image-1.png");
        assert_eq!(
            shown,
            format!(
                "an ${{TOKEN}}\n[image saved to {}]\n[resource: a://${{TOKEN}}]\n",
                path.display()
            )
        );
        std::fs::remove_dir_all(dir).unwrap();
        let result = json!({"structuredContent": {"a": "image"}});
        let (shown, _) = render(&result, &mut Files::default(), hide);
        assert_eq!(shown, "{\n  \"a\": \"${TOKEN}\"\n}\n");
    }

    #[test]
    fn structured_content_is_shown_if_there_is_nothing_else() {
        let show = |result: Value| render(&result, &mut Files::default(), str::to_string).0;
        let structured = json!({"a": 1});
        assert_eq!(
            show(json!({"content": [], "structuredContent": structured})),
            "{\n  \"a\": 1\n}\n"
        );
        assert_eq!(
            show(
                json!({"content": [{"type": "text", "text": "t"}], "structuredContent": structured})
            ),
            "t\n"
        );
    }

    #[test]
    fn a_list_of_tools_has_one_short_line_for_each() {
        let tools = [
            json!({"name": "a", "description": format!("first\nsecond {}", "x".repeat(300))}),
            json!({"name": "b"}),
        ];
        let shown = list(&tools, &Secrets::default());
        let lines: Vec<&str> = shown.lines().collect();
        assert_eq!(lines.len(), 2, "{shown}");
        assert!(lines[0].starts_with("- a: first second xxx") && lines[0].ends_with("..."));
        assert_eq!(lines[0].len(), "- a: ".len() + MAX_DESCRIPTION_CHARS);
        assert_eq!(lines[1], "- b");
    }
}
