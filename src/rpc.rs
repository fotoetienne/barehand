//! `barehand --rpc`: one session driven by another program, with commands on stdin and events
//! on stdout. Compiled only with the `cli` feature.
//!
//! The protocol is documented in `docs/design-spec.md` ("RPC mode"). Sessions, folder trust,
//! and turns work as in the terminal loop and share its code in `cli.rs`.

use std::sync::Arc;
use std::time::Duration;

use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use tokio::sync::mpsc::UnboundedReceiver;

use crate::agent::{Agent, AgentError, ModelSwitch, trust_decision};
use crate::cli::{
    Driven, LateSignals, Options, Resuming, Sessions, Sig, Signals, Target, answers_queued,
    drive_turn, exit_on, exit_on_signals, record_trust, terminate,
};
use crate::config::{ProviderKind, SessionStatus};
use crate::events::{AgentEvent, JsonlWriter, print_diagnostic};
use crate::input::spawn_stdin_reader;
use crate::resume::ColdPolicy;

/// The `protocol` field of `ready`. New fields and types do not change it.
const PROTOCOL: u32 = 1;

/// How long a client may read nothing while the process waits for it: at the end, and with more
/// than the queue holds still unread.
const STALL: Duration = Duration::from_secs(10);

/// What `--rpc` sends in addition to [`AgentEvent`]s.
#[derive(Serialize)]
#[serde(tag = "type", rename_all = "snake_case")]
enum RpcEvent<'a> {
    Ready {
        protocol: u32,
        workdir: &'a str,
        status: SessionStatus,
    },
    Idle {
        status: SessionStatus,
        text: &'a str,
    },
    TrustRequired {
        workdir: &'a str,
    },
    Response {
        /// `null` when the command had none.
        id: Value,
        ok: bool,
        #[serde(skip_serializing_if = "Option::is_none")]
        result: Option<Value>,
        #[serde(skip_serializing_if = "Option::is_none")]
        error: Option<String>,
    },
}

#[derive(Debug, PartialEq, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
enum Command {
    Submit {
        text: String,
        /// Paths, relative to the working directory of the session.
        images: Option<Vec<String>>,
    },
    Cancel,
    Model {
        model: String,
        provider: Option<ProviderKind>,
        effort: Option<String>,
        api_base: Option<String>,
        api_key_env: Option<String>,
        #[serde(default)]
        send_headers: bool,
        #[serde(default)]
        no_key: bool,
    },
    Trust {
        trusted: bool,
    },
    State,
    Shutdown,
}

/// The command on one line and its `id`, or why there is none.
fn parse(line: &[u8]) -> (Option<Value>, Result<Command, String>) {
    let value: Value = match serde_json::from_slice(line) {
        Ok(v) => v,
        Err(e) => return (None, Err(format!("invalid JSON: {e}"))),
    };
    if !value.is_object() {
        return (None, Err("a command is a JSON object".to_string()));
    }
    let id = value.get("id").cloned();
    let command = serde_json::from_value(value).map_err(|e| format!("invalid command: {e}"));
    (id, command)
}

/// The program on the other end of stdin and stdout.
struct Client {
    lines: UnboundedReceiver<Vec<u8>>,
    out: Arc<JsonlWriter>,
    /// It disconnected: stdin ended, or stdout takes no more events.
    gone: bool,
}

impl Client {
    /// The next valid command and its `id`, or `None` once the client is gone. Lines that are
    /// not a command are answered here. Cancel-safe.
    async fn next(&mut self) -> Option<(Option<Value>, Command)> {
        while !self.gone {
            let line = tokio::select! {
                biased;
                () = self.out.closed() => None,
                line = self.lines.recv() => line,
            };
            let Some(line) = line else {
                self.gone = true;
                break;
            };
            if line.trim_ascii().is_empty() {
                continue;
            }
            match parse(&line) {
                (id, Ok(command)) => return Some((id, command)),
                (id, Err(e)) => self.respond(id, Err(e)),
            }
        }
        None
    }

    fn respond(&self, id: Option<Value>, reply: Result<Value, String>) {
        let ok = reply.is_ok();
        let (result, error) = match reply {
            Ok(r) => (Some(r), None),
            Err(e) => (None, Some(e)),
        };
        self.out.write(&RpcEvent::Response {
            id: id.unwrap_or_default(),
            ok,
            result,
            error,
        });
    }

    /// Confirms a command, if its sender asked for that with an `id`.
    fn confirm(&self, id: Option<Value>, result: Value) {
        if id.is_some() {
            self.respond(id, Ok(result));
        }
    }
}

/// How the process ends, for `session_end`.
struct End {
    /// `None` when no session was opened.
    agent: Option<Box<Agent>>,
    status: SessionStatus,
    summary: String,
    exit_code: i32,
}

impl End {
    /// Without a session.
    fn early(status: SessionStatus, exit_code: i32) -> Self {
        Self {
            agent: None,
            status,
            summary: String::new(),
            exit_code,
        }
    }

    /// With the status the session was saved with. Messages that cannot be saved make it a failure:
    /// queued ones, though they were accepted, or those of a turn that could not be saved.
    fn saved(client: &Client, mut agent: Box<Agent>, exit_code: i32) -> Self {
        if let Err(e) = agent.save_queued_messages() {
            return Self::failed(client, Some(agent), unsaved(&e));
        }
        let meta = agent.meta();
        Self {
            status: meta.status,
            summary: meta.finish_summary.clone().unwrap_or_default(),
            agent: Some(agent),
            exit_code,
        }
    }

    /// Reports a failure outside a turn.
    fn failed(client: &Client, agent: Option<Box<Agent>>, message: String) -> Self {
        print_diagnostic(&message);
        client.out.write(&AgentEvent::Error {
            turn: agent.as_ref().map_or(0, |a| a.meta().turn),
            message: message.clone(),
        });
        Self {
            agent,
            status: SessionStatus::Error,
            summary: message,
            exit_code: 1,
        }
    }
}

/// Runs the session until the client ends it or disconnects, and returns the process exit
/// code. `opts.initial_prompt` is not used: messages come from the client.
pub fn run(opts: Options) -> i32 {
    let out = Arc::new(JsonlWriter::new(std::io::stdout()).give_up_after(STALL));
    let rt = match tokio::runtime::Builder::new_multi_thread()
        .enable_all()
        .build()
    {
        Ok(rt) => rt,
        Err(e) => {
            print_diagnostic(&format!("runtime error: {e}"));
            return 1;
        }
    };
    let end = rt.block_on(run_async(opts, out.clone()));
    let last = AgentEvent::session_end(
        end.agent.as_deref(),
        end.status,
        &end.summary,
        end.exit_code,
    );
    // Releases the session first, so whoever reads `session_end` can open it at once, and a
    // stuck reader cannot keep it locked.
    drop(end.agent);
    out.write(&last);
    out.drain(Some(STALL));
    end.exit_code
}

/// Runs the session until everything is saved. From then on, signals end the process at once.
async fn run_async(opts: Options, out: Arc<JsonlWriter>) -> End {
    let client = Client {
        lines: spawn_stdin_reader(Some),
        out,
        gone: false,
    };
    let (mut signals, late) = match LateSignals::watch(Signals::new) {
        Ok(h) => h,
        Err(e) => {
            exit_on_signals();
            let message = format!("cannot install signal handlers: {e}");
            return End::failed(&client, None, message);
        }
    };
    let end = run_session(opts, client, &mut signals).await;
    // Only a slow reader can still keep the process from ending, until it has read nothing for
    // `STALL`. After the signal that ended the session, a `SIGHUP` waits for that: it can be the
    // repeated one of a closed terminal, which must not cut off `session_end`.
    match signals.ended() {
        Some(Sig::Hup) => late.exit_on_late(),
        Some(_) => exit_on(&[libc::SIGINT, libc::SIGTERM]),
        None => exit_on_signals(),
    }
    end
}

/// The next command, `None` once the client is gone, or the signal that came first. A pending
/// signal has priority: whoever ends this process may close its stdin at the same time.
async fn next_input(
    signals: &mut Signals,
    client: &mut Client,
) -> Result<Option<(Option<Value>, Command)>, Sig> {
    tokio::select! {
        biased;
        sig = signals.next() => Err(sig),
        input = client.next() => Ok(input),
    }
}

async fn run_session(opts: Options, mut client: Client, signals: &mut Signals) -> End {
    let sessions = Sessions {
        root: opts.home.join("sessions"),
        home: opts.home,
        load_config: opts.load_config,
        prompt_override: opts.prompt_override,
        first_provider: std::sync::OnceLock::new(),
    };
    // Trust is asked about the folder the session will really work in.
    let target = match sessions.resolve(&opts.start) {
        Ok(t) => t,
        Err(e) => return End::failed(&client, None, e),
    };
    let cfg = match sessions.config(&target) {
        Ok(c) => c,
        Err(e) => return End::failed(&client, None, e),
    };
    if trust_decision(&cfg.projects, &cfg.workdir).is_none() {
        let workdir = cfg.workdir.to_string_lossy();
        client
            .out
            .write(&RpcEvent::TrustRequired { workdir: &workdir });
        loop {
            let input = match next_input(signals, &mut client).await {
                Ok(input) => input,
                Err(Sig::Int) => continue,
                Err(sig) => return End::early(SessionStatus::Interrupted, sig.exit_code()),
            };
            match input {
                None => return End::early(SessionStatus::Idle, 0),
                Some((id, Command::Shutdown)) => {
                    client.confirm(id, json!({}));
                    return End::early(SessionStatus::Idle, 0);
                }
                Some((id, Command::Trust { trusted })) => {
                    match record_trust(&sessions.home, &cfg.workdir, trusted) {
                        Ok(()) => {
                            client.confirm(id, json!({}));
                            break;
                        }
                        Err(e) => {
                            client.respond(id, Err(format!("cannot save the trust decision: {e}")))
                        }
                    }
                }
                Some((id, _)) => client.respond(
                    id,
                    Err("answer trust_required first, with trust or shutdown".to_string()),
                ),
            }
        }
    }

    let forked = matches!(target, Target::Fork { .. });
    let sink = client.out.clone();
    let mut agent = match sessions.open(target, true, |b| b.on_event(move |e| sink.write(&e))) {
        Ok(a) => Box::new(a),
        Err(e) => return End::failed(&client, None, e),
    };
    client.out.write(&AgentEvent::session_start(&agent));
    // Loads the history for `state`, and recovers it if the last process died.
    if let Err(e) = agent.start() {
        return End::failed(&client, Some(agent), e.to_string());
    }
    if agent.meta().status == SessionStatus::Running {
        // That process died during a turn, which nobody is running now.
        let _ = agent.set_idle();
    }
    let mut resuming = Resuming::new(opts.cold, ColdPolicy::Reopen, &agent, forked);
    // Before `ready`, because a client does not expect a command to wait for this.
    while resuming.waits_first(&agent) {
        let stopped = tokio::select! {
            biased;
            sig = signals.next() => Some(sig),
            () = agent.wait_until_ready() => None,
        };
        // No turn to cancel for a `SIGINT`.
        if let Some(sig) = stopped.filter(|sig| *sig != Sig::Int) {
            let exit_code = terminate(&mut agent, sig);
            return End::saved(&client, agent, exit_code);
        }
    }
    client.out.write(&RpcEvent::Ready {
        protocol: PROTOCOL,
        workdir: &agent.config().workdir.to_string_lossy(),
        status: agent.meta().status,
    });

    loop {
        let input = match next_input(signals, &mut client).await {
            Ok(input) => input,
            // No turn to cancel.
            Err(Sig::Int) => continue,
            Err(sig) => {
                let exit_code = terminate(&mut agent, sig);
                return End::saved(&client, agent, exit_code);
            }
        };
        let Some((id, command)) = input else {
            break;
        };
        match command {
            Command::Submit { text, images } => {
                // Before a fresh session is made for it.
                let message = match agent
                    .image_reader()
                    .message(text, images.unwrap_or_default())
                {
                    Ok(message) => message,
                    Err(e) => {
                        client.respond(id, Err(e.to_string()));
                        continue;
                    }
                };
                // Changes another process made to the files come first.
                let submitted = agent
                    .sync_with_disk()
                    // The next check would find an empty message only after the switch.
                    .and_then(|_| match message.is_empty() {
                        true => Ok(None),
                        false => {
                            let sink = client.out.clone();
                            resuming.route(&mut agent, |b| b.on_event(move |e| sink.write(&e)))
                        }
                    })
                    .and_then(|fresh| {
                        if let Some((fresh, decision)) = fresh {
                            print_diagnostic(&decision.report());
                            let _ = agent.set_idle();
                            *agent = fresh;
                            client.out.write(&AgentEvent::session_start(&agent));
                        }
                        agent.submit_message(message)
                    });
                if let Err(e) = submitted {
                    client.respond(id, Err(e.to_string()));
                    continue;
                }
                client.confirm(id, json!({"queued": false}));
                if let Next::Exit(sig) = run_turns(&mut agent, signals, &mut client).await {
                    return End::saved(&client, agent, sig.exit_code());
                }
            }
            Command::Model {
                model,
                provider,
                effort,
                api_base,
                api_key_env,
                send_headers,
                no_key,
            } => match switch_model(
                &mut agent,
                ModelSwitch {
                    provider,
                    model: Some(model),
                    effort,
                    api_base,
                    api_key_env,
                    send_headers,
                    no_key,
                },
            ) {
                Ok(result) => client.confirm(id, result),
                Err(e) => client.respond(id, Err(e)),
            },
            Command::State => client.respond(id, state(&agent)),
            Command::Shutdown => {
                client.confirm(id, json!({}));
                break;
            }
            Command::Cancel => client.respond(id, Err("no turn is running".to_string())),
            Command::Trust { .. } => client.respond(id, Err(TRUST_SETTLED.to_string())),
        }
    }
    let _ = agent.set_idle();
    End::saved(&client, agent, 0)
}

fn unsaved(e: &AgentError) -> String {
    format!("messages could not be saved: {e}")
}

const TRUST_SETTLED: &str = "no trust_required is waiting for an answer";

enum Next {
    Commands,
    /// `SIGTERM` (also for `shutdown`) or `SIGHUP`: the turn is saved, exit with its code.
    Exit(Sig),
}

/// Runs a turn for the message just submitted, and more while queued messages wait for an
/// answer. Then sends `idle`, unless the session does not accept commands any more.
async fn run_turns(agent: &mut Agent, signals: &mut Signals, client: &mut Client) -> Next {
    loop {
        let queue = agent.message_queue();
        let reader = agent.image_reader();
        let cancel = agent.cancel_token();
        let mut submitted_after_cancel = false;
        let mut closing = false;
        let Driven { result, stopped } = drive_turn(agent, signals, async || {
            loop {
                let Some((id, command)) = client.next().await else {
                    // The turn goes on without the client.
                    return std::future::pending().await;
                };
                match command {
                    Command::Submit { .. } if closing => {
                        client.respond(id, Err("the session is shutting down".to_string()));
                    }
                    Command::Submit { text, images } => {
                        match reader.message(text, images.unwrap_or_default()) {
                            Err(e) => client.respond(id, Err(e.to_string())),
                            Ok(message) if message.is_empty() => {
                                client.respond(id, Err("the message is empty".to_string()));
                            }
                            Ok(message) => {
                                if let Err(e) = reader.store(&message) {
                                    client.respond(id, Err(e.to_string()));
                                    continue;
                                }
                                queue.push(message);
                                submitted_after_cancel |= cancel.is_cancelled();
                                client.confirm(id, json!({"queued": true}));
                            }
                        }
                    }
                    Command::Cancel => {
                        // Also covers what was sent after an earlier one.
                        submitted_after_cancel = false;
                        client.confirm(id, json!({}));
                        return Sig::Int;
                    }
                    Command::Shutdown => {
                        closing = true;
                        client.confirm(id, json!({}));
                        return Sig::Term;
                    }
                    Command::Model { .. } | Command::State => {
                        client.respond(
                            id,
                            Err("not possible while a turn runs; wait for idle".to_string()),
                        );
                    }
                    Command::Trust { .. } => client.respond(id, Err(TRUST_SETTLED.to_string())),
                }
            }
        })
        .await;
        let (status, text) = match result {
            Ok(outcome) => (outcome.status, outcome.text),
            Err(e) => (SessionStatus::Error, e.to_string()),
        };
        let exiting = stopped.filter(|sig| sig.ends_session());
        if !queue.is_empty() && answers_queued(status, stopped, submitted_after_cancel) {
            continue;
        }
        // `End::saved` saves what is still queued.
        if let Some(sig) = exiting {
            return Next::Exit(sig);
        }
        if !client.gone {
            // Queued messages are not answered here, but the next turn sees them. If this fails,
            // they stay in memory, as do those of a turn that could not be saved, and it is tried
            // again at the end.
            if let Err(e) = agent.save_queued_messages() {
                client.out.write(&AgentEvent::Error {
                    turn: agent.meta().turn,
                    message: unsaved(&e),
                });
            }
            client.out.write(&RpcEvent::Idle {
                status,
                text: &text,
            });
        }
        return Next::Commands;
    }
}

fn switch_model(agent: &mut Agent, mut to: ModelSwitch) -> Result<Value, String> {
    to.expand_preset(agent.config())
        .map_err(|e| e.to_string())?;
    agent.switch(to).map_err(|e| match e {
        AgentError::HeadersNotConfirmed { .. } => {
            format!("{e}. Set \"send_headers\": true to allow it")
        }
        e => e.to_string(),
    })?;
    let cfg = agent.config();
    Ok(json!({
        "provider": cfg.provider,
        "model": cfg.request_model(),
        "effort": cfg.reasoning_effort,
    }))
}

/// Everything a client needs to draw the session, without credentials from the configuration.
fn state(agent: &Agent) -> Result<Value, String> {
    let config = agent.config().to_redacted_json();
    let mut meta = agent.meta().clone();
    // They can hold credentials, and `config` has those in use.
    meta.provider_settings.clear();
    Ok(json!({
        "items": agent.items(),
        "meta": meta,
        "config": config.map_err(|e| e.to_string())?,
    }))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn a_pending_hangup_comes_before_a_disconnect() {
        let _serial = crate::agent::SIGNAL_TESTS.lock().await;
        // Without the priority, each round fails half of the time.
        for _ in 0..20 {
            let mut signals = Signals::with_pending_hangup().await;
            let mut client = Client {
                lines: tokio::sync::mpsc::unbounded_channel().1,
                out: Arc::new(JsonlWriter::new(std::io::sink())),
                gone: false,
            };
            let input = next_input(&mut signals, &mut client).await;
            assert_eq!(input, Err(Sig::Hup));
            assert_eq!(signals.ended(), Some(Sig::Hup));
        }
    }

    #[test]
    fn a_bad_line_keeps_the_id_it_has() {
        for (line, id, error) in [
            (&b"{oops"[..], json!(null), "invalid JSON"),
            (b"\xff", json!(null), "invalid JSON"),
            (b"[1]", json!(null), "a command is a JSON object"),
            (br#"{"id":1}"#, json!(1), "missing field `type`"),
            (br#"{"id":"a","type":"x"}"#, json!("a"), "unknown variant"),
            (
                br#"{"id":2,"type":"submit"}"#,
                json!(2),
                "missing field `text`",
            ),
            (
                br#"{"id":3,"type":"model","model":"m","provider":"x"}"#,
                json!(3),
                "unknown variant",
            ),
        ] {
            let (got, command) = parse(line);
            assert_eq!(got.unwrap_or_default(), id);
            let e = command.unwrap_err();
            assert!(e.contains(error), "{e}");
        }
    }

    #[test]
    fn unknown_fields_are_ignored() {
        let (id, command) = parse(br#"{"type":"cancel","later":true}"#);
        assert_eq!((id, command), (None, Ok(Command::Cancel)));
        let (id, _) = parse(br#"{"type":"cancel","id":null}"#);
        assert_eq!(id, Some(Value::Null), "an id like any other");
        let (_, command) = parse(br#"{"type":"model","model":"m","later":1}"#);
        assert_eq!(
            command,
            Ok(Command::Model {
                model: "m".into(),
                provider: None,
                effort: None,
                api_base: None,
                api_key_env: None,
                send_headers: false,
                no_key: false,
            })
        );
    }
}
