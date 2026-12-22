# RPC mode and multi-session frontends

Status: `--rpc` accepted 2026-12-20 and built (#95). [design-spec.md](design-spec.md#rpc-mode---rpc) has the exact protocol; this document has the reasons. The supervisor and UI are deferred.

**Summary.** `barehand --rpc` is a machine-readable mode that speaks JSON lines over stdio: commands in, events out. The events are those of `--json`, plus a few for commands and session state. On top of that protocol, a separate supervisor process (a web UI, a desktop app, or `barehand daemon`) lists sessions from disk and spawns one `barehand --rpc` child per active session, so one UI manages many sessions. The core runtime gains no web server, no multi-session state, and no new dependencies. `--rpc` is useful on its own for scripting and tests, whichever frontend comes later.

## What exists today

- **Frontends.** The spec's architecture diagram names "Frontends (CLI, TUI, Container runner)" above the core loop. The only interactive frontend is `src/cli.rs`, gated behind the default-on `cli` Cargo feature, which drives the agent purely through the public library API: `Agent::create`/`Agent::open`, `AgentBuilder::on_event`, `submit_user_message`, `submit_message`, `run_turn`, `cancel_token`, `rearm`, `set_idle`, `write_final`, `switch_model`, `items()`, and `meta()`.
- **Live events.** `AgentBuilder::on_event` delivers `AgentEvent`s: streamed text and reasoning, tool calls and results, usage, errors, and recoveries. `barehand --json` writes them to stdout as JSON lines in the format documented in [design-spec.md](design-spec.md#headless-jsonl-events---json). The terminal CLI shows replies and tool calls from the same events (`src/output.rs`).
- **Journal.** `Journal::emit` appends `{"ts", "turn", "kind", ...fields}` lines to `log/journal.jsonl` (mode 0600). Kinds emitted today include `user`, `model_call`, `assistant`, `tool_call`, `tool_result`, `tool_error`, `tool_result_repair`, `model_error`, `recovery`, `refusal`, `transcript_edit`, `interrupt`, and `finish`. The spec already describes the journal as being "for replay, export, UI".
- **Locking and sync.** An `Agent` holds the exclusive `.state/session.lock` from the moment it is created or opened until it is dropped. The interactive CLI therefore keeps it between turns, and a second process that opens the session gets `SessionBusy`. `Agent::sync_with_disk` reloads changes made to the files before a turn.
- **Input.** Messages are text, images, or both (`UserMessage`; `Agent::image_reader` reads the images). `run_turn` borrows the `Agent` mutably; `Agent::message_queue` returns a shared handle that adds messages while a turn runs.
- **Process-global state.** The runtime does not call `set_current_dir`, `set_var`, or `remove_var`, and keeps no global mutable statics. Signal handling is opt-in (`Agent::handle_signals`, and `cli.rs` installs its own handlers). The bash tool's working directory comes from each session's config. Several `Agent`s can therefore coexist in one process, which keeps option C below open.

## Options considered

### A. Web server inside barehand

`barehand serve` runs axum in the barehand process, owns one `Agent` per session in its own task, and streams events to the browser.

- For: one binary; no inter-process protocol; axum is already a dev-dependency.
- Against: puts HTTP serving, auth, and a frontend into the core binary; a single process hosts every session (see C's costs); the UI cannot be written in another stack.

### B. Supervisor with one process per session

A separate local process (the UI) spawns one `barehand --rpc` child per active session and talks JSON lines over its stdio.

- For: per-session process isolation (crash, hang, memory, working directory, environment, signals); `SessionLock` keeps its current meaning; upgrades affect only newly spawned sessions; the UI can be any stack; the core stays headless; history is browsable from disk with no child running.
- Against: needs a protocol (but every other option needs one too); one process per active session (a few MB each); warm in-process state such as the HTTP connection pool is per session.

### C. Daemon hosting many sessions in process

`barehand daemon` listens on a Unix socket and runs one `Agent` per session as tokio tasks. The CLI and UI become thin clients.

- For: one endpoint; sessions outlive terminals; shared connection pool, shared auth refresh (useful for the Phase 7 OAuth work), and global concurrency, rate, and spend limits; one place for idle and cache-expiry timers.
- Against:
  - Shared fate. Tokio contains panics per task, but an abort, OOM, deadlock, or blocking I/O on the runtime (transcript writes use synchronous `std::fs`) affects every session.
  - Upgrading the binary means restarting the daemon, which interrupts every session.
  - Every session inherits the daemon's environment (`PATH`, virtualenvs, `nvm`, `AWS_PROFILE`, and so on) instead of the launching terminal's. Clients would have to ship their environment with each new session and the bash tool would have to apply it per call. In a coding agent this is the most visible difference.
  - Lifecycle chores: auto-start, pidfile, socket permissions, stale sockets, client and daemon version skew.
  - `SessionLock` is a per-process OS lock, so it no longer separates sessions inside the daemon; the daemon needs its own per-session ownership table (the lock still guards against an outside CLI).

## Decision

One protocol, three deployments, built in this order:

1. **`barehand --rpc`**: one session over stdio. This is the unit everything else composes.
2. **Supervisor (B)**: a UI process, or `barehand daemon` acting as a supervisor rather than a host. It owns the endpoint, lists sessions from disk, spawns `--rpc` children on demand, and multiplexes their streams, adding `session` ids.
3. **In-process hosting (C)**, only if shared resources (connection pool, global rate limits) turn out to matter. Clients and protocol stay the same.

B delivers most of what a daemon offers (one endpoint, sessions outliving the UI's terminal, a central session list) while keeping process isolation, painless upgrades, and per-session environments. Because the protocol is shared, choosing B now does not foreclose C. A is rejected because it binds the UI's stack and lifecycle to the core binary for no gain over B.

## Event fan-out (done)

`AgentBuilder::on_event` and the `--json` event format landed with #57, including a `usage` event per model call. `--rpc` builds on both, and the journal needs no subscriber.

## Protocol

JSON lines, one object per line, UTF-8, `\n` terminated. Stdout carries only protocol lines; diagnostics go to stderr and `log/harness.log`. The version is the `protocol` field of `ready`. Clients ignore unknown fields and event types, and barehand ignores unknown fields, so either side can add them without a version bump. An unknown command gets an error response.

### Events (barehand to client)

Every `--json` event is sent with the same `type`, fields, and meaning. That format is the only one to document and test; journal lines stay internal. Their order is that of `--json`: `session_start` is the first of them and `session_end` the last. With `--fresh` or `--on-cold fresh`, a second `session_start` follows when a prompt goes to a fresh session instead of the open one: from then on, everything is about that session. Only `trust_required`, and the `response` to a command that answers it, can come before `session_start`.

`--rpc` adds these:

| `type` | Fields | Meaning |
|---|---|---|
| `ready` | `protocol` (`1`), `workdir`, `status` | Sent once after `session_start` and any recovery: the session accepts commands. |
| `idle` | `status`, `text` | A turn ended, no message is queued, and the session accepts commands. |
| `trust_required` | `workdir` | Folder trust is undecided. Sent before `session_start`; only `trust` and `shutdown` are accepted until it is answered. |
| `response` | `id`, `ok`, `result` or `error` | Reply to a command carrying `id`, to `state`, and to anything invalid (`id` is `null` if there was none). |

Events are queued as for `--json`, so a slow reader never blocks a turn. If the reader falls too far behind or stdout cannot be written, no more events are sent, and the client counts as disconnected (see [Lifecycle](#lifecycle)). This differs from `--json`, where the run goes on without events: an `--rpc` process without a client has nothing left to do after its turn, and would keep the session locked.

### Commands (client to barehand)

| `type` | Fields | Effect |
|---|---|---|
| `submit` | `text`, optional `images` (paths) | Starts a turn, or queues the message if one is running. |
| `cancel` | | Same as `SIGINT` in the CLI: cancel the turn, `set_idle`, `rearm`. |
| `model` | `model`, optional `provider`, `effort`, `api_base`, `api_key_env`, `no_key`, `send_headers` | Switches between turns, to another provider too. `model` can name a preset. |
| `trust` | `trusted` (bool) | Answers `trust_required`; records it via `record_trust`. |
| `state` | | Responds with `items()`, `meta()`, and `config()` for a full redraw. Between turns only. |
| `shutdown` | | During a turn, same as `SIGTERM`: cancel it, `write_final` with status `interrupted`, exit 143. Between turns, same as `/exit`: `set_idle`, exit 0. |

Commands may carry an `id`; the matching `response` echoes it. Commands that are invalid for the current state (for example `model` mid-turn) get `ok: false` rather than being queued.

A `submit` mid-turn goes into a shared queue (`Agent::message_queue`) that the loop drains before each model call. Type-ahead in the CLI (Phase 8 item 2) uses the same. A cancelled or failed turn saves the messages that were waiting without answering them; a `submit` after the last `cancel` starts a new turn. `images` lists paths, as the library takes them, and not image data: client and session share a file system, and a line stays short. A file is read when the command arrives, so the client can delete it after the response; if one cannot be used, the command fails and the message is not sent.

### Startup and reconnecting

- `barehand --rpc [--resume <id> | --continue] [--model ...]` in the session's working directory. New sessions are created as the CLI creates them.
- A client that wants history sends `state` after `ready`. There is no replay by line number: a client that lost its connection starts a new process with `--resume` and requests the state again.
- `--rpc` never reads the terminal. Folder trust is either recorded by the supervisor before spawning (`barehand trust <dir>`) or answered through `trust_required`.
- Stdin and stdout are the only transport. A socket could be added later with the same messages.

## Lifecycle

- **Locking.** The `--rpc` process holds `SessionLock` until just before it sends `session_end`, so one frontend has the session at a time. To hand a session over, the first process has to end. If spawning fails with `SessionBusy`, the supervisor falls back to the read-only view.
- **Disconnect.** Stdin EOF, a stdout that cannot be written, and a reader that fell too far behind are handled alike:
  - The running turn is not cancelled. It finishes, messages already queued included, within its usual limits (`--max-turns`, `--max-cost`, `retry_budget_s`). By default nothing bounds the retries during a network outage, so a supervisor that wants the session back then sends `SIGTERM`, which saves it as `interrupted`. No further commands are read.
  - The session is saved as after any turn, then `set_idle` runs, which keeps an `error` or `stopped_*` status. The process exits 0, or 1 if messages it had accepted could not be saved.
  - `session_end` is sent if stdout still works. The process waits for unread output only until nothing was read for 10 seconds, so a stuck reader cannot keep the session locked.
  - Nothing depends on the client having received `session_end`. A client that did not get it resumes the session and sends `state`, which has the result of the turn. Until the old process has finished, this fails with `SessionBusy`, so the client tries again.

  Losing the supervisor therefore never truncates a turn.
- **Signals.** `SIGTERM` behaves as in the interactive CLI: `interrupted()`, `write_final`, and exit 143, also between turns. `SIGHUP` does the same with exit 129, unless it was ignored when the process started (`nohup`). A repeated `SIGHUP` does not cut the cleanup short, and neither does a `SIGINT` or `SIGTERM` within 100 ms after it. A supervisor that wants a clean end sends `shutdown`.
- **Idle reaping.** All state is on disk, so the supervisor may `shutdown` children idle past a threshold and respawn on the next `submit`. Respawning loses nothing but the process. The prompt cache is on the provider's side, so a new process can still hit it if it sends the same prefix before the cache expires. That is likely but not guaranteed: Anthropic matches the prefix up to its cache breakpoints, OpenAI also uses `cache_key` for routing unless `prompt_cache_key` is off, and any provider can evict early. A miss costs more but loses no data. The threshold should come from the cache clock in [cache-awareness.md](cache-awareness.md): reaping usually costs nothing while the cache is warm and the savepoint decision belongs to the session, not the supervisor.
- **Read-only view.** Sessions started from a terminal, headless benchmark runs, and sessions held by another process are shown by tailing `log/journal.jsonl` and reading `transcript.json` and `.state/meta.json`, without taking the lock. Readers tolerate a partial last journal line.
- **Session list.** Read the sessions root as `cli::list_sessions` does, plus `session.json` titles; no child is needed.

## Security

The bash tool executes arbitrary commands, so any endpoint that reaches `submit` is remote code execution as the user.

- **Stdio** inherits the supervisor's trust and needs nothing more.
- **Unix socket** (not planned; if a supervisor exposes one later, or option C): created mode 0600 inside a 0700 directory under `$BAREHAND_HOME`; refuse to start if the directory has looser permissions or another owner.
- **Local web UI**: bind `127.0.0.1` only; require a random per-start token (printed in the URL, then held in an HttpOnly cookie); reject requests whose `Host` is not the loopback address and port or whose `Origin` differs (defeats DNS rebinding); no CORS; serve images only from the session's `.state/images/`.
- Never serve `config.json` keys or API key values; `state` responses redact header and key values.

## Phases

1. **Event fan-out**: done (#57).
2. **`--rpc` mode**: done (#95), in `src/rpc.rs` behind `cli`. It shares `cli.rs`'s session open, trust, and turn logic; `drive_turn` takes its cancellation from a signal or a command.

Deferred:

3. **Read-only viewer**: a supervisor that lists sessions and tails journals. Standalone value: watching benchmark and CLI sessions.
4. **Interactive supervisor UI**: spawns `--rpc` children, multiplexes, submit, cancel, model switch, trust. Reuses Phase 8's rendering decisions (collapsed tool output, Markdown).
5. **Optional**: socket attach for sessions that outlive the supervisor; option C if shared resources justify it.

The supervisor lives outside the core binary: a separate workspace crate (for example `crates/barehand-ui`) that shares the protocol types, or any other stack.

## Verification

- **Protocol golden tests** (`tests/phase6_rpc.rs`): scripted command sequences against the mock provider, asserting the exact event stream, including `stream_reset` on retries, queued `submit` mid-turn, `cancel`, and `shutdown` exit codes.
- **Event parity**: for the same scripted turn, `--rpc` and `--json` send the same events apart from the ones `--rpc` adds.
- **Reconnecting**: after the process ends, a new one with `--resume` reports the full history through `state`.
- **Locking**: a second process on the same session gets `SessionBusy`, and can open it once the first has exited, including after stdin EOF mid-turn (verify-transcript-and-recovery).

## Decisions (2026-12-20)

- `--rpc` reuses the `--json` events instead of sending journal lines.
- Stdin and stdout are the only transport. There is no per-session socket.

## Deferred

- Browser UI served by the supervisor, or a desktop shell (Tauri), which avoids the network surface entirely.
- Environment for new sessions spawned by a long-running supervisor: inherit the supervisor's, or capture it from the requesting client.
- Whether `barehand daemon` (supervisor form) ships in this repository or the UI is the only supervisor.
