# Design specification: barehand

Build `barehand`, a single-binary Rust coding agent harness that gives a frontier model a short runtime description, a single `bash` tool, direct read-write access to its own conversation transcript, and a per-turn resource meter, leaving all task strategy and context management to the model.

This specification captures the architecture, wire contracts, caching invariants, failure recoveries, CLI contract, Rust blueprint, and offline test matrix needed to build a clean-room harness modeled on `microsoft/FreeHand` (MIT License, analyzed at v0.1.3 on 2026-12-07). If any code is ported directly from FreeHand, retain its MIT license notice in `THIRD_PARTY_NOTICES.md`.

## 1. Design constraints and boundaries

Keep the model-facing surface minimal and place human-facing ergonomics in outer layers that do not change what the model sees.

1. **Minimal model-facing surface.** Do not add planning modes, todo-list tools, sub-agent tools, specialized file tools (read, edit, or search), image-viewing tools, approval prompts, or default-on automatic context compaction. Every task capability flows through `bash` and transcript editing.
2. **Single static binary runtime.** Compile the core runtime as a self-contained Rust binary (targeting native macOS and static musl Linux) with bundled `webpki-roots` as a fallback when no OS CA bundle is present. A bare container needs only `bash` (or `sh`) and the `barehand` binary, removing both Python bootstrapping and `ca-certificates` dependencies.
3. **Trust boundary outside the harness.** The harness does not sandbox commands and does not prompt before running them. Users isolate untrusted code by running `barehand` inside a container or VM. Repository-supplied instructions (`AGENTS.md`, `CLAUDE.md`, and project skills) load only in folders the user has explicitly trusted.
4. **No hidden model calls in the core loop.** Background helpers (such as session title generation or optional compaction) must never pollute the model's transcript or silently alter its conversation state.

```mermaid
flowchart LR
    UI["Frontends (CLI, TUI, Container runner)"] --> Agent["Core runtime loop (Rust)"]
    Agent <--> Disk["Session dir (transcript.json, config.json, .state/)"]
    Agent --> Bash["bash -lc (single tool, file-backed stdio)"]
    Bash -. "edits directly" .-> Disk
    Agent <--> Providers["Provider adapters (Responses, Anthropic, Chat)"]
    Agent --> Trace["External call trace (outside session dir)"]
```

## 2. Session directory layout, persistence, and CLI contract

Each run owns one session directory (`$BAREHAND_SESSION`, defaulting to `$BAREHAND_HOME/sessions/<session_id>` or `/barehand` in container mode). Only `transcript.json` is hot-reloaded during a run. Both `prompt.md` and `config.json` load once at startup.

```text
$BAREHAND_SESSION/
  prompt.md                     # System prompt template; loaded once at startup
  config.json                   # Session configuration; loaded once at startup
  task.md                       # Initial user message (headless mode)
  session.json                  # Optional UI metadata (session_id, cwd, created, interactive, title) and the links resumed_from, continued_in, and counted_in
  transcript.json               # {"items": [...]} in active provider's native format
  log/
    journal.jsonl               # Append-only structured event log (for replay, export, UI)
    harness.log                 # Timestamped human-readable diagnostics
    outputs/
      t001_c1.txt               # Full unclipped stdout+stderr of turn 1, tool call 1
    result.md                   # Final status and summary (headless mode)
  .state/
    meta.json                   # Counters, cost, hashes, cache_anchors, cache_key, status
    transcript.last_good.json   # Last transcript accepted by the model API (rollback target)
    switch_undo.json            # Only during a provider switch: the original files, to undo it
    switch_edit.<hash>.json     # An edit of transcript.json, set aside when a switch was undone
    stale_edit.<hash>.json      # An edit of transcript.json in the format of the provider used before a switch
    switch_edits.unreported     # Names of the switch_edit and stale_edit files that were not reported yet
    inflight.json               # Current turn's assistant tool calls written atomically before running bash
    images/                     # Immutable content-addressed snapshots (<sha256>.<ext>) of path images
    session.lock                # Advisory non-blocking exclusive file lock (std::fs::File::try_lock)
    last_error.txt              # Panic or crash diagnostics written on unexpected exit
```

### Persistence invariants

- **Crash-safe atomic writes.** Write every JSON state file (`transcript.json`, `transcript.last_good.json`, `meta.json`, `inflight.json`, and `config.json`) to a sibling temporary file in the same directory, call `sync_all()` on the file handle, and replace the target with an atomic rename (`std::fs::rename`). Never update `transcript.last_good.json` via a plain file copy; an interrupted write or power loss must never leave a truncated rollback target.
- **Session locking.** Acquire a non-blocking exclusive advisory file lock via `std::fs::File::try_lock()` (stable in Rust 1.89) on `.state/session.lock` for the duration of a headless run or interactive turn. Fail fast with `SessionBusy` if another process already holds the lock. Never unlink `.state/session.lock` on drop (unlinking breaks POSIX advisory locking when two processes open different inodes for the same path). Rust sets `O_CLOEXEC` on opened files on Unix, ensuring detached background jobs started by `bash` never inherit `session.lock`.
- **Cross-process sync.** Interactive frontends attached to the same session synchronize between turns only while holding `SessionLock` (enforced by requiring `&SessionLock` in `sync(&mut self, _lock: &SessionLock)`). Reading `meta.json` and `transcript.json` under the lock eliminates races between the two separate atomic renames. If `disk_meta.transcript_sha != self.transcript_sha` and `disk_meta.transcript_sha == sha256(disk_transcript_bytes)`, reload state cleanly instead of treating the other process's turn as a manual context edit.
- **Distinct session and cache identifiers.** Name the two identifiers separately: `session_id` is the directory slug (`YYYYMMDD-HHMMSS-<6hex>`), and `cache_key` is a 32-hex UUID used for provider cache routing (`prompt_cache_key`, `session_id`, and `x-session-id` headers). When `/fork` branches a session, the new session gets a fresh `session_id` but inherits `cache_key`, so that its requests are routed to the parent's cache. They can read it only if provider, model, and `prompt.md` are the same (see "Cache clock").
- **External lossless call trace.** Store the full request-and-response audit trail outside `$BAREHAND_SESSION` (for example `$BAREHAND_HOME/trace/<session_id>` or a hidden sibling `.<name>.trace`). Keeping it outside the session tree keeps heavy request blobs out of the session directory and reduces accidental re-reading of pruned context (note that this is convenience hygiene rather than a security boundary, because `journal.jsonl`, `transcript.last_good.json`, and `log/outputs/` remain inside the session directory). Store each final post-`cache_control`, post-canonicalization wire blob once in `blobs.jsonl` keyed by SHA-256, and write prefix-delta records (`keep`, `add`, `frame`, `cache_points`, `sha`, `bytes`) in `requests.jsonl` so append-only growth costs only a few hashes per call while `TraceReader::check(n)` guarantees exact byte-level request reconstruction regardless of `cache_control` insertion order.

### Runtime state schema (`.state/meta.json`)

Persist these keys in `.state/meta.json` after every turn and on shutdown:

- Lifecycle: `turn` (u64), `t0` (Unix timestamp f64), `elapsed_s` (f64), `status` (`SessionStatus` enum serialized as snake_case: `"running"`, `"idle"`, `"done"`, `"replied"`, `"interrupted"`, `"error"`, `"context_full"`, `"stopped_max_turns"`, `"stopped_max_cost"`, `"stopped_refusal"`, `"stopped_incomplete"`, or `"stopped_usage_limit"`), `finish_summary` (string or `null`), `session_id` (directory slug), `cache_key` (32-hex UUID), `auth` (string or `null`), `version` (the barehand version that made the last accepted model call, or created the session if there was none), `prompt_override` (`{"append": text}`, `{"replace": text}`, or `null`), `prompt_sha` (hash of `prompt.md` as last written with that override, or `null`), `prompt_no_tools` (the `no_tools` setting it was written for, or `null`), `prompt_pending` (the override, hash, `no_tools` setting, and `cache_key` of a `prompt.md` about to be written, saved first so a crash between the two files can be resolved on the next open; otherwise `null`), `save_id` (a new random id on every save, so that a fork, which reads the files without the lock, notices a change even after it was rolled back).
- Usage and cost: `model_calls`, `input_tokens`, `cached_tokens`, `cache_write_tokens`, `cache_write_5m_tokens`, `cache_write_1h_tokens`, `output_tokens`, `reasoning_tokens`, `last_context_tokens`, `last_cached_tokens`, `last_cache_write_tokens`, `last_call_ts` (f64), `last_cache_ttl_s` (u64 or `null`; how long the prompt cache lives after the last accepted call, see below), `last_call_request` (call-trace index or `null`), `last_call_backend` (hash of the provider and endpoint, or `null`), `last_request` (`{"provider", "model", "prompt_sha"}` of the last accepted call, with the requested model and the hash of `prompt.md`; `null` before the first call), `cache_expiry_logged` (the `last_call_ts` whose lost cache was already logged as `cache_expired`, or `null`), `savepoint_attempt_turn` (`turn` right after the model was last asked for a savepoint, else `0`), `cost_usd` (unrounded f64 accumulated across calls; round only on display), `cost_known` (bool), `prior_cost_usd` and `prior_cost_known` (the same for the sessions this one continues, see [Cold sessions](#cold-sessions)), `usage_complete` (bool; `false` once the usage of any response is unknown), `usage_pending` (bool; saved as `true` before every model call and cleared with its counters, so one left behind by a crash makes `usage_complete` `false` on resume), `model_latency_s`, `throttle_waits`, `throttle_wait_s`.
- Activity and integrity: `tool_calls`, `bash_calls`, `transcript_edits`, `crashes`, `transcript_sha`, `prefix_changed` (bool, set by a recovery, a provider or model switch, or a new system prompt until the next accepted call), `transcript_edit_pending` (bool), `edit_grew_context` (bool), `rollback_tried_with_tail` (bool, stored in `Meta` only), `cache_anchors` (array of usize transcript-item counts for Anthropic prompt-cache breakpoints, persisted across resumes), `prev_cache_anchors` (snapshot of `cache_anchors` before the pending edit so rollback restores them).

**Cache clock.** The prompt cache is estimated to expire at `last_call_ts + last_cache_ttl_s`. `last_cache_ttl_s` is set with every accepted call. On Anthropic, and for Claude models on OpenRouter, it is the TTL the call wrote according to `usage.cache_creation` (`300` or `3600`; `300` when it wrote both, because the 5m breakpoints come last), or the configured `cache_ttl` when it wrote nothing. For everything else on the OpenAI APIs it is `86400` with `prompt_cache_retention: "24h"`, else `300`. A session saved without the field uses the TTL of its current configuration. `Meta::cache_state` turns this into `Warm { secs_left }`, `Cold { secs_since }`, or `Unknown`, with the pure functions in `barehand-core`'s `cache_state.rs`:

- `Cold` from exactly `last_call_ts + last_cache_ttl_s`, and at any time when `version` differs from the running binary, since another version may send a different prefix (this rule comes first).
- `Cold` at any time when the next request would differ from `last_request`: another provider (API), another requested model, or another `prompt.md`. Switching back before a call is accepted restores the clock.
- `Unknown` before the first call, for sessions whose last call was made before `last_request` was recorded, and for sessions on the OpenAI APIs without `24h` retention (OpenRouter Claude excepted) after `300` seconds, because in-memory retention has no published TTL.

A fork copies the parent's clock along with `last_request`, so the same rules apply: it keeps the parent's state if provider, model, and prompt are unchanged, and is `Cold` otherwise. The built-in prompt (with tools) and the note that `prompt_cache_hint` adds contain the path of `transcript.json`, which is rewritten for the fork, so a fork of a session with either is `Cold` and pays the full write. Only a prompt without the path stays the same in a fork: a container's own `prompt.md`, the built-in prompt for `no_tools`, or a `--system-prompt` without `{transcript_path}`, the latter two without the note.

The clock compares nothing else. An edited transcript, a history that a provider switch and back converted twice, other tools, another `reasoning_effort` (on Anthropic, a change of thinking or effort invalidates the cached messages, though not the tools and system prompt), a system prompt in `request_extra`, another `api_base`, or a `cache_key` renewed by changing the prompt and changing it back can also make the next request miss a cache that counts as `Warm`.

### Journal event schema (`log/journal.jsonl`) and `log/result.md`

Every line in `log/journal.jsonl` is a JSON object with `{"ts": <f64 unix secs>, "turn": <u64>, "kind": <string>, ...}`:

- `user`: `text`, `images` (usize), `queued` (bool), `context_only` (bool).
- `assistant`: `text`.
- `reasoning`: `text` (streamed reasoning summary, written only after the response succeeds).
- `model_call`: `request` (trace index), `model`, `request_model`, `status`, `input_tokens`, `cached_tokens`, `cache_write_tokens`, `cache_write_5m_tokens`, `cache_write_1h_tokens`, `output_tokens`, `reasoning_tokens`, `cost_usd` (or `null`), `latency_s`, `incomplete`.
- `tool_call`: `tool`, `args` (JSON string).
- `tool_result`: `tool`, `exit_code`, `killed` (bool), `duration_s`, `chars`, `output` (path to output file).
- `tool_error`: `tool`, `error`.
- `transcript_edit`: `when`, `items_before`, `items_after`, `tail`, `bytes_before`, `bytes_after`, `tokens_before`, `tokens_after_est`, `images_before`, `images_after`, `viewed` (array of image size dicts or `null`).
- `transcript_revert`: `error`, `kept_tail` (bool).
- `unexpected_cache_miss`: `request`, `expected_prefix_tokens`, `actual_cached_tokens`, `wire_prefix_identical` (bool), `first_diff_index` (usize or `null`), `first_diff_byte` (usize or `null`).
- `cache_expired`: `gap_s` (f64, seconds since the last accepted call), `ttl_s` (the `last_cache_ttl_s` it is compared with; `gap_s` is smaller when the cache is `Cold` for another reason than time), `rewrite_tokens` (estimated context size), `rewrite_usd` (estimated cost of sending it uncached, or `null` without a known price). Both estimates start from the input size of the last accepted request, so the reply to it and messages added since, such as a large pasted prompt, are usually not counted. Written when a request is sent to a session whose cache state is `Cold`, including one that turned `Cold` during the failed attempts and retry waits of a call that then succeeded. It is logged once per lost cache (`cache_expiry_logged`), so retries do not repeat it, also after a reopen. The mark is saved before the event is written, so a crash in between loses the event instead of repeating it. A fork has its own journal and does not copy `cache_expiry_logged`, so it logs the loss of the parent's cache again when its own first request is `Cold`.
- `resume_decision`: `policy` (`auto`, `fresh`, `reopen`, or `fail`), `choice` (`reopen`, `fresh`, or `fail`), `overridden` (`true` when `/reopen` went back afterwards, which is logged as a second event with the choice `reopen`), `context_tokens`, `limit_tokens`, `savepoint` (bool), `reopen_tokens`, `fresh_tokens` (both estimates, in tokens at the uncached input rate). Written to the old session's journal for each prompt that finds its cache `Cold`, or that comes with `--fresh`. Headless runs log it only with one of the flags for cold sessions.
- `savepoint_check`: `ran` (bool), `stopped_by` (the first condition that did not hold: `cache_not_warm`, `not_idle`, `cost_cap`, `no_activity`, `would_reopen`, `prefix_changed`, or `input_queued`; `null` when it ran), `outcome` (`written`, `declined`, `empty`, `cut_off`, `tool_call`, `refused`, `cancelled`, `failed`, `not_saved` when the session could not be saved after the reply, or `error` when it could not be saved before that; `null` when it did not run), `context_tokens` (before the request), `limit_tokens`. Written once per expiry of an idle interactive session with `auto_savepoint`, see [Savepoints before the expiry](#savepoints-before-the-expiry).
- `tool_result_repair`, `image_strip`, `reasoning_strip`, `api_switch`, `refusal`, `interrupt`, `finish` (`status`, `summary`).

In headless mode, `finish()` writes `log/result.md` as:

```markdown
# <status>

<summary>
```

### CLI flags and exit codes

Expose a clean CLI surface usable by both humans and automated benchmark runners:

- `barehand` (interactive session in cwd), `barehand -c` (continue most recent session in cwd), `barehand --resume <prefix> [--fork]`. Each takes an optional first message after `--` (`barehand -- "hello"`): it runs as the first turn, is never read as a slash command, and the prompt stays open afterwards. `Ctrl-C` at the folder trust question drops it. It conflicts with `-p` and `--session`.
- `barehand -p "<prompt>"` (headless run: status logs on stderr, final reply on stdout). Combine with `-c` or `--resume <prefix> [--fork]` to append the prompt to an existing session; a missing or ambiguous prefix exits `1`. When the session's recorded `max_turns` is `null` (it was interactive), the user-level or default headless cap applies.
- `barehand -p -` (headless run with the prompt read from stdin until EOF; also works with `--session <dir>`, where it overrides `task.md`, and with `-c` or `--resume`. An empty or whitespace-only prompt exits `1`).
- `--json` (with `-p` or `--session`): stream events to stdout as JSON lines instead of the final reply (see below).
- `barehand --rpc` (one session driven by another program over stdin and stdout; see [RPC mode](#rpc-mode---rpc)). Combine with `-c` or `--resume <prefix>`.
- `barehand --session <dir>` (container mode: read `task.md`, `config.json`, and `prompt.md` from `<dir>`). Cannot be combined with `-c` or `--resume`.
- Runtime overrides: `--provider <openai-responses|anthropic|openai-chat>`, `--model <id>`, `--effort <level>`, `--api-base <url>`, `--api-key-env <VAR>`, `--max-turns <n>`, `--max-cost <usd>`, `--cache-ttl <5m|1h>`, `-H`/`--header "Name: Value"` (repeatable, merged on top of `extra_headers`), `--no-tools`.
- Cold sessions: `--fresh`, `--full`, and `--on-cold <reopen|fresh|fail>`, see [Cold sessions](#cold-sessions).
- System prompt: `--append-system-prompt <text>` adds literal text after the rendered prompt (or after a container's own `prompt.md`); `--system-prompt <text>` replaces the base template, with the same placeholders and the interactive and cache notes still appended; with `--session` it overwrites the container's `prompt.md`. The two are mutually exclusive. The change is written to `prompt.md` and recorded in `meta.json` (`prompt_override`), so resumes, forks, and provider switches keep it without the flag. Passing a different value on resume rewrites `prompt.md` and gives the session a new `cache_key`; passing the same value changes nothing, unless someone else wrote `prompt.md` since (its hash is no longer `prompt_sha`). Then `--system-prompt` overwrites it again, and `--append-system-prompt` adds its text to the new file unless the file already ends with it. A prompt written by someone else is never cut or dropped by an append. In a running REPL, `/new` uses the flags, while `/resume` and `/fork` keep that session's own prompt.
- `barehand login <service>` (atomically creates `$BAREHAND_HOME/auth.json` with mode `0600` before writing API key secrets).
- `barehand docs [name]` (prints `README.md` or a file from `docs/`, embedded at build time, to stdout; without a name, lists them with one-line descriptions). A unique prefix is enough, case is ignored, and the file name or path (`docs/design-spec.md`) works too. An unknown or ambiguous name exits `1` with the list on stderr.

#### Headless JSONL events (`--json`)

Stdout carries one JSON object per line, flushed as each event occurs, and nothing else; status logs and warnings stay on stderr. Every object has `type` and `ts` (f64 Unix seconds). All but `session_start` and `session_end` have `turn`. Consumers should ignore unknown types and fields.

- `session_start`: `session_id`, `session_dir`, `provider`, `model` (as requests name it, so `request_extra.model` wins). Absent when startup fails. `SIGINT` and `SIGTERM` are handled from this event on.
- `text_delta`, `reasoning_delta`: `text`. `reasoning_part_done`, `response_completed`: no other fields.
- `stream_reset`: the response failed midway and is requested again, by a `retry` or after a `recovery`; discard the deltas since the last `response_completed`.
- `retry`: `error`, `delay_ms`. The failed request is sent again after the delay.
- `usage` (one per model call, sent once its counters are saved): `model`, `reported` (`false` when the response carried no usage, so the counts are 0), `input_tokens`, `cached_tokens`, `cache_write_tokens`, `output_tokens`, `reasoning_tokens`, `cost_usd`, `latency_s`, and `total`.
- `assistant_message`: `text`, the whole reply text of the turn (also when the response was not streamed).
- `tool_call`: `call_id`, `tool`, `command` (or `null`), `arguments` (raw JSON string).
- `tool_result`: `call_id`, `tool`, `command`, `exit_code` (`null` if nothing ran or a signal or the timeout ended the command), `killed` (it hit the timeout), `duration_s`, `output` (truncated to about 2,000 characters), `output_path` (or `null`), `error` (or `null`; why the harness could not run the call or lost its result).
- `error`: `message`. A model error may be followed by a `recovery`.
- `recovery`: `action` (`resume`, `interrupted_tool_calls`, `finished_tool_calls`, `retry_empty_reply`, `continue_incomplete`, `rollback_edit`, `send_new_edit`, `repair_tool_pairs`, `strip_images`, `strip_reasoning`, `undo_switch`, `stale_edit`), `message`. When `--fresh` or `--on-cold` opened a session that then does not run, its recoveries are reported too, and `message` starts with `session <id>:`.
- `session_end` (always last, also when startup fails; a stream that ends without it, possibly in a partial line, means that the process died, a signal cut the output off, or the reader fell too far behind): `session_id` (or `null`), `status` (`SessionStatus`), `summary`, `exit_code`, `turns`, `usage`.

`total` and `session_end.usage` hold `model_calls`, `input_tokens`, `cached_tokens`, `cache_write_tokens`, `output_tokens`, `reasoning_tokens`, `complete` (`false` once the usage of any response is unknown, because the call did not report it, was cut short by a failure, a cancellation, or a crash, or sent a request that got no answer; the counts may then be too low), and `cost_usd`, accumulated over the whole session, including earlier runs of a resumed one, but not the sessions it continues. A `cost_usd` is `null` when a price is unknown, and in the totals also when `complete` is `false`; `--max-cost` then keeps counting the known cost. Arguments the parser rejects exit 1 with a message on stderr and no events. If stdout cannot be written, the run continues without events. Events are written by a separate thread, so a slow reader never blocks the run. If more than 16 MiB of events wait to be read, no more are sent (with a warning on stderr), so keep draining stdout until EOF. At the end of the run the process waits until stdout has taken every queued event; a run that got a signal stops waiting once nothing was read for 10 seconds. A second signal, or any signal once the run is over and only the final output remains, ends the process at once with `128 + signal`.

#### RPC mode (`--rpc`)

`barehand --rpc [--resume <prefix> | --continue] [--model ...]` lets another program drive one session: it writes commands to stdin and reads events from stdout, both as JSON lines in UTF-8. The other runtime overrides and the system prompt flags work too. It conflicts with `-p`, `--session`, `--json`, and a first message after `--`, and it exits `1` if stdin is a terminal, which it never reads. Stdout carries nothing but protocol lines. A session is resent when its cache is cold, unless `--fresh` or `--on-cold` says otherwise; a prompt that goes to a fresh session instead makes `session_start` come again, with the new session, before the response to `submit`. The design and its reasons are in [rpc-and-frontends.md](rpc-and-frontends.md).

**Events** are those of `--json`, with the same fields, order, and queueing, and these. Like the others they have `ts`, but no `turn`:

- `trust_required`: `workdir`. The folder has no trust decision. Comes before `session_start`, only `trust` and `shutdown` are accepted until it is answered, and no session is created or opened before.
- `ready`: `protocol` (`1`), `workdir`, `status`. Follows `session_start` and any `recovery` of a session whose last process died: commands are accepted from now on.
- `idle`: `status`, `text`. The turn ended, nothing is queued, and commands are accepted. `status` is how the turn ended (`replied`, `interrupted`, `error`, ...) and `text` its reply or the reason. Not sent when the process ends instead.
- `response`: `id`, `ok`, and `result` or `error` (a string).

**Commands** are objects with a `type` and an optional `id` of any JSON type, which the `response` repeats. A command without the field gets a response (with `id: null`) only when it fails, or for `state`. A line that is not valid JSON, an unknown `type`, a missing field, and a command that the current state does not allow all get `ok: false`, change nothing, and do not end the process. Unknown fields and blank lines are ignored.

| `type` | Fields | When | Effect and `result` |
|---|---|---|---|
| `submit` | `text` | after `ready` | Starts a turn (`{"queued": false}`), or queues the message during one (`{"queued": true}`). |
| `cancel` | | during a turn | Cancels it, as `SIGINT` does. |
| `model` | `model`, optional `provider`, `effort`; with another provider also `api_base`, `api_key_env`, `no_key` (bool), `send_headers` (bool) | between turns | Switches the model for this run, or to another provider for the session (see [Cross-provider transcript conversion](#cross-provider-transcript-conversion)). Returns `provider`, `model`, `effort`. With custom headers set, another provider is refused without `send_headers`: the error names them, but not their values. |
| `trust` | `trusted` (bool) | after `trust_required` | Records the decision in `$BAREHAND_HOME/config.json` and goes on, in an untrusted folder without its instructions. |
| `state` | | between turns | Returns `items`, `meta`, and `config`. |
| `shutdown` | | always | During a turn cancels it and exits `143`; otherwise saves the session as `idle` and exits `0`. |

A queued message goes out with the next model call of the running turn. If there is none, a turn that ended with a reply is followed by another turn before `idle`. When the turn ends in any other way, the queued messages are saved in the transcript and the next turn sees them, except that messages sent after the last `cancel` are answered in a turn of their own. If saving fails, for example because `transcript.json` holds an edit that cannot be read, an `error` event says so before `idle`, and it is tried again when the process ends.

`state` has no credentials from the configuration: `meta.provider_settings` (the settings of a session whose provider was switched) is left out, header values, `shell_environment_policy.set`, and strings and numbers in `request_extra` below keys such as `authorization` or `api_key` are redacted, URLs there and in `api_base` show only their scheme, host, and port, and the user-level keys (`hooks`, `mcp_servers`, `projects`) are left out. `items` is the history as it is, including whatever commands printed.

**End of the process.** `session_end` is last, and the session's lock is released before it is sent, so its reader can resume the session at once. The exit code says how the process ended, not how the last turn did:

| Cause | Session | Exit code |
|---|---|---|
| `shutdown` between turns | `idle` (an `error` or `stopped_*` status stays) | `0` |
| Disconnect: stdin EOF, a failed write to stdout, or a reader more than 16 MiB behind (a single event larger than that, such as a `state` response, does not count, but some output has to be read every 10 seconds while it waits) | A running turn finishes first, queued messages included; then as above | `0` |
| `shutdown` during a turn, `SIGTERM` at any time | `interrupted`, with `log/result.md` | `143` |
| Startup failure, `SessionBusy` included | unchanged | `1` |
| Queued messages could not be saved at the end, by any of the causes above | without these messages | `1`, with an `error` event and `session_end.status` `error` |

`SIGINT` cancels a running turn and does nothing between turns. A second signal during the same turn ends the process at once with `128 + signal`. A turn that goes on after a disconnect keeps its usual limits only: during a network outage it retries until the network is back, unless `retry_budget_s` is set or `unbounded_connection_retries` is off, and holds the lock until then. Send `SIGTERM` to stop it. At the end the process waits for unread output until nothing was read for 10 seconds.

Process exit codes in headless mode:

| `SessionStatus` | Exit code |
|---|---|
| `done` | `0` |
| `stopped_max_turns`, `stopped_max_cost`, `stopped_refusal`, `stopped_incomplete`, `context_full` | `2` (cleanly bounded or refused stop, distinct from `0` so CI scripts do not confuse non-completion with success) |
| `error`, `stopped_usage_limit`, `SessionBusy`, invalid CLI or config | `1` |
| `interrupted` (`SIGINT` or `SIGTERM`) | `130` (`SIGINT`) or `143` (`SIGTERM`) after cancelling, running `interrupted()`, setting `status = "interrupted"`, and saving `transcript.json`, `meta.json`, and `log/result.md` |

#### Headless delegation

What a program or agent that calls `barehand -p` (or `--session <dir>`) can rely on. Bugs that break these rules, or make them surprising, are linked where they apply.

```sh
printf '%s' "$task" | barehand -p - --max-cost 1 --max-turns 50 >reply.txt 2>status.txt
```

**Prompts and stdin.** A headless run never asks anything and reads stdin only for `-p -`, so an open stdin does not block it. Without `-p`, `--session`, or `--rpc`, `barehand` starts the interactive mode, which reads stdin until EOF.

- *Folder trust* is not asked for. A new `-p` session in a folder without a decision, or with a declined one, runs without the folder's `AGENTS.md`, `CLAUDE.md`, and project skills, and does not say so ([#128](https://github.com/fotoetienne/barehand/issues/128)). Nothing is recorded. To load them, trust the folder first, in an interactive run or as `{"projects": {"/abs/path": true}}` in `$BAREHAND_HOME/config.json`. The first message fixes the choice: trusting the folder later does not change an existing session. A container run that takes its first message from `task.md` never loads them. Commands are never confirmed, trusted folder or not.
- `-p -` reads until EOF, so close the pipe. The text must be UTF-8 and is kept verbatim. `barehand` sets no size limit; the model's context does (`context_full`, exit `2`). An empty or blank prompt exits `1` and creates no session. Prefer it to `-p "<text>"` for generated tasks: it avoids the operating system's argument limits. `-p` takes a text that starts with `-`, such as `- fix the bug`, but not one that is exactly one of barehand's own flags (also as `--flag=value`) or `--`: `barehand -p --json` is a forgotten prompt and exits `1` with an error message. Send such a text on stdin. Short flags that are combined or have a value attached (`-p -cH`, `-p -Hfoo`) are not recognized and are taken as the prompt.

**Output.**

| | stdout | stderr |
|---|---|---|
| `-p`, status `done` | The final reply plus one newline, nothing else | `barehand: session <dir>`, `barehand: done`, warnings |
| `-p`, any other status | Empty | The session line, `barehand: <status>`, `barehand: <reason>` |
| `-p`, startup failure | Empty | `barehand: <reason>`, no session line |
| `--json` | Only JSON lines, normally ending with `session_end` | As above |
| Arguments the parser rejects, also with `--json` | Empty | Usage message |

With `--json`, a stream without a final `session_end` is incomplete, even if the exit code is `0`: once more than 16 MiB of events wait for a slow reader, the rest are dropped with a warning on stderr, and the run goes on. The final state is in the session's `.state/meta.json` and `log/result.md`.

Text and tool output from before the final reply appear only with `--json` and in the session's `log/`. Check the exit code before using stdout, and keep reading both streams until the process ends. A closed stream can currently end the run with a panic and exit code `101` ([#126](https://github.com/fotoetienne/barehand/issues/126)):

- *stderr*, with or without `--json`: at the next line written there. If it was closed from the start, that is the session line, before the first model call. If it was closed later, it can be the final status line, after the work is finished and saved.
- *stdout*, without `--json`: only when a `done` run prints its reply, after the session was saved. Other statuses print nothing there and keep their exit code.

So `101` does not mean that nothing ran: look at the session's status before you retry, because a retry may repeat finished work.

**Exit codes.** The table above maps every `SessionStatus`. By cause:

| Cause | Exit code | Status |
|---|---|---|
| The model gave its final reply | `0` | `done` |
| `--max-turns` or `--max-cost` reached, context full, refusal, or a reply cut off 5 times | `2` | `stopped_max_turns`, `stopped_max_cost`, `context_full`, `stopped_refusal`, `stopped_incomplete` |
| HTTP 401, or another provider error left after retries | `1` | `error` |
| Quota exhausted | `1` | `stopped_usage_limit` |
| `--max-cost` when the session's cost is unknown: a response had neither a cost reported by the provider nor usage that can be priced | `1`, after that response | `error` |
| Bad arguments or configuration, missing API key, blank prompt, unknown session, session in use | `1` | None recorded |
| `SIGINT` or `SIGTERM` during the run | `130`, `143` | `interrupted` |
| `SIGINT` or `SIGTERM` after the run, while the final output is written | `130`, `143` | The final status, such as `done` |
| `SIGINT` or `SIGTERM` during startup (before `session_start`, or up to just after the session line), for example while `-p -` waits for input | Killed by the signal (a shell also shows `130` or `143`) | None recorded, or `idle` |
| `SIGHUP` at any time | Killed by the signal; a running command goes on ([#130](https://github.com/fotoetienne/barehand/issues/130)) | Whatever was saved last: `running` during the run, the final status after it |

So `130` or `143` alone does not mean that the task was cut short; the saved status tells. Exit `0` means that the model stopped calling tools, not that the task succeeded.

**Limits.** Without flags or configuration, a headless run stops after 1000 turns and has no cost limit. `--max-turns` counts the model turns of this run. `--max-cost` counts the whole session, earlier runs, a fork's parent, and the sessions it continues included, and is checked before each turn: a run can overshoot it by one turn, and a final reply that crosses it still exits `0`. It limits the *recorded* cost and is not a hard spending ceiling: a request that failed or was cancelled midway may be billed without being counted (`usage.complete` is then `false`). A session created by `-p` saves both, and they apply when it is resumed; flags given on resume hold for that run only. So continuing after `stopped_max_cost` takes a higher `--max-cost` each time. An unknown cost is permanent for the session and its forks, also when it came from a run without a cap: every later run with a cap, given or saved, exits `1` before any model call, and neither a higher `--max-cost` nor adding a price helps. Start a new session instead. A `--session <dir>` container does not save them: pass them on every run, or put `max_turns` and `max_cost_usd` in its `config.json`.

There is no overall time limit. While the network is down, or when the API host name does not resolve, a run retries forever and, without `--json`, silently ([#129](https://github.com/fotoetienne/barehand/issues/129)). Set `retry_budget_s`, or `unbounded_connection_retries: false`, in `$BAREHAND_HOME/config.json` before the session is created (an existing session keeps the values in its own `config.json`), or end the run with `SIGTERM` after a time of your choice.

**Concurrency.** The lock is per session, not per directory:

- Each plain `-p` run creates its own session, so runs in the same directory go in parallel. Nothing coordinates their file changes; give them separate worktrees if they write.
- Opening a session that is in use (`--resume`, `-c`, or the same `--session <dir>`) is rejected at once with exit `1` and `session is currently locked by another barehand process`. It does not wait, and the session does not change.
- `--resume <id> --fork` works while the session is in use, and copies its last saved state. A turn is saved after its commands have finished, so the copy lacks the calls that are running and does not say so. Their effects on the files may already be there, and the fork's model may repeat the work. Wait for the original run to end, or describe the running work in the prompt.
- `-c` opens the session with the same `workdir` whose state was *saved* last, whether headless or interactive. After parallel runs that is usually the one that finished last, and while one is still running it may be that one, which is then rejected. The `workdir` it looks for is the current directory, unless `$BAREHAND_HOME/config.json` sets `workdir`: then it is that one, wherever `-c` is called. Use the id instead.

**Finding the session again.** The session line on stderr, `barehand: session <dir>`, is written before the first model call. For a session under `$BAREHAND_HOME/sessions`, the last component of `<dir>` is the id. With `--json`, take `session_id` from `session_start` or `session_end` (there it is `null` if startup failed).

```sh
id=$(sed -n 's|^barehand: session .*/||p' status.txt)
barehand --resume "$id" -p "Now add a test."         # same session
barehand --resume "$id" --fork -p "Try another way." # copy, original unchanged
```

Resuming works from any directory; commands run in the `workdir` saved when the session was created: the one in `$BAREHAND_HOME/config.json` if set, otherwise the directory the first run was started in. A relative `workdir` in a configuration file is saved as it is and resolved against the current directory of each run, also on resume, so use absolute paths. A `--session <dir>` container is not listed under `$BAREHAND_HOME/sessions`, so `--resume` and `-c` do not find it, not even by the `session_id` in its events. Continue it with `--session <dir> -p "<prompt>"`. Its commands run in the `workdir` of its own `config.json`, else in that of `$BAREHAND_HOME/config.json`, else in the current directory of each run.

### Cold sessions

A prompt to a session whose cache state is `Cold` makes the provider write the whole context again. Above a limit, barehand continues in a fresh session that reads the old one with `bash` instead. The reasons are in [cache-awareness.md](cache-awareness.md) ("Decision 2").

- **When.** The context is larger than `resume_fresh_tokens`, or than `resume_fresh_tokens_with_savepoint` if a reply of the session is a savepoint (its first line is `<!-- savepoint -->`). It is checked for each prompt in interactive mode, whether the session was left open or opened with `-c`, `--resume`, or `/resume`. Nothing happens on `Warm` and `Unknown`. Switching the model with `/model` also makes the cache `Cold`.
- **Never switched** is a session that has reached `max_cost_usd`, which stays stopped, one with `no_tools`, whose model could not read the old session, and a fork at its first prompt, which was asked for with its whole history.
- **The fresh session** has the configuration of the current run, flags included (except that its `config.json` keeps the old session's `max_turns` and `max_cost_usd`, so limits given for one run stay limits of that run), and the old session's `prompt.md`, edits made by hand included, with the transcript path changed. Its first message holds the `<context>` block with a `<prior_session>` section (paths of the old transcript, journal, and call trace, and the latest savepoint) and the user's prompt. The section is also saved as `.state/prior_session.txt`. `prior_cost_usd` in its `meta.json` is what the old session and the ones before it have cost.
- **Links.** `session.json` has the directory name of the old session as `resumed_from`, and that of the fresh one as `continued_in`. `-c` goes on to the end of the chain. So do `--resume <prefix>` and `/resume <prefix>`, with a notice, except where cold sessions are always resent (`--full`, and by default `-p` and `--rpc`). `/resume` without a prefix shows the link. If the link cannot be saved, the fresh session is removed and the prompt is refused.
- **Budget.** One session of a chain holds its total cost, and the links lead to it from every other. When one of the others is used again (a new prompt, or a run without one such as `--session <dir>`), it first takes over the total, loses its `continued_in`, and the previous holder gets a `counted_in` link to it. That needs the holder's lock, so the run is refused with exit `1` while the holder is open in another process. A fork is a copy with a budget of its own, as always.
- **`/reopen`** goes back to the old session, adds the cost of the fresh one to its `prior_cost_usd`, and sends it everything the user sent to the fresh one. It exists in the terminal only (not in `--rpc`), and works in the process that made the switch, until the fresh session has run a tool call. After that, `barehand --resume <old id> --full` still opens the old session. Interrupt a running turn with `Ctrl-C` first. The old session is then resent in full until a call is accepted.
- **Flags.** `--fresh` (with `-c` or `--resume`) continues in a fresh session for the first prompt, whatever the cache state and context size; later prompts follow the default. `--full` always resends. `--on-cold <reopen|fresh|fail>` (with `-p` or `--rpc`) sets what happens above the limit: `reopen` is the default there, and `fail` exits `1` without sending the prompt (with `--rpc`, `submit` fails), also for a session with `no_tools`. A session at its cost cap stops as usual, without a model call. The three exclude each other, and none can be combined with `--session`. `--fresh` and `--on-cold` cannot be combined with `--fork`, which always resends the whole history.

### Savepoints before the expiry

With `auto_savepoint` on, barehand asks the model for a savepoint while the cache of an idle session is still warm, which makes a later fresh session cheaper and more accurate. It is off by default, because it is a paid model call that the user did not type. The reasons are in [cache-awareness.md](cache-awareness.md) ("Decision 1").

- **When.** Only in interactive mode (also when its input is a pipe that stays open), never in headless runs or with `--rpc`. `savepoint_lead` seconds before the cache expires, once per expiry, if all of these hold: the cache is `Warm` for at least 15 more seconds; the last turn ended with a reply or was interrupted; the session is below `max_cost_usd`; there was a turn since the last attempt (`turn > savepoint_attempt_turn`); a prompt after the expiry would continue in a fresh session (the context is over `resume_fresh_tokens_with_savepoint`, the expiry is known, the session has tools, and neither `--full` nor `/reopen` asks for the whole history); no pending edit, recovery, or model switch has changed the start of the next request; and no message is queued. With a lead longer than the cache lives, the check runs right after each turn.
- **The request** is that of a normal turn plus one `[harness]` user message, so it reads the cache. It is sent once: no retry after a failure, an empty reply, or one that was cut off. A tool call in the reply is never run. `savepoint_attempt_turn` is saved before it is sent.
- **The reply.** A savepoint, or the answer that there is nothing to save, joins the transcript together with the request, in one save. Anything else is discarded together with the request. The cost counts towards `cost_usd` and `max_cost_usd` either way.
- **Meanwhile** the user can type. A message entered during the call goes out after it, and a draft stays as it is. `Ctrl-C`, `Ctrl-D`, and `SIGTERM` cancel the call. What came of it is printed after the next input.

For a session over its limit for fresh sessions, the prompt editor shows the state of the cache at the right end of the line, such as `cache warm 12 min | context 310k`, whatever `auto_savepoint` says.

`barehand transcript digest <session> [--from <idx>]` prints the user prompts, commands, replies, and tool errors of a session (the last two up to 2,000 characters each, cut in the middle), each after the index of its transcript item. `<session>` is a session directory or the start of an id. Harness messages, successful output, reasoning, and images are left out. It only reads `transcript.json`, so the session may be in use, and stores nothing. The `<prior_session>` section names it.

### Configuration schema (`config.json`)

Load defaults first and overlay keys from `config.json`. If `config.json` is invalid JSON during startup, keep the previous settings and queue a harness note explaining the parse error. Core v1 supports API keys via environment variables and `0600` `$BAREHAND_HOME/auth.json` (`auth`: `"api_key"` or `"none"`). The key is the one in the variable that `api_key_env` names, else the one stored under that name in `auth.json`, else the one stored for the provider (`barehand login anthropic` or `openai`). That last one is not used when both `api_key_env` and `api_base` are custom, since it would go to another host; OAuth and Google ADC cloud auth are deferred to Phase 7.

| Key | Default | Behavior |
|---|---|---|
| `provider` | `"openai-responses"` | Active wire format: `"openai-responses"`, `"anthropic"`, or `"openai-chat"`. In a session whose provider was switched, the one recorded in `meta.json` replaces it, so editing it there does not change the provider, and nothing reports that unless other settings are left over (see Cross-provider transcript conversion). |
| `model` | provider default | Logical model identifier sent to the API. |
| `api_base` | provider default | Base URL including version prefix where required. |
| `api_key_env` | provider default | Environment variable holding the API key. |
| `auth` | `"api_key"` | Credential mode in v1: `"api_key"` (env var or `auth.json`) or `"none"`. |
| `stream` | `true` | Stream responses via SSE. |
| `prompt_cache_key` | `true` | Send `cache_key` for provider-side prompt cache affinity. |
| `cache_ttl` | `"1h"` interactive, `"5m"` headless | Anthropic prompt-cache TTL (`"5m"` or `"1h"`). Use `"1h"` for headless workflows with long `bash` commands. A session keeps the value it was created with. |
| `resume_fresh_tokens` | `150000` | A session whose prompt cache has expired is continued in a fresh one if its context is larger than this, see [Cold sessions](#cold-sessions). |
| `resume_fresh_tokens_with_savepoint` | `100000` | The same limit for a session with a savepoint. |
| `auto_savepoint` | `false` | In interactive mode, ask the model for a savepoint before the prompt cache of a large idle session expires. A paid model call that nobody typed, see [Savepoints before the expiry](#savepoints-before-the-expiry). A session keeps the value it was created with. |
| `savepoint_lead` | `180` | How many seconds before the expiry `auto_savepoint` asks. |
| `cache_stride` | `20` | Message stride for Anthropic's pinned mid-history cache milestone (Slot 3). |
| `min_cache_tokens` | `null` | Optional override for Anthropic's minimum cacheable prefix size (defaults to per-model table). |
| `prompt_cache_retention` | `null` | Optional OpenAI prompt-cache retention (`"in_memory"` or `"24h"` when supported). |
| `prompt_cache_hint` | `false` (`true` interactive) | Append one descriptive sentence to `prompt.md` stating how prefix caching interacts with transcript edits. Off by default in headless runs for FreeHand parity. |
| `reasoning_effort` | `"high"` | Reasoning level mapped per provider (`"none"`, `"minimal"`, `"low"`, `"medium"`, `"high"`, `"xhigh"`, `"max"`). |
| `reasoning_summary` | `null` | Request reasoning summaries for UI display (`"auto"`, `"concise"`, `"detailed"`, or `null`). |
| `keep_reasoning_items` | `true` | Retain encrypted reasoning or signed thinking blocks in `transcript.json`. |
| `send_reasoning` | `null` | Override Chat Completions interleaved reasoning forwarding (`true`, `false`, or `null` for host-based default). |
| `parallel_tool_calls` | `true` | Allow multiple tool calls per assistant turn (executed sequentially in emitted order). |
| `no_tools` | `false` | Offer the model no tools, for classification or judging over untrusted input. Requests carry no tool definitions (the known tool keys in `request_extra` are dropped, with a CLI warning; this is a denylist, so do not enable server-side tools through other provider-specific keys), `prompt.md` uses a tool-free prompt, the `<context>` block omits `shell`, `<skills>`, and `<mcp_servers>` (removed from the request copy when the session was created with tools), tool blocks in an Anthropic history, provider-hosted ones included, are sent as text, and a response that still contains a tool call, provider-hosted ones included, ends the turn as `error` (exit `1`) with nothing appended or run. User-configured `post_turn` hooks still run. The setting sticks: opening a session with it saves `no_tools: true` in that session's `config.json`, because what the session read stays in its history. Only editing that file turns tools back on. `true` in the user-level `config.json` covers every session, whatever the session's own file says. |
| `max_output_tokens` | `null` | Per-call output token cap (`null` uses provider maximum, or a per-model default on Anthropic where `max_tokens` is required). |
| `service_tier` | `null` | Optional OpenAI `service_tier` request field (`"auto"`, `"default"`, `"flex"`, or `"priority"`). |
| `request_extra` | `{}` | Optional JSON object merged last into the outgoing provider request body (overriding generated fields). |
| `extra_headers` | `{}` | HTTP headers (name to string value) added to every provider request, replacing generated headers of the same name. Names match case-insensitively across layers: `ANTHROPIC_CUSTOM_HEADERS` (Anthropic only, newline-separated `Name: Value`), then user-level config, session config, and `--header`. Invalid names or values, `Content-Length`, and `Transfer-Encoding` are rejected before any request. Values may be credentials: barehand never logs or traces them, and a new session's `config.json` omits them, so pass `--header` again when resuming (`/fork` does copy headers set by hand in the parent's `config.json`). `bash` commands inherit `ANTHROPIC_CUSTOM_HEADERS`, like API key variables, unless `shell_environment_policy` is set. When a header replaces the API key, set `auth` to `"none"`. |
| `image_max_bytes` | provider default | Maximum byte size for `path` image blocks (defaults to 5 MB on Anthropic, 20 MB on OpenAI). |
| `workdir` | `"/app"` or cwd | Working directory for `bash` commands. |
| `bash_timeout_s` | `120` | Default per-command timeout in seconds when `timeout_s` is omitted. |
| `tool_output_max_chars` | `40000` | Middle-truncation limit for bash output inserted into `transcript.json`. |
| `status_line` | `true` | Append the one-line telemetry meter after every turn. |
| `max_turns` | `1000` (`null` interactive) | Loop iterations allowed per headless run or per interactive user submission. |
| `max_cost_usd` | `null` | Stop the loop once the accumulated cost of the session, and of the sessions it continues, meets or exceeds this cap. |
| `context_window` | `null` | Model window in tokens; displayed in the status line when known. |
| `pricing_per_token` | `{}` | Optional map of model ID (or `"*"` wildcard) to rate overrides (`input`, `cached_input`, `cache_write`, `cache_write_1h`, `output`, optional `long` tier and `long_above`). |
| `shell_environment_policy` | `null` | Subprocess env filter (`inherit`, `ignore_default_excludes`, `exclude`, `include_only`, `set`). |
| `hooks` | `{}` | User-level lifecycle hooks (`pre_bash`, `post_bash`, `post_turn`) with command and optional `timeout_s` (`1..=120`, default 15s). Never loaded from a repository. |
| `mcp_servers` | `{}` | User-level MCP server definitions (stdio or streamable HTTP) for Phase 7 CLI bridging. Never loaded from a repository. |
| `projects` | `{}` | User-level trusted folder registry (in `$BAREHAND_HOME/config.json`) gating repository `AGENTS.md`, `CLAUDE.md`, and project skills. |
| `prompt_history` | `true` | Keep the prompts typed on a terminal in `$BAREHAND_HOME/history`: one file for all projects, mode `0600`, the last 10,000 prompts. User-level only. |
| `compaction` | `{"enabled": false, ...}` | Optional rolling summarization; must default to `false`. |
| `progress_updates` | `false` (`true` interactive) | Optional silence-budget reminders for human observers. |
| `request_max_retries` | `4` | Pre-stream HTTP 5xx and transient network retries (clamped `0..100`). |
| `stream_max_retries` | `5` | Mid-stream drop, HTTP 408, HTTP 409, and rate-limit retries (clamped `0..100`). |
| `unbounded_connection_retries` | `true` | Keep waiting with capped backoff (5s to 60s) on network-down errors until cancelled. |
| `retry_budget_s` | `null` | Optional total cap on retry wait time per model call, excluding active request time. |
| `stream_idle_timeout_ms` | `300000` | Socket read timeout in milliseconds before treating a stream as stalled. |

## 3. Model-facing contract

Every token the model sees before it acts is strictly controlled and intentionally small (roughly 350 tokens for the base prompt and single tool schema).

### System prompt (`prompt.md`)

Keep the base prompt purely descriptive, around 170 to 200 words, with two runtime template substitutions filled in a single pass (substituting `{image_part}` before `{transcript_path}` so literal braces inside paths never re-expand): `{transcript_path}` (absolute path to `transcript.json`) and `{image_part}`. Fill `{image_part}` with these exact per-provider strings showing a complete user message wrapper so the model inserts valid message items and avoids dumping walls of base64 into `transcript.json` (and if a model still inserts a bare top-level `{"type": "image", "path": "..."}` item directly into `items`, wire materialization auto-wraps it into a `user` message):

- OpenAI Responses: ``{"role": "user", "content": [{"type": "image", "path": "<file>"}]} (or as a content part of a user message; relative paths resolve against workdir; native input_image parts are also accepted)``
- Anthropic Messages: ``{"role": "user", "content": [{"type": "image", "path": "<file>"}]} (or as a content part of a user message; relative paths resolve against workdir; native image blocks are also accepted)``
- OpenAI Chat Completions: ``{"role": "user", "content": [{"type": "image", "path": "<file>"}]} (or as a content part of a user message; relative paths resolve against workdir; native image_url parts are also accepted)``

Use this reference template for headless runs:

```text
You are a coding agent. You run inside a minimal framework: one loop that sends this conversation to you, executes the tools you call, and appends their results. Nothing else is decided for you. How you approach the task, how you use your context, and so on are all yours to manage. We do not restrict how you complete the task; your goal is to complete it as efficiently and accurately as possible, giving it your best effort.

Tool: bash.

Your editable context is stored in {transcript_path}. The framework writes it after every turn. You can edit it to remove, shorten or reorganize anything; if the file changes, your version is what gets sent next. Good context management should reduce overhead and remove irrelevant information from the context so you can stay more focused and do better work. To view an image, add it as {image_part} to {transcript_path}; you will see it on the next turn.

After each turn the framework appends one line with the turn number, the current context size, tokens and cost so far, and elapsed time. When the task is done, reply without calling a tool: that reply ends the task, so say what was produced and where.
```

For interactive sessions only, append one short sentence clarifying that a reply without a tool call ends the current turn and hands control back to the user. For interfaces that render local Markdown images, append a short note explaining that `![desc](path)` displays an image to the user whereas editing `transcript.json` lets the model inspect it. When `prompt_cache_hint` is enabled, append one purely factual sentence describing prefix-cache mechanics (with no behavioral rules):

```text
Prompt caching matches from the start of {transcript_path}: unchanged prefixes stay cached, while edits invalidate caching for everything after the earliest changed item.
```

Keep headless benchmark runs on the bare base prompt by default so `prompt_cache_hint` can be A/B tested cleanly against FreeHand.

With `no_tools`, use `src/prompt_no_tools.md` instead, with none of the notes above. Resuming a session under the other `no_tools` setting swaps a generated `prompt.md`; one the user wrote is left alone. `--append-system-prompt` text follows this prompt too, and a `--system-prompt` template is used without the notes, which come and go with the setting. With either flag recorded, only a `prompt.md` that still has the hash `prompt_sha` is swapped.

### Single tool specification (`bash`)

Expose exactly one function tool:

```json
{
  "type": "function",
  "name": "bash",
  "description": "Run a bash command (bash -lc) as <user> in the workdir from config.json. Returns combined stdout+stderr and the exit code; the process group is killed after timeout_s seconds (default from config.json). For a job that should keep running, start it detached and log to a file: nohup CMD > LOG 2>&1 &  then read LOG later.",
  "parameters": {
    "type": "object",
    "properties": {
      "command": { "type": "string" },
      "timeout_s": { "type": "integer", "description": "seconds before the command is killed" },
      "description": { "type": "string", "description": "Short active-voice plain-language description of what this command does for the UI." }
    },
    "required": ["command", "description"],
    "additionalProperties": false
  }
}
```

Interpolate `<user>` dynamically from the OS user running the process (`root` in most containers). Toggle `description` at runtime: include it in both `properties` and `required` for interactive sessions, and omit it from both `properties` and `required` in headless runs to save tokens. Preserve the exact property key order of `tools` on the wire (never re-sort `tools` keys alphabetically). If `bash` is absent from `PATH` in a minimal container, fall back to `sh -c` and update the tool's `description` string to say `sh -c` instead of `bash -lc` so the model knows which shell executes its commands.

### First-message context block

In headless container runs, prepend a minimal `<environment>` block naming `cwd` and the OS user to `task.md`.

In interactive or project sessions, prepend a `<context>` block once to the very first user message containing only the sections that exist:

- `<environment>`: `cwd`, OS name and architecture, user shell plus `(commands run in bash -lc)`, current ISO date, and git repository root if inside one. Always invoke git with `-c core.fsmonitor=false` so inspecting an untrusted directory never runs repository hooks or monitors. Compute this block once at session creation so the prefix never mutates on later turns.
- `<user_instructions path="...">`: Contents of `$BAREHAND_HOME/AGENTS.md` if present (truncated at 40,000 chars with a path pointer).
- `<project_instructions path="...">`: Loaded only if the folder is trusted. Walk from git root down to `cwd`, loading the first of `AGENTS.md` or `CLAUDE.md` found in each directory, outermost first.
- `<skills>`: Loaded only if skills exist (user skills from `~/.agents/skills/*/SKILL.md` and `$BAREHAND_HOME/skills/*/SKILL.md` always; project `.agents/skills/*/SKILL.md` and `.barehand/skills/*/SKILL.md` only if trusted, with project overriding user by skill name). Parse YAML frontmatter for `name`, `description`, and `disable-model-invocation`. List only skill name, one-line description, and file path so the model reads `SKILL.md` via `bash` only when relevant.
- `<mcp_servers>`: Loaded only if the user configured MCP servers in user-level `config.json` (never from a repository). List server names and the CLI invocation pattern (`barehand mcp tools <server>`, `barehand mcp tools <server> <tool>`, and `barehand mcp call <server> <tool> '<json>'`). Never register MCP tools directly in the model's `tools` array.

### Per-turn telemetry meter

After every turn (when `status_line` is true), append one harness note formatted as:

```text
[harness] turn {turn} | context {last_context_tokens:,}{" / " + context_window if known} tokens ({last_cached_pct}% cached{", " + last_cache_write_tokens + " write" if > 0}) | total in {input_tokens:,} (cached {cached_tokens:,}) out {output_tokens:,}{" | $" + cost_usd:.2f if cost_known} | {elapsed_min:.1f} min elapsed
```

Resolve per-call pricing from `pricing_per_token` in order (exact key match on trimmed model ID, case-insensitive match on trimmed model ID, exact match on `base_model(model)` with gateway/region prefixes and `:variant` suffixes stripped, case-insensitive match on `base_model(model)`, then wildcard `"*"`), falling back to the built-in or cached price table when no override matches. If the pricing entry defines a `long` tier and `input_tokens` exceeds its threshold (`long_above` is model-specific, e.g. `100_000` on Claude Haiku 5.5 and `272_000` on OpenAI GPT-5 built-in entries, while Claude 4.6+ Opus, Sonnet, Fable, and Mythos models have flat pricing across their 1M context window), bill the entire request at the `long` tier rates. When Anthropic returns `usage.cache_creation.ephemeral_5m_input_tokens` and `ephemeral_1h_input_tokens`, bill 5-minute and 1-hour writes separately from those exact counts (falling back to `cache_write_tokens` at the configured TTL rate only when that breakdown object is absent):

```text
plain_input = max(input_tokens - cached_tokens - cache_write_tokens, 0)
cost = plain_input * rate.input
     + cached_tokens * rate.cached_input
     + cache_write_5m_tokens * rate.cache_write       # defaults to 1.25x input (Anthropic) or input
     + cache_write_1h_tokens * rate.cache_write_1h    # defaults to 2.0x input
     + output_tokens * rate.output
```

Accumulate `meta.cost_usd` unrounded in `f64` and round only when formatting for display. If no price table entry exists and the API does not report `cost_usd`, set `cost_known = false` and omit the dollar segment from the status line rather than printing `$0.00`.

## 4. Editable transcript lifecycle and safety invariants

Treating `transcript.json` as live shared memory between the harness and the model introduces five failure modes: mid-turn overwrites, no-op reformatting, malformed JSON edits, API schema rejections, and image payload errors. Handle all five deterministically.

### Native-format storage

Write `transcript.json` as `{"items": [...]}` where every element is a raw `serde_json::Value` (with `serde_json`'s `preserve_order` feature enabled for human-readable disk layout) already in the active provider's native request schema (Responses `input` items, Anthropic `messages`, or Chat Completions `messages`). Do not invent an intermediate canonical Markdown or custom JSONL format on disk, because lossy round-trips break thinking-block cryptographic signatures and prefix byte-identity. Do not deserialize transcript items into rigid structs that drop unknown vendor fields.

### Change detection, mid-turn tail preservation, and anchor pruning

Maintain two invariants in memory after every `save_transcript()` call:

- `transcript_sha`: SHA-256 of the exact bytes written to `transcript.json`.
- `saved_len`: `self.items.len()` at the time `transcript.json` was written.

Check for edits (`load_transcript_if_edited(when)`) at three points: between interactive turns (`when = "between turns"`), at the top of each loop iteration (`when = "before the call"`), and immediately after running all tool calls in a turn (`when = "mid-turn"`).

```mermaid
sequenceDiagram
    participant Loop as Agent loop
    participant File as transcript.json
    participant Bash as bash tool

    Note over Loop,File: End of Turn N: save_transcript() writes items[0..saved_len]
    Loop->>Loop: Turn N+1 model call appends assistant + tool_call to memory
    Loop->>Bash: Execute bash command (model rewrites transcript.json)
    Bash->>File: Writes edited_items[0..M]
    Loop->>Loop: Append tool_result to memory (tail = items[saved_len..])
    Loop->>File: load_transcript_if_edited("mid-turn") detects SHA change
    Loop->>Loop: Keep tail in memory; prune cache_anchors > first_diff; items = edited_items + tail
    Loop->>File: Flush notes + status line, save_transcript() (keep last_good unchanged)
```

When `sha256(raw) != self.transcript_sha`, run these eight steps:

1. **Preserve the in-flight tail.** Slice `tail = self.items[self.saved_len..].to_vec()`. During a mid-turn edit, `tail` holds the current turn's assistant output and tool results, which were not yet on disk when the model edited `transcript.json`.
2. **Parse permissively.** Accept either `{"items": [...]}` or a bare JSON array `[...]`, validating that every element is a JSON object.
3. **Handle parse errors without looping.** If JSON decoding or validation fails, keep the previous in-memory `self.items`, update `self.transcript_sha = sha256(raw)` so the same broken file does not trigger repeated warnings, and queue a harness note: `[harness] transcript.json was edited but could not be loaded (<error>); the previous transcript is used.`
4. **Suppress formatting-only no-ops.** Compare parsed `edited_items` structurally against `self.items[..self.saved_len]`. If they are equal (for example, a script pretty-printed `transcript.json` with different indentation without changing content), update `self.transcript_sha = sha256(raw)` and return silently without bumping `transcript_edits`, setting `edited_pending`, or injecting a spurious note.
5. **Snapshot `cache_anchors` and prune stale entries.** Compute `first_changed_idx` (the first transcript-item index where `edited_items` differs from `self.items[..self.saved_len]`). If `!meta.transcript_edit_pending`, save a copy of `meta.cache_anchors` to `meta.prev_cache_anchors` (preserving the pre-edit snapshot across consecutive unconfirmed edits so rollback restores the last accepted anchors), then remove any entries in `meta.cache_anchors` strictly greater than `first_changed_idx`. Because `cache_anchors` stores transcript-item counts (not post-filtering wire counts), `first_changed_idx` and `cache_anchors` share the exact same coordinate space even when wire sanitization drops empty or unsigned-thinking messages.
6. **Snapshot new or changed `path` images into `.state/images/`.** Scan `edited_items` for any `{"type": "image", "path": p}` block where `block["snapshot"]["path"] != p` (covering new blocks, blocks whose `"snapshot"` field was removed, and blocks the model copied and edited to point at a new path). Validate `p` (no NUL bytes, regular file via `metadata.is_file()`, valid PNG, JPEG, GIF, or WEBP magic bytes, and size within the active provider's per-image cap such as 5 MB on Anthropic). On success, copy bytes atomically to `.state/images/<sha256>.<ext>` and attach `"snapshot": {"path": p, "sha256": "<64-hex>", "ext": "<ext>"}` onto the block. On failure, attach `"snapshot": {"path": p, "error": "<reason>"}` so wire serialization immediately emits `[harness] image not sent: <reason> (change path or remove the snapshot field to retry)` without re-reading disk on future turns (preventing a later-created file from appearing mid-history and busting the cache). Snapshots retry only when a subsequent edit changes `path` or removes `"snapshot"`.
7. **Adopt valid edits, accumulate the pending tail in memory, and save `meta.json` first.** Record the diff in the external call trace. When `meta.transcript_edit_pending` is already true (for example, a second edit before the next API call, or a queued user message submitted while an edit is pending), append any non-empty `tail` (or queued user message) to the existing in-memory pending tail instead of replacing it, so Stage 1 rollback never drops earlier side-effect outputs or user input. Otherwise the pending tail becomes `tail`, after the calls, results and note that a crash recovery added since the last accepted request (see "Crash recovery" below). The pending tail is never written to disk (see "Crash recovery" below). Set `self.items = edited_items + tail`, update `self.transcript_sha`, increment `meta.transcript_edits`, set `meta.transcript_edit_pending = true`, `meta.edit_grew_context = tokens_after_est > tokens_before` (falling back to `bytes_after > bytes_before` when no token estimate is available), and `meta.rollback_tried_with_tail = false`, persist `meta.json` before writing the updated `transcript.json` (so a crash between the two saves never leaves an adopted edit with `transcript_edit_pending == false`), and queue a harness note stating the old and new item counts (and noting how many current-turn items were appended after them if `tail` is non-empty).
8. **Crash-safe pending persistence and deferred `last_good` promotion.** Whenever `meta.transcript_edit_pending` is true, persist `meta.json` (recording `transcript_edit_pending = true`, `prev_cache_anchors`, `edit_grew_context`, and `rollback_tried_with_tail`) before writing the edited `transcript.json`, so a crash between the two atomic renames never leaves an unaccepted `transcript.json` paired with `transcript_edit_pending = false`. Have `save_transcript(good: bool)` copy `transcript.json` to `.state/transcript.last_good.json` only when `good && !meta.transcript_edit_pending`. Clear `meta.transcript_edit_pending = false`, `meta.edit_grew_context = false`, `meta.rollback_tried_with_tail = false`, `meta.prev_cache_anchors.clear()`, and drop the pending tail only after the next API call returns successfully.

### Side-effect-preserving rollback on API rejection

If `meta.transcript_edit_pending` is true and the model API rejects the request with a history error (or with a context overflow when `meta.edit_grew_context` is true), run a two-stage rollback:

- **Stage 1 (preserve the turn's side effects):** If `!meta.rollback_tried_with_tail` and the in-memory pending tail is non-empty, restore `last_good + pending_tail`, restore `meta.cache_anchors = meta.prev_cache_anchors`, set `meta.rollback_tried_with_tail = true` (keeping `meta.transcript_edit_pending = true` for one retry), append a harness note explaining the revert with the first 1,500 chars of the API error, save `transcript.json` and `meta.json`, and retry. Keeping `pending_tail` ensures the model does not lose sight of `bash` commands whose side effects already happened on disk during the turn that made the edit.
- **Stage 2 (fallback to bare `last_good`):** If `pending_tail` is empty (a between-turn edit with no recovered calls waiting for acceptance, or a process restart since the edit whose recovery merged no interrupted calls and added no note) or Stage 1 still triggers a history rejection, restore bare `.state/transcript.last_good.json`, restore `meta.cache_anchors = meta.prev_cache_anchors`, clear `meta.transcript_edit_pending`, `meta.edit_grew_context`, and `meta.rollback_tried_with_tail`, drop the pending tail, append the error note, save, and retry.

Classify an API error as a non-history configuration error (Step 1 of the recovery cascade) only when HTTP 400 does not reference `messages[N]`, `messages.N`, `input[N]`, or `input.N`, and either:

- The structured JSON `error.param` field equals one of `max_tokens`, `max_output_tokens`, `max_completion_tokens`, `model`, `reasoning.effort`, `reasoning_effort`, `output_config`, or `service_tier` (OpenAI returns exact parameter names in `error.param`, while history errors set `error.param` to `input[3].content` or `messages[3].content`).
- When `error.param` is absent (such as on Anthropic), the error message begins with a structured parameter prefix (`max_tokens:`, `model:`, `output_config:`, or `thinking:`) or matches an explicit parameter diagnostic (`invalid reasoning effort`, `model not found`, or `model: .* does not exist`). Never match a bare occurrence of the word `model` in free-form error text, so errors such as `"this model does not support image input"` still reach `strip_images` (Step 5) or rollback (Step 3).

Classify an API error as a transcript-edit rejection when it is not a non-history configuration error, and either:

- It is a context overflow and `meta.edit_grew_context` is true.
- It is any remaining HTTP 400 (not an overflow when `!meta.edit_grew_context`).
- It is HTTP 422 whose diagnostic names a content schema problem on `messages[i].content` or `input[i].content` (`missing field`, `invalid type`, `unknown variant`, or `unknown field`), or a `missing field` problem for `content` itself on `messages[i]` or `input[i]`. The problem must be reported for that path; one about another field in the same body does not count.
- It is an HTTP 200 stream failure with code or error `type` `validation_error` or `invalid_request_error`, or code `400` (OpenRouter puts the upstream HTTP status in `code`), whose message reports unpaired tool calls or missing function outputs.

### Crash recovery (Phase 2)

**The pending tail is memory-only.** `TranscriptStore` keeps the pending tail (the turn's output and queued input that Stage 1 restores after `last_good`) in process memory and never writes it to disk. A restart loses it, so a rejected edit after a restart rolls back to `last_good` plus only what that restart's own recovery added. `Agent::start` merges the interrupted calls of `inflight.json`, their synthetic results and the harness note into the transcript and the tail, also when no edit is pending. They stay in the tail until a request is accepted, since `last_good` lacks them until then: an edit made before that and rejected does not lose them in Stage 1. If a save of `start()` fails and the same agent calls it again, the tail is kept when `transcript.json` already holds exactly the store's items. Phase 4 reads and extends the tail only through `TranscriptStore` (`pending_tail`, `append_pending_tail`).

**Rules.** `TranscriptStore` keeps two rules, and `recover_on_start` decides from them alone. (1) `meta.json` describes `transcript.json` only when `meta.transcript_sha` matches it, as raw bytes or as the canonical serialization every save writes (so a whitespace-only reformat still matches); otherwise `rollback_tried_with_tail` and `cache_anchors` are untrusted. (2) `last_good` only ever holds a transcript the API accepted, and it is replaced by atomic rename.

**Write orders** (each step one atomic rename or a synced removal): clean save is `transcript.json` → `last_good` (when accepted) → `meta.json` → remove `inflight.json`. Pending save is `meta.json` (pending, blank SHA) → `transcript.json` → `meta.json` (new SHA) → remove `inflight.json`. Acceptance (`confirm_accepted`) clears the pending state and runs a clean save that promotes `last_good`; when an edit was pending it is `transcript.json` → `meta.json` (clean, blank SHA) → `last_good` → `meta.json` (new SHA), so `last_good` never changes while `meta.json` on disk is pending. If `transcript.json` no longer matches what the store last wrote or read (a detached job edited it while the request was in flight), acceptance skips the `transcript.json` step and `meta.json` records the accepted SHA. The edit is then pending against the new `last_good` on restart, and in process the next `load_transcript_if_edited` adopts it: the accepted items the file lacks follow it, and only later turn output joins the tail. A restart before that adoption loads only the edited file, so those accepted items are lost, as the tail is. A file that already holds exactly the accepted items is the store's own earlier write (a retry after a failed save), not an edit. Callers save only through `commit` and `confirm_accepted`. A provider switch is `switch_undo.json` (the original files and their metadata) → `prompt.md` → `transcript.json` → `last_good` → `meta.json` → remove `switch_undo.json`. It fails if `transcript.json` holds an edit that was not loaded when it begins, which leaves the edit in place, or one made before the converted transcript replaces the file, which sets the edit aside (see Startup recovery). The file is compared right before the rename, so only an edit in that instant can be lost.

**Startup recovery** (`recover_on_start`, the normative rule for Phase 4's `start()`; an unreadable `last_good` (no transcript in it, or no permission to read it) counts as a missing one, here and when a later edit is adopted): an unusable `transcript.json` (after a provider switch, one in the format of the old provider too, which is first saved as `.state/stale_edit.<hash>.json` and reported like a `switch_edit`) restores `last_good` (clean). A transcript `meta.json` describes is kept as is. Otherwise a transcript equal to `last_good` is clean, and anything else is a pending edit (first `prev_cache_anchors` kept, anchors pruned, Stage 1 marker cleared, `edit_grew_context` from its size against `last_good`). On the committed-`last_good` branch the cache anchors are cleared, because `meta.json` described another transcript. Recovery then snapshots path images and saves the result; it never writes `last_good` and leaves `inflight.json` in place. It returns the branch it took and the items `inflight.json` held. `recover_on_start` itself does not merge these items; `Agent::start` (Phase 4) then does. It merges the returned batch items that the transcript lacks into it (reasoning and messages included, in order), runs `repair_tool_pairs()` to close them, and, when at least one command is left to report, adds a harness note listing the commands of the interrupted batch that may or may not have run: those the transcript lacks or keeps without a result, and every call of the batch unless `transcript.json` is exactly what the last save wrote. The merged calls, their synthetic results and the note also go into the pending tail, where they stay until a request is accepted, also when no edit is pending. So when an edit is pending they form its new tail, and a rejected edit rolls back to `last_good` plus that tail (Stage 1), not straight to bare `last_good`. A batch that `last_good` ends with, results included, is left out: its turn was saved and only the cleanup is missing, so it is neither reported as lost nor merged back, even if an edit removed it, and a rollback restores it with its results. If an edit removed only results, the note says that these calls finished. Its next `commit` saves that note and only then removes `inflight.json`, so a second crash before the note is saved reports the calls again. Before any of this, a leftover `switch_undo.json` means that a provider switch did not finish: it is undone as soon as the session is opened. The metadata and `transcript.json` are always restored from the record. `last_good` and `prompt.md` are restored only if they hold what the switch wrote; any other content of them stays. A `transcript.json` that is neither the original nor the converted transcript, whatever its format and even if malformed, is first saved as `.state/switch_edit.<hash>.json`. So an edit of the original made around a failed switch is set aside too, not adopted. The edit is listed in `.state/switch_edits.unreported` until the report was delivered (for `--json`, written to stdout; in the text and interactive modes, printed on stderr), so a process that stops in between leaves the report to the next one. A fork does the same in its copy, and also gets the edits its parent has saved but not reported.

### Image viewing across all providers and edit classification

Because there is no separate image tool, the model inspects local screenshots or diagrams by adding an image block to `transcript.json` via a short script in `bash`.

- **Immutable content-addressed `path` image blocks across all three providers.** Support `{"type": "image", "path": "relative-or-abs.png"}` inside user messages (and inside Anthropic `tool_result.content`, auto-wrapping bare top-level image items on the wire) across OpenAI Responses, Anthropic Messages, and OpenAI Chat Completions. When first adopted (or whenever a copied block's `path` differs from `snapshot.path`, or `"snapshot"` was removed), copy valid image bytes to `.state/images/<sha256>.<ext>` (enforcing per-provider byte caps, such as 5 MB on Anthropic, and validating magic bytes and `metadata.is_file()`) and attach `"snapshot": {"path": p, "sha256": "<64-hex>", "ext": "<ext>"}` (or `{"path": p, "error": "<reason>"}` on validation failure so failed paths are never re-read on later turns). On every subsequent request, wire materialization reads `.state/images/<sha256>.<ext>` directly (falling back to validating `path` only if the snapshot file is missing from `.state/images/`), strips `"snapshot"` before sending, and re-checks the active provider's byte cap on send (since a mid-session provider switch can tighten the limit). Overwriting or deleting a reused filename such as `screen.png` never corrupts earlier turns or busts the prompt cache, and copying an image block to point at a new file always takes a fresh snapshot. Copy `.state/images/` on `/fork`. Continue accepting native provider image blocks (`input_image`, Anthropic `source`, Chat `image_url`) as well. Replace invalid, oversized, or missing references on the wire with `[harness] image not sent: <reason> (change path or remove the snapshot field to retry)` while preserving any `cache_control` key.
- **Magic-byte sniffing and dimension parsing.** Always sniff MIME types from leading magic bytes (`\x89PNG\r\n\x1a\n`, `\xff\xd8\xff`, `GIF87a` or `GIF89a`, and `RIFF....WEBP`), never from filename extensions. Parse pixel dimensions for PNG (`IHDR`), JPEG (`0xFFC0..=0xFFCF` excluding non-SOF markers `0xFFC4` DHT, `0xFFC8` JPG, and `0xFFCC` DAC), GIF (`LSD`), and WEBP (`VP8 `, `VP8L`, and `VP8X` headers).
- **Distinguishing views from edits.** For UI telemetry, compare flattened text and structure tokens before and after the edit. If only image payloads or path references changed (plus optional new user wrappers and at most 400 chars of added label text), tag the journal event as an image view rather than a general context edit.
- **Post-edit token estimation.** Estimate new context tokens by stripping image payloads before measuring JSON character length (base64 inflates bytes without matching token count), scaling the prior non-image token count by the character ratio, and adding a fixed estimate (`1500` tokens) per image.

## 5. Execution engine: the `bash` tool

Every action in the environment runs through `tool_bash(args, k)`.

### Argument validation

Before spawning a subprocess, validate two constraints:

- `args` is a JSON object and `args["command"]` is a string.
- If `args["timeout_s"]` is provided (not `null`), parse it as an integer number of seconds and verify `1 <= timeout_s <= 86400`. Default to `config.bash_timeout_s` (120).

On any validation error (including malformed JSON arguments from a truncated stream), do not crash the loop. Return a descriptive error string as the tool result so the model can self-correct on the next turn.

### Process execution and detached job support

Run each `bash` call through these six steps:

1. **Wait on snapshot gate (if attached).** If an interactive frontend is taking a background pre-turn filesystem snapshot, wait on `tools_gate` while selecting against the cancellation token so no command mutates files before the undo checkpoint finishes.
2. **Optional `pre_bash` hook.** If configured in user-level `config.json`, run each hook with `{event, session, cwd, command}` written to a seeked temporary file for `stdin`, plus temporary files for `stdout` and `stderr` (never pipes), bounded by per-hook `timeout_s` (default 15s, clamped `1..=120`) with process-group kill on timeout. Using files instead of pipes prevents both `BrokenPipe` and pipe-buffer deadlocks on large events (1 MB or more) when a hook exits without reading `stdin`, and prevents background processes started by hooks from hanging output capture. If a hook times out or exits non-zero, abort execution and return `bash: blocked by hook: <stderr-or-stdout>` (capped at 1,000 chars, preferring `stderr` over `stdout`).
3. **Prepare environment.** Apply `shell_environment_policy` to `std::env::vars()` (`inherit`: `"all"`, `"core"`, or `"none"`; optional `ignore_default_excludes: false` to drop case-insensitive `*KEY*`, `*SECRET*`, `*TOKEN*`, and `*CUSTOM_HEADERS*`; custom `exclude` globs; `include_only` globs; and explicit `set` overrides). Always set `BAREHAND_SESSION` to the session directory path after filtering.
4. **Spawn with file-backed output and drop guard.** Ensure `workdir` exists. Create `log/outputs/t{turn:03d}_c{k}.txt`, write the exact byte prefix `header = format!("$ {cmd}\n")`, flush, clone the file descriptor via `outfile.try_clone()`, and spawn `bash -lc` (falling back to `sh -c` if `bash` is not in `PATH`) with `tokio::process::Command` using its inherent Unix `.process_group(0)` method, `.stdin(Stdio::null())`, `.stdout(Stdio::from(out_fd))`, and `.stderr(Stdio::from(err_fd))`. Drop the parent's write file descriptors immediately after `spawn()` succeeds. Wrap the child PID in a `ProcessGroupGuard` whose `Drop` implementation verifies `pid > 1` (never signalling `killpg(0)` or `killpg(-1)`) and sends `SIGKILL` to `-(pid as i32)` if the future is dropped before disarming. Redirecting directly to a file instead of pipes ensures detached background jobs (`nohup server > log 2>&1 &`) do not hold open pipes that hang `wait()`.
5. **Cancellation and timeout.** Await `child.wait()` inside `tokio::select!` alongside `tokio::time::sleep(timeout)` and `cancel_token.cancelled()`. Disarm `ProcessGroupGuard` immediately once `child.wait()` resolves so a later drop can never kill a recycled PID. On timeout or cancellation, kill the entire process group via `SIGKILL` (guarding `pid > 1`), reap `child.wait().await` so no zombie processes remain, and disarm the guard. If cancelled, return `Err(Cancelled)` so partial output is never appended to the transcript.
6. **Optional `post_bash` and `post_turn` hooks.** Run `post_bash` with `{event, session, cwd, command, exit_code, killed, duration_s}` and `post_turn` (in Step 11) with `{event, session, cwd, turn, status, reply_chars, tool_calls, cost_usd, prior_cost_usd}`, using seeked temporary files and bounded `timeout_s`; never fail the turn if an observational hook errors or times out.

### Output reading and truncation

1. **Seek past header and apply body read cap.** Open a fresh read handle on `outfile`, query `file_len`, and seek directly to `header_len = header.len()` (never splitting on the first `\n`, since `cmd` may be multi-line, and never slicing a capped buffer with `header.len()` which would panic if `$ {cmd}\n` exceeded 2 MB). Compute `body_len = file_len.saturating_sub(header_len)`. If `body_len > 4_000_000`, read only the first 2,000,000 bytes starting at `header_len` and the last 2,000,000 bytes before EOF, recording `omitted_bytes = body_len - 4_000_000`. Decode with `String::from_utf8_lossy`.
2. **Middle truncation.** If `omitted_bytes > 0` or the decoded body exceeds `tool_output_max_chars` (default 40,000 characters, sliced on UTF-8 char boundaries), keep `head = limit / 2` and `tail = limit - head`, inserting `\n…[{removed} chars truncated{", " + omitted_bytes + " bytes skipped on read" if omitted_bytes > 0}; full output: {outfile}]…\n` so both skipped bytes and truncated characters are reported accurately.
3. **Status trailer.** Append `[killed after {timeout}s timeout]` if timed out, otherwise `[exit {rc}, {dur:.1f}s]`.

## 6. Core ReAct loop, stop conditions, and self-healing

`run_turn(interactive)` executes a single loop until the model finishes without calling a tool or hits a stop condition.

### Turn lifecycle

Record `start_turn = meta.turn` at entry so per-run `max_turns` budgets are enforced while session-wide turn numbers keep incrementing monotonically.

On each iteration, execute these eleven steps:

1. **Budget and cancellation checks.** If `meta.turn - start_turn >= max_turns`, return `("stopped_max_turns", ...)`. If `max_cost_usd` is set and `meta.prior_cost_usd + meta.cost_usd >= max_cost_usd`, return `("stopped_max_cost", ...)`. Check cancellation.
2. **Pre-call transcript sync.** Call `load_transcript_if_edited("before the call")`, call `flush_notes()`, and drain any user messages queued during an interactive turn (appending them as user messages with any attached images, and also appending them to the in-memory pending tail through `TranscriptStore::append_pending_tail` when `meta.transcript_edit_pending` is true so rollback never drops user messages).
3. **Increment turn and run optional pre-call gates.** Increment `meta.turn` once per outer turn (never on recovery or empty-reply retries). If opt-in compaction is enabled and `compacted_this_turn` is false, check the compaction threshold and summarize if exceeded (setting `compacted_this_turn = true` and re-checking `max_cost_usd` afterward). If opt-in progress updates are enabled and the silence budget expired, append the reminder note and save.
4. **Call the model inside a bounded inner recovery loop.** Record `sent_item_count = self.items.len()` before each attempt and wrap `call_model().await` in an inner loop (capped at 6 recovery iterations per turn so contradictory server errors can never spin forever; the cap is checked before a retrying step, which then neither changes the history nor reports a recovery). On `ModelError`, run the recovery cascade below; every cascade retry continues this inner loop rather than jumping back to Step 1 (preventing double-incremented `meta.turn`, premature `max_turns` exhaustion, and reset `compacted_this_turn`).
5. **Accept, account, and check cache health.** Before mutating `meta`, snapshot `(prev_call_ts, prev_context, prev_cached, prev_write) = (meta.last_call_ts, meta.last_context_tokens, meta.last_cached_tokens, meta.last_cache_write_tokens)` and capture `let was_mutated_turn = meta.transcript_edit_pending || take(meta.prefix_changed);` (covering transcript edits, rollbacks, `strip_images`, `strip_reasoning`, `repair_tool_pairs`, `/model` provider switches, and system prompt changes, also when they happened before this turn or before a restart). Then call `TranscriptStore::confirm_accepted(meta, meta_path)`, which clears `transcript_edit_pending`, `edit_grew_context`, `rollback_tried_with_tail` and `prev_cache_anchors`, drops the pending tail, and promotes `last_good` in crash-safe order (never clear these fields by hand). If a detached job edited `transcript.json` during the request, it leaves the file for the next `load_transcript_if_edited` (Step 10, or the checks before the saves in Steps 6 and 8) to adopt. Only after it returns, (on Anthropic) push `sent_item_count` (the item count of the request that was sent, recorded before Step 9 appends the response) into `meta.cache_anchors`. Update token, cache, latency (excluding retry sleep waits), and unrounded cost counters in `account(resp)` and write a `model_call` journal entry. Let `expected_prefix_tokens = prev_cached + prev_write` (catching Turn 2 misses when `prev_cached == 0` but Turn 1 wrote the cache), and define the provider TTL window (`cache_ttl == "1h"` -> `3600s`, `"5m"` -> `300s` on Anthropic; `prompt_cache_retention == "24h"` -> `86400s`, else `300s` on OpenAI; Claude behind OpenRouter follows `cache_ttl`, and a value in `request_extra` wins). Only when `!was_mutated_turn`, the provider and endpoint are those of the previous call, `prev_call_ts > 0.0`, elapsed time since `prev_call_ts` is within the TTL window, and `prev_context >= min_cache_tokens`, run the `unexpected_cache_miss` wire-diff diagnostic against `CallTrace` (comparing `model`, `system` or `instructions`, `tools`, Anthropic's `thinking`, `output_config` and `tool_choice`, and `messages[0..prev_len]`) if `meta.last_cached_tokens == 0` or `< expected_prefix_tokens / 2`.
6. **Safety classifier refusal check.** If the provider reported a refusal (`stop_reason == "refusal"`, `finish_reason == "content_filter"`, or a refusal content block), discard the entire response without appending anything or running any tool calls, call `load_transcript_if_edited("mid-turn")` and save state, and return `("stopped_refusal", ...)`. Never retry a refusal or route it to another model.
7. **Digest response.** Extract `(new_items, tool_calls, reply_text)` via `provider.digest(resp, keep_reasoning_items)`. Whenever `resp.status == "incomplete"`, tag only the unfinished or truncated `ToolCall`s (those whose streaming block did not finish cleanly or whose `arguments_json` is not valid JSON) with `invalid_reason = Some("response cut off before tool arguments completed")` uniformly across all three providers, while allowing earlier completed tool calls in the same response to run normally.
8. **Empty-reply retry (inner loop).** If `tool_calls.is_empty()`, `reply_text.trim().is_empty()`, and `resp.status != "incomplete"`, increment `empty_replies`. Call `load_transcript_if_edited("mid-turn")` and save, sleep 0.2s (cancellable), and retry inside the inner `call_model()` loop (without incrementing `meta.turn` or adding empty assistant turns) up to 2 times. On the 3rd consecutive empty reply, return `("error", ...)`. Otherwise reset `empty_replies = 0`.
9. **Checkpoint in-flight calls, append assistant output, and run tool calls.** Append `new_items` to `self.items`. If `resp.status == "incomplete"`, queue `[harness] the model response was cut off: <details>`. Before spawning any `bash` command, write `new_items` atomically to `.state/inflight.json` (leaving `transcript.json` untouched during `bash` so mid-turn edits never duplicate or orphan assistant tool calls while guaranteeing a crash mid-command leaves a durable record of started calls). Execute each tool call sequentially in emitted order: check `tc.invalid_reason` first (returning it immediately as an error tool output without spawning `bash`), then parse arguments, validate, run `tool_bash` (converting non-`Cancelled` errors into error tool outputs), and append `provider.tool_result(call_id, result)`.
10. **Mid-turn edit check, meter, and save.** Call `load_transcript_if_edited("mid-turn")`, call `flush_notes()`, append the status line if enabled, then call `TranscriptStore::commit(true, meta, meta_path)`, which owns the write order (`meta.json` first while an edit is pending, `last_good` promoted atomically only when clean) and removes `.state/inflight.json` after the save.
11. **Termination check and `post_turn` hook.** If `tool_calls.is_empty()` and `resp.status != "incomplete"`, reset `incomplete_continuations = 0`, run any configured observational `post_turn` hooks (with bounded `timeout_s`, never failing the turn), and return `("replied" if interactive else "done", reply_text)`. If `tool_calls.is_empty()` and `resp.status == "incomplete"`, increment `incomplete_continuations`: allow up to 4 continuations with the cutoff note so the model can finish cleanly, and on the 5th consecutive cutoff without a tool call or completed reply stop with `("stopped_incomplete", ...)` so interactive mode (`max_turns = null`) can never spin forever. Reset `incomplete_continuations = 0` whenever a response includes tool calls or completes normally.

### Error recovery cascade on `ModelError`

An edit adopted only after the rejected request was sent is unknown to the server. If the error is about the history (anything Steps 2 to 6 handle, not a configuration, quota, or other request-parameter error), send that edit as it is first (`send_new_edit`, counted against the cap of 6), whether or not `last_good` exists. Only an error for a request that held the edit may strip it, roll it back, or stop for an overflow.

Evaluate recoveries in this exact order before failing the turn:

1. **Non-history configuration errors.** If HTTP 400 does not mention `messages.N`, `messages[N]`, `input.N`, or `input[N]` and either matches a structured `error.param` top-level parameter (`max_tokens`, `max_output_tokens`, `max_completion_tokens`, `model`, `reasoning.effort`, `reasoning_effort`, `output_config`, or `service_tier`) or (when `error.param` is absent) matches a leading parameter prefix (`max_tokens:`, `model:`, `output_config:`, `thinking:`) or explicit effort or model-not-found diagnostic (never bare occurrences of the word `model` in free-form error text), return `("error", failure_text)` immediately without mutating history.
2. **Context overflow (preserving growth-edit rollback).** Check `is_context_overflow(exc)`:
   - If `meta.transcript_edit_pending && meta.edit_grew_context` and `transcript.last_good.json` exists, fall through to Step 3 so the edit that blew the context window is reverted rather than killing the run.
   - Otherwise, if compaction is enabled and has not yet run on this turn, run `compact_context(true)` and retry; if compaction is disabled or fails, return `("context_full", ...)`.
3. **Rejected transcript edit.** If `meta.transcript_edit_pending` is true, `exc.rejects_transcript_edit()` is true, and `transcript.last_good.json` exists, run the two-stage rollback (Stage 1: `last_good + pending_tail`; Stage 2: bare `last_good`), restore `meta.cache_anchors = meta.prev_cache_anchors`, mark `meta.prefix_changed = true`, append the error note, save, and retry. Keeping this step ahead of `strip_images` ensures a bad image inserted via a transcript edit reverts cleanly while a bad user-attached image (where `meta.transcript_edit_pending` is false) falls through to step 5 and is stripped in place.
4. **Unpaired tool calls.** If HTTP 400 (or a stream validation failure, as in Step 3) matches known unpaired tool call diagnostics and `repair_tool_pairs()` inserts at least one synthetic result, mark `meta.prefix_changed = true`, save, and retry.
5. **Rejected image data.** If HTTP 400 or 422 mentions `image`, `vision`, or `multimodal` (or a stream 200 matches image normalization or decoding errors) and `provider.strip_images(&mut items)` replaces at least one image part with a text placeholder, mark `meta.prefix_changed = true`, append a note explaining the strip, save, and retry.
6. **Rejected reasoning items.** If HTTP 400 mentions `reasoning`, `encrypted`, `thinking`, `signature`, or `thought` (and was not already caught as an effort parameter error in Step 1) and `provider.strip_reasoning(&mut items)` removes at least one item, mark `meta.prefix_changed = true`, append a note explaining the strip (common after switching models), save, and retry.
7. **Quota or usage limit.** Return `("stopped_usage_limit", ...)`.
8. **All other errors.** Return `("error", failure_text)`.

Steps 4 to 6 also run while `meta.transcript_edit_pending` is true, for what Step 3 does not take: `transcript.last_good.json` is missing or unreadable, or the error is not a transcript-edit rejection. They repair the history in place through `TranscriptStore::rewrite_items`, which applies the repair to the pending tail too, moves the saved boundary with the items, and prunes `cache_anchors` past the first changed item. The edit stays pending, and `last_good` and `prev_cache_anchors` do not change. Until the API accepts a request, a rollback strips images or reasoning again if Step 5 or 6 stripped them, since `last_good` may still hold them. Steps 4 to 6 never run for an error whose `error.param` names another request parameter, such as `tools[0]`. Every retrying step runs `repair_tool_pairs()` before it saves, because an edit made during the rejected request may have left a call open.

### Crash, signal, and interrupt hygiene

- **Startup resume.** On `start()`, if `.state/meta.json` exists, reload counters (including `cache_anchors`, `prev_cache_anchors`, and `cache_key`), then call `TranscriptStore::recover_on_start`, which classifies `transcript.json`, `meta.json`, and `transcript.last_good.json`, saves its result, and returns the interrupted batch's items, as described in §4 ("Crash recovery"). Unless `last_good` ends with the batch and its results, merge the returned batch items the transcript lacks (in their original order, reasoning and messages included) into the items and the in-memory pending tail. Then run `repair_tool_pairs()` to inject `[harness] this tool call has no result: the agent process stopped before it returned` for any tool call left open by a crash, which also answers the merged calls. Then append a harness note to the items and the tail: for an interrupted batch it names the commands left to report, if any (see §4; they may have run, and their results are lost); for a batch `last_good` ends with, it is added only if an edit removed some of its results, and says that those calls finished. All of this happens before any save, so when recovery adds a note, the first `commit` after recovery, which removes `.state/inflight.json`, always carries it. The tail keeps the merged items, their results and the note until a request is accepted, also when no edit is pending, so a rejected edit rolls back to `last_good` plus them (Stage 1) rather than to bare `last_good`. If a note was appended, anything was repaired, or `inflight.json` held any items, save the note and the repairs together with one `TranscriptStore::commit(false, meta, meta_path)`; that commit is what removes `inflight.json`.
- **Signals (`SIGINT` and `SIGTERM`) in headless and interactive modes.** Register Tokio signal handlers for both `SIGINT` and `SIGTERM`. On receipt, cancel `CancellationToken` and call `interrupted()` to close any unanswered tool calls via `provider.open_calls(&items)` with `[interrupted by the user before this finished]` and queue `[harness] the user interrupted your previous turn.`. In interactive mode, `SIGINT` (`Ctrl-C`) saves `transcript.json` and `meta.json` (status `"idle"`) and returns to the interactive prompt; `SIGTERM` in interactive mode, and both `SIGINT` and `SIGTERM` in headless mode, set `meta.status = SessionStatus::Interrupted` (`"interrupted"`), save `transcript.json` and `meta.json` (plus `log/result.md` with `# interrupted` in headless mode), and exit with `130` (`SIGINT`) or `143` (`SIGTERM`).
- **Unexpected failure.** In the top-level headless entrypoint, write diagnostics to `.state/last_error.txt`, increment `crashes`, call `save_transcript(false)` (so a crash never overwrites `transcript.last_good.json`), save `meta.json`, and exit 1.

## 7. Provider abstraction, prompt caching, and transport resilience

Keep provider differences behind a shared `Provider` contract dispatched statically via `pub enum AnyProvider { Responses(ResponsesProvider), Anthropic(AnthropicProvider), Chat(ChatProvider) }` (avoiding `dyn Provider` object-safety friction with `async fn` in Rust 1.89) so the core loop never branches on wire formats.

### Provider interface

Each provider adapter implements:

- `image_part(&self) -> &'static str`: Prompt phrase describing `{"type": "image", "path": "<file>"}` plus the provider's native image block name.
- `user(&self, parts: &[InputPart]) -> Value`: Build a native user message from normalized text and image parts.
- `note(&self, text: &str) -> Value` and `add_note(&self, items: &mut Vec<Value>, text: &str)`: Append a harness note or status line in a cache-stable role.
- `tool_result(&self, call_id: &str, output: &str) -> Value`: Build a native tool output item.
- `digest(&self, resp: &NormalizedResponse, keep_reasoning: bool) -> (Vec<Value>, Vec<ToolCall>, String)`: Extract native transcript items, tool calls, and reply text.
- `open_calls(&self, items: &[Value]) -> Vec<String>` and `pair_calls(&self, items: &mut Vec<Value>, error_text: &str) -> usize`: Detect and close dangling tool calls in native positions.
- `strip_images(&self, items: &mut Vec<Value>) -> usize` and `strip_reasoning(&self, items: &mut Vec<Value>) -> usize`: In-place recovery sanitizers returning the count removed.
- `send(&self, ctx: &mut SendContext<'_>) -> Result<NormalizedResponse, ProviderError>`: Execute one API call returning normalized `output`, `usage` (`input_tokens` inclusive of cached reads and cache writes, `cached_tokens`, `cache_write_tokens`, `cache_write_5m_tokens`, `cache_write_1h_tokens`, `output_tokens`, `reasoning_tokens`), `status`, `incomplete_details`, `refusal`, `stop_reason`, and `model`.

### Per-provider reasoning effort mapping

Map configured `reasoning_effort` per provider instead of forwarding arbitrary strings verbatim:

| Configured effort | OpenAI Responses | Anthropic Messages | OpenAI Chat Completions |
|---|---|---|---|
| `none` or `off` | `none` (or omit when unsupported) | `thinking: {"type": "disabled"}` | Host-specific off toggle (`thinking: disabled`, `enable_thinking: false`, or omit) |
| `minimal` | `minimal` | `low` | `minimal` or `low` per host |
| `low`, `medium`, or `high` | `low`, `medium`, or `high` | `low`, `medium`, or `high` | Host-specific field (`reasoning_effort`, `thinking`, or OpenRouter `reasoning.effort`) |
| `xhigh` | `xhigh` | `high` | Host-specific (`xhigh` or `high`) |
| `max` | `xhigh` (OpenAI does not accept `"max"`) | `max` | Host-specific (`max` or `high`) |

### Prompt caching deep dive and gotchas

Prompt caching is where editable-transcript harnesses quietly lose money if wire serialization, breakpoint placement, or edit patterns fight longest-common-prefix (LCP) cache physics.

#### History-rewrite economics and why FreeHand's benchmarks masked interactive gaps

Every major provider caches prefixes from token 0 up to the first changed token. Because of this, rewriting history is cheap for tail edits (such as appending and removing a screenshot or summarizing the most recent detour), cheap for bulk stage collapses (replacing 80K tokens with a 2K summary), and valuable when staying below a long-context pricing cliff (such as 100K on Claude Haiku 5.5 or 272K on OpenAI GPT-5, where crossing the threshold raises the rate on every token in the request). By contrast, small mid-prefix deletions (such as deleting 10K at `msg[2]` while keeping 60K in `msg[3..40]`) shift the kept suffix left and force a full cache write on all 60K tokens, taking dozens of subsequent turns to break even on Anthropic.

FreeHand's Harbor benchmarks hid most of its interactive caching gaps for four reasons: Harbor runs single-shot containers that never resume (hiding lost in-memory `request_ends`), headless `msg[0]` holds only a two-line `<environment>` tag without `AGENTS.md` or skills (so losing a `msg[0]` anchor costs almost nothing), automated runs have zero human think time between turns (so the 5-minute TTL rarely expires), and headless turns have no human follow-up user messages after a status line (so the Anthropic `system` to `user` role flip rarely fires). Meanwhile, FreeHand already patched the main benchmark-visible miss (OSWorld tail screenshot swaps) with `request_ends[-3:]`, and its 49% average cost savings from a 0.35K prompt and batched `bash` scripts swamped smaller cache misses.

In real interactive repositories (large `AGENTS.md` prefixes, session resumes, human pauses over 5 minutes, and multi-turn subtasks), these caching gotchas matter directly:

1. **Anthropic mid-conversation `system` role-flip bug (FreeHand gotcha).** FreeHand appends harness notes as `role: "system"` on newer Claude models when the previous message is `role: "user"`, and downgrades any `role: "system"` message to `role: "user"` on the wire if it is later followed by a `user` message. If a turn ends with a cached `role: "system"` status line and the next turn appends a user message or an image-view message after it, that earlier message mutates from `role: "system"` to `role: "user"` on the wire and busts the entire prefix cache from that point forward. Fix in `barehand`: always emit Anthropic harness notes and status lines as `role: "user"`, which Anthropic natively accepts consecutively and which is 100% cache-stable across user follow-ups and image views.
2. **Anthropic `request_ends` lost on session resume and stale after edits (FreeHand gotcha).** FreeHand keeps `self.request_ends` only in memory and never prunes indices after an edit earlier in the transcript. Fix in `barehand`: record `cache_anchors` as transcript-item counts in `.state/meta.json`, restore them in `start()`, snapshot them to `prev_cache_anchors` and prune entries strictly greater than `first_changed_idx` on edits (restoring `prev_cache_anchors` on rollback), and map the largest surviving anchor (`anchor - 1`) to its post-filtering wire index for Slot 4.
3. **Anthropic 4-slot breakpoint layout.** Anthropic writes cache entries only at breakpoints (with a 20-position lookback where consecutive `tool_use` or `tool_result` blocks count as one position). Allocate Anthropic's 4 breakpoints across four distinct roles:
   - Slot 1 (automatic top-level `cache_control`): caches the full conversation up to the final message on normal turns.
   - Slot 2 (sticky prefix anchor at `msg[0]`): placed once `system + tools + msg[0]` exceeds the model's per-model minimum cacheable size (512 tokens on Opus 5.5, Sonnet 5.5, Haiku 5.5, Opus 5, Fable, and Mythos; 1,024 on Sonnet 5, Opus 4.8, Sonnet 4.6, and Sonnet 4.5; 2,048 on Opus 4.7; 4,096 on Opus 4.6, Opus 4.5, and Haiku 4.5; overridable via `min_cache_tokens`). Keeps large `AGENTS.md` and task prefixes warm even after a full reset to summary.
   - Slot 3 (pinned stride milestone): placed at `M = (len - 2) - ((len - 2) % cache_stride)` when `M > 0` (default `cache_stride = 20` messages). Because `M` stays pinned at 20 for messages 22 through 41, then 40 for messages 42 through 61, it stays warm without churning and catches multi-turn collapses back to `>= M` (once `M` advances from 20 to 40, the entry at 20 expires after the configured TTL, so collapses back past the current milestone hit 20 only while still within TTL, such as under `cache_ttl: "1h"`).
   - Slot 4 (previous turn anchor): largest surviving entry `anchor` in `meta.cache_anchors` mapped from transcript index `anchor - 1` to its wire index (clamped to `<= wire_messages.len() - 2`), covering 1-turn tail edits such as screenshot swaps.
   Always recursively strip any pre-existing `cache_control` keys from `wire_messages` (including nested `tool_result.content`) on the wire clone before placing the 4 slots. That keeps the budget predictable (counting any `cache_control` keys in `system` and `tools` against the 4-slot limit) and prevents Anthropic HTTP 400 errors caused by a stale marker whose TTL conflicts with the configured `cache_ttl`. Skip explicit message breakpoints (Slots 2 through 4) whenever `wire_messages.len() < 2` so no slot ever targets `wire_messages.len() - 1` (already covered by top-level `cache_control`) or underflows on empty transcripts; when walking downward from a candidate index past uncacheable messages, use `checked_sub(1)` and drop the candidate cleanly if no cacheable message exists at or before it. On the wire clone, normalize string `content` on `user` and `assistant` messages to `[{"type": "text", "text": s}]` so edited string-content messages remain eligible for Slots 2 through 4, and check the entire message (not just its last block) for an existing `cache_control` before placing a breakpoint on it. If TTLs are ever mixed across slots, place 1-hour breakpoints earlier in the request than 5-minute breakpoints (Anthropic's required ordering).
4. **Anthropic 5-minute TTL expiry and exact write billing.** FreeHand hardcodes `{"type": "ephemeral"}` (5-minute TTL). Any `bash` command or interactive pause over 5 minutes expires the entire Anthropic prompt cache before the next turn. Fix in `barehand`: support `cache_ttl: "5m" | "1h"` (sending `{"type": "ephemeral", "ttl": "1h"}` when configured), bill 5m and 1h cache writes separately from `usage.cache_creation.ephemeral_5m_input_tokens` and `ephemeral_1h_input_tokens`, and support OpenAI's `prompt_cache_retention: "24h"` on Responses endpoints.
5. **Canonical wire key sorting for transcript items only (Rust-specific gotcha).** Standard Rust `HashMap` randomizes key order per process (`RandomState`), and a model script running `jq -S`, Python, or Go against `transcript.json` can reorder keys inside untouched earlier items and silently invalidate prefix caches byte-for-byte. Equally dangerous, strongly typed Rust structs silently drop unknown vendor fields (`extra_content.google.thought_signature` on Gemini, `reasoning_details` on OpenRouter, `encrypted_content` on OpenAI). Fix in `barehand`: store `items` as raw `Vec<serde_json::Value>` (using `preserve_order` for readable disk `transcript.json`), recursively canonicalize JSON object keys into sorted `BTreeMap` order on the cloned wire transcript items (`input` or `messages`) only, leave `tools` and `system` in their exact harness-defined key order (some models follow `tools[].parameters.properties` order when generating arguments), and ban `std::collections::HashMap` crate-wide via `clippy.toml`.
6. **Prefix immutability.** Never inject ticking clocks, turn counts, or mutable notes into `prompt.md`, `tools`, or `msg[0]`. Compute `<environment>` once at session creation. Keep every dynamic notice (`status_line`, progress reminders, edit confirmations) strictly append-only at the tail of `items`.
7. **No-op reformat edit noise (FreeHand gotcha).** FreeHand triggers an edit event, sets `edited_pending = true`, and injects a harness note whenever `transcript.json`'s raw byte SHA changes, even if a script only changed whitespace or indentation. Checking structural JSON equality after a SHA mismatch suppresses false edits and avoids unnecessary token churn.
8. **Per-turn cache visibility and factual prompt description.** FreeHand's status line reports only cumulative `total in X (cached Y)`, hiding a single turn's cache miss inside lifetime averages. Reporting last-turn cached percentage and cache-write tokens in the status line, combined with the optional 1-sentence `prompt_cache_hint` describing prefix-matching behavior, lets frontier models observe cache economics directly without adding prescriptive rules.
9. **Automatic unexpected-cache-miss prefix diffing.** Before calling `account(resp)` or clearing `meta.transcript_edit_pending`, snapshot `(prev_call_ts, prev_context, prev_cached, prev_write)` and capture `was_mutated_turn` (true if `meta.transcript_edit_pending`, any error recovery such as rollback, `strip_images`, `strip_reasoning`, or `repair_tool_pairs`, or a `/model` provider switch or a new system prompt since the last accepted call, which `meta.prefix_changed` remembers across turns and restarts). Define `expected_prefix_tokens = prev_cached + prev_write` (catching Turn 2 misses where `prev_cached == 0`) and the provider TTL window (`3600s` for Anthropic `"1h"`, also behind OpenRouter, `86400s` for OpenAI `"24h"`, `300s` otherwise; a value in `request_extra` wins). On any append-only turn (`!was_mutated_turn`) to the same provider and endpoint as the previous call, where `prev_call_ts > 0.0`, elapsed time is within the TTL window, and `prev_context` exceeded the model's minimum cache threshold, check whether `last_cached_tokens == 0` or dropped below `expected_prefix_tokens / 2`. Strip `cache_control` keys recursively from both the current and prior canonical wire bodies before diffing `(model, system/instructions, tools, messages[0..prev_len])` and Anthropic's `thinking`, `output_config` and `tool_choice` (a changed value drops the cached messages, for example after a resume with another effort), and log `unexpected_cache_miss` with either the first diverging item and byte offset or `wire_prefix_identical: true` (pointing to upstream eviction rather than harness serialization drift or a changed configuration).

### Provider-specific wire rules

1. **OpenAI Responses (`openai-responses`)**
   - Send `store: false`, `include: ["reasoning.encrypted_content"]`, and optional `prompt_cache_retention`.
   - On send, materialize any `{"type": "image", "path": "..."}` blocks to `{"type": "input_image", "image_url": "data:<mime>;base64,..."}`, strip `id` from `message`, `reasoning`, and `function_call` items (pooled connections reject item IDs minted on another connection when `store: false`), drop any `reasoning` item lacking `encrypted_content`, and canonicalize object keys inside `input` items.
   - Append harness notes with `role: "developer"`.
   - For cache affinity, send both `prompt_cache_key: meta.cache_key` in the body and `session_id: UUID(meta.cache_key)` as an HTTP header.
   - Pair missing tool outputs immediately after the contiguous run of `function_call` and `function_call_output` items.

2. **Anthropic Messages (`anthropic`)**
   - Send `x-api-key` (never `Authorization: Bearer` for API keys, because Anthropic-compatible endpoints require `x-api-key`), `anthropic-version: 2023-06-01`, and explicit `User-Agent: barehand/<version>` over direct HTTP + SSE. Always send an explicit integer `max_tokens` (Anthropic rejects omitted `max_tokens` with HTTP 400): use `config.max_output_tokens` when set, otherwise a per-model `default_max_output_tokens(model, stream)` table (for example 64,000 when streaming on 4.5+/5.x models, capped lower when non-streaming to avoid Anthropic's long-request timeout rule). Do not send `anthropic-beta` block-binding headers so signed thinking blocks remain verifiable across transcript edits.
   - Select thinking schema by model family: on Claude 4.6+ and 5.x models, send adaptive thinking (`thinking: {"type": "adaptive"}`, `output_config: {"effort": effort}`, supporting `xhigh` where accepted, or `{"type": "disabled"}` when effort is `"none"` or `"off"`); on older Claude 3.7 and 4.5 models (which reject `type: "adaptive"`), map effort to legacy `thinking: {"type": "enabled", "budget_tokens": ...}` (ensuring `budget_tokens < max_tokens`). Preserve `thinking` and `redacted_thinking` blocks with their signatures in `transcript.json`.
   - On send, normalize string `content` on `user` and `assistant` messages to `[{"type": "text", "text": s}]`, materialize `{"type": "image", "path": "..."}` blocks (auto-wrapping bare top-level image items), drop `thinking` blocks lacking `signature`, `redacted_thinking` lacking `data`, empty `text` blocks, and messages left with empty content, and canonicalize object keys inside `messages`.
   - Append harness notes and status lines as `role: "user"` (Anthropic natively accepts consecutive `role: "user"` messages).
   - Strip any pre-existing `cache_control` keys from `wire_messages` first, then apply the 4-slot cache breakpoints (top-level automatic, sticky `msg[0]`, pinned stride milestone, and surviving previous-turn anchor) on the cloned wire copy only; never write `cache_control` back into `transcript.json`.
   - Pair missing tool outputs right after the `assistant` message with dangling `tool_use` blocks: if the immediately following message is already a `role: "user"` message containing `tool_result` blocks for that turn (partial completion before a crash or edit), append the missing synthetic `tool_result` blocks (`is_error: true`) into that existing `role: "user"` message so all `tool_result` blocks for the turn stay in the single immediately following `user` message; otherwise insert a new `role: "user"` message containing the missing `tool_result` blocks right after the `assistant` message. Map `stop_reason == "max_tokens"` to `ResponseStatus::Incomplete` and mark only unfinished or truncated `tool_use` blocks (those missing `content_block_stop` or valid JSON object input) invalid so completed earlier tool calls still run. Map `stop_reason == "refusal"` to `refusal: Some(...)` with `ResponseStatus::Completed` (never `Incomplete`), because Step 6 handles refusals before `digest()` runs.

3. **OpenAI Chat Completions (`openai-chat`)**
   - Prepend `{"role": "system", "content": prompt}` on send (`transcript.json` holds only non-system messages). Append harness notes with `role: "user"`.
   - On send, materialize `{"type": "image", "path": "..."}` blocks to `image_url` data URLs, normalize malformed image wrappers, drop empty assistant messages (no `content`, no `tool_calls`, and no sent reasoning), coerce `content: null` on assistant messages to `""`, flatten any non-string `role: "tool"` `content` (such as content-part arrays written by the model) to a plain string without mutating `transcript.json`, and canonicalize object keys inside `messages`.
   - Send `stream_options: {"include_usage": true}` when streaming. If an endpoint returns HTTP 400 mentioning `stream_options`, disable it for the session and retry once.
   - Send `prompt_cache_key: meta.cache_key` when configured on OpenAI-compatible hosts that accept it (and `x-session-id` on OpenRouter).
   - Preserve vendor-specific reasoning fields (`reasoning_content`, `reasoning`, and `reasoning_details`) and extra tool-call fields (such as Gemini `extra_content.google.thought_signature`) across tool-call turns for endpoints that expect interleaved reasoning, and strip them for generic servers that reject unknown assistant fields.
   - Map `reasoning_effort` to the target host and model's expected schema (`reasoning_effort`, `thinking`, `enable_thinking`, or OpenRouter's `reasoning.effort`), letting `request_extra` override any generated field.
   - On Mistral endpoints, deterministically remap tool call IDs to 9 alphanumeric characters and insert a short assistant bridge message if a `user` message immediately follows a `tool` message.
   - On OpenRouter Anthropic routes, mark `cache_control: {"type": "ephemeral"}` on message 0 and the final message.
   - Pair missing tool outputs immediately after their `assistant` message as `role: "tool"` messages.

### Cross-provider transcript conversion

To support switching models across APIs mid-session, convert `transcript.json` through a hub-and-spoke translator using the Responses item schema as the hub:

- Drop non-transferable encrypted reasoning and thinking blocks.
- Map Responses `role: "developer"` items to `role: "user"` on Anthropic and Chat Completions.
- Remap tool call IDs through a deterministic bijection map (so two distinct IDs such as `call.1` and `call:1` never collide after character sanitization for Anthropic's `[A-Za-z0-9_-]` requirement).
- Convert image blocks cleanly across formats (keeping `{"type": "image", "path": "..."}` intact, with its `snapshot`, also as a bare item), and hoist any images embedded inside Anthropic `tool_result.content` into an immediately following `user` message when targeting Responses or Chat Completions (which accept string tool outputs only).
- Clear `cache_anchors`, `prev_cache_anchors`, `transcript_edit_pending`, `edit_grew_context`, and `rollback_tried_with_tail`, drop the in-memory pending tail, immediately overwrite `.state/transcript.last_good.json` with the converted transcript (so a later rollback never restores the old provider's schema), render `prompt.md` again so `{image_part}` reflects the new format, and queue a harness note telling the model its transcript format changed. A `prompt.md` that is not wholly generated (the user wrote or changed it, or text was appended to one the user wrote) is kept as it is, and the note then says how to view an image in the new format.
- Turn what has no counterpart in the new format, such as the web searches a provider ran itself (Anthropic `server_tool_use` and `*_tool_result` blocks, Responses `web_search_call` items), into text, without encrypted fields, and never between a tool call and its result. Refuse the switch, without changing anything, if the history holds content that only the old provider can look up or read: images and files known by an id, documents, audio, and encrypted compactions.
- Before converting, adopt an edit of `transcript.json` made since the last sync, so it is converted too. If the file was edited after `start` and cannot be parsed, refuse the switch with an error that names it and says why, and leave the files, the provider, and the history as they were.
- Record the new provider as `transcript_format` in `meta.json`, in the same save and covered by the same undo record, so a fork has the right one. An undone switch records the old provider, even if none was recorded before it, so that opening the session with a provider read meanwhile fails. `config.json` is not changed. `Config::load` uses the recorded provider in place of the configured one; after `Agent::switch` with the settings recorded for it (next item). After `Agent::switch_api`, which records none, the other settings (`model`, `api_base`, `api_key_env`, `request_extra`, `extra_headers`) still come from the configuration, so the new provider's key goes to a configured `api_base`, and configured `request_extra` fields and headers go to the new provider; while the configuration names another provider, a warning lists those of them that are set (`api_base` and `api_key_env` only when `auth` is not `"none"`). `Agent::warnings` returns it when `build` loaded the configuration. A fork's configuration is loaded from the copy, not from the parent, whose provider may be switched meanwhile. Opening the session with another provider (a caller's `Config` or provider object, `--provider`) fails instead of misreading the history or converting it unasked, which would drop its reasoning. Sessions that never switched record nothing and use the configured provider. So do sessions switched by a version that did not record it: open those with the right provider.
- `Agent::switch` (behind `/model` and the RPC command `model`) also changes the settings that belong to one provider: `model`, `api_base`, `api_key_env`, `auth`, `service_tier`, `max_output_tokens`, `context_window`, and `request_extra`. The new provider starts with those it had when the session last used it, otherwise with its defaults, and then with the address and key variable named in the command (`--no-key` for none). An address other than the provider's usual one needs `--api-key-env` or `--no-key`: its usual key is never sent to another address unasked; an address with a query or fragment is refused, since the endpoint path is appended to it, and so is one with a user or password, since the address is saved in `meta.json`. So a key never goes to an address that was set for another provider. `api_key_env` and `auth` stay when the old provider's address (also when set explicitly) is the new one's default. `resolve_api_key` does not fall back to the provider's stored key when both the key variable and the address are custom ones.
- The settings of both providers are recorded as `provider_settings` in `meta.json`, covered by the undo record. A fresh session that continues a switched one (`--fresh`, `--on-cold`, or a cold prompt after `/model`) is created with the configuration in use, so its `config.json` names the new provider and its settings, and it takes over `provider_settings` so that switching back restores the old provider's address, key variable, and confirmed headers. `Config::load` applies those of the recorded provider while `config.json` names another one; once it names the same one, `config.json` applies. Command-line flags still win at startup, with a warning that names a `--model` other than the recorded one, `-H` headers that were not confirmed, and an `--api-base` or `--api-key-env` that differs from the recorded one (also both together, which may be the old provider's gateway and its key), unless `--provider` is given too. But `/new`, `/resume`, and `/fork` in a running process apply `--provider`, `--model`, `--api-base`, `--api-key-env`, and `-H` only to sessions with the provider of the first one (`-H` also where the header was confirmed). For `/fork` that is the provider the open session uses, even if nothing recorded it and `config.json` names another.
- Custom headers (`extra_headers`) can hold a key, and barehand cannot tell which do. With any set, `Agent::switch` refuses another provider unless the caller confirms it (`--send-headers`, `send_headers`), or all of them, with their values, were confirmed for that provider before or were in use when the session left it. The error has their names, never their values. The confirmed headers are recorded by name, with a short salted fingerprint of the value (too short to find the value by guessing), so another value under the same name is not confirmed: reopening the session warns about it, and `/new`, `/resume`, and `/fork` do not pass it on as a flag. Leaving a provider does not confirm headers that were added since for it. `ANTHROPIC_CUSTOM_HEADERS` needs no confirmation: it is meant for Anthropic, and goes to whatever address that provider is given.
- Everything that can fail without touching the session comes first: the settings, the headers (`ANTHROPIC_CUSTOM_HEADERS` included), and the API key. The conversion then happens as one step that is undone if it fails.
- After a switch, an edit of `transcript.json` whose items are in another provider's format, from a program that read the file before the switch, is saved as `.state/stale_edit.<hash>.json`, reported, and replaced by the history of the session, which is saved at once (`inflight.json` stays), so later turns are not kept in memory only. A restart does the same before it restores `last_good`. A file that this store saved is not checked. Chat reasoning fields (`reasoning_content`, `reasoning`, `reasoning_details`) and Mistral's list-valued `thinking` parts count as Chat's. That includes `text` parts in a session that uses the Responses API, which rejects them. The parts that the Chat provider rewrites are accepted there.

### Transport, unified retry loop, and immediate cancellation

- **Single unified retry loop (no multiplicative nesting).** Run one retry loop in `src/providers/retry.rs` with independent per-class counters (`request_retries`, `stream_retries`, `connection_retries`, and `json_retries`) rather than nesting a request loop inside a stream loop, enforcing `retry_budget_s` across all retry classes and excluding retry sleep waits from `meta.model_latency_s`:
  1. Pre-stream HTTP 5xx (excluding `NON_RETRYABLE_CODES` and context overflow) and pre-stream transient network errors increment `request_retries` up to `request_max_retries` (default 4) with jittered exponential backoff (`0.2s * 2^n * uniform(0.9, 1.1)`), honoring `Retry-After`. Walk `reqwest::Error::source()` to inspect underlying `rustls::Error` (fail immediately on TLS cert errors) and `io::ErrorKind` (cap localhost `ConnectionRefused` on `127.x`, `localhost`, `::1`, or `0.0.0.0` at 3 attempts).
  2. Mid-stream drops (`StreamInterrupted`), retryable `StreamFailure`, HTTP 408, HTTP 409, HTTP 429 rate limits, and HTTP 5xx carrying `Retry-After` increment `stream_retries` up to `stream_max_retries` (default 5) with jittered exponential backoff (`min(0.5s * 2^n, 30s) * uniform(0.9, 1.1)`, overridden by `Retry-After` when larger). Fail fast if a server returns an excessive `Retry-After` (> 600s). Before retrying any mid-stream failure, emit `StreamEvent::Reset` to UI observers so partial streamed deltas are cleared rather than duplicated.
  3. Malformed JSON response bodies increment `json_retries` (at most 1 retry after a 0.2s delay).
  4. Network-down or DNS failures when `unbounded_connection_retries` is true increment `connection_retries` with backoff `min(5.0 * 2^min(n, 4), 60.0)` seconds until recovered, cancelled, or `retry_budget_s` is exceeded.
  5. Non-retryable fail-fast codes: never retry authentication, permission, invalid request, model not found, quota exhaustion, billing hard limit, context length exceeded, or content policy codes.
- **Immediate cancellation.** Await every HTTP connect, header read, and SSE chunk read inside `tokio::select!` with a `tokio_util::sync::CancellationToken`. Dropping the `reqwest` response future cancels the underlying TCP and TLS stream immediately.
- **Stream and non-stream completeness checks.** Use a dedicated ~60-line byte-line SSE parser over `reqwest::Response::bytes_stream()` (splitting raw bytes on `b'\n'` before UTF-8 decoding, stripping an optional leading BOM, using a read cursor instead of `Vec::drain`, and clearing `current_event.take()` unconditionally on every blank line so keepalives such as `event: ping\n\n` never leak onto the next unnamed frame). Never accept an SSE stream that closes before its terminal event (`response.completed` or `response.incomplete`, Anthropic `message_stop` with a non-empty `stop_reason`, or Chat `[DONE]` or `finish_reason`). For non-streamed HTTP 200 JSON responses (or servers that ignore `stream: true`), validate that the body is a JSON object with no `error` key and represents a finished reply (`Responses`: `status` is `"completed"` or `"incomplete"` and `output` is an array; `Anthropic`: `type == "message"`, `content` is an array, and `stop_reason` is non-empty; `Chat`: `choices[0].message` is an object and `finish_reason` is non-null). Classify JSON `error` bodies as `StreamFailure` and unfinished or non-object bodies as `StreamInterrupted` so partial outputs are retried and never committed to `transcript.json`.
- **Retry-After and credential hygiene.** Parse `Retry-After` HTTP headers as either numeric seconds or IMF-fixdate (RFC 9110) timestamps, and also honor `retry_after_ms` inside JSON SSE error payloads (failing fast when `Retry-After > 600s`). Never persist API keys into `config.json`, `transcript.json`, logs, or call traces.

## 8. Rust implementation blueprint

Structure `barehand` as a minimal 2-crate Cargo workspace (Rust edition 2024, MSRV 1.89 pinned in `rust-toolchain.toml`):

- **`crates/barehand-core`:** A zero-dependency (`std`-only) library holding pure, I/O-free logic (cost accounting, UTF-8 middle truncation, binary image header and dimension parsing, unified retry decisions, Anthropic 4-slot breakpoint selection including `transcript_to_wire` mapping, newtypes `TranscriptIdx`, `WireIdx`, `SessionId`, and `CacheKey`, and `EditState`) with `#![forbid(unsafe_code)]`, panic-free Clippy lints, and `#[cfg(kani)]` proof harnesses so `cargo kani -p barehand-core` and `cargo mutants -p barehand-core` compile in seconds without `tokio`, `reqwest`, or `ring`.
- **Root `barehand` crate:** Splits `lib.rs` (runtime library with a clean public embedding facade) from `main.rs` (CLI entrypoint), depends on `barehand-core`, and owns I/O, HTTP, SSE, `bash` execution, and frontends. Gate CLI-only modules (`main.rs`, `cli.rs`, `input.rs`, `output.rs`, `markdown.rs`) and CLI dependencies (`clap`, `reedline`, `pulldown-cmark`, `unicode-width`, and any future interactive terminal crates) behind a default-on `cli` Cargo feature so external Rust crates can embed `barehand` with `default-features = false` without pulling CLI dependencies. Commit `Cargo.lock` at bootstrap with pinned versions.

### Crate choices

- Async runtime and cancellation: `tokio` (`rt-multi-thread`, `macros`, `process`, `time`, `signal`, `fs`, `io-util`, `sync`, `net`) and `tokio-util` (default features only; `CancellationToken` does not require `rt`).
- HTTP, TLS, and SSE: `reqwest` (`0.12.15+`, verified to expose `"system-proxy"`) with `default-features = false` plus `["json", "stream", "charset", "system-proxy", "rustls-tls-manual-roots"]` (HTTP/1.1 is sufficient for single-stream API calls and keeps transport behavior simple). Pin `rustls` to the exact `0.23.x` major and minor version used by `reqwest` (verified via `cargo tree -p rustls` showing a single `rustls` crate, since `use_preconfigured_tls` downcasts via `Any` at runtime) and initialize it via `ClientConfig::builder_with_provider(Arc::new(rustls::crypto::ring::default_provider()))`. Load roots via `rustls_native_certs::load_native_certs()` first (honoring OS keychains, `SSL_CERT_FILE`, and `SSL_CERT_DIR`) and fall back to `webpki_roots::TLS_SERVER_ROOTS` when `root_store.add_parsable_certificates(res.certs).0 == 0` in bare containers. Always set `User-Agent: barehand/<version>`, and call `.no_proxy()` only when `api_base` is a loopback host (`127.0.0.1`, `localhost`, `::1`, or `0.0.0.0`) so `reqwest`'s built-in env and OS system-proxy detection remains active for external API hosts. Stream via `futures-util` and a custom ~60-line byte-line SSE parser in `src/providers/sse.rs`.
- JSON and deterministic ordering: `serde`, `serde_json` (`features = ["preserve_order"]`), and `indexmap`, plus a recursive `BTreeMap` key canonicalizer for wire transcript items and a crate-wide `clippy.toml` ban on `std::collections::HashMap`.
- Hashing, IDs, and OS primitives: `sha2`, `hex`, `uuid` (`v4`), `base64`, `std::fs::File::try_lock` (stdlib since Rust 1.89; no `fs2`), `libc` (for `killpg` on Unix), `glob-match`, `httpdate`, `regex`, `tempfile`, `thiserror`, `rand` (0.9 API: `rand::rng()` and `random_range()`), `chrono`, and optional `clap`, `reedline`, `pulldown-cmark`, and `unicode-width` (gated behind the default-on `cli` feature). `reedline` stays at 0.49, because later releases need Rust 1.95.
- Optional crates for Phase 7 extensions: `tokio-tungstenite` (WebSocket steering), `ratatui` and `crossterm` (interactive TUI).

### Module layout

```text
crates/barehand-core/src/
  lib.rs                # Zero-dependency pure core (#![forbid(unsafe_code)], #[cfg(kani)] proofs)
  types.rs              # TranscriptIdx, WireIdx, SessionId, CacheKey, EditState
  pricing.rs            # Cost accounting (unrounded f64, split 5m/1h writes, long tier)
  truncate.rs           # UTF-8 char-safe middle truncation
  cache_state.rs        # Pure prompt-cache clock (Warm, Cold, Unknown)
  resume.rs             # Pure choice between resending a cold session and a fresh one, with both estimates
  images.rs             # Magic-byte sniffing and PNG/JPEG/GIF/WEBP dimension parser
  retry.rs              # Pure RetryState decision machine (independent counters, Reset, budget)
  cache_points.rs       # Pure Anthropic 4-slot breakpoint selector (with transcript_to_wire), anchor pruning, TTL ordering
src/
  main.rs               # CLI entrypoint (required-features = ["cli"]; headless -p, interactive, resume, fork, container mode)
  docs.rs               # `barehand docs`: README.md and docs/*.md embedded via include_str!
  lib.rs                # Public embedding facade (Agent, AgentBuilder, Config, Session, StreamEvent) and module exports
  prompt.md             # Base system prompt template (embedded via include_str!)
  config.rs             # Config defaults, overlay loading, validation, pricing and min-cache tables
  auth.rs               # API key resolution (env vars + atomic 0600 $BAREHAND_HOME/auth.json)
  session.rs            # Session dir creation, atomic sync_all writes, File::try_lock, sync, context_block
  resume.rs             # Switch to a fresh session when the cache is cold, session links
  images.rs             # .state/images/ snapshots and wire materializer (delegates parsing to barehand-core)
  transcript.rs         # Editable transcript loader, SHA + structural diff, in-memory tail rollback, inflight report, image view classifier
  bash.rs               # Process-group execution, ProcessGroupGuard, file-backed stdio, seeked header strip, truncation
  headers.rs            # extra_headers, --header, and ANTHROPIC_CUSTOM_HEADERS parsing, validation, and precedence
  shellenv.rs           # shell_environment_policy filtering
  hooks.rs              # Seeked-tempfile pre_bash / post_bash / post_turn hooks with process-group timeouts
  agent.rs              # Core ReAct loop, bounded recovery loop, stop conditions, meter, unexpected_cache_miss diff
  calltrace.rs          # External content-addressed blobs.jsonl + prefix-delta requests.jsonl
  cli.rs                # Interactive terminal loop, slash commands, folder trust prompt (#[cfg(feature = "cli")])
  input.rs              # Multiline prompt editor, prompt history, plain-line input without a terminal (#[cfg(feature = "cli")])
  output.rs             # Interactive turn output: replies, tool lines with previews, /output (#[cfg(feature = "cli")])
  markdown.rs           # Block-by-block terminal Markdown, control sequence removal (#[cfg(feature = "cli")])
  providers/
    mod.rs              # AnyProvider static dispatch, NormalizedResponse, SendContext, canonicalize_json, effort mapping
    sse.rs              # Custom async byte-line SSE framer (raw byte split, BOM strip, cursor, idle timeout)
    retry.rs            # Async transport retry loop delegating decisions to barehand-core::retry
    responses.rs        # OpenAI Responses API
    anthropic.rs        # Anthropic Messages API (mandatory max_tokens, adaptive/legacy thinking, 4-slot breakpoints)
    chat.rs             # OpenAI-compatible Chat Completions (interleaved reasoning, vendor extras)
    convert.rs          # Hub-and-spoke cross-provider conversion (bijection ID remap, tool_result image hoisting)
  extensions/
    compaction.rs       # Opt-in rolling summarization (disabled by default)
    progress.rs         # Opt-in silence-budget reminders
    snapshots.rs        # Optional per-turn private git undo checkpoints
    mcp.rs              # Optional CLI-bridged MCP client (stdio + streamable HTTP)
```

## 9. Optional extensions outside the core loop

Keep these features optional and decoupled from the minimal runtime so headless benchmark parity is never compromised.

1. **Opt-in rolling compaction (`compaction.enabled = false` by default).** When enabled, trigger when estimated or checkpointed context tokens exceed `min(threshold_tokens, context_window - reserve_tokens)` or on overflow error. Find a cut boundary that preserves `keep_recent_tokens` without splitting a tool-call and tool-result group or a Responses assistant item group. Run summarization through an isolated request with `tools = []` and shared cancellation and accounting. Before replacing `self.items`, reject summaries that fail to reduce token count and abort if `transcript.json`'s SHA changed while summarizing (concurrent edits win). Archive the original transcript to `log/outputs/compaction-*.json` and set `edited_pending = true`.
2. **Opt-in progress reminders (`progress_updates`).** Off by default headless, on interactive. Track a per-user-turn silence budget (`5` tool-only turns without assistant text or `60` seconds elapsed, max `3` reminders per user turn, resetting on any non-empty assistant text). Reminders ride the next existing model request as a harness note and never make a separate API call.
3. **Per-turn filesystem undo snapshots.** Maintain one private git directory per working directory (`--git-dir=... --work-tree=...`), borrowing the project's existing objects via `objects/info/alternates` (read-only) without modifying the project's git repository. Exclude `.gitignore` entries, files over 1 MB, and common cache directories (`node_modules/`, `.venv/`, and `__pycache__/`). Run pre-turn checkpointing on a background task so the first model request starts immediately, using `tools_gate` to block only the first `bash` execution until the snapshot finishes.
4. **CLI-bridged MCP client.** Expose `barehand mcp tools <server> [tool]` and `barehand mcp call <server> <tool> '<json>'` over stdio (with an optional idle-timeout 0600 Unix-socket daemon for stateful servers) and streamable HTTP, expanding `${ENV_VAR}` in headers and environment maps. Save binary image or audio tool outputs to temp files, sanitizing MIME subtypes against `^[a-z0-9]{1,10}$` (falling back to `.bin` to prevent path traversal), and print their paths so the model can inspect them via `bash` or `transcript.json`.
5. **OAuth, cloud auth, and WebSocket mid-turn steering.** Add ChatGPT OAuth sign-in, Google Cloud ADC (Vertex AI), 401 refresh handling, and OpenAI WebSocket mid-turn steering (`response.steer` with automatic HTTPS SSE fallback) as Phase 7 extensions. Never send session OAuth tokens to a custom or local `api_base`.
6. **Interactive UX polish and daily-driver ergonomics (Phase 8, gated behind `cli`).** Keep daily-driver terminal UX strictly in the outer CLI frontend so headless runs and library builds stay lean: multiline prompt editor with bracketed paste and persistent history, concurrent type-ahead message queueing while streaming or running `bash`, interactive image attachment (`@path` and clipboard paste), compact collapsible tool-output previews with terminal Markdown rendering, user-defined model aliases and presets (`config.json`), interactive `/resume` session picker with isolated background session titling (never polluting the model's transcript), human-invoked `/skill-name` commands, `@file` and `/command` tab completion, `!cmd` local shell passthrough, `/edit` to open `transcript.json` in `$EDITOR`, on-demand `/compact`, and terminal bell or OSC 9 completion notifications.

## 10. Verification matrix

Validate the implementation offline using local `axum` mock servers replaying recorded real-API SSE fixtures, plus a gated live smoke suite (`BAREHAND_LIVE_TESTS=1`) and a bare-container TLS test before tagging v1.

| Area | Required test cases |
|---|---|
| Core loop | Multi-turn `bash` execution ending on text-only reply; `max_turns`, `max_cost_usd`, `stopped_refusal`, `stopped_incomplete`, and `context_full` stops exit with code `2`; `status="incomplete"` tags only unfinished or truncated tool calls with `invalid_reason` (allowing earlier completed calls in the same response to run), continues up to 4 times with a cutoff note, and stops with `stopped_incomplete` on the 5th consecutive cutoff; Anthropic `stop_reason == "refusal"` stops with `stopped_refusal` in Step 6 without mapping to `Incomplete`; recovery cascade and empty-reply retries run inside a bounded inner loop without double-incrementing `meta.turn`; 3 consecutive empty replies fail cleanly while 1 or 2 recover without polluting history; table-driven `tests/fixtures/provider_errors.json` validates real error payloads from OpenAI, Anthropic, Chat, and OpenRouter against expected cascade steps 1 through 8; `SIGTERM` in both headless and interactive modes cancels, calls `interrupted()`, sets `status = "interrupted"`, writes `meta.json` (and `log/result.md` headless), and exits `143`, while `SIGINT` returns to the interactive prompt or exits `130` headless. |
| Transcript editing and rollback | Between-turn edit adopted (persisting `meta.json` before `transcript.json`); mid-turn edit via `bash` preserves `tail = items[saved_len..]`; consecutive edits and queued user messages while `edited_pending == true` append to the in-memory pending tail rather than replacing it; formatting-only whitespace rewrite is ignored; invalid JSON edit keeps previous items and warns once; API edit rejection restores `last_good + pending_tail` first (preserving bash side effects) and restores `prev_cache_anchors`, falling back to bare `last_good` only if the tail itself fails; Anthropic `invalid_request_error` referencing `messages.3.content` triggers rollback (not caught by Step 1); HTTP 400 `"this model does not support image input"` is not caught by Step 1 and reaches `strip_images` (or rollback); overflow after a growth edit (`edit_grew_context == true`) rolls back instead of returning `context_full`, while overflow after a shrink edit returns `context_full`; structured `error.param` `max_tokens` or effort 400s never trigger rollback. |
| Caching invariants | Canonical `BTreeMap` wire sorting produces byte-identical transcript prefixes even after key-shuffling edits, while leaving `tools` and `system` key order untouched; Anthropic 4-slot layout always strips pre-existing `cache_control` keys from `wire_messages` first (preventing 5-breakpoint and mixed-TTL 400s), skips explicit message breakpoints when `wire_messages.len() < 2`, walks downward with `checked_sub(1)` past uncacheable messages without underflow, places sticky `msg[0]` (using per-model min cache table: 512, 1024, 2048, or 4096), pinned stride milestone (`20` for messages `22..=41`), and surviving transcript-indexed `cache_anchors` slot (recording `sent_item_count` before Step 9 appends the response, pruned on edits, restored on rollback), normalizes string `content` on wire, persists `cache_anchors` across resume, bills 5m and 1h writes from `usage.cache_creation`, orders 1h before 5m if mixed, and always uses `role: "user"` notes; Responses sends `prompt_cache_key: cache_key`, `session_id` header, and optional `prompt_cache_retention`; `/fork` inherits `cache_key`; `unexpected_cache_miss` snapshots prior metrics before `account(resp)`, checks `expected_prefix_tokens = prev_cached + prev_write` (catching Turn 2 misses), skips after recoveries or switches, strips `cache_control` before diffing `(model, system/instructions, tools, thinking/output_config/tool_choice, messages[0..prev_len])`, and logs `wire_prefix_identical: true` or the exact diverging index. |
| Image handling | `{"type": "image", "path": "..."}` works across all 3 providers (including auto-wrapping bare top-level image items), snapshots bytes once to `.state/images/<sha256>.<ext>` storing `"snapshot": {"path", "sha256", "ext"}` (or `{"path", "error"}` on failure, emitting retry hint `(change path or remove the snapshot field to retry)` so later-created files do not appear mid-history), re-snapshots whenever a copied block's `path` differs from `snapshot.path` or `"snapshot"` is removed, falls back to `path` if `.state/images/<sha256>.<ext>` is missing, and enforces per-provider byte caps both on snapshot and on send (5 MB on Anthropic, handling provider switches); magic-byte sniffing and dimension parsing cover PNG, JPEG (excluding `0xFFC4`, `0xFFC8`, and `0xFFCC`), GIF, and WEBP; rejects NUL paths, missing files, FIFOs, oversized files, and fake images without crashing; bad model-inserted images revert via `edited_pending` while bad user-attached images strip in place. |
| Bash execution and hooks | `timeout_s` kills entire process group; dropping the future triggers `ProcessGroupGuard` kill (guarding `pid > 1` and disarming on `child.wait()`); `nohup sleep 60 > log 2>&1 &` returns immediately and does not hold `session.lock`; multi-line and >2 MB `$ cmd\n` headers seek cleanly past `header.len()` without slicing panics; output over 40 KB is middle-truncated on valid UTF-8 boundaries with accurate omitted-byte reporting and full output saved to `log/outputs/`; `shell_environment_policy` filters secrets while setting `BAREHAND_SESSION`; `pre_bash` hook blocks on non-zero exit, enforces `timeout_s` with process-group kill, handles 1 MB unread stdin, and returns promptly if it spawns a background process; `post_turn` hook runs on turn completion without failing the turn. |
| Crash, interrupt, and locking | Restarting after a crash mid-`bash` reports the `.state/inflight.json` commands in a harness note (even if `bash` edited `transcript.json` before crashing), removes the file only once that note is saved, and repairs pairs across all 3 providers (including merging missing `tool_result` blocks into an existing partial `role: "user"` message on Anthropic) and saves immediately; `transcript.last_good.json` writes atomically via temp file + `sync_all()` + `rename`; crash fault-injection between `inflight.json`, `meta.json`, `transcript.json`, and `transcript.last_good.json` renames never truncates `last_good.json` or promotes an unaccepted edit; startup fallback to `last_good.json` clears `edited_pending`; cancelling `CancellationToken` kills active `bash` and aborts in-flight HTTP calls before headers arrive; `interrupted()` closes open calls cleanly; concurrent `File::try_lock` fails with `SessionBusy` without unlinking `.state/session.lock` on drop; cross-process `sync(&mut self, &SessionLock)` reloads cleanly without logging a false edit. |
| Provider wire and retries | Replays recorded real-API SSE fixtures for OpenAI Responses, Anthropic Messages, and Chat Completions; SSE parser clears `current_event` on keepalives (`event: ping\n\n`) and splits raw bytes on `b'\n'`; per-provider effort mapping translates `"max"` to `"xhigh"` on OpenAI; Anthropic sends `x-api-key`, mandatory `max_tokens`, adaptive thinking on 4.6+ and 5.x and `budget_tokens` on 3.7 and 4.5, and omits `block_binding`; Chat drops empty assistant messages, flattens array tool results on wire, retries once without `stream_options` on 400, and preserves Gemini `thought_signature` and OpenRouter `reasoning_details`; cross-provider conversion uses bijection tool-ID remapping, hoists `tool_result` images, maps `developer` to `user`, and overwrites `last_good.json`; non-streamed unfinished or error HTTP 200 bodies retry across all 3 providers; single retry loop respects independent per-class counters (never 4 x 5 = 25), enforces `retry_budget_s` across all classes, fails fast on `Retry-After > 600s`, excludes retry waits from `model_latency_s`, and emits `StreamEvent::Reset` before stream retries; honors numeric and IMF-fixdate (RFC 9110) `Retry-After` plus SSE `retry_after_ms`. |
| Call trace, TLS, and live smoke | `TraceReader::body(n)` matches recorded request SHA byte-for-byte; bare-container test runs the static musl binary (built via `cargo-zigbuild` or `cross` in CI) without `ca-certificates` using `webpki-roots` fallback; `#[ignore]` `BAREHAND_LIVE_TESTS=1` smoke suite pads its prompt past 4,500 tokens and validates real streaming, reasoning round-trip, path image viewing, and non-zero live cache hits on each provider. |
