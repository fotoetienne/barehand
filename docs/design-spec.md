# Design specification: barehand

Build `barehand`, a single-binary Rust coding agent harness that gives a frontier model a short runtime description, a single `bash` tool, direct read-write access to its own conversation transcript, and a per-turn resource meter, leaving all task strategy and context management to the model.

This specification captures the architecture, wire contracts, caching invariants, failure recoveries, Rust crate blueprint, and offline test matrix needed to reproduce and harden a harness modeled on `microsoft/FreeHand` (analyzed at v0.1.3 on 2026-12-07).

## 1. Design constraints and boundaries

Keep the model-facing surface minimal and place human-facing ergonomics in outer layers that do not change what the model sees.

1. **Four negative rules for the model-facing surface.** Do not add planning modes, todo-list tools, sub-agent tools, specialized file tools (read, edit, or search), image-viewing tools, approval prompts, or default-on automatic context compaction. Every task capability flows through `bash` and transcript editing.
2. **Single static binary runtime.** Compile the core runtime as a self-contained Rust binary (targeting native macOS and static musl Linux) with no external interpreter or package dependencies. A container image needs only `bash` (or `sh`) and the `barehand` binary, removing FreeHand's need to bootstrap Python in bare benchmark containers.
3. **Trust boundary outside the harness.** The harness does not sandbox commands and does not prompt before running them. Users isolate untrusted code by running `barehand` inside a container or VM. Repository-supplied instructions (`AGENTS.md`, `CLAUDE.md`, and project skills) load only in folders the user has explicitly trusted.
4. **No hidden model calls in the core loop.** Background helpers (such as session title generation or optional compaction) must never pollute the model's transcript or silently alter its conversation state.

```mermaid
flowchart LR
    UI["Frontends (CLI, TUI, Web, Container runner)"] --> Agent["Core runtime loop (Rust)"]
    Agent <--> Disk["Session dir (transcript.json, config.json, .state/)"]
    Agent --> Bash["bash -lc (single tool, file-backed stdio)"]
    Bash -. "edits directly" .-> Disk
    Agent <--> Providers["Provider adapters (Responses, Anthropic, Chat)"]
    Agent --> Trace["External call trace (outside session dir)"]
```

## 2. Session directory layout and persistence

Each run owns one session directory (`$BAREHAND_SESSION`, defaulting to `$BAREHAND_HOME/sessions/<id>` or `/barehand` in container mode). Only `transcript.json` is hot-reloaded during a run. Both `prompt.md` and `config.json` load once at startup.

```text
$BAREHAND_SESSION/
  prompt.md                     # System prompt template; loaded once at startup
  config.json                   # Session configuration; loaded once at startup
  task.md                       # Initial user message (headless mode)
  session.json                  # Optional UI metadata (id, cwd, created, interactive, title)
  transcript.json               # {"items": [...]} in active provider's native format
  log/
    journal.jsonl               # Append-only structured event log (for replay, export, UI)
    harness.log                 # Timestamped human-readable diagnostics
    outputs/
      t001_c1.txt               # Full unclipped stdout+stderr of turn 1, tool call 1
    result.md                   # Final status and summary (headless mode)
  .state/
    meta.json                   # Counters, cost, hashes, cache_anchors, session_id, status
    transcript.last_good.json   # Last transcript accepted by the model API (rollback target)
    session.lock                # Advisory non-blocking exclusive flock
    last_error.txt              # Panic or crash diagnostics written on unexpected exit
```

### Persistence invariants

- **Atomic writes.** Write JSON files (`transcript.json`, `meta.json`, and `config.json`) to a sibling temporary file in the same directory, flush, and replace the target with an atomic rename (`std::fs::rename`). An interrupted write must never leave a truncated file.
- **Session locking.** Acquire a non-blocking exclusive advisory file lock (`flock(LOCK_EX | LOCK_NB)`) on `.state/session.lock` for the duration of a headless run or interactive turn. Fail fast with a busy error if another process already holds the lock.
- **Cross-process sync.** Interactive frontends attached to the same session synchronize between turns by comparing `meta.json["transcript_sha"]` against the process's in-memory `transcript_sha`. If `meta.json` holds a newer hash that matches the current on-disk `transcript.json`, reload state cleanly instead of treating the other process's turn as a manual context edit.
- **External lossless call trace.** Store the full request-and-response audit trail strictly outside `$BAREHAND_SESSION` (for example `$BAREHAND_HOME/trace/<session_id>` or a hidden sibling `.<name>.trace`). Keeping it outside the session tree prevents the model from reading back context it pruned. Store each distinct JSON value once in `blobs.jsonl` keyed by SHA-256, and write prefix-delta records (`keep`, `add`, `frame`, `cache_points`, `sha`, `bytes`) in `requests.jsonl` so append-only growth costs only a few hashes per call while allowing exact byte-level request reconstruction.

### Runtime state schema (`.state/meta.json`)

Persist these keys in `.state/meta.json` after every turn and on shutdown:

- Lifecycle: `turn` (u64), `t0` (Unix timestamp f64), `elapsed_s` (f64), `status` (`"running"`, `"idle"`, `"done"`, `"replied"`, `"error"`, `"context_full"`, `"stopped_max_turns"`, `"stopped_max_cost"`, `"stopped_refusal"`, or `"stopped_usage_limit"`), `finish_summary` (string or `null`), `session_id` (32-char hex UUID), `auth` (string or `null`), `version` (string).
- Usage and cost: `model_calls`, `input_tokens`, `cached_tokens`, `cache_write_tokens`, `output_tokens`, `reasoning_tokens`, `last_context_tokens`, `last_cached_tokens`, `last_cache_write_tokens`, `cost_usd` (f64 rounded to 6 decimals), `cost_known` (bool), `model_latency_s`, `throttle_waits`, `throttle_wait_s`.
- Activity and integrity: `tool_calls`, `bash_calls`, `transcript_edits`, `crashes`, `transcript_sha`, `transcript_edit_pending` (bool), `cache_anchors` (array of u64 message counts for Anthropic prompt-cache breakpoints, persisted across resumes).

### Configuration schema (`config.json`)

Load defaults first and overlay keys from `config.json`. If `config.json` is invalid JSON during startup, keep the previous settings and queue a harness note explaining the parse error.

| Key | Default | Behavior |
|---|---|---|
| `provider` | `"openai-responses"` | Active wire format: `"openai-responses"`, `"anthropic"`, or `"openai-chat"`. |
| `model` | provider default | Logical model identifier sent to the API. |
| `api_base` | provider default | Base URL including version prefix where required. |
| `api_key_env` | provider default | Environment variable holding the API key. |
| `auth` | `"auto"` | Credential resolution mode (`"auto"`, `"api_key"`, `"none"`, or OAuth and cloud modes). |
| `stream` | `true` | Stream responses via SSE (or WebSocket when steering is enabled). |
| `prompt_cache_key` | `true` | Send `session_id` for provider-side prompt cache affinity. |
| `cache_ttl` | `"5m"` | Anthropic prompt-cache TTL (`"5m"` or `"1h"`). Use `"1h"` for workflows with long `bash` commands or interactive pauses over 5 minutes. |
| `cache_stride` | `20` | Message stride for Anthropic's pinned mid-history cache milestone (Slot 3). |
| `prompt_cache_retention` | `null` | Optional OpenAI prompt-cache retention (`"in_memory"` or `"24h"` when supported). |
| `prompt_cache_hint` | `false` (`true` interactive) | Append one descriptive sentence to `prompt.md` stating how prefix caching interacts with transcript edits. Off by default in headless runs for FreeHand parity. |
| `reasoning_effort` | `"high"` | Reasoning level (`"none"`, `"low"`, `"medium"`, `"high"`, `"max"` as supported). |
| `reasoning_summary` | `null` | Request reasoning summaries for UI display (`"auto"`, `"concise"`, `"detailed"`, or `null`). |
| `keep_reasoning_items` | `true` | Retain encrypted reasoning or signed thinking blocks in `transcript.json`. |
| `parallel_tool_calls` | `true` | Allow multiple tool calls per assistant turn (executed sequentially in emitted order). |
| `max_output_tokens` | `null` | Per-call output token cap (`null` uses provider maximum). |
| `workdir` | `"/app"` or cwd | Working directory for `bash` commands. |
| `bash_timeout_s` | `120` | Default per-command timeout in seconds when `timeout_s` is omitted. |
| `tool_output_max_chars` | `40000` | Middle-truncation limit for bash output inserted into `transcript.json`. |
| `status_line` | `true` | Append the one-line telemetry meter after every turn. |
| `max_turns` | `1000` (`null` interactive) | Loop iterations allowed per headless run or per interactive user submission. |
| `max_cost_usd` | `null` | Stop the loop once accumulated session cost meets or exceeds this cap. |
| `context_window` | `null` | Model window in tokens; displayed in the status line when known. |
| `pricing_per_token` | `null` | Optional override map (`input`, `cached_input`, `cache_write`, `output`, optional `long` tier). |
| `shell_environment_policy` | `null` | Subprocess env filter (`inherit`, `ignore_default_excludes`, `exclude`, `include_only`, `set`). |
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

Keep the base prompt purely descriptive, around 170 to 200 words, with two runtime template substitutions filled when loading `prompt.md`: `{transcript_path}` (absolute path to `transcript.json`) and `{image_part}` (provider-specific noun phrase: `"an input_image part"`, `"an image block"`, or `"an image_url part"`).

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

Interpolate `<user>` dynamically from the OS user running the process (`root` in most containers). In headless-only builds where no human reads tool titles, omit `description` to save tokens.

### First-message context block

In headless container runs, prepend a minimal `<environment>` block naming `cwd` and the OS user to `task.md`.

In interactive or project sessions, prepend a `<context>` block once to the very first user message containing only the sections that exist:

- `<environment>`: `cwd`, OS name and architecture, user shell plus `(commands run in bash -lc)`, current ISO date, and git repository root if inside one. Always invoke git with `-c core.fsmonitor=false` so inspecting an untrusted directory never runs repository hooks or monitors. Compute this block once at session creation so the prefix never mutates on later turns.
- `<user_instructions path="...">`: Contents of `$BAREHAND_HOME/AGENTS.md` if present (truncated at 40,000 chars with a path pointer).
- `<project_instructions path="...">`: Loaded only if the folder is trusted. Walk from git root down to `cwd`, loading the first of `AGENTS.md` or `CLAUDE.md` found in each directory, outermost first.
- `<skills>`: Loaded only if skills exist (user skills always; project `.agents/skills/*/SKILL.md` and `.barehand/skills/*/SKILL.md` only if trusted, with project overriding user by skill name). Parse YAML frontmatter for `name`, `description`, and `disable-model-invocation`. List only skill name, one-line description, and file path so the model reads `SKILL.md` via `bash` only when relevant.
- `<mcp_servers>`: Loaded only if the user configured MCP servers in user-level `config.json` (never from a repository). List server names and the CLI invocation pattern (`barehand mcp tools <server>`, `barehand mcp tools <server> <tool>`, and `barehand mcp call <server> <tool> '<json>'`). Never register MCP tools directly in the model's `tools` array.

### Per-turn telemetry meter

After every turn (when `status_line` is true), append one harness note formatted as:

```text
[harness] turn {turn} | context {last_context_tokens:,}{" / " + context_window if known} tokens ({last_cached_pct}% cached{", " + last_cache_write_tokens + " write" if > 0}) | total in {input_tokens:,} (cached {cached_tokens:,}) out {output_tokens:,}{" | $" + cost_usd:.2f if cost_known} | {elapsed_min:.1f} min elapsed
```

Surfacing the last turn's cache hit percentage and cache-write count improves on FreeHand's cumulative-only status line: it gives the model immediate factual feedback when a mid-prefix transcript edit invalidates the cache, without adding prescriptive rules to `prompt.md`.

Compute per-call cost from `pricing_per_token`, or fall back to a built-in or cached price table after stripping gateway prefixes from the model name. If the pricing entry defines a `long` tier and `input_tokens` exceeds its threshold (default `272_000`), bill the entire request at the `long` tier rates:

```text
plain_input = max(input_tokens - cached_tokens - cache_write_tokens, 0)
write_rate  = rate.cache_write_1h if cache_ttl == "1h" else rate.cache_write
cost = plain_input * rate.input
     + cached_tokens * rate.cached_input
     + cache_write_tokens * write_rate   # 5m defaults to 1.25x input (Anthropic) or input; 1h defaults to 2.0x input
     + output_tokens * rate.output
```

If no price table entry exists and the API does not report `cost_usd`, set `cost_known = false` and omit the dollar segment from the status line rather than printing `$0.00`.

## 4. Editable transcript lifecycle and safety invariants

Treating `transcript.json` as live shared memory between the harness and the model introduces five failure modes: mid-turn overwrites, no-op reformatting, malformed JSON edits, API schema rejections, and image payload errors. Handle all five deterministically.

### Native-format storage

Write `transcript.json` as `{"items": [...]}` where every element is a raw `serde_json::Value` (with `serde_json`'s `preserve_order` feature enabled) already in the active provider's native request schema (Responses `input` items, Anthropic `messages`, or Chat Completions `messages`). Do not invent an intermediate canonical format on disk, and do not deserialize transcript items into rigid structs that drop unknown vendor fields.

### Change detection and mid-turn tail preservation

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
    Loop->>Loop: Check structural diff; items = edited_items + tail; edited_pending = true
    Loop->>File: Flush notes + status line, save_transcript() (keep last_good unchanged)
```

When `sha256(raw) != self.transcript_sha`, run these six steps:

1. **Preserve the in-flight tail.** Slice `tail = self.items[self.saved_len..].to_vec()`. During a mid-turn edit, `tail` holds the current turn's assistant output and tool results, which were not yet on disk when the model edited `transcript.json`.
2. **Parse permissively.** Accept either `{"items": [...]}` or a bare JSON array `[...]`, validating that every element is a JSON object.
3. **Handle parse errors without looping.** If JSON decoding or validation fails, keep the previous in-memory `self.items`, update `self.transcript_sha = sha256(raw)` so the same broken file does not trigger repeated warnings, and queue a harness note: `[harness] transcript.json was edited but could not be loaded (<error>); the previous transcript is used.`
4. **Suppress formatting-only no-ops.** Compare parsed `edited_items` structurally against `self.items[..self.saved_len]`. If they are equal (for example, a script pretty-printed `transcript.json` with different indentation without changing content), update `self.transcript_sha = sha256(raw)` and return silently without bumping `transcript_edits`, setting `edited_pending`, or injecting a spurious note.
5. **Adopt valid edits.** Record the diff in the external call trace, set `self.items = edited_items + tail`, update `self.transcript_sha`, increment `meta.transcript_edits`, set `self.edited_pending = true`, and queue a harness note stating the old and new item counts (and noting how many current-turn items were appended after them if `tail` is non-empty).
6. **Defer promoting `last_good`.** Have `save_transcript(good: bool)` copy `transcript.json` to `.state/transcript.last_good.json` only when `good && !self.edited_pending`. Persist `transcript_edit_pending` in `meta.json` so rollback still works across a restart. Clear `self.edited_pending = false` only after the next API call returns successfully.

### Rollback on API rejection

If `self.edited_pending` is true and the model API rejects the request with a history error, restore `.state/transcript.last_good.json`, clear `edited_pending`, append a harness note containing the first 1,500 chars of the API error, save `transcript.json` and `meta.json`, and retry the loop iteration.

Classify an API error as a transcript-edit rejection when any of these match:

- HTTP 400 (except reasoning-effort validation errors, which fail fast).
- HTTP 422 whose diagnostic names a content schema problem on `messages[i].content` or `input[i].content` (`missing field`, `invalid type`, `unknown variant`, or `unknown field`).
- HTTP 200 stream failure with code `validation_error` or `invalid_request_error` whose message reports unpaired tool calls or missing function outputs.

### Image viewing and edit classification

Because there is no separate image tool, the model inspects local screenshots or diagrams by adding image blocks to `transcript.json` via a short script in `bash`.

- **Distinguishing views from edits.** For UI telemetry, compare flattened text and structure tokens before and after the edit. If only image payloads changed (plus optional new user wrappers and at most 400 chars of added label text), tag the journal event as an image view rather than a general context edit.
- **Post-edit token estimation.** Estimate new context tokens by stripping image payloads before measuring JSON character length (base64 inflates bytes without matching token count), scaling the prior non-image token count by the character ratio, and adding a fixed estimate (`1500` tokens) per image.
- **Wire-only image materialization and repair.**
  - On Anthropic, support a convenience block `{"type": "image", "path": "relative-or-abs.png"}` resolved to base64 only on the wire so a missing or corrupt file never poisons `transcript.json`. Reject NUL bytes, non-regular files (check `metadata.is_file()` because FIFOs and device nodes can hang reads), and files whose magic bytes are not PNG, JPEG, GIF, or WEBP. Replace invalid references on the wire with `[harness] image not sent: <reason>` while preserving any `cache_control` key on the block.
  - On Chat Completions, normalize common model formatting mistakes on the wire (nested `image_url` objects, `input_image` parts, or Anthropic `source` blocks) into valid `{"type": "image_url", "image_url": {"url": ...}}` blocks.
  - Always sniff image MIME types from leading magic bytes (`\x89PNG\r\n\x1a\n`, `\xff\xd8\xff`, `GIF87a` or `GIF89a`, and `RIFF....WEBP`), never from filename extensions.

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
2. **Optional `pre_bash` hook.** If configured in user-level `config.json`, run the hook with `{event, session, cwd, command}` written to a seeked temporary file for `stdin`, plus temporary files for `stdout` and `stderr` (never pipes). Using files instead of pipes prevents both `BrokenPipe` and pipe-buffer deadlocks on large events (1 MB or more) when a hook exits without reading `stdin`, and prevents background processes started by hooks from hanging output capture. If the hook exits non-zero, abort execution and return `bash: blocked by hook: <stderr-or-stdout>` (capped at 1,000 chars, preferring `stderr` over `stdout`).
3. **Prepare environment.** Apply `shell_environment_policy` to `std::env::vars()` (`inherit`: `"all"`, `"core"`, or `"none"`; optional `ignore_default_excludes: false` to drop case-insensitive `*KEY*`, `*SECRET*`, and `*TOKEN*`; custom `exclude` globs; `include_only` globs; and explicit `set` overrides). Always set `BAREHAND_SESSION` to the session directory path after filtering.
4. **Spawn with file-backed output.** Ensure `workdir` exists. Create `log/outputs/t{turn:03d}_c{k}.txt`, write `$ {cmd}\n`, flush, clone the file descriptor via `outfile.try_clone()`, and spawn with `tokio::process::Command` using `.process_group(0)` (from `std::os::unix::process::CommandExt`), `.stdin(Stdio::null())`, `.stdout(Stdio::from(out_fd))`, and `.stderr(Stdio::from(err_fd))`. Redirecting directly to a file instead of pipes ensures detached background jobs (`nohup server > log 2>&1 &`) do not hold open pipes that hang `wait()`.
5. **Cancellation and timeout.** Await `child.wait()` inside `tokio::select!` alongside `tokio::time::sleep(timeout)` and `cancel_token.cancelled()`. On timeout or cancellation, send `SIGKILL` to the entire process group (`killpg` on `-(pid as i32)`) and reap `child.wait().await` so no zombie processes remain. If cancelled, return `Err(Cancelled)` so partial output is never appended to the transcript.
6. **Optional `post_bash` hook.** Run with exit code and duration; never fail the turn if the hook errors.

### Output reading and truncation

1. **Disk read cap.** If the output file exceeds 4,000,000 bytes, read only the first 2,000,000 bytes and last 2,000,000 bytes with an omission marker pointing to the full file path. Decode with `String::from_utf8_lossy` and strip the leading `$ {cmd}\n` header.
2. **Middle truncation.** If the decoded string exceeds `tool_output_max_chars` (default 40,000 characters, sliced on UTF-8 char boundaries), keep `head = limit / 2` and `tail = limit - head`, inserting `\n…[{removed} chars truncated; full output: {outfile}]…\n`.
3. **Status trailer.** Append `[killed after {timeout}s timeout]` if timed out, otherwise `[exit {rc}, {dur:.1f}s]`.

## 6. Core ReAct loop, stop conditions, and self-healing

`run_turn(interactive)` executes a single loop until the model finishes without calling a tool or hits a stop condition.

### Turn lifecycle

Record `start_turn = meta.turn` at entry so per-run `max_turns` budgets are enforced while session-wide turn numbers keep incrementing monotonically.

On each iteration, execute these eleven steps:

1. **Budget and cancellation checks.** If `meta.turn - start_turn >= max_turns`, return `("stopped_max_turns", ...)`. If `max_cost_usd` is set and `meta.cost_usd >= max_cost_usd`, return `("stopped_max_cost", ...)`. Check cancellation.
2. **Pre-call transcript sync.** Call `load_transcript_if_edited("before the call")`, call `flush_notes()`, and drain any user messages queued during an interactive turn (appending them as user messages with any attached images).
3. **Increment turn and run optional pre-call gates.** Increment `meta.turn`. If opt-in compaction is enabled and an overflow compaction did not just run, check the compaction threshold and summarize if exceeded (re-checking `max_cost_usd` afterward). If opt-in progress updates are enabled and the silence budget expired, append the reminder note and save.
4. **Call the model.** Call `call_model().await`. On `ModelError`, run the recovery cascade below.
5. **Accept and account.** Set `edited_pending = false`. If live mid-turn steering delivered queued messages during the call, remove them from the inbox and log them. Update token, cache, latency, and cost counters in `account(resp)` and write a `model_call` journal entry.
6. **Safety classifier refusal check.** If the provider reported a refusal (`stop_reason == "refusal"`, `finish_reason == "content_filter"`, or a refusal content block), discard the entire response without appending anything or running any tool calls, save state, and return `("stopped_refusal", ...)`. Never retry a refusal or route it to another model.
7. **Digest response.** Extract `(new_items, tool_calls, reply_text)` via `provider.digest(resp, keep_reasoning_items)`.
8. **Empty-reply retry.** If `tool_calls.is_empty()`, `reply_text.trim().is_empty()`, and `resp.status != "incomplete"`, increment `empty_replies`. Keep any steered user messages, save, sleep 0.2s (cancellable), and retry up to 2 times without adding empty assistant turns. On the 3rd consecutive empty reply, return `("error", ...)`. Otherwise reset `empty_replies = 0`.
9. **Append assistant output and run tool calls.** Append `new_items` to `self.items`. If `resp.status == "incomplete"`, queue `[harness] the model response was cut off: <details>`. Execute each tool call sequentially in emitted order: parse arguments, validate, run `tool_bash` (converting non-`Cancelled` errors into error tool outputs), and append `provider.tool_result(call_id, result)`.
10. **Mid-turn edit check, meter, and save.** Call `load_transcript_if_edited("mid-turn")`, call `flush_notes()`, append the status line if enabled, call `save_transcript(true)`, and call `save_meta()`.
11. **Termination check.** If `tool_calls.is_empty()` and `resp.status != "incomplete"`, return `("replied" if interactive else "done", reply_text)`. A response truncated by the output token limit (`status == "incomplete"`) with no tool calls does not terminate the loop; the model gets another turn with the cutoff note so it can finish cleanly.

### Error recovery cascade on `ModelError`

Evaluate recoveries in this exact order before failing the turn:

1. **Effort validation error (HTTP 400 mentioning `effort` or `reasoning_effort`).** Return `("error", failure_text)` immediately without rewriting history.
2. **Context overflow with compaction enabled.** If compaction has not yet run on this turn, run `compact_context(true)` and retry. If compaction fails or already ran, return `("context_full", ...)`.
3. **Rejected transcript edit.** If `edited_pending` is true, `exc.rejects_transcript_edit()` is true, and `transcript.last_good.json` exists, restore `last_good`, append the error note, clear `edited_pending`, save, and retry. Keeping this step ahead of `strip_images` ensures a bad image inserted by the model via a transcript edit cleanly reverts that edit, while a bad user-attached image (where `edited_pending` is false) falls through to step 5 and is stripped in place.
4. **Unpaired tool calls.** If HTTP 400 matches known unpaired tool call diagnostics and `repair_tool_pairs()` inserts at least one synthetic result, save and retry.
5. **Rejected image data.** If HTTP 400 or 422 mentions `image`, `vision`, or `multimodal` (or a stream 200 matches image normalization or decoding errors) and `provider.strip_images(&mut items)` replaces at least one image part with a text placeholder, append a note explaining the strip, save, and retry.
6. **Rejected reasoning items.** If HTTP 400 mentions `reasoning`, `encrypted`, `thinking`, `signature`, or `thought` and `provider.strip_reasoning(&mut items)` removes at least one item, append a note explaining the strip (common after switching models), save, and retry.
7. **Quota or usage limit.** Return `("stopped_usage_limit", ...)`.
8. **Context overflow (compaction disabled).** Return `("context_full", ...)`.
9. **All other errors.** Return `("error", failure_text)`.

### Crash and interrupt hygiene

- **Startup resume.** On `start()`, if `.state/meta.json` exists, reload counters (including `cache_anchors`) and `transcript.json` (falling back to `transcript.last_good.json` if `transcript.json` is corrupt), then run `repair_tool_pairs()` to inject `[harness] this tool call has no result: the agent process stopped before it returned` for any tool call left open by a crash.
- **User interrupt.** When `submit()` catches `Cancelled`, call `interrupted()`: find every unanswered tool call via `provider.open_calls(&items)`, append a tool result `[interrupted by the user before this finished]`, queue `[harness] the user interrupted your previous turn.`, reset `status = "idle"`, and save.
- **Unexpected failure.** In the top-level headless entrypoint, write diagnostics to `.state/last_error.txt`, increment `crashes`, call `save_transcript(false)` (so a crash never overwrites `transcript.last_good.json`), save `meta.json`, and exit 1.

## 7. Provider abstraction, prompt caching, and transport resilience

Keep provider differences behind one `Provider` trait so the core loop never branches on wire formats.

### Provider trait

Each provider adapter implements:

- `image_part(&self) -> &'static str`: Prompt phrase describing an image object in that provider's format.
- `user(&self, parts: &[InputPart]) -> Value`: Build a native user message from normalized text and data-URL image parts.
- `note(&self, text: &str) -> Value` and `add_note(&self, items: &mut Vec<Value>, text: &str)`: Append a harness note or status line in a cache-stable role.
- `tool_result(&self, call_id: &str, output: &str) -> Value`: Build a native tool output item.
- `digest(&self, resp: &NormalizedResponse, keep_reasoning: bool) -> (Vec<Value>, Vec<ToolCall>, String)`: Extract native transcript items, tool calls, and reply text.
- `open_calls(&self, items: &[Value]) -> Vec<String>` and `pair_calls(&self, items: &mut Vec<Value>, error_text: &str) -> usize`: Detect and close dangling tool calls in native positions.
- `strip_images(&self, items: &mut Vec<Value>) -> usize` and `strip_reasoning(&self, items: &mut Vec<Value>) -> usize`: In-place recovery sanitizers returning the count removed.
- `send(&self, ctx: &SendContext) -> Result<NormalizedResponse, ProviderError>`: Execute one API call returning normalized `output`, `usage` (`input_tokens` inclusive of cached reads and cache writes, `cached_tokens`, `cache_write_tokens`, `output_tokens`, `reasoning_tokens`), `status`, `incomplete_details`, `refusal`, `stop_reason`, and `model`.

### Prompt caching deep dive and gotchas

Prompt caching is where editable-transcript harnesses quietly lose money if wire serialization, breakpoint placement, or edit patterns fight longest-common-prefix (LCP) cache physics.

#### History-rewrite economics and why FreeHand's benchmarks masked interactive gaps

Every major provider caches prefixes from token 0 up to the first changed token. Because of this, rewriting history is cheap for tail edits (such as appending and removing a screenshot or summarizing the most recent detour), cheap for bulk stage collapses (replacing 80K tokens with a 2K summary), and valuable when staying below a long-context pricing cliff (where crossing 200K or 272K doubles the rate on every token in the request). By contrast, small mid-prefix deletions (such as deleting 10K at `msg[2]` while keeping 60K in `msg[3..40]`) shift the kept suffix left and force a full cache write on all 60K tokens, taking dozens of subsequent turns to break even on Anthropic.

FreeHand's Harbor benchmarks hid most of its interactive caching gaps for four reasons: Harbor runs single-shot containers that never resume (hiding lost in-memory `request_ends`), headless `msg[0]` holds only a two-line `<environment>` tag without `AGENTS.md` or skills (so losing a `msg[0]` anchor costs almost nothing), automated runs have zero human think time between turns (so the 5-minute TTL rarely expires), and headless turns have no human follow-up user messages after a status line (so the Anthropic `system` to `user` role flip rarely fires). Meanwhile, FreeHand already patched the main benchmark-visible miss (OSWorld tail screenshot swaps) with `request_ends[-3:]`, and its 49% average cost savings from a 0.35K prompt and batched `bash` scripts swamped smaller cache misses.

In real interactive repositories (large `AGENTS.md` prefixes, session resumes, human pauses over 5 minutes, and multi-turn subtasks), all eight caching gotchas below matter directly:

1. **Anthropic mid-conversation `system` role-flip bug (FreeHand gotcha).** FreeHand appends harness notes as `role: "system"` on newer Claude models when the previous message is `role: "user"`, and downgrades any `role: "system"` message to `role: "user"` on the wire if it is later followed by a `user` message. If a turn ends with a cached `role: "system"` status line and the next turn appends a user message or an image-view message after it, that earlier message mutates from `role: "system"` to `role: "user"` on the wire and busts the entire prefix cache from that point forward. Fix in `barehand`: always emit Anthropic harness notes and status lines as `role: "user"`, which Anthropic natively accepts consecutively and which is 100% cache-stable across user follow-ups and image views.
2. **Anthropic `request_ends` lost on session resume (FreeHand gotcha).** FreeHand keeps `self.request_ends` only in memory. Resuming a session (`-c`, `--resume`, or restart) resets it to `[]`, leaving no prior tail anchor if the model edits near the end on the first resumed turn. Fix in `barehand`: persist `cache_anchors` in `.state/meta.json` and restore them in `load_state()`.
3. **Anthropic breakpoint layout for both tail edits and multi-turn collapses (FreeHand gotcha).** Anthropic only looks back roughly 20 content blocks from a breakpoint, and FreeHand's `request_ends[-3:]` loses `msg[0]` after turn 3 and misses whenever a model collapses a 10-turn subtask back to before the detour. Fix in `barehand`: allocate Anthropic's 4 breakpoints across four distinct caching roles:
   - Slot 1 (automatic top-level `cache_control`): caches the full conversation up to the final message on normal turns.
   - Slot 2 (sticky prefix anchor at `msg[0]`): placed once `system + tools + msg[0]` exceeds the model's minimum cacheable threshold (1,024 to 2,048 tokens) and never moves, keeping large `AGENTS.md` and task prefixes warm even after a full reset to summary.
   - Slot 3 (pinned stride milestone): placed at `M = (len - 2) - ((len - 2) % cache_stride)` when `M > 0` (default `cache_stride = 20` messages). Because `M` stays pinned at 20, then 40, then 60 for 20 messages at a time, it stays warm without churning and catches multi-turn subtask collapses.
   - Slot 4 (previous turn end `prev_end - 1`): covers 1-turn tail edits such as viewing a screenshot on turn N and removing it on turn N+1.
   Count existing `cache_control` markers recursively across all nested blocks (including `tool_result.content`), `system`, and `tools` so total breakpoints never exceed 4.
4. **Anthropic 5-minute TTL expiry during long `bash` calls and human pauses (FreeHand gotcha).** FreeHand hardcodes `{"type": "ephemeral"}` (5-minute TTL). Any `bash` command or interactive pause over 5 minutes expires the entire Anthropic prompt cache before the next turn. Fix in `barehand`: support `cache_ttl: "5m" | "1h"` (sending `{"type": "ephemeral", "ttl": "1h"}` and billing at the 1h write rate when configured) and support OpenAI's `prompt_cache_retention: "24h"` on Responses endpoints.
5. **Rust JSON key-order drift and dropped vendor fields (Rust-specific gotcha).** Standard Rust `HashMap` randomizes key order per process (`RandomState`), and a model script running `jq -S`, Python, or Go against `transcript.json` can reorder keys inside untouched earlier items and silently invalidate prefix caches byte-for-byte. Equally dangerous, strongly typed Rust structs silently drop unknown vendor fields (`extra_content.google.thought_signature` on Gemini, `reasoning_details` on OpenRouter, `encrypted_content` on OpenAI). Fix in `barehand`: store `items` as raw `Vec<serde_json::Value>` (using `serde_json`'s `preserve_order` for readable on-disk `transcript.json`), canonicalize every JSON object's keys recursively into sorted `BTreeMap` order on the cloned wire copy right before tracing and sending, and ban `HashMap` in serialized paths. This preserves every unknown vendor field while making wire prefix bytes immune to key-order shuffling by model scripts.
6. **Prefix immutability.** Never inject ticking clocks, turn counts, or mutable notes into `prompt.md`, `tools`, or `msg[0]`. Compute `<environment>` once at session creation. Keep every dynamic notice (`status_line`, progress reminders, edit confirmations) strictly append-only at the tail of `items`.
7. **No-op reformat edit noise (FreeHand gotcha).** FreeHand triggers an edit event, sets `edited_pending = true`, and injects a harness note whenever `transcript.json`'s raw byte SHA changes, even if a script only changed whitespace or indentation. Checking structural JSON equality after a SHA mismatch suppresses false edits and avoids unnecessary token churn.
8. **Per-turn cache visibility and factual prompt description.** FreeHand's status line reports only cumulative `total in X (cached Y)`, hiding a single turn's cache miss inside lifetime averages. Reporting last-turn cached percentage and cache-write tokens in the status line, combined with the optional 1-sentence `prompt_cache_hint` describing prefix-matching behavior, lets frontier models observe cache economics directly and prefer tail edits or batched stage collapses without adding prescriptive rules.
9. **Automatic unexpected-cache-miss prefix diffing.** On any append-only turn where no transcript edit occurred (`!edited_pending`), elapsed time since the previous call is within the configured cache TTL, and the prior input exceeded the model's minimum cache threshold, check whether `last_cached_tokens == 0` (or dropped below 50% of the prior cached prefix). When an unexpected miss occurs, diff the canonical wire payload against the previous request stored in `CallTrace` and write an `unexpected_cache_miss` record to `journal.jsonl` and `harness.log` with either the first diverging item index and byte offset or `wire_prefix_identical: true` (proving upstream cache eviction rather than harness serialization drift).

### Provider-specific wire rules

1. **OpenAI Responses (`openai-responses`)**
   - Send `store: false`, `include: ["reasoning.encrypted_content"]`, and optional `prompt_cache_retention`.
   - On send, strip `id` from `message`, `reasoning`, and `function_call` items (pooled connections reject item IDs minted on another connection when `store: false`), and drop any `reasoning` item lacking `encrypted_content`.
   - Append harness notes with `role: "developer"`.
   - For cache affinity, send both `prompt_cache_key: session_id` in the body and `session_id: UUID(session_id)` as an HTTP header.
   - Pair missing tool outputs immediately after the contiguous run of `function_call` and `function_call_output` items.

2. **Anthropic Messages (`anthropic`)**
   - Send `x-api-key` (never `Authorization: Bearer` for API keys, because Anthropic-compatible endpoints require `x-api-key`), `anthropic-version`, and explicit `User-Agent: barehand/<version>` over direct HTTP + SSE without requiring a Python SDK. Do not send `anthropic-beta` block-binding headers so signed thinking blocks remain verifiable across transcript edits.
   - Use adaptive thinking (`thinking: {"type": "adaptive"}`, `output_config: {"effort": effort}`, or `{"type": "disabled"}` when effort is `"none"` or `"off"`) on current models. Preserve `thinking` and `redacted_thinking` blocks with their signatures in `transcript.json`.
   - On send, drop `thinking` blocks lacking `signature`, `redacted_thinking` lacking `data`, empty `text` blocks, and messages left with empty content.
   - Append harness notes and status lines as `role: "user"` (Anthropic natively accepts consecutive `role: "user"` messages), avoiding FreeHand's mid-conversation `role: "system"` downgrade hazard and prefix cache busts.
   - Apply the 4-slot cache breakpoints (top-level automatic, sticky `msg[0]`, pinned stride milestone, and previous turn end) on a cloned wire copy only; never write `cache_control` back into `transcript.json`.
   - Pair missing tool outputs by inserting a `role: "user"` message containing `tool_result` blocks (`is_error: true`) right after the `assistant` message with the dangling `tool_use` blocks. If `stop_reason` is `max_tokens` or `refusal`, mark emitted `tool_use` calls invalid so truncated arguments are never executed.

3. **OpenAI Chat Completions (`openai-chat`)**
   - Prepend `{"role": "system", "content": prompt}` on send (`transcript.json` holds only non-system messages). Append harness notes with `role: "user"`.
   - On send, drop empty assistant messages (no `content`, no `tool_calls`, and no sent reasoning), coerce `content: null` on assistant messages to `""`, and flatten any non-string `role: "tool"` `content` (such as content-part arrays written by the model) to a plain string without mutating `transcript.json`.
   - Send `stream_options: {"include_usage": true}` when streaming. If an endpoint returns HTTP 400 mentioning `stream_options`, disable it for the session and retry once.
   - Send `prompt_cache_key: session_id` when configured on OpenAI-compatible hosts that accept it (and `x-session-id` on OpenRouter).
   - Preserve vendor-specific reasoning fields (`reasoning_content`, `reasoning`, and `reasoning_details`) and extra tool-call fields (such as Gemini `extra_content.google.thought_signature`) across tool-call turns for endpoints that expect interleaved reasoning, and strip them for generic servers that reject unknown assistant fields.
   - Map `reasoning_effort` to the target host and model's expected schema (`reasoning_effort`, `thinking`, `enable_thinking`, or OpenRouter's `reasoning.effort`), letting `request_extra` override any generated field.
   - On Mistral endpoints, deterministically remap tool call IDs to 9 alphanumeric characters and insert a short assistant bridge message if a `user` message immediately follows a `tool` message.
   - On OpenRouter Anthropic routes, mark `cache_control: {"type": "ephemeral"}` on message 0 and the final message.
   - Pair missing tool outputs immediately after their `assistant` message as `role: "tool"` messages.

### Cross-provider transcript conversion

To support switching models across APIs mid-session, convert `transcript.json` through a hub-and-spoke translator using the Responses item schema as the hub. Drop non-transferable encrypted reasoning and thinking blocks, remap tool call IDs to provider constraints (such as Anthropic's `[A-Za-z0-9_-]` requirement), convert image blocks, clear `cache_anchors` and `edited_pending`, reload `prompt.md` so `{image_part}` reflects the new format, and queue a harness note telling the model its transcript format changed.

### Transport, retries, and immediate cancellation

- **Layered retry policy.**
  1. Request layer (`request_max_retries`, default 4): Retry pre-stream HTTP 5xx (unless non-retryable or context overflow) and pre-stream transient network errors with jittered exponential backoff (`0.2s * 2^attempt * uniform(0.9, 1.1)`), honoring `Retry-After` headers. Fail immediately on TLS certificate errors. Fail after 3 attempts on `ConnectionRefused` against localhost (`127.x`, `localhost`, `::1`, or `0.0.0.0`) because waiting will not start a local server.
  2. Stream layer (`stream_max_retries`, default 5): Retry mid-stream drops (`StreamInterrupted`), retryable stream errors (`StreamFailure`), HTTP 408, HTTP 409, HTTP 429 rate limits, and HTTP 5xx carrying `Retry-After`. On HTTP 401 with OAuth or cloud credentials, force one token refresh before failing. On malformed JSON response bodies, retry once.
  3. Connection layer (`unbounded_connection_retries`, default true): For network-down or DNS failures after request retries exhaust, keep retrying with exponential backoff (`5s * 2^min(n, 4)`, capped at 60s) until recovered or cancelled, bounded only if `retry_budget_s` is explicitly configured.
  4. Non-retryable fail-fast codes: Never retry authentication, permission, invalid request, model not found, quota exhaustion, billing hard limit, context length exceeded, or content policy codes.
- **Immediate cancellation.** Await every HTTP connect, header read, and SSE chunk read inside `tokio::select!` with a `tokio_util::sync::CancellationToken`. Dropping the `reqwest` response future cancels the underlying TCP and TLS stream immediately without needing socket monkey-patching.
- **Stream and non-stream completeness checks.** Never accept an SSE stream that closes before its terminal event (`response.completed` or `response.incomplete`, Anthropic `message_stop` with a non-empty `stop_reason`, or Chat `[DONE]` or `finish_reason`). For non-streamed HTTP 200 JSON responses (or servers that ignore `stream: true`), validate that the body is a JSON object with no `error` key and represents a finished reply (`Responses`: `status` is `"completed"` or `"incomplete"` and `output` is an array; `Chat`: `choices[0].message` is an object and `finish_reason` is non-null). Classify JSON `error` bodies as `StreamFailure` and unfinished or non-object bodies as `StreamInterrupted` so partial outputs are retried and never committed to `transcript.json`.
- **Retry-After and credential hygiene.** Parse `Retry-After` HTTP headers as either numeric seconds or IMF-fixdate (RFC 2822) timestamps, and also honor `retry_after_ms` inside JSON SSE error payloads. Never send session OAuth tokens to a custom or local `api_base`, and never persist API keys or bearer tokens into `config.json`, `transcript.json`, logs, or call traces.
- **Optional WebSocket mid-turn steering.** For interactive sessions on endpoints supporting WebSocket Responses (`response.create` and `response.steer`), open a WebSocket via `tokio-tungstenite` and forward queued text-only user messages mid-turn. On handshake refusal (other than 401, 429, or 5xx) or proxy and firewall failure, disable WebSockets for the remainder of the session and fall back transparently to HTTPS SSE.

## 8. Rust implementation blueprint

Structure `barehand` as a small Cargo workspace or single crate with a clean split between the core runtime library and frontends.

### Crate choices

- Async runtime and cancellation: `tokio` (features: `rt-multi-thread`, `macros`, `process`, `time`, `signal`, `fs`, `io-util`) and `tokio-util` (`CancellationToken`).
- HTTP, TLS, and SSE: `reqwest` with `rustls-tls-native-roots` (uses the OS CA store on macOS and Linux and honors `SSL_CERT_FILE` and `SSL_CERT_DIR` without OpenSSL dynamic-linking issues), `eventsource-stream` (or a ~40-line byte-line SSE parser for full control over custom retry and framing quirks), and `futures-util`. Always set `User-Agent: barehand/<version>`.
- JSON and deterministic ordering: `serde`, `serde_json` with `features = ["preserve_order"]`, and `indexmap`.
- Hashing, IDs, and locking: `sha2`, `hex`, `uuid` (`v4`), `base64`, `fs2` (advisory `flock`), `libc` (for `killpg` on Unix), `glob-match` (for `shell_environment_policy`), and `clap` (CLI argument parsing).
- Optional crates for outer layers: `tokio-tungstenite` (WebSocket steering), `ratatui` and `crossterm` (interactive TUI), `axum` (optional local web UI).

### Module layout

```text
src/
  main.rs               # CLI entrypoint (headless -p, interactive, resume, mcp)
  lib.rs                # Re-exports for integration tests
  config.rs             # Config defaults, overlay loading, validation, pricing table
  session.rs            # Session dir creation, atomic writes, flock, sync, context_block
  transcript.rs         # Editable transcript loader, SHA + structural diff, rollback, image view classifier
  bash.rs               # Process-group execution, file-backed stdio, truncation, shellenv, hooks
  agent.rs              # Core ReAct loop, stop conditions, recovery cascade, meter formatting
  calltrace.rs          # External content-addressed blobs.jsonl + prefix-delta requests.jsonl
  providers/
    mod.rs              # Provider trait, NormalizedResponse, retry/backoff runner, cross-provider convert
    responses.rs        # OpenAI Responses API (SSE + optional WebSocket steering)
    anthropic.rs        # Anthropic Messages API (sticky+rolling cache breakpoints, path image materializer)
    chat.rs             # OpenAI-compatible Chat Completions (interleaved reasoning, vendor extras)
  extensions/
    compaction.rs       # Opt-in rolling summarization (disabled by default)
    progress.rs         # Opt-in silence-budget reminders
    snapshots.rs        # Optional per-turn private git undo checkpoints
    mcp.rs              # Optional CLI-bridged MCP client (stdio + streamable HTTP)
```

## 9. Optional extensions outside the core loop

Keep these features optional and decoupled from the minimal runtime so headless benchmark parity is never compromised.

1. **Opt-in rolling compaction (`compaction.enabled = false` by default).** When enabled, trigger when estimated or checkpointed context tokens exceed `min(threshold_tokens, context_window - reserve_tokens)` or on overflow error. Find a cut boundary that preserves `keep_recent_tokens` without splitting a tool-call and tool-result group or a Responses assistant item group. Run summarization through an isolated request with `tools = []`, no steering, and shared cancellation and accounting. Before replacing `self.items`, reject summaries that fail to reduce token count and abort if `transcript.json`'s SHA changed while summarizing (concurrent edits win). Archive the original transcript to `log/outputs/compaction-*.json` and set `edited_pending = true`.
2. **Opt-in progress reminders (`progress_updates`).** Off by default headless, on interactive. Track a per-user-turn silence budget (`5` tool-only turns without assistant text or `60` seconds elapsed, max `3` reminders per user turn, resetting on any non-empty assistant text). Reminders ride the next existing model request as a harness note and never make a separate API call.
3. **Per-turn filesystem undo snapshots.** Maintain one private git directory per working directory (`--git-dir=... --work-tree=...`), borrowing the project's existing objects via `objects/info/alternates` (read-only) without modifying the project's git repository. Exclude `.gitignore` entries, files over 1 MB, and common cache directories (`node_modules/`, `.venv/`, and `__pycache__/`). Run pre-turn checkpointing on a background task so the first model request starts immediately, using `tools_gate` to block only the first `bash` execution until the snapshot finishes.
4. **CLI-bridged MCP client.** Expose `barehand mcp tools <server> [tool]` and `barehand mcp call <server> <tool> '<json>'` over stdio (with an optional idle-timeout 0600 Unix-socket daemon for stateful servers) and streamable HTTP, expanding `${ENV_VAR}` in headers and environment maps. Save binary image or audio tool outputs to temp files, sanitizing MIME subtypes against `^[a-z0-9]{1,10}$` (falling back to `.bin` to prevent path traversal), and print their paths so the model can inspect them via `bash` or `transcript.json`.

## 10. Offline verification matrix

Validate the implementation entirely offline using local `tokio` mock HTTP and SSE servers (`axum` or `wiremock`). Never call live model APIs from automated tests.

| Area | Required test cases |
|---|---|
| Core loop | Multi-turn `bash` execution ending on text-only reply; `max_turns` and `max_cost_usd` stops; `status="incomplete"` continues for another turn with a cutoff note; 3 consecutive empty replies fail cleanly while 1 or 2 recover without polluting history. |
| Transcript editing | Between-turn edit adopted; mid-turn edit via `bash` preserves `tail = items[saved_len..]`; formatting-only whitespace rewrite is ignored without triggering `edited_pending` or a harness note; invalid JSON edit keeps previous items and warns once; HTTP 400, content-422, or stream-validation rejection restores `transcript.last_good.json` and retries; successful turn clears `edited_pending` and updates `last_good`. |
| Caching invariants | Canonical `BTreeMap` wire serialization produces byte-identical prefix bytes even when a model script shuffles JSON object key order inside `transcript.json`; Anthropic places 1 sticky prefix anchor at `msg[0]`, 1 pinned 20-message stride milestone, and 1 previous-turn end (plus automatic top-level), persists `cache_anchors` across session resume, counts nested `cache_control` blocks recursively to stay at or below 4, honors `cache_ttl: "1h"` with 1h write pricing, and never flips a cached note's role from `system` to `user` on a subsequent turn; Responses sends `prompt_cache_key`, `session_id` header, and optional `prompt_cache_retention`; status line reports last-turn cached percentage and cache-write tokens; `prompt_cache_hint` appends the factual cache sentence only when enabled; unexpected append-only cache misses log an `unexpected_cache_miss` prefix-diff diagnostic. |
| Image handling | Adding an image part to `transcript.json` triggers image-view classification; bad model-inserted images revert via `edited_pending` while bad user-attached images strip in place; Anthropic wire-only `path` materialization sniffs magic bytes and rejects missing, non-regular, or non-image files without mutating `transcript.json`; Chat image wrapper normalization; API image rejection strips image parts and recovers. |
| Bash execution | `timeout_s` kills entire process group (parent and child processes); `nohup sleep 60 > log 2>&1 &` returns immediately without hanging; output over 40 KB is middle-truncated with full output saved to `log/outputs/`; invalid arguments or out-of-range `timeout_s` return error tool results; `shell_environment_policy` filters secrets while still setting `BAREHAND_SESSION`; `pre_bash` hook blocks command on non-zero exit, handles 1 MB stdin when exiting unread, and returns immediately if it spawns a background process. |
| Crash and interrupt | Restarting a session with an unanswered tool call repairs pairs across Responses, Anthropic, and Chat; cancelling `CancellationToken` kills an active `bash` process group and aborts an in-flight HTTP request before response headers arrive; `interrupted()` closes open calls cleanly. |
| Provider wire | Responses strips item IDs and unsigned reasoning; Anthropic sends `x-api-key` without `block_binding`, drops unsigned thinking blocks and empty text on wire only; Chat drops empty assistant messages, flattens non-string tool results to strings on wire, retries once without `stream_options` on 400, and preserves unknown vendor fields such as Gemini `extra_content.google.thought_signature` and OpenRouter `reasoning_details`; non-streamed unfinished or error HTTP 200 bodies retry without polluting history; cross-provider conversion round-trips tool calls and strips reasoning. |
| Refusals and retries | Safety classifier refusal discards tool calls and stops without retry; non-retryable codes fail fast; localhost `ConnectionRefused` stops after 3 attempts; HTTP 429 honors numeric and HTTP-date `Retry-After` plus SSE `retry_after_ms`; stream cutoff before terminal event retries. |
| Call trace and locking | Trace directory is created outside `$BAREHAND_SESSION`; `Reader::body(n)` matches recorded request SHA byte-for-byte including restored Anthropic cache points; concurrent process acquiring `.state/session.lock` fails with `SessionBusy`; cross-process `sync()` reloads cleanly without logging a false transcript edit. |
