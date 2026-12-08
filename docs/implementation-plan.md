# Implementation plan: barehand

This plan translates [docs/design-spec.md](design-spec.md) into concrete Rust types, wire state machines, Cargo dependencies, phased milestones, and an audit traceability checklist so an engineering agent can build `barehand` end to end without ambiguity.

## 1. Scope and delivery phases

Build `barehand` in two tiers so the core benchmark-ready harness lands cleanly before interactive extras:

- **Core v1 (Phases 0 through 6):** Static Rust binary supporting headless runs (`barehand -p`), container mode (`BAREHAND_SESSION=/barehand`), interactive CLI with session resume and `Ctrl-C` cancellation, all three model providers (`openai-responses`, `anthropic`, and `openai-chat`), cross-provider transcript conversion, editable `transcript.json` with rollback and image viewing, hardened prompt caching, external lossless call traces, `shell_environment_policy`, user hooks, and a full offline mock-server test suite.
- **Optional extensions (Phase 7):** Opt-in rolling compaction (`compaction.enabled = false` by default), progress reminders, private git undo snapshots, CLI-bridged MCP client, and OpenAI WebSocket mid-turn steering.

## 2. Cargo configuration and static build targets

Initialize a single Cargo crate at `~/prj/barehand` (keeping `lib.rs` cleanly separated from `main.rs` so integration tests import the full runtime directly).

```toml
[package]
name = "barehand"
version = "0.1.0"
edition = "2021"
rust-version = "1.80"
license = "MIT"

[dependencies]
base64 = "0.22"
chrono = { version = "0.4", default-features = false, features = ["clock"] }
clap = { version = "4.5", features = ["derive", "env"] }
fs2 = "0.4"
futures-util = "0.3"
glob-match = "0.2"
hex = "0.4"
httpdate = "1.0"
indexmap = { version = "2.6", features = ["serde"] }
libc = "0.2"
rand = "0.8"
regex = "1.11"
reqwest = { version = "0.12", default-features = false, features = ["json", "stream", "rustls-tls-native-roots"] }
serde = { version = "1.0", features = ["derive"] }
serde_json = { version = "1.0", features = ["preserve_order"] }
sha2 = "0.10"
tempfile = "3.14"
thiserror = "2.0"
tokio = { version = "1.41", features = ["rt-multi-thread", "macros", "process", "time", "signal", "fs", "io-util"] }
tokio-util = { version = "0.7", features = ["rt"] }
uuid = { version = "1.11", features = ["v4"] }

[dev-dependencies]
axum = "0.7"
tokio-stream = "0.1"

[profile.release]
lto = "thin"
strip = true
```

### Build and lint invariants

- **Canonical wire JSON and readable disk JSON.** Enable `serde_json`'s `preserve_order` feature (`IndexMap`) so `transcript.json` stays human-readable on disk while holding arbitrary `serde_json::Value` items without dropping unknown vendor fields. Before recording to `CallTrace` and transmitting over HTTP, pass the cloned request body through a recursive `canonicalize_json(&Value)` helper that sorts every JSON object's keys via `BTreeMap`, making wire bytes 100% immune to key-order shuffling when a model script rewrites `transcript.json` (for example with `jq -S` or Python). Add a `clippy.toml` `disallowed-types` rule warning against `std::collections::HashMap` in `src/providers/` and `src/transcript.rs`.
- **System TLS roots.** Use `reqwest` with `rustls-tls-native-roots` so macOS Keychain and non-standard Linux CA locations work out of the box and `SSL_CERT_FILE` or `SSL_CERT_DIR` overrides stay respected, while keeping `x86_64-unknown-linux-musl` and `aarch64-unknown-linux-musl` static cross-builds free of OpenSSL dynamic linking.
- **Explicit User-Agent.** Build the shared `reqwest::Client` with `.user_agent(format!("barehand/{}", env!("CARGO_PKG_VERSION")))` so gateways such as Cloudflare do not reject requests.
- **Loopback proxy bypass.** Configure `reqwest::ClientBuilder` to bypass system proxies for `127.0.0.1`, `localhost`, and `::1` so local gateways (LiteLLM, Ollama) and offline test servers never route through corporate proxies.

## 3. Core Rust types and contracts

Define these core types before writing loop or provider logic so modules compile against stable interfaces.

### Configuration and state (`src/config.rs`, `src/session.rs`)

```rust
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum ProviderKind {
    OpenaiResponses,
    Anthropic,
    OpenaiChat,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum CacheTtl {
    #[serde(rename = "5m")]
    FiveMin,
    #[serde(rename = "1h")]
    OneHour,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PricingRate {
    pub input: f64,
    pub cached_input: f64,
    pub cache_write: Option<f64>,
    pub cache_write_1h: Option<f64>,
    pub output: f64,
    pub long: Option<Box<PricingRate>>,
    pub long_above: Option<u64>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Meta {
    pub turn: u64,
    pub t0: f64,
    pub elapsed_s: f64,
    pub status: String,
    pub finish_summary: Option<String>,
    pub model_calls: u64,
    pub input_tokens: u64,
    pub cached_tokens: u64,
    pub cache_write_tokens: u64,
    pub output_tokens: u64,
    pub reasoning_tokens: u64,
    pub cost_usd: f64,
    pub cost_known: bool,
    pub last_context_tokens: u64,
    pub last_cached_tokens: u64,
    pub last_cache_write_tokens: u64,
    pub model_latency_s: f64,
    pub throttle_waits: u64,
    pub throttle_wait_s: f64,
    pub tool_calls: u64,
    pub bash_calls: u64,
    pub transcript_edits: u64,
    pub crashes: u64,
    pub transcript_sha: String,
    pub transcript_edit_pending: bool,
    pub cache_anchors: Vec<usize>,
    pub session_id: String,
    pub auth: Option<String>,
    pub version: String,
}
```

Overlay `config.json` onto `Config::defaults()` field by field using `serde_json::Value` merge before deserializing, so partial user configs preserve all defaults. Validate `bash_timeout_s` (`1..=86400`), `request_max_retries` (`0..=100`), `stream_max_retries` (`0..=100`), and optional `compaction` budgets on load.

### Editable transcript store (`src/transcript.rs`)

```rust
pub struct TranscriptStore {
    pub path: PathBuf,
    pub last_good_path: PathBuf,
    pub items: Vec<serde_json::Value>,
    pub transcript_sha: String,
    pub saved_len: usize,
    pub saved_bytes: usize,
    pub edited_pending: bool,
    pub context_est: Option<u64>,
}

pub enum EditOutcome {
    Unchanged,
    NoOpReformat,
    Invalid { error: String },
    Adopted {
        old_items: Vec<serde_json::Value>,
        new_items: Vec<serde_json::Value>,
        tail_kept: usize,
        tokens_before: Option<u64>,
        tokens_after_est: Option<u64>,
        images_before: usize,
        images_after: usize,
        viewed: Option<Vec<ImageInfo>>,
    },
}
```

Key behaviors in `TranscriptStore`:

1. `save(good: bool)` serializes `json!({ "items": self.items })` with 1-space pretty indentation plus trailing newline (`serde_json::Serializer::with_formatter` using `PrettyFormatter::with_indent(b" ")`), writes atomically via sibling temp file and `rename`, updates `transcript_sha`, `saved_len`, and `saved_bytes`, and copies to `last_good_path` only when `good && !self.edited_pending`.
2. `load_if_edited(last_context_tokens: u64, when: &str)` checks SHA-256 of raw file bytes first. If unchanged, returns `EditOutcome::Unchanged`. If changed, slices `tail = self.items[self.saved_len..].to_vec()`, parses either `{"items": [...]}` or bare `[...]` validating every element is a JSON object, and compares `parsed == self.items[..self.saved_len]`. Equal parsed items update `transcript_sha` and return `EditOutcome::NoOpReformat`. Otherwise adopt `parsed + tail`, set `edited_pending = true`, compute `viewed_images()` (only when `when != "between turns"`), and compute `estimate_tokens()` using non-image JSON char ratio plus `1500` tokens per image.
3. `restore_last_good()` reads `last_good_path`, replaces `self.items`, clears `self.edited_pending`, and resets `self.context_est = None`.

### Provider trait and normalized response (`src/providers/mod.rs`)

```rust
pub struct Usage {
    pub input_tokens: u64,       // Always inclusive of cached + cache_write
    pub cached_tokens: u64,
    pub cache_write_tokens: u64,
    pub output_tokens: u64,
    pub reasoning_tokens: u64,
    pub reported_cost_usd: Option<f64>,
}

pub struct NormalizedResponse {
    pub output: serde_json::Value,   // Array for Responses/Anthropic, assistant Object for Chat
    pub usage: Usage,
    pub model: Option<String>,
    pub status: ResponseStatus,      // Completed | Incomplete
    pub incomplete_details: Option<serde_json::Value>,
    pub refusal: Option<serde_json::Value>,
    pub stop_reason: Option<String>,
}

pub struct ToolCall {
    pub call_id: String,
    pub name: String,
    pub arguments_json: String,
    pub invalid_reason: Option<String>,
}

pub enum ModelErrorKind {
    HttpStatus { status: u16, body: String, retry_after: Option<Duration> },
    StreamFailure { code: Option<String>, body: String, retry_after: Option<Duration> },
    StreamInterrupted { message: String },
    Connection { message: String, is_local_refused: bool, is_tls_cert: bool, is_network_down: bool },
    JsonDecode { message: String },
    AuthMissing { message: String },
    Cancelled,
}
```

Implement `ModelError::rejects_transcript_edit(&self) -> bool` directly on the error type using the exact rules from Section 4 of `design-spec.md`: HTTP 400, HTTP 422 with content-schema regex `\b(?:messages|input)(?:\[\d+\]|\.\d+)\.content\b` plus `\b(?:missing field|invalid type|unknown variant|unknown field)\b`, or HTTP 200 stream validation error with code `validation_error` or `invalid_request_error` matching unpaired tool calls.

## 4. Provider wire protocols and SSE state machines

### Shared SSE line parser (`src/providers/sse.rs`)

Write a dedicated ~60-line async SSE framer over `reqwest::Response::bytes_stream()` instead of relying on opaque third-party wrappers:

1. Maintain a `Vec<u8>` buffer, reading chunks inside `tokio::select!` with `tokio::time::timeout(idle_timeout, stream.next())` and `cancel_token.cancelled()`.
2. Split complete lines on `\n` (stripping trailing `\r`). Ignore lines starting with `:`.
3. Track `current_event: Option<String>` and `data_lines: Vec<String>`. Parse `field:value` (stripping a single leading space from `value`).
4. On an empty line, if `data_lines` is non-empty, emit `SseFrame { event: current_event.take(), data: data_lines.join("\n") }` and clear `data_lines`. At EOF, flush any remaining `data_lines`.
5. Never treat a closed stream without a provider terminal event as success.

### OpenAI Responses (`src/providers/responses.rs`)

- **Endpoint and headers:** `POST {api_base}/responses` with `Content-Type: application/json`, optional `Authorization: Bearer <token>`, and when `prompt_cache_key` is true, `session_id: <uuid-hyphenated>` header plus `"prompt_cache_key": meta.session_id` in the JSON body.
- **Wire sanitization (on cloned `items` only):** Drop any item where `type == "reasoning"` and `encrypted_content` is missing or empty. Remove the `"id"` key from items where `type` is `"message"`, `"reasoning"`, or `"function_call"`.
- **Body fields:** `model`, `instructions`, `input`, `tools`, `parallel_tool_calls`, `reasoning: {"effort": ...}` (plus optional `"summary"`), `store: false`, `include: ["reasoning.encrypted_content"]`, `stream`, optional `max_output_tokens`, optional `service_tier`, optional `prompt_cache_retention`.
- **SSE state machine:**
  - Collect `(output_index, item)` pairs from `response.output_item.done`.
  - Forward `response.output_text.delta` and `response.reasoning_summary_text.delta` to the stream observer.
  - On `response.completed` or `response.incomplete`, sort collected items by `output_index` into `final["output"]` (if any arrived) and return `NormalizedResponse`.
  - On `response.failed` or `error`, parse `code`, `body`, and optional `retry_after_ms` and return `StreamFailure`.
  - If the stream hits `[DONE]` or EOF before `response.completed` or `response.incomplete`, return `StreamInterrupted`.
- **Non-stream JSON validation:** Reject non-object JSON or objects containing `"error"` (as `StreamFailure`) or objects where `status` is neither `"completed"` nor `"incomplete"` or `output` is not an array (as `StreamInterrupted`).
- **`pair_calls`:** Collect answered `call_id`s from `type == "function_call_output"`. Walk `items` tracking open `function_call` IDs; whenever a non-call, non-output item (or end of list) is reached while `pending` is non-empty, emit `function_call_output` items for every pending ID right there.

### Anthropic Messages (`src/providers/anthropic.rs`)

- **Endpoint and headers:** `POST {api_base}/v1/messages` with `x-api-key: <token>` (never `Authorization: Bearer` for API keys), `anthropic-version: 2023-06-01`, `Content-Type: application/json`, and `User-Agent: barehand/<version>`. Do not emit `anthropic-beta` block-binding headers.
- **Cache-stable harness notes:** Always append harness notes and status lines as `{"role": "user", "content": [{"type": "text", "text": text}]}`. Never emit mid-conversation `role: "system"` messages, eliminating both HTTP 400 ordering errors and retroactive wire role flips.
- **Wire sanitization (on cloned `messages` only):**
  1. Drop content blocks where `type == "thinking"` and `signature` is missing or empty, `type == "redacted_thinking"` and `data` is missing or empty, or `type == "text"` and `text` is empty. Drop any message whose `content` becomes empty.
  2. Materialize local `{"type": "image", "path": "..."}` blocks (including nested inside `tool_result.content`): reject NUL bytes, check `fs::metadata(&path)?.is_file()` (avoiding FIFOs and device nodes), read first 12 bytes to sniff PNG, JPEG, GIF, or WEBP magic bytes, base64-encode on success, or replace with `{"type": "text", "text": "[harness] image not sent: <reason>"}` while keeping any `cache_control` key intact.
- **4-slot cache breakpoints (`cache_points`):**
  1. Count existing `"cache_control"` keys recursively across all `messages` (including nested `tool_result.content`), `system`, and `tools`. Let `budget = 4usize.saturating_sub(1 + used)` (reserving 1 slot for top-level `"cache_control"`).
  2. Determine up to 3 candidate indices strictly less than `messages.len() - 1` (because the top-level automatic breakpoint covers the final message):
     - Slot 2 (sticky prefix anchor): index `0` if `estimate_tokens(system + tools + msg[0]) >= min_cache_tokens(model)` (default 1,024 for Sonnet, 2,048 for Opus and Haiku, configurable).
     - Slot 3 (pinned stride milestone): let `stride = cfg.cache_stride.max(1)` (default `20`); if `messages.len() > stride + 1`, let `milestone = (messages.len() - 2) - ((messages.len() - 2) % stride)` (stays pinned at 20, 40, 60 across turns so multi-turn subtask collapses hit a warm anchor).
     - Slot 4 (previous turn end): `meta.cache_anchors.last()` mapped to `min(end.saturating_sub(1), messages.len().saturating_sub(2))` (covers 1-turn tail edits such as screenshot viewing and removal).
  3. For each candidate index (ordered `[sticky, milestone, prev_end]`), if `messages[i]` is not cacheable (must have `role` in `"user"` or `"assistant"`, `content` as non-empty array whose last block is neither `"thinking"`, `"redacted_thinking"`, empty `"text"`, nor already carrying `"cache_control"`), walk `i` downward until a cacheable message is found. Deduplicate, cap at `budget`, sort ascending, and mark `content.last_mut().unwrap()["cache_control"] = cache_control_obj(cfg.cache_ttl)`.
  4. Top-level body carries `"cache_control": {"type": "ephemeral"}` (or `{"type": "ephemeral", "ttl": "1h"}` when `cache_ttl == CacheTtl::OneHour`).
  5. On accepted response, record `wire_messages.len()` in `meta.cache_anchors` (keeping the most recent distinct values, persisted in `meta.json`).
- **SSE state machine:**
  - `message_start`: capture `model` and initial `usage` (`input_tokens`, `cache_read_input_tokens`, `cache_creation_input_tokens`).
  - `content_block_start`: allocate block at `index` (`text`, `thinking`, `redacted_thinking`, or `tool_use` with `id` and `name`).
  - `content_block_delta`: append `text_delta`, `thinking_delta`, `signature_delta`, or accumulate raw JSON string for `input_json_delta`.
  - `content_block_stop`: for `tool_use`, parse accumulated JSON string into `input` object (default `{}` if empty; keep raw error marker if malformed so `digest` returns a validation tool result rather than crashing).
  - `message_delta`: capture `stop_reason`, `stop_details`, and updated `usage.output_tokens`.
  - `message_stop`: verify `stop_reason` is non-empty (if missing or stream ended early, return `StreamInterrupted`).
  - Normalize `usage.input_tokens = raw_input + cache_read + cache_creation`.
- **Cutoff tool-use protection:** If `stop_reason` is `"max_tokens"` or `"refusal"`, mark every emitted `tool_use` with `invalid_reason = Some("the response was cut off before this call was complete; it was not run")`.

### OpenAI Chat Completions (`src/providers/chat.rs`)

- **Endpoint and headers:** `POST {api_base}/chat/completions` with `Content-Type: application/json`, optional `Authorization: Bearer <token>`, and `x-session-id: <uuid>` on `openrouter.ai`.
- **Wire sanitization (on cloned `messages` only):**
  1. Prepend `{"role": "system", "content": prompt}`.
  2. Normalize malformed or cross-format image blocks (`input_image`, Anthropic `image`, or doubly-nested `image_url`) into `{"type": "image_url", "image_url": {"url": ...}}` preserving `detail` and `cache_control`.
  3. On `role == "assistant"`: strip `reasoning_content`, `reasoning`, and `reasoning_details` unless `send_reasoning` is active for this host and model; drop the message entirely if `content`, `tool_calls`, and sent reasoning are all empty; coerce `content: null` to `""`; backfill `reasoning_content: ""` on tool-call turns for DeepSeek, Kimi, and GLM hosts when required.
  4. On `role == "tool"`: flatten non-string `content` (such as content-part arrays) into plain text without mutating `transcript.json`.
  5. On Mistral hosts and models: remap `tool_calls[*].id` and `tool_call_id` deterministically to 9 alphanumeric chars and insert `{"role": "assistant", "content": "Done."}` if a `user` message directly follows a `tool` message.
  6. On OpenRouter Anthropic routes: attach `cache_control: {"type": "ephemeral"}` to message 0 and the final message on the wire copy.
- **SSE state machine:** Accumulate `delta.content`, `delta.reasoning_content` (or `delta.reasoning`), indexed `delta.reasoning_details`, and indexed `delta.tool_calls`, copying any unknown keys on `tc` (such as Gemini `extra_content.google.thought_signature`) into the accumulated tool call object. Require `[DONE]` or a non-null `finish_reason` before returning.
- **`stream_options` fallback:** If HTTP 400 mentions `stream_options`, flip an in-memory flag `no_stream_options = true` for the session and retry once immediately.

### Three-layer retry and error-detail engine (`src/providers/retry.rs`)

Implement the exact nested retry hierarchy:

1. **Inner request loop** (`0..=request_max_retries`, default 4): catches pre-stream HTTP 5xx (excluding `NON_RETRYABLE_CODES` and context overflow) and pre-stream network errors. Fails immediately on TLS certificate errors and after 3 tries on localhost `ConnectionRefused`.
2. **Outer stream loop** (`0..=stream_max_retries`, default 5): catches `StreamInterrupted`, retryable `StreamFailure` (failing fast on `NON_RETRYABLE_CODES`, `image_input_error`, overflow, or `edited_pending && rejects_transcript_edit()`), HTTP 408, HTTP 409, HTTP 429 rate limits, HTTP 5xx carrying `Retry-After`, and one retry on `JsonDecode`. On HTTP 401 with refreshable OAuth credentials, forces one refresh.
3. **Connection recovery branch** (when `unbounded_connection_retries == true`): on `is_network_down` errors (DNS failure, `ENETDOWN`, `ENETUNREACH`, `EHOSTUNREACH`, connection drop), backs off `min(5.0 * 2^min(n, 4), 60.0)` seconds until recovered, cancelled, or `retry_budget_s` is exceeded.
4. **Error message extraction (`error_detail`):** Unwrap nested JSON error bodies recursively (handling gateways like LiteLLM that embed upstream `{"error": {"message": "..."}}` inside an outer error string), HTML `<title>` tags, and plain text capped at 400 chars.
5. **`Retry-After` parser:** Parse positive finite floats, `httpdate::parse_http_date` timestamps (clamped at `>= 0`), and JSON `retry_after_ms` fields.

## 5. Phased implementation roadmap

Execute phases strictly in order. Do not advance until every test listed under the current phase passes with `cargo test` and `cargo clippy --all-targets -- -D warnings`.

### Phase 0: Crate bootstrap, config, session storage, and locking

- **Create:** `Cargo.toml`, `.gitignore`, `clippy.toml`, `src/lib.rs`, `src/config.rs`, `src/session.rs`, `src/prompt.md` (embedded via `include_str!`).
- **Build:**
  - Atomic JSON write helper (`write_json_atomic`) using `tempfile::NamedTempFile::new_in(parent)` + `persist(path)`.
  - Advisory non-blocking session lock (`SessionLock` wrapping `fs2::FileExt::try_lock_exclusive`) with `SessionBusy` error.
  - `Config` default table, JSON overlay merging, validation, built-in pricing table with `base_model()` prefix stripping and 5m, 1h, and long-context tier billing.
  - `Session::create()` generating session ID (`YYYYMMDD-HHMMSS-<6hex>`), writing `prompt.md`, `config.json`, `session.json`, `.state/`, `log/outputs/`.
  - `context_block()` assembling `<environment>` (using `git -c core.fsmonitor=false`), user `AGENTS.md`, trust-gated project `AGENTS.md` or `CLAUDE.md` (git root down to `cwd`), trust-gated `SKILL.md` frontmatter index, and user-only `<mcp_servers>` note.
- **Exit tests (`tests/phase0_session.rs`):**
  - Atomic write survives simulated interruption without corrupting existing file.
  - Second lock on same session dir returns `SessionBusy`.
  - Untrusted folder omits `AGENTS.md` and project skills; trusted folder includes them outermost-first.
  - `base_model()` resolves gateway-prefixed names; 1h TTL and long-context pricing calculate accurately; unknown models set `cost_known = false`; `prompt_cache_hint` appends the factual prefix-cache sentence to `prompt.md` only when enabled; `cache_stride` defaults to `20`.

### Phase 1: Bash execution engine, truncation, shellenv, and hooks

- **Create:** `src/bash.rs`, `src/shellenv.rs`, `src/hooks.rs`.
- **Build:**
  - `filter_env()` implementing `inherit` (`all`, `core`, `none`), `ignore_default_excludes` (`*KEY*`, `*SECRET*`, `*TOKEN*`), `exclude`, `include_only`, and `set`, always setting `BAREHAND_SESSION` afterward.
  - `BashExecutor::run()` validating `command` and `timeout_s` (`1..=86400`), waiting on optional `tools_gate`, running optional `pre_bash` hook, spawning `[shell, "-lc", cmd]` with `.process_group(0)` and file-backed stdout+stderr (`try_clone()`), racing `child.wait()` against timeout and `CancellationToken`, killing process group via `libc::kill(-(pid as i32), libc::SIGKILL)`, reaping child, reading capped at 4 MB (2 MB head + 2 MB tail), UTF-8 char-safe middle truncation at `tool_output_max_chars`, appending trailer `[exit RC, DURs]` or `[killed after Ns timeout]`, and running optional `post_bash` hook.
  - `HookRunner::run_event()` using seeked temporary files for stdin, stdout, and stderr (never pipes), preferring stderr over stdout (capped at 1,000 chars) on non-zero exit.
- **Exit tests (`tests/phase1_bash.rs`):**
  - `timeout_s = 1` kills both shell and spawned child `sleep 30` (verify grandchild PID is dead).
  - `nohup sleep 30 > bg.log 2>&1 &` returns in under 1 second without hanging (clean up child PID in test teardown).
  - Output >40 KB is middle-truncated on valid UTF-8 boundaries (test multi-byte emoji and CJK characters at cut boundary) with full text in `log/outputs/t001_c1.txt`.
  - Invalid `timeout_s` (`0`, `-5`, `999999`, `"soon"`) returns error string without spawning a shell.
  - `shell_environment_policy` scrubs secrets while preserving `BAREHAND_SESSION`.
  - `pre_bash` hook blocks command with stderr (or stdout fallback), handles 1 MB stdin when exiting unread, and returns promptly when spawning a background process.

### Phase 2: Editable transcript store, image inspection, and external call trace

- **Create:** `src/transcript.rs`, `src/calltrace.rs`.
- **Build:**
  - `TranscriptStore` with `preserve_order` JSON, SHA-256 detection, structural equality check for no-op reformatting, mid-turn `tail = items[saved_len..]` preservation, deferred `transcript.last_good.json` promotion, rollback, `viewed_images()` classifier (PNG, JPEG, GIF dimension parsing + 400-char label budget), and `estimate_tokens()` (excluding base64 image bytes + `1500` tokens per image).
  - `CallTrace` writing strictly outside `$BAREHAND_SESSION` (`$BAREHAND_HOME/trace/<id>` or `.<name>.trace`) with content-addressed `blobs.jsonl` and prefix-delta `requests.jsonl` (`keep`, `add`, `frame`, `cache_points`, `sha`, `bytes`), plus `TraceReader::body(n)` and `TraceReader::check(n)`.
- **Exit tests (`tests/phase2_transcript.rs`):**
  - Mid-turn edit preserves current turn's assistant + tool_call + tool_result tail.
  - Whitespace-only reformat of `transcript.json` returns `NoOpReformat` (no edit note, `edited_pending` stays false).
  - Invalid JSON edit keeps prior items, updates SHA so it warns only once.
  - Pure image addition classifies as `viewed` with dimensions; deleting or modifying text returns `viewed = None`.
  - Token estimate scales text bytes and adds 1,500 per image rather than scaling base64 bytes.
  - `TraceReader::check(n)` verifies byte-exact SHA reconstruction across append-only turns, edits, and Anthropic cache points, and confirms trace path is outside session directory.

### Phase 3: SSE parser, retry engine, and OpenAI Responses provider

- **Create:** `src/providers/mod.rs`, `src/providers/sse.rs`, `src/providers/retry.rs`, `src/providers/responses.rs`, `tests/support/mock_server.rs`.
- **Build:**
  - Reusable local `axum` mock HTTP and SSE server harness for all offline provider and runtime tests.
  - Byte-line SSE framer with per-chunk idle timeout and `CancellationToken`.
  - Three-layer retry runner with `NON_RETRYABLE_CODES`, numeric + HTTP-date `Retry-After`, SSE `retry_after_ms`, localhost `ConnectionRefused` 3-try cap, and `error_detail()` recursive unwrapping.
  - `ResponsesProvider` implementing full wire sanitization, `prompt_cache_key`, `session_id` header, `prompt_cache_retention`, SSE + non-stream JSON validation, `digest`, `open_calls`, `pair_calls`, `strip_images`, `strip_reasoning`.
- **Exit tests (`tests/phase3_responses.rs`):**
  - Full SSE streaming assembly + reasoning encrypted_content preservation + wire `id` stripping while keeping `id` in `transcript.json`.
  - Non-streamed HTTP 200 error, `in_progress`, and array bodies retry cleanly.
  - Stream closed before `response.completed` retries without committing partial output.
  - Cancellation token aborts in-flight slow-header HTTP call in under 200ms.
  - Retry classification tests: non-retryable HTTP 400, 401, and 403, localhost refused 3-try cap, 429 numeric and IMF-fixdate `Retry-After`, SSE `retry_after_ms`.

### Phase 4: Core ReAct loop, meter, self-healing cascade, and headless CLI

- **Create:** `src/agent.rs`, `src/main.rs` (headless `-p` and container runner mode).
- **Build:**
  - `Agent::start()`, `Agent::run_headless()`, `Agent::run_turn()` implementing the 11-step loop and 9-step `ModelError` recovery cascade in exact precedence order.
  - Enhanced per-turn meter formatting with last-turn cached % and cache-write count, plus automatic `unexpected_cache_miss` detection: on append-only turns within the configured cache TTL where the prior prefix exceeded the minimum cacheable token count and `last_cached_tokens` drops to `0` (or below 50% of prior cached tokens), diff the canonical wire body against the previous `CallTrace` request and log the first diverging item and byte offset (or `wire_prefix_identical: true`).
  - `journal.jsonl`, `harness.log`, `log/result.md`, and crash handler writing `.state/last_error.txt` with `save_transcript(false)`.
- **Exit tests (`tests/phase4_loop.rs`):**
  - Multi-turn bash loop ending on text-only reply; `max_turns` per-run budget across resumes while preserving cumulative turn numbers; `max_cost_usd` cap.
  - `status == "incomplete"` with no tool calls continues for another turn with cutoff note.
  - 1 or 2 empty completed replies recover silently; 3rd consecutive empty reply exits with error.
  - Safety classifier refusal discards tool calls, writes nothing from the response, and stops without retry.
  - Recovery cascade precedence: effort 400 fails fast; `edited_pending` HTTP 400, content-422, or stream-validation error reverts to `last_good` (including bad model-inserted image); non-edited bad user image strips in place; bad reasoning strips in place; crash with dangling tool call repairs on resume.
  - Unexpected append-only cache miss emits `unexpected_cache_miss` in `journal.jsonl` with `wire_prefix_identical: true` when wire bytes matched, and reports the first diverging index when drift is injected.

### Phase 5: Anthropic Messages, OpenAI Chat Completions, and conversion

- **Create:** `src/providers/anthropic.rs`, `src/providers/chat.rs`, `src/providers/convert.rs`.
- **Build:**
  - `AnthropicProvider` with `x-api-key`, no `block_binding`, adaptive thinking, `role: "user"` cache-stable notes, wire-only `path` image materialization, 4-slot cache breakpoints (automatic top-level + sticky `msg[0]` + pinned `cache_stride` milestone + persisted previous-turn end, recursively counting `cache_control` <= 4), `cache_ttl` (`5m` or `1h`), SSE accumulator requiring non-empty `stop_reason`, and cutoff `tool_use` invalidation.
  - `ChatProvider` with system prompt prepending, empty assistant dropping, `content: null` coercion, non-string tool-result flattening, `stream_options` 400 fallback, `_chat_effort` mapping, interleaved reasoning and vendor extra-field preservation (`thought_signature`, `reasoning_details`), Mistral ID remapping and assistant bridge, OpenRouter cache markers, and image wrapper normalization.
  - Hub-and-spoke `convert(items, src, dst)` via Responses format + `Agent::switch_api()`.
- **Exit tests (`tests/phase5_providers.rs`):**
  - Anthropic 4-slot breakpoints across 25+ messages: keeps sticky `msg[0]` anchor, pins stride milestone at index 20 across messages 22 through 39 without churning, places previous-turn anchor for 1-turn tail screenshot swaps, persists `cache_anchors` across session resume, recursively caps `cache_control` at 4, sends `ttl: "1h"` and bills at 1h rate when configured, keeps identical `role: "user"` bytes on wire when a user follow-up follows a status note, rejects missing, FIFO, and fake-PNG `path` images without mutating `transcript.json`, and refuses to execute `max_tokens`-truncated `tool_use`.
  - Chat drops empty assistant turns, flattens array tool results on wire, preserves Gemini `extra_content.google.thought_signature` and OpenRouter `reasoning_details` verbatim across turns, retries once without `stream_options` on 400, normalizes malformed image blocks, and produces byte-identical canonical wire prefixes even if a script shuffles JSON object key order inside `transcript.json`.
  - Cross-provider conversion round-trips Responses, Anthropic, and Chat tool calls and strips reasoning.

### Phase 6: Interactive CLI, session management, and cross-process sync

- **Create:** `src/cli.rs`, `src/auth.rs` (API key store with `0600` permissions in `$BAREHAND_HOME/auth.json` + env var lookup).
- **Build:**
  - Interactive terminal loop with streaming stdout Markdown and text, `Ctrl-C` wired to `CancellationToken` calling `agent.interrupted()`, slash commands (`/model`, `/new`, `/resume`, `/fork`, `/context`, `/cost`), first-run folder trust prompt stored in `config.json["projects"]`, and cross-process `sync()`.
  - Credential guard ensuring keys are never written to session files, logs, or call traces, and session OAuth tokens never leave official API hosts.
- **Exit tests (`tests/phase6_interactive.rs`):**
  - `Ctrl-C` during bash or model call calls `interrupted()`, closes open tool calls, and leaves session resumable.
  - Cross-process `sync()` reloads a turn saved by a second process without flagging a manual edit.
  - `fork()` copies transcript, journal, and meta cleanly into a new session without modifying the source.
  - Credential non-leakage check across `config.json`, `transcript.json`, `journal.jsonl`, `harness.log`, and external `trace/`.

### Phase 7: Optional extensions (post-v1)

Implement behind modular structs so core headless runs stay untouched:

1. `src/extensions/compaction.rs`: Opt-in rolling summarization (`enabled: false` default) with tool-pair-safe boundary splitting, isolated no-tool summary call, concurrent-edit SHA guard, archive to `log/outputs/compaction-*.json`, and size-reduction check.
2. `src/extensions/progress.rs`: Opt-in silence-budget reminders (5 tool-only turns or 60s, max 3 per user turn) riding existing requests.
3. `src/extensions/snapshots.rs`: Private shared git store per `workdir` borrowing project objects via `objects/info/alternates`, excluding `.gitignore`, >1 MB files, and cache dirs, running pre-turn checkpoints asynchronously behind `tools_gate`.
4. `src/extensions/mcp.rs`: `barehand mcp tools|call` over stdio (with optional 0600 Unix-socket idle daemon) and streamable HTTP, `${VAR}` expansion, and `^[a-z0-9]{1,10}$` MIME extension sanitization.
5. Optional WebSocket mid-turn steering inside `src/providers/responses.rs` via `tokio-tungstenite` with automatic session-wide HTTPS SSE fallback.

## 6. Audit findings traceability matrix

Every gotcha uncovered during the `microsoft/FreeHand` audit maps to a concrete owner module and verification test:

| Audit finding | Owner module | Concrete mitigation | Verification test |
|---|---|---|---|
| Anthropic `system` to `user` role-flip cache bust | `providers/anthropic.rs` | Emit all Anthropic harness notes as `role: "user"` (no mid-conversation `system` downgrade). | `phase5_providers`: follow-up after status line keeps identical prefix bytes. |
| Anthropic `request_ends` lost on session resume | `session.rs`, `providers/anthropic.rs` | Persist `cache_anchors` in `.state/meta.json` and restore in `start()`. | `phase5_providers`: resume retains prior cache anchor on first call. |
| Anthropic loses `msg[0]` cache and mid-history subtask anchors | `providers/anthropic.rs` | Allocate 4 slots: top-level automatic + sticky `msg[0]` (when >= threshold) + pinned `cache_stride` (20-message) milestone + previous turn end; count `cache_control` recursively. | `phase5_providers`: 25+ message run pins `msg[0]` and index 20, preserves tail anchor, and never exceeds 4 markers. |
| 5-minute TTL expiry on long `bash` commands and pauses | `config.rs`, `providers/anthropic.rs`, `providers/responses.rs` | Support `cache_ttl: "1h"` (with 1h write billing rate) and OpenAI `prompt_cache_retention: "24h"`. | `phase0_session` + `phase5_providers`: wire TTL and cost math verified. |
| Rust JSON key reordering and dropped vendor fields | `Cargo.toml`, `transcript.rs`, `providers/mod.rs`, `providers/chat.rs` | Store raw `Vec<Value>` with `preserve_order` on disk, canonicalize keys with `BTreeMap` on wire and in `CallTrace`, ban `HashMap` on wire paths, copy unknown tool-call keys. | `phase5_providers`: shuffled disk key order still yields byte-identical wire prefix; Gemini `thought_signature` survives round-trip. |
| Formatting-only `transcript.json` rewrite churn | `transcript.rs` | Check structural JSON equality after SHA mismatch; ignore formatting-only writes. | `phase2_transcript`: re-indented file yields `NoOpReformat`. |
| Cumulative-only meter and blind history rewrites | `agent.rs`, `session.rs` | Report last-turn cached % and cache writes in status line; optional 1-sentence factual `prompt_cache_hint` in `prompt.md`. | `phase0_session` + `phase4_loop`: meter shows per-turn cache % and write count; `prompt_cache_hint` toggles cleanly. |
| Silent cache regressions on append-only turns | `agent.rs`, `calltrace.rs` | Detect `last_cached_tokens == 0` (or >50% drop) on append-only in-TTL turns and log canonical wire diff against prior `CallTrace` request. | `phase4_loop`: `unexpected_cache_miss` logs `wire_prefix_identical: true` or first diverging item index. |
| Bad model image vs bad user image recovery order | `agent.rs` | Run `edited_pending` rollback (Step 3) strictly before `strip_images` (Step 5). | `phase4_loop`: model-edited bad image reverts; user-attached bad image strips. |
| Non-streamed unfinished or error HTTP 200 replies | `providers/responses.rs`, `providers/chat.rs` | Validate terminal status, object shape, and absent `error` key on JSON 200 replies. | `phase3_responses` + `phase5_providers`: `in_progress` and 200-error bodies retry. |
| Chat empty assistant turns and array tool results | `providers/chat.rs` | Drop empty assistant messages, coerce `content: null` to `""`, flatten non-string tool results on wire. | `phase5_providers`: wire body drops empties and flattens tool arrays without mutating disk. |
| Hook pipe deadlocks on 1 MB stdin or background jobs | `hooks.rs` | Use seeked temporary files for hook stdin, stdout, and stderr instead of pipes. | `phase1_bash`: 1 MB unread stdin and backgrounded `sleep 30 &` both return immediately. |
| Anthropic `x-api-key` and `block_binding` | `providers/anthropic.rs` | Send `x-api-key` header and omit `anthropic-beta` block-binding headers. | `phase5_providers`: assert request headers match contract. |
| `Retry-After` HTTP-date and `retry_after_ms` | `providers/retry.rs` | Parse float seconds, RFC 2822 HTTP dates, and SSE JSON `retry_after_ms`. | `phase3_responses`: all three formats schedule expected backoff. |
| MCP MIME subtype path traversal | `extensions/mcp.rs` | Validate extension against `^[a-z0-9]{1,10}$`, else `.bin`. | Phase 7 MCP test: `image/../../evil` writes `image-1.bin`. |
