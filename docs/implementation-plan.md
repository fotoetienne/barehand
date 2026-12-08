# Implementation plan: barehand

This plan translates [docs/design-spec.md](design-spec.md) into concrete Rust types, wire state machines, Cargo dependencies, phased milestones, and an audit traceability matrix with `microsoft/FreeHand` (MIT License, v0.1.3) file and line citations. If any code is ported directly from FreeHand, retain its MIT license notice in `THIRD_PARTY_NOTICES.md`.

## 1. Scope and delivery phases

Build `barehand` in two tiers so the core benchmark-ready harness lands cleanly before optional extras:

- **Core v1 (Phases 0 through 6):** Static Rust binary (edition 2024, MSRV 1.89) supporting headless runs (`barehand -p`), container mode (`barehand --session /barehand`), interactive CLI with session resume, `/fork`, and `Ctrl-C` cancellation, API-key auth (`env` plus `0600` `auth.json`), all three model providers (`openai-responses`, `anthropic`, and `openai-chat`), cross-provider transcript conversion, editable `transcript.json` with two-stage `pending_tail` rollback and unified `path` image viewing across all providers, hardened 4-slot prompt caching, external lossless call traces, `shell_environment_policy`, timed user hooks, recorded real-API SSE fixtures, bare-container TLS test, and an `#[ignore]` live smoke suite.
- **Optional extensions (Phase 7):** Opt-in rolling compaction (`compaction.enabled = false` by default), progress reminders, private git undo snapshots, CLI-bridged MCP client, OAuth and Google Cloud ADC auth (with 401 token refresh), and OpenAI WebSocket mid-turn steering.

## 2. Cargo configuration and static build targets

Initialize a single Cargo crate at `~/prj/barehand`, separating `lib.rs` from `main.rs` so integration tests import the full runtime directly. Commit `Cargo.lock` immediately after `cargo generate-lockfile` so dependency versions stay pinned.

```toml
[package]
name = "barehand"
version = "0.1.0"
edition = "2024"
rust-version = "1.89"
license = "MIT"

[dependencies]
base64 = "0.22"
chrono = { version = "0.4", default-features = false, features = ["clock"] }
clap = { version = "4.5", features = ["derive", "env"] }
futures-util = "0.3"
glob-match = "0.2"
hex = "0.4"
httpdate = "1.0"
indexmap = { version = "2.6", features = ["serde"] }
libc = "0.2"
rand = "0.9"
regex = "1.11"
reqwest = { version = "0.12", default-features = false, features = ["json", "stream", "rustls-tls-manual-roots"] }
rustls = { version = "0.23", default-features = false, features = ["ring", "std", "tls12"] }
rustls-native-certs = "0.8"
serde = { version = "1.0", features = ["derive"] }
serde_json = { version = "1.0", features = ["preserve_order"] }
sha2 = "0.10"
tempfile = "3.14"
thiserror = "2.0"
tokio = { version = "1.44", features = ["rt-multi-thread", "macros", "process", "time", "signal", "fs", "io-util"] }
tokio-util = "0.7"
uuid = { version = "1.16", features = ["v4"] }
webpki-roots = "0.26"

[dev-dependencies]
axum = "0.8"
tokio-stream = "0.1"

[profile.release]
lto = "thin"
strip = true
```

### Build and lint invariants

- **Canonical wire JSON on transcript items only.** Enable `serde_json`'s `preserve_order` feature (`IndexMap`) so `transcript.json` stays human-readable on disk while holding arbitrary `serde_json::Value` items without dropping unknown vendor fields. Before recording to `CallTrace` and transmitting over HTTP, run a recursive `canonicalize_json(&Value)` helper that sorts object keys via `BTreeMap` inside the cloned transcript items (`input` or `messages`) only. Leave `tools` and `system` in their exact harness-defined key order so `tools[].parameters.properties` never shifts. Add a `clippy.toml` `disallowed-types` rule warning against `std::collections::HashMap` in `src/providers/` and `src/transcript.rs`.
- **Native TLS roots with `webpki-roots` fallback.** Build the `rustls::RootCertStore` by calling `rustls_native_certs::load_native_certs()` first (which honors macOS Keychain, system Linux CA bundles, and `SSL_CERT_FILE` or `SSL_CERT_DIR`). If zero valid native roots load (for example inside a `scratch` or bare container with no `ca-certificates` package), load `webpki_roots::TLS_SERVER_ROOTS` as fallback so HTTPS calls still succeed.
- **Explicit User-Agent and loopback proxy bypass.** Build the shared `reqwest::Client` with `.user_agent(format!("barehand/{}", env!("CARGO_PKG_VERSION")))` and `.no_proxy()` for `127.0.0.1`, `localhost`, and `::1` so local gateways (LiteLLM, Ollama) and offline mock servers never route through corporate proxies.
- **Stdlib file locking.** Use `std::fs::File::try_lock()` (stable since Rust 1.89) instead of unmaintained `fs2`.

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
    pub cache_write_5m_tokens: u64,
    pub cache_write_1h_tokens: u64,
    pub output_tokens: u64,
    pub reasoning_tokens: u64,
    pub cost_usd: f64,                    // Accumulated unrounded; round only on display
    pub cost_known: bool,
    pub last_context_tokens: u64,
    pub last_cached_tokens: u64,
    pub last_cache_write_tokens: u64,
    pub last_call_ts: f64,
    pub model_latency_s: f64,
    pub throttle_waits: u64,
    pub throttle_wait_s: f64,
    pub tool_calls: u64,
    pub bash_calls: u64,
    pub transcript_edits: u64,
    pub crashes: u64,
    pub transcript_sha: String,
    pub transcript_edit_pending: bool,
    pub rollback_tried_with_tail: bool,
    pub cache_anchors: Vec<usize>,
    pub session_id: String,               // Directory slug: YYYYMMDD-HHMMSS-<6hex>
    pub cache_key: String,                // 32-hex UUID inherited on /fork
    pub auth: Option<String>,
    pub version: String,
}
```

Overlay `config.json` onto `Config::defaults()` field by field using `serde_json::Value` merge before deserializing, so partial user configs preserve all defaults. Validate `bash_timeout_s` (`1..=86400`), `cache_stride` (`>= 1`), `request_max_retries` (`0..=100`), `stream_max_retries` (`0..=100`), and optional `compaction` budgets on load.

### Per-model minimum cacheable token table (`src/config.rs`)

Anthropic's minimum prefix length varies by model family. Encode a table with `config.min_cache_tokens` override:

- `claude-opus-5-5`, `claude-sonnet-5-5`, `claude-haiku-5-5`, `claude-opus-5`, `claude-sonnet-5`: `512` tokens.
- `claude-opus-4-6`, `claude-sonnet-4-6`, `claude-sonnet-4-5`, `claude-3-7-sonnet`: `1024` tokens.
- `claude-opus-4-5`, `claude-haiku-4-5`: `4096` tokens.
- Unknown Claude model fallback: `2048` tokens (overridable via `config.min_cache_tokens`).

### Editable transcript store (`src/transcript.rs`)

```rust
pub struct TranscriptStore {
    pub path: PathBuf,
    pub last_good_path: PathBuf,
    pub pending_tail_path: PathBuf,
    pub items: Vec<serde_json::Value>,
    pub transcript_sha: String,
    pub saved_len: usize,
    pub saved_bytes: usize,
    pub edited_pending: bool,
    pub rollback_tried_with_tail: bool,
    pub context_est: Option<u64>,
}

pub enum EditOutcome {
    Unchanged,
    NoOpReformat,
    Invalid { error: String },
    Adopted {
        old_items: Vec<serde_json::Value>,
        new_items: Vec<serde_json::Value>,
        first_changed_idx: usize,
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

1. `save(good: bool)` serializes `json!({ "items": self.items })` with 1-space indentation plus trailing newline, writes to a sibling `NamedTempFile`, calls `file.sync_all()`, atomically renames via `persist(&self.path)`, updates `transcript_sha`, `saved_len`, and `saved_bytes`, and copies to `last_good_path` only when `good && !self.edited_pending`.
2. `load_if_edited(last_context_tokens: u64, when: &str)` checks SHA-256 of raw file bytes first. If changed, slices `tail = self.items[self.saved_len..].to_vec()`, parses either `{"items": [...]}` or bare `[...]` validating every element is a JSON object, and compares `parsed == self.items[..self.saved_len]`. Equal parsed items update `transcript_sha` and return `EditOutcome::NoOpReformat`. Otherwise compute `first_changed_idx`, persist `tail` atomically to `pending_tail_path`, adopt `parsed + tail`, set `edited_pending = true` and `rollback_tried_with_tail = false`, compute `viewed_images()` (only when `when != "between turns"`, parsing PNG, JPEG, GIF, and WEBP dimensions), and compute `estimate_tokens()` using non-image JSON char ratio plus `1500` tokens per image.
3. `rollback_pending()` implements the two-stage rollback: if `!self.rollback_tried_with_tail` and `pending_tail_path` holds a non-empty item list, restore `last_good + pending_tail`, set `self.rollback_tried_with_tail = true`, and return `kept_tail = true`. Otherwise restore bare `last_good`, clear `edited_pending` and `rollback_tried_with_tail`, delete `pending_tail_path`, and return `kept_tail = false`.
4. `confirm_accepted()` clears `edited_pending = false`, `rollback_tried_with_tail = false`, and removes `pending_tail_path`.

### Provider trait and normalized response (`src/providers/mod.rs`)

```rust
pub struct Usage {
    pub input_tokens: u64,          // Always inclusive of cached + cache_write
    pub cached_tokens: u64,
    pub cache_write_tokens: u64,
    pub cache_write_5m_tokens: u64, // From Anthropic usage.cache_creation.ephemeral_5m_input_tokens
    pub cache_write_1h_tokens: u64, // From Anthropic usage.cache_creation.ephemeral_1h_input_tokens
    pub output_tokens: u64,
    pub reasoning_tokens: u64,
    pub reported_cost_usd: Option<f64>,
}

pub enum StreamEvent {
    TextDelta(String),
    ReasoningDelta(String),
    ReasoningPartDone,
    Reset,                          // Emitted before retrying a mid-stream failure so UIs clear partial output
    Completed,
}

pub struct NormalizedResponse {
    pub output: serde_json::Value,   // Array for Responses or Anthropic, assistant Object for Chat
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

Implement `ModelError::is_non_history_config_error(&self) -> bool` (matching effort, `max_tokens`, `max_output_tokens`, or `max_completion_tokens` bounds, unknown model, or invalid request parameter 400s), `ModelError::is_context_overflow(&self) -> bool`, and `ModelError::rejects_transcript_edit(&self) -> bool` (which returns `false` for all non-history config errors and context overflows, and matches remaining HTTP 400s, content-schema HTTP 422s, and HTTP 200 stream validation errors for unpaired tool calls).

### Unified wire-only image materializer (`src/providers/mod.rs`)

Write one shared helper `materialize_path_image(block: &Value, workdir: &Path, target: ProviderKind) -> Value` called by all three providers during wire preparation:

1. If `block["type"] == "image"` and `block.get("path")` is a string (and no valid native `source` is present):
   - Reject NUL bytes in `path`.
   - Resolve relative paths against `workdir`; verify `std::fs::metadata(&resolved)?.is_file()` (never open FIFOs or device nodes).
   - Read first 12 bytes to sniff PNG, JPEG, GIF, or WEBP magic bytes, then read remaining bytes and base64-encode.
   - Return native wire block for `target`:
     - `OpenaiResponses`: `{"type": "input_image", "image_url": "data:<mime>;base64,<b64>", "detail": "auto"}`
     - `Anthropic`: `{"type": "image", "source": {"type": "base64", "media_type": "<mime>", "data": "<b64>"}, ...preserved cache_control}`
     - `OpenaiChat`: `{"type": "image_url", "image_url": {"url": "data:<mime>;base64,<b64>"}, ...preserved cache_control}`
   - On any error, return a provider-native text block `[harness] image not sent: <reason>` preserving any `cache_control` key.
2. Parse image dimensions in `src/transcript.rs` for PNG (`IHDR`), JPEG (`SOF0..SOF15`), GIF (`LSD`), and WEBP (`VP8 `, `VP8L`, and `VP8X` headers).

## 4. Provider wire protocols and SSE state machines

### Shared byte-line SSE parser (`src/providers/sse.rs`)

Write a dedicated ~60-line async SSE framer over `reqwest::Response::bytes_stream()`:

1. Maintain a `Vec<u8>` buffer, reading chunks inside `tokio::select!` with `tokio::time::timeout(idle_timeout, stream.next())` and `cancel_token.cancelled()`.
2. Split complete lines on `\n` (stripping trailing `\r`). Ignore lines starting with `:`.
3. Track `current_event: Option<String>` and `data_lines: Vec<String>`. Parse `field:value` (stripping a single leading space from `value`).
4. On an empty line, if `data_lines` is non-empty, emit `SseFrame { event: current_event.take(), data: data_lines.join("\n") }` and clear `data_lines`. At EOF, flush any remaining `data_lines`.
5. Never treat a closed stream without a provider terminal event as success.

### OpenAI Responses (`src/providers/responses.rs`)

- **Endpoint and headers:** `POST {api_base}/responses` with `Content-Type: application/json`, optional `Authorization: Bearer <token>`, and when `prompt_cache_key` is true, `session_id: <uuid-hyphenated(meta.cache_key)>` header plus `"prompt_cache_key": meta.cache_key` in the JSON body.
- **Wire sanitization (on cloned `items` only):** Materialize any `{"type": "image", "path": "..."}` blocks to `input_image` parts, drop any item where `type == "reasoning"` and `encrypted_content` is missing or empty, remove `"id"` from items where `type` is `"message"`, `"reasoning"`, or `"function_call"`, and run `canonicalize_json` on each item in `input` (leaving `tools` and `instructions` untouched).
- **Effort mapping:** Map `"max"` to `"xhigh"` (OpenAI does not accept `"max"`).
- **Body fields:** `model`, `instructions`, `input`, `tools`, `parallel_tool_calls`, `reasoning: {"effort": ...}` (plus optional `"summary"`), `store: false`, `include: ["reasoning.encrypted_content"]`, `stream`, optional `max_output_tokens`, optional `service_tier`, optional `prompt_cache_retention`.
- **SSE state machine:** Collect `(output_index, item)` from `response.output_item.done`; emit deltas to observer; on `response.completed` or `response.incomplete`, sort by `output_index` and return `NormalizedResponse`; on `response.failed` or `error`, parse `code`, `body`, and optional `retry_after_ms` into `StreamFailure`; EOF before terminal event returns `StreamInterrupted`.
- **Non-stream JSON validation:** Reject non-object JSON or objects containing `"error"` (`StreamFailure`) or objects where `status` is neither `"completed"` nor `"incomplete"` or `output` is not an array (`StreamInterrupted`).
- **`pair_calls`:** Emit missing `function_call_output` items right after the contiguous run of `function_call` and `function_call_output` items.

### Anthropic Messages (`src/providers/anthropic.rs`)

- **Endpoint and headers:** `POST {api_base}/v1/messages` with `x-api-key: <token>` (never `Authorization: Bearer` for API keys), `anthropic-version: 2023-06-01`, `Content-Type: application/json`, and `User-Agent: barehand/<version>`. Do not emit `anthropic-beta` block-binding headers.
- **Cache-stable harness notes:** Always append harness notes and status lines as `{"role": "user", "content": [{"type": "text", "text": text}]}`. Never emit mid-conversation `role: "system"` messages.
- **Wire sanitization (on cloned `messages` only):** Drop `thinking` without `signature`, `redacted_thinking` without `data`, empty `text` blocks, and empty messages; materialize `{"type": "image", "path": "..."}` blocks (including inside `tool_result.content`); run `canonicalize_json` on each message in `messages` (leaving `tools` and `system` untouched).
- **4-slot cache breakpoints (`cache_points`):**
  1. Count existing `"cache_control"` keys recursively across all `messages` (including nested `tool_result.content`), `system`, and `tools`. Let `budget = 4usize.saturating_sub(1 + used)` (reserving 1 slot for top-level `"cache_control"`).
  2. Determine up to 3 candidate indices strictly less than `messages.len() - 1` (the top-level automatic breakpoint covers the final message):
     - Slot 2 (sticky prefix anchor): index `0` if `estimate_tokens(system + tools + msg[0]) >= min_cache_tokens(cfg, model)`.
     - Slot 3 (pinned stride milestone): let `stride = cfg.cache_stride.max(1)` (default `20`); if `messages.len() > stride + 1`, let `milestone = (messages.len() - 2) - ((messages.len() - 2) % stride)` (pinned at 20 for messages `22..=41`, 40 for `42..=61`; catches collapses back to `>= milestone`, or back to the prior milestone only while still within TTL).
     - Slot 4 (surviving previous-turn anchor): largest anchor in `meta.cache_anchors` (already pruned past `first_changed_idx` on edits), mapped to `min(anchor.saturating_sub(1), messages.len().saturating_sub(2))`.
  3. For each candidate index (ordered `[sticky, milestone, prev_anchor]`), walk `i` downward if `messages[i]` is not cacheable (`role` in `"user"` or `"assistant"`, `content` non-empty array whose last block is neither `"thinking"`, `"redacted_thinking"`, empty `"text"`, nor already carrying `"cache_control"`). Deduplicate, cap at `budget`, sort ascending, and attach `cache_control_obj(cfg.cache_ttl)`. If TTLs are ever mixed across slots, validate that every `"1h"` breakpoint index is strictly less than every `"5m"` breakpoint index.
  4. Top-level body carries `"cache_control": {"type": "ephemeral"}` (or `{"type": "ephemeral", "ttl": "1h"}` when `cache_ttl == CacheTtl::OneHour`).
  5. On accepted response, push `wire_messages.len()` into `meta.cache_anchors` (deduplicated, sorted, retaining recent anchors, persisted in `meta.json`).
- **SSE state machine and usage extraction:** Accumulate `message_start`, `content_block_start`, `content_block_delta` (`text_delta`, `thinking_delta`, `signature_delta`, `input_json_delta`), `content_block_stop`, `message_delta`, and `message_stop` (requiring non-empty `stop_reason`, else `StreamInterrupted`). Read `usage.cache_creation.ephemeral_5m_input_tokens` and `ephemeral_1h_input_tokens` directly when present (falling back to `cache_creation_input_tokens` at configured TTL otherwise). Normalize `usage.input_tokens = raw_input + cache_read + cache_creation`.
- **Cutoff tool-use protection:** If `stop_reason` is `"max_tokens"` or `"refusal"`, mark every emitted `tool_use` with `invalid_reason`.

### OpenAI Chat Completions (`src/providers/chat.rs`)

- **Endpoint and headers:** `POST {api_base}/chat/completions` with `Content-Type: application/json`, optional `Authorization: Bearer <token>`, and `x-session-id: <uuid(meta.cache_key)>` on `openrouter.ai`.
- **Wire sanitization (on cloned `messages` only):** Prepend `{"role": "system", "content": prompt}`; materialize `{"type": "image", "path": "..."}` and normalize malformed image wrappers; on `assistant` strip reasoning unless `send_reasoning` is active, drop empty assistant turns, coerce `content: null` to `""`, and backfill `reasoning_content: ""` for DeepSeek, Kimi, and GLM tool turns; on `tool` flatten non-string `content` to plain text; apply Mistral 9-char ID remapping and assistant bridge; mark OpenRouter Anthropic cache breakpoints; run `canonicalize_json` on each item in `messages` (leaving `tools` untouched).
- **SSE state machine:** Accumulate `delta.content`, `delta.reasoning_content` (or `delta.reasoning`), indexed `delta.reasoning_details`, and indexed `delta.tool_calls`, copying any unknown keys on `tc` (such as Gemini `extra_content.google.thought_signature`). Require `[DONE]` or a non-null `finish_reason`.
- **`stream_options` fallback:** If HTTP 400 mentions `stream_options`, flip `no_stream_options = true` and retry once.

### Single unified retry loop (`src/providers/retry.rs`)

Use one `loop` with independent counters (`request_retries`, `stream_retries`, `connection_retries`, and `json_retries`) rather than nested loops (avoiding multiplicative `4 x 5 = 25` retries):

- Track `response_started: bool` per attempt.
- Pre-stream HTTP 5xx (non-overflow, non-fatal) or pre-stream transient network error increments `request_retries` (limit `request_max_retries`, default 4; localhost `ConnectionRefused` capped at 3; TLS cert error fails immediately).
- Mid-stream drop (`StreamInterrupted`), retryable `StreamFailure`, HTTP 408, HTTP 409, HTTP 429 rate limits, or HTTP 5xx with `Retry-After` emits `StreamEvent::Reset` if `response_started` and increments `stream_retries` (limit `stream_max_retries`, default 5).
- Malformed JSON body increments `json_retries` (limit 1).
- Network-down or DNS error with `unbounded_connection_retries == true` emits `StreamEvent::Reset` if `response_started`, increments `connection_retries`, and sleeps `min(5.0 * 2^min(n, 4), 60.0)` seconds until recovered, cancelled, or `retry_budget_s` is exceeded.
- Parse `Retry-After` headers as positive floats or IMF-fixdate (RFC 9110) via `httpdate::parse_http_date`, plus JSON `retry_after_ms`.
- Unwrap nested gateway error strings recursively in `error_detail()`.

## 5. Phased implementation roadmap

Execute phases strictly in order. Do not advance until every test listed under the current phase passes with `cargo test` and `cargo clippy --all-targets -- -D warnings`.

### Phase 0: Crate bootstrap, config, session storage, and locking

- **Create:** `Cargo.toml`, `Cargo.lock`, `.gitignore`, `clippy.toml`, `src/lib.rs`, `src/prompt.md`, `src/config.rs`, `src/auth.rs`, `src/session.rs`.
- **Build:**
  - Crash-safe `write_json_atomic()` (`NamedTempFile::new_in` + `sync_all()` + `persist()`).
  - `SessionLock` wrapping `std::fs::File::try_lock()` returning `SessionBusy` on `TryLockError::WouldBlock`.
  - `Session::sync(&self, _lock: &SessionLock)` requiring the lock in its type signature.
  - `Config` defaults, JSON overlay merging, validation, built-in pricing table with `base_model()`, 5m, 1h, and long-context billing (unrounded `f64`), per-model `min_cache_tokens` table, `cache_stride`, and `prompt_cache_hint`.
  - `Session::create()` separating `session_id` (`YYYYMMDD-HHMMSS-<6hex>`) and `cache_key` (32-hex UUID), `Session::fork()` inheriting `cache_key`, and `context_block()` (using `git -c core.fsmonitor=false`).
- **Exit tests (`tests/phase0_session.rs`):**
  - Atomic write calls `sync_all` and preserves prior file on simulated write failure.
  - Second `SessionLock::acquire` on same session returns `SessionBusy`.
  - `/fork` creates a new `session_id` while preserving `cache_key`.
  - Untrusted folder omits `AGENTS.md` and project skills; trusted folder includes them outermost-first.
  - `base_model()`, per-model `min_cache_tokens`, unrounded `f64` cost accumulation with separate 5m and 1h write counts, `prompt_cache_hint` toggle, and `cache_stride` default (`20`).

### Phase 1: Bash execution engine, truncation, shellenv, and hooks

- **Create:** `src/bash.rs`, `src/shellenv.rs`, `src/hooks.rs`.
- **Build:**
  - `filter_env()` implementing `inherit`, `ignore_default_excludes`, `exclude`, `include_only`, and `set`, always setting `BAREHAND_SESSION` afterward.
  - `BashExecutor::run()` with `.process_group(0)`, `ProcessGroupGuard` (`Drop` kills `-pid` with `SIGKILL`), file-backed stdout+stderr (`try_clone()`), exact byte-length `$ {cmd}\n` header stripping, 4 MB read cap, UTF-8 char-safe 40 KB middle truncation, and `[exit RC, DURs]` or `[killed after Ns timeout]` trailer.
  - `HookRunner::run_event()` using seeked temporary files for stdin, stdout, and stderr (never pipes), bounded by per-hook `timeout_s` (default 15s, clamped `1..=120`) with process-group kill on timeout.
- **Exit tests (`tests/phase1_bash.rs`):**
  - `timeout_s = 1` kills shell and grandchild `sleep 30`.
  - Dropping an in-flight `BashExecutor::run()` future kills the child process group via `ProcessGroupGuard`.
  - `nohup sleep 30 > bg.log 2>&1 &` returns in under 1s AND does not hold `session.lock` after `SessionLock` drops.
  - Multi-line bash command (`"echo line1\necho line2"`) strips `$ cmd\n` cleanly by exact byte length.
  - Output >40 KB truncates safely on multi-byte UTF-8 (emoji and CJK) boundaries with full text in `log/outputs/t001_c1.txt`.
  - Invalid `timeout_s` returns error string without spawning a shell; `shell_environment_policy` scrubs secrets while preserving `BAREHAND_SESSION`.
  - `pre_bash` hook blocks with stderr (or stdout fallback), kills hung hooks on `timeout_s`, handles 1 MB unread stdin, and returns promptly when spawning a background process.

### Phase 2: Editable transcript store, image inspection, and external call trace

- **Create:** `src/transcript.rs`, `src/calltrace.rs`.
- **Build:**
  - `TranscriptStore` with `preserve_order` on disk, SHA-256 + structural no-op detection, `first_changed_idx` calculation (for pruning `meta.cache_anchors`), mid-turn `tail = items[saved_len..]` preservation persisted to `.state/pending_tail.json`, two-stage rollback (`last_good + pending_tail`, fallback to bare `last_good`), `viewed_images()` classifier (PNG, JPEG, GIF, and WEBP dimensions), and `estimate_tokens()`.
  - `CallTrace` writing outside `$BAREHAND_SESSION` (`blobs.jsonl` + prefix-delta `requests.jsonl`), `TraceReader::body(n)`, `TraceReader::check(n)`, and `diff_without_cache_control(prev, curr)`.
- **Exit tests (`tests/phase2_transcript.rs`):**
  - Mid-turn edit persists `pending_tail.json` and preserves tail; Stage 1 rollback restores `last_good + pending_tail`; Stage 2 rollback falls back to bare `last_good`.
  - Earlier edit prunes `cache_anchors > first_changed_idx`.
  - Whitespace-only reformat returns `NoOpReformat`; invalid JSON warns once.
  - Dimension parsing verified for PNG, JPEG, GIF, and WEBP (VP8, VP8L, VP8X).
  - `TraceReader::check(n)` verifies byte-exact SHA reconstruction; `diff_without_cache_control` ignores moving `cache_control` keys while flagging real byte drift.

### Phase 3: SSE parser, unified retry loop, TLS builder, and OpenAI Responses provider

- **Create:** `src/providers/mod.rs`, `src/providers/sse.rs`, `src/providers/retry.rs`, `src/providers/responses.rs`, `tests/support/mock_server.rs`, `tests/fixtures/responses_*.sse`.
- **Build:**
  - TLS client builder loading `rustls-native-certs` first and falling back to `webpki-roots` when empty, plus loopback proxy bypass and explicit `User-Agent`.
  - Shared `canonicalize_json` (for transcript items only), `materialize_path_image`, effort mapping, and custom ~60-line SSE parser.
  - Single unified retry loop with independent per-class counters, `StreamEvent::Reset` emission, IMF-fixdate (RFC 9110) + numeric `Retry-After` + SSE `retry_after_ms`, and `error_detail()`.
  - `ResponsesProvider` replaying recorded OpenAI Responses SSE fixtures.
- **Exit tests (`tests/phase3_responses.rs`):**
  - Replays recorded real-API Responses SSE fixture; preserves `encrypted_content`; strips wire `id`; sends `prompt_cache_key: cache_key` and `session_id` header; maps `"max"` effort to `"xhigh"`; materializes `{"type": "image", "path": "..."}` to `input_image` on wire only.
  - Canonical sorting applies to `input` items while preserving `tools[].parameters.properties` key order.
  - Non-streamed unfinished or error HTTP 200 replies retry; stream EOF before `response.completed` retries and emits `StreamEvent::Reset`.
  - Single retry loop caps request and stream retries independently (never 4 x 5 = 25); cancellation aborts in-flight HTTP call in under 200ms; honors numeric and IMF-fixdate `Retry-After` plus `retry_after_ms`.

### Phase 4: Core ReAct loop, meter, self-healing cascade, and headless CLI

- **Create:** `src/agent.rs`, `src/main.rs`.
- **Build:**
  - `Agent::start()`, `Agent::run_headless()`, `Agent::run_turn()` implementing the 11-step loop, the hardened 8-step recovery cascade (non-history 400s, context overflow, two-stage `edited_pending` rollback, unpaired calls, `strip_images`, `strip_reasoning`, quota, and generic error), `journal.jsonl` event writer, `log/result.md` writer, CLI exit code mapping, per-turn cache meter, and automatic `unexpected_cache_miss` diagnostic.
- **Exit tests (`tests/phase4_loop.rs`):**
  - Multi-turn loop, per-run `max_turns`, `max_cost_usd`, `status == "incomplete"` continuation, empty-reply retry (1 or 2 recover, 3rd errors), safety refusal stop, and exact exit codes (`0`, `1`, `130`).
  - Recovery cascade: `max_tokens` 400 and context overflow after a transcript edit do NOT trigger rollback; bad mid-turn transcript edit restores `last_good + pending_tail` keeping earlier bash tool outputs visible; if tail also fails, falls back to bare `last_good`; bad user-attached image strips in place.
  - Unexpected append-only cache miss strips `cache_control` before diffing and logs `unexpected_cache_miss` with `wire_prefix_identical: true` or the exact first diverging index.

### Phase 5: Anthropic Messages, OpenAI Chat Completions, and conversion

- **Create:** `src/providers/anthropic.rs`, `src/providers/chat.rs`, `src/providers/convert.rs`, `tests/fixtures/anthropic_*.sse`, `tests/fixtures/chat_*.sse`.
- **Build:**
  - `AnthropicProvider` with `x-api-key`, no `block_binding`, adaptive thinking, `role: "user"` notes, unified `path` image materializer, 4-slot breakpoints (automatic + sticky `msg[0]` per model min-cache table + pinned `cache_stride` milestone + surviving pruned `cache_anchors` slot, recursive `cache_control` count <= 4, 1h-before-5m ordering check), `usage.cache_creation` 5m and 1h billing, SSE accumulator requiring non-empty `stop_reason`, and cutoff `tool_use` invalidation.
  - `ChatProvider` with system prompt prepending, unified `path` image materializer, empty assistant dropping, `content: null` coercion, non-string tool-result flattening, `stream_options` 400 fallback, host and model effort mapping, interleaved reasoning and vendor extra-field preservation (`thought_signature`, `reasoning_details`), Mistral ID remapping and assistant bridge, and OpenRouter cache markers.
  - Hub-and-spoke `convert(items, src, dst)` preserving `{"type": "image", "path": "..."}` blocks cleanly across provider switches.
- **Exit tests (`tests/phase5_providers.rs`):**
  - Replays recorded real-API Anthropic and Chat SSE fixtures.
  - Anthropic 4-slot breakpoints across 45+ messages: keeps sticky `msg[0]` (testing both 512-token Opus 5.5 and 4,096-token Opus 4.5 thresholds), pins stride milestone at `20` for messages `22..=41` and `40` for `42..=61`, prunes stale anchors on earlier edits and picks largest surviving anchor for Slot 4, persists `cache_anchors` across resume, caps recursive `cache_control` at 4, enforces 1h-before-5m ordering, bills 5m and 1h writes from `usage.cache_creation`, keeps `role: "user"` bytes identical across follow-ups, and blocks `max_tokens`-truncated `tool_use`.
  - Chat drops empty assistant turns, flattens array tool results on wire, preserves Gemini `thought_signature` and OpenRouter `reasoning_details`, retries once without `stream_options` on 400, materializes `path` images, and yields byte-identical canonical wire prefixes even after a script shuffles JSON object key order inside `transcript.json` while keeping `tools` property order untouched.
  - Cross-provider conversion round-trips Responses, Anthropic, and Chat tool calls and `path` image blocks.

### Phase 6: Interactive CLI, bare-container TLS test, and gated live smoke suite

- **Create:** `src/cli.rs`, `tests/phase6_interactive.rs`, `tests/live_smoke.rs`.
- **Build:**
  - Interactive terminal loop with streaming output (handling `StreamEvent::Reset` cleanly on retries), `Ctrl-C` wired to `CancellationToken` calling `agent.interrupted()`, slash commands (`/model`, `/new`, `/resume`, `/fork`, `/context`, `/cost`), folder trust prompt, and lock-guarded `sync(&SessionLock)`.
  - `tests/live_smoke.rs` (`#[ignore]`, gated on `BAREHAND_LIVE_TESTS=1`): runs one real multi-turn streaming task, reasoning/thinking round-trip, `path` image view, and verifies real non-zero `cached_tokens` on turn 2 against each configured provider.
  - Bare-container musl build verification script running `barehand` inside a minimal container with no `ca-certificates` package to prove `webpki-roots` fallback works end to end.
- **Exit tests (`tests/phase6_interactive.rs`, `tests/live_smoke.rs`):**
  - `Ctrl-C` calls `interrupted()`, closes open tool calls, and leaves session resumable.
  - Cross-process `sync(&SessionLock)` reloads cleanly without logging a false edit.
  - Credential non-leakage check across `config.json`, `transcript.json`, `journal.jsonl`, `harness.log`, and external `trace/`.
  - Container TLS test passes without `ca-certificates`; `BAREHAND_LIVE_TESTS=1 cargo test -- --ignored` passes before cutting v1.

### Phase 7: Optional extensions (post-v1)

Implement behind modular structs so core headless runs stay untouched:

1. `src/extensions/compaction.rs`: Opt-in rolling summarization (`enabled: false` default) with tool-pair-safe boundary splitting, isolated no-tool summary call, concurrent-edit SHA guard, archive to `log/outputs/compaction-*.json`, and size-reduction check.
2. `src/extensions/progress.rs`: Opt-in silence-budget reminders (5 tool-only turns or 60s, max 3 per user turn) riding existing requests.
3. `src/extensions/snapshots.rs`: Private shared git store per `workdir` borrowing project objects via `objects/info/alternates`, excluding `.gitignore`, >1 MB files, and cache dirs, running pre-turn checkpoints asynchronously behind `tools_gate`.
4. `src/extensions/mcp.rs`: `barehand mcp tools|call` over stdio (with optional 0600 Unix-socket idle daemon) and streamable HTTP, `${VAR}` expansion, and `^[a-z0-9]{1,10}$` MIME extension sanitization.
5. OAuth and Google Cloud ADC auth (with 401 token refresh and official-host guard) plus optional WebSocket mid-turn steering inside `src/providers/responses.rs` via `tokio-tungstenite` with automatic HTTPS SSE fallback.

## 6. Audit findings traceability matrix

Every gotcha uncovered during the `microsoft/FreeHand` (v0.1.3) audit and design review maps to its FreeHand reference, target module, mitigation, and verification test:

| Audit finding | FreeHand v0.1.3 reference | Owner module | Concrete mitigation | Verification test |
|---|---|---|---|---|
| Mid-turn rollback erases commands whose side effects already ran | `runtime/agent.py:1729` | `transcript.rs`, `agent.rs` | Persist `pending_tail.json`; Stage 1 rollback restores `last_good + pending_tail`, falling back to bare `last_good` only if tail fails. | `phase2_transcript` + `phase4_loop`: Stage 1 keeps bash tool output; Stage 2 falls back cleanly. |
| `rejects_transcript_edit` catches unrelated HTTP 400s and runs before overflow | `runtime/agent.py:560, 1729` | `providers/mod.rs`, `agent.rs` | Check non-history 400s (`max_tokens`, effort, params) and context overflow before `edited_pending` rollback. | `phase4_loop`: overflow or `max_tokens` 400 after edit does not revert valid edit. |
| Bare container lacks OS CA bundle for `rustls-native-certs` | (Rust-specific) | `providers/mod.rs` | Load `rustls-native-certs` first; fall back to `webpki-roots` when zero native roots load. | Phase 6 container test without `ca-certificates`. |
| Anthropic `system` to `user` role-flip cache bust | `runtime/providers.py:1176, 1395` | `providers/anthropic.rs` | Emit all Anthropic harness notes as `role: "user"` (no mid-conversation `system` downgrade). | `phase5_providers`: follow-up after status line keeps identical prefix bytes. |
| Anthropic `request_ends` lost on resume and stale after edits | `runtime/agent.py:749`, `providers.py:1209` | `session.rs`, `transcript.rs`, `providers/anthropic.rs` | Persist `cache_anchors` in `meta.json`; prune entries `> first_changed_idx` on edit; pick largest surviving anchor for Slot 4. | `phase2_transcript` + `phase5_providers`: resume and post-edit anchor selection verified. |
| Anthropic `msg[0]` loss, min token table, and subtask collapses | `runtime/providers.py:1209, 1400` | `config.rs`, `providers/anthropic.rs` | 4-slot layout: automatic + sticky `msg[0]` (per-model 512 to 4096 table) + pinned 20-message stride (`22..=41`) + surviving anchor; recursive count <= 4; 1h-before-5m ordering. | `phase5_providers`: 45+ message run verifies all 4 slots, per-model thresholds, and ordering. |
| 5-minute TTL expiry and exact 5m vs 1h write billing | `runtime/providers.py:1400` | `config.rs`, `providers/anthropic.rs`, `providers/responses.rs` | Support `cache_ttl: "1h"` and `prompt_cache_retention: "24h"`; bill from `usage.cache_creation.ephemeral_5m_input_tokens` and `ephemeral_1h_input_tokens`. | `phase0_session` + `phase5_providers`: wire TTL and split write billing verified. |
| Rust JSON key reordering without scrambling `tools` schema | (Rust-specific) | `transcript.rs`, `providers/mod.rs`, `providers/chat.rs` | Store raw `Vec<Value>` with `preserve_order` on disk; `BTreeMap`-canonicalize transcript items only on wire; leave `tools` and `system` key order intact; ban `HashMap`. | `phase3_responses` + `phase5_providers`: shuffled disk keys keep identical wire prefix; `tools` order untouched; Gemini `thought_signature` survives. |
| Formatting-only `transcript.json` rewrite churn | `runtime/agent.py:1006` | `transcript.rs` | Check structural JSON equality after SHA mismatch; ignore formatting-only writes. | `phase2_transcript`: re-indented file yields `NoOpReformat`. |
| Cumulative-only meter and silent append-only cache misses | `runtime/agent.py:1590` | `agent.rs`, `calltrace.rs` | Report last-turn cached % and writes; optional `prompt_cache_hint`; strip `cache_control` before diffing on `unexpected_cache_miss`. | `phase4_loop`: meter output and `unexpected_cache_miss` wire diff verified. |
| Base64 walls in `transcript.json` on image views | `runtime/providers.py:1339` | `providers/mod.rs`, `transcript.rs` | Support wire-only `{"type": "image", "path": "..."}` across all 3 providers; parse PNG, JPEG, GIF, and WEBP dimensions. | `phase2_transcript` + `phase3_responses` + `phase5_providers`: all 3 providers materialize `path` on wire only. |
| Non-streamed unfinished or error HTTP 200 replies | `runtime/providers.py:127` | `providers/responses.rs`, `providers/chat.rs` | Validate terminal status, object shape, and absent `error` key on JSON 200 replies. | `phase3_responses` + `phase5_providers`: `in_progress` and 200-error bodies retry. |
| Chat empty assistant turns and array tool results | `runtime/providers.py:920, 936` | `providers/chat.rs` | Drop empty assistant messages, coerce `content: null` to `""`, flatten non-string tool results on wire. | `phase5_providers`: wire body drops empties and flattens tool arrays without mutating disk. |
| Hook pipe deadlocks, missing timeouts, and bash cleanup | `hooks.py:26, 77` | `hooks.rs`, `bash.rs` | Seeked temporary files for hook stdio, enforced `timeout_s` with `killpg`, `ProcessGroupGuard` drop guard, exact byte-length `$ cmd\n` strip, `O_CLOEXEC` on `session.lock`. | `phase1_bash`: 1 MB stdin, hung hook timeout, dropped future kill, multi-line header, and background `session.lock` non-inheritance verified. |
| Anthropic `x-api-key` and no `block_binding` | `runtime/providers.py:1085` | `providers/anthropic.rs` | Send `x-api-key` header and omit `anthropic-beta` block-binding headers. | `phase5_providers`: assert request headers match contract. |
| Multiplicative retry loops and duplicate UI deltas on retry | `runtime/agent.py:1156, 1244` | `providers/retry.rs` | Single retry loop with independent per-class counters; emit `StreamEvent::Reset` before stream retries; parse float + IMF-fixdate (RFC 9110) `Retry-After` + `retry_after_ms`. | `phase3_responses`: counter caps, `Reset` event, and all 3 `Retry-After` formats verified. |
| MCP MIME subtype path traversal | `mcp.py:45, 439` | `extensions/mcp.rs` | Validate extension against `^[a-z0-9]{1,10}$`, else `.bin`. | Phase 7 MCP test: `image/../../evil` writes `image-1.bin`. |
