# Implementation plan: barehand

This plan translates [docs/design-spec.md](design-spec.md) into concrete Rust types, wire state machines, Cargo dependencies, phased milestones, and an audit traceability matrix with `microsoft/FreeHand` (MIT License, v0.1.3) file and line citations. If any code is ported directly from FreeHand, retain its MIT license notice in `THIRD_PARTY_NOTICES.md`.

## 1. Scope and delivery phases

Build `barehand` in three tiers so the core benchmark-ready harness lands cleanly before runtime extensions and terminal polish:

- **Core v1 (Phases 0 through 6):** Static Rust binary (edition 2024, MSRV 1.89) supporting headless runs (`barehand -p`), container mode (`barehand --session /barehand`), interactive CLI with session resume, `/fork`, and `Ctrl-C` cancellation, API-key auth (`env` plus `0600` `auth.json`), all three model providers (`openai-responses`, `anthropic`, and `openai-chat`), cross-provider transcript conversion, editable `transcript.json` with two-stage `pending_tail` rollback and unified `path` image viewing across all providers, hardened 4-slot prompt caching, external lossless call traces, `shell_environment_policy`, timed user hooks, recorded real-API SSE fixtures, bare-container TLS test, and an `#[ignore]` live smoke suite.
- **Runtime and protocol extensions (Phase 7):** Opt-in rolling compaction (`compaction.enabled = false` by default), progress reminders, private git undo snapshots (`/undo`), CLI-bridged MCP client (`barehand mcp`), OAuth and Google Cloud ADC auth (with 401 token refresh), OpenAI WebSocket mid-turn steering, and Tier 3 interactive caching benchmarks.
- **Interactive UX polish and daily-driver ergonomics (Phase 8):** Terminal-only daily-driver improvements behind `#[cfg(feature = "cli")]` (multiline editor and history, type-ahead queueing, interactive image attachment, compact tool output and Markdown rendering, model presets, interactive session picker and background titling, `/skill-name`, `!cmd`, `/edit`, `/compact`, tab completion, and completion notifications).

## 2. Cargo workspace, lints, and static build targets

Initialize a 2-crate Cargo workspace at the repository root (pinning MSRV `1.89` in `rust-toolchain.toml`):

- **`crates/barehand-core`:** Zero-dependency (`std`-only) library for pure algorithms, newtypes (`TranscriptIdx`, `WireIdx`, `SessionId`, `CacheKey`), `EditState`, and `#[cfg(kani)]` proof harnesses. Keeping `barehand-core` dependency-free lets `cargo kani -p barehand-core` and `cargo mutants -p barehand-core` compile and run in seconds without pulling in `tokio`, `reqwest`, or `ring`.
- **Root `barehand` crate:** Separates `lib.rs` (runtime library with a clean public embedding facade) from `main.rs` (CLI entrypoint behind the default-on `cli` feature), and depends on `barehand-core`. Commit `Cargo.lock` immediately after `cargo generate-lockfile` so dependency versions stay pinned.

```toml
[workspace]
members = [".", "crates/barehand-core"]

[workspace.lints.rust]
unexpected_cfgs = { level = "warn", check-cfg = ['cfg(kani)'] }

[package]
name = "barehand"
version = "0.1.0"
edition = "2024"
rust-version = "1.89"
license = "MIT"

[lints]
workspace = true

[features]
default = ["cli"]
cli = ["dep:clap"]

# Added in Phase 4 alongside src/main.rs (omitted at Phase 0 so cargo test and clippy --all-targets succeed before main.rs exists):
# [[bin]]
# name = "barehand"
# path = "src/main.rs"
# required-features = ["cli"]

[dependencies]
barehand-core = { path = "crates/barehand-core" }
base64 = "0.22"
chrono = { version = "0.4", default-features = false, features = ["clock"] }
clap = { version = "4.5", features = ["derive", "env"], optional = true }
futures-util = "0.3"
glob-match = "0.2"
hex = "0.4"
httpdate = "1.0"
indexmap = { version = "2.6", features = ["serde"] }
libc = "0.2"
rand = "0.9"
regex = "1.11"
reqwest = { version = "0.12.15", default-features = false, features = ["json", "stream", "charset", "system-proxy", "rustls-tls-manual-roots"] }
rustls = { version = "0.23", default-features = false, features = ["ring", "std", "tls12"] } # Must match reqwest's exact rustls version (verified via cargo tree -p rustls)
rustls-native-certs = "0.8"
serde = { version = "1.0", features = ["derive"] }
serde_json = { version = "1.0", features = ["preserve_order"] }
sha2 = "0.10"
tempfile = "3.14"
thiserror = "2.0"
tokio = { version = "1.44", features = ["rt-multi-thread", "macros", "process", "time", "signal", "fs", "io-util", "sync", "net"] }
tokio-util = "0.7"
uuid = { version = "1.16", features = ["v4"] }
webpki-roots = "1"

[dev-dependencies]
axum = "0.8"
proptest = "1.6"
tokio-stream = "0.1"

[profile.release]
lto = "thin"
strip = true
```

In `crates/barehand-core/src/lib.rs`, enforce `#![forbid(unsafe_code)]`, `#![cfg_attr(not(any(test, kani)), deny(clippy::unwrap_used, clippy::expect_used, clippy::panic))]`, and `#![cfg_attr(not(any(test, kani)), warn(clippy::indexing_slicing))]`. Add `deny.toml` (for `cargo-deny` license and advisory checks in CI) and a `justfile` exposing two commands: `just check` (fast inner loop: `cargo fmt --check`, `cargo clippy --all-targets -- -D warnings`, and `cargo test -p barehand-core`) and `just verify` (full suite: `cargo test`, `cargo kani -p barehand-core`, `cargo mutants -p barehand-core`, and `/statechart` TLA+ checks).

### Build and lint invariants

- **Canonical wire JSON on transcript items only.** Enable `serde_json`'s `preserve_order` feature (`IndexMap`) so `transcript.json` stays human-readable on disk while holding arbitrary `serde_json::Value` items without dropping unknown vendor fields. Before recording to `CallTrace` and transmitting over HTTP, run a recursive `canonicalize_json(&Value)` helper that sorts object keys via `BTreeMap` inside the cloned transcript items (`input` or `messages`) only. Leave `tools` and `system` in their exact harness-defined key order so `tools[].parameters.properties` never shifts. Add a crate-wide `clippy.toml` `disallowed-types` rule banning `std::collections::HashMap` (since `clippy.toml` applies to the whole crate; use `BTreeMap` or `IndexMap` everywhere).
- **Native TLS roots with `webpki-roots` fallback and HTTP/1.1.** Pin `rustls` to the exact `0.23.x` major and minor version pulled by `reqwest` (verify `cargo tree -p rustls` shows a single `rustls` crate in Phase 0, because `use_preconfigured_tls` accepts `Box<dyn Any>` and fails at runtime if two `rustls` versions exist). Initialize `rustls` explicitly with `rustls::ClientConfig::builder_with_provider(Arc::new(rustls::crypto::ring::default_provider()))` (calling `ClientConfig::builder()` panics when `default-features = false` omits a process-wide default provider). Build `rustls::RootCertStore` by calling `rustls_native_certs::load_native_certs()` (which returns `CertificateResult { certs, errors }` in `0.8`, honoring macOS Keychain, Linux CA bundles, and `SSL_CERT_FILE` or `SSL_CERT_DIR`) and checking `root_store.add_parsable_certificates(res.certs).0 == 0`. If zero valid native roots load (for example inside a `scratch` or bare container with no `ca-certificates` package), load `webpki_roots::TLS_SERVER_ROOTS` as fallback so HTTPS calls still succeed. Pass the `ClientConfig` to `.use_preconfigured_tls(cfg)`. Pin `reqwest` to `0.12.15+` (verifying `"system-proxy"` exists in the pinned release) with `"charset"` and `"system-proxy"` enabled while omitting `"http2"` (HTTP/1.1 is sufficient for single-stream API calls and keeps transport behavior simple).
- **Explicit User-Agent and loopback proxy bypass.** Build the `reqwest::Client` with `.user_agent(format!("barehand/{}", env!("CARGO_PKG_VERSION")))`. Call `.no_proxy()` only when `api_base` is a loopback host (`127.0.0.1`, `localhost`, `::1`, or `0.0.0.0`) so local gateways and offline mock servers bypass corporate proxies while external API hosts keep `reqwest`'s built-in env and OS `"system-proxy"` detection active (never use `Proxy::custom(...)`, which disables automatic env and system-proxy detection).
- **Static musl cross-compilation tooling.** Because `rustls` uses `ring` (which requires a C compiler for musl targets), wire `cargo-zigbuild` (or `cross`) for `x86_64-unknown-linux-musl` and `aarch64-unknown-linux-musl` plus a `.github/workflows/ci.yml` musl build job in Phase 0 so Phase 6's bare-container TLS test works from day one.
- **Stdlib file locking and `rand 0.9` API.** Use `std::fs::File::try_lock()` (stable since Rust 1.89) instead of unmaintained `fs2`, and never unlink `.state/session.lock` on `Drop` (unlinking breaks POSIX advisory locking across concurrent processes). Note `rand 0.9` uses `rand::rng()` and `random_range(...)` rather than `thread_rng()` and `gen_range(...)`.
- **Library-only builds without CLI deps.** Gate `clap`, `src/cli.rs`, and the `barehand` binary target behind the default-on `cli` feature (`required-features = ["cli"]`) starting in Phase 4, and check `cargo check --lib --no-default-features` in CI so external Rust embedders never pull CLI dependencies.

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

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SessionStatus {
    Running,
    Idle,
    Done,
    Replied,
    Interrupted,
    Error,
    ContextFull,
    StoppedMaxTurns,
    StoppedMaxCost,
    StoppedRefusal,
    StoppedIncomplete,
    StoppedUsageLimit,
}

/// Pure core types in `crates/barehand-core/src/types.rs` making illegal states unrepresentable:
/// - `TranscriptIdx(usize)` vs `WireIdx(usize)` prevent coordinate-space confusion.
/// - `SessionId(String)` vs `CacheKey(String)` prevent mixing directory slugs with cache UUIDs.
/// - `CanonicalJson(serde_json::Value)` (in root crate) marks canonicalized wire items.
/// - `EditState` replaces loose coupled rollback booleans in memory:
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum EditState {
    Clean,
    Pending {
        grew_context: bool,
        tried_with_tail: bool,
        prev_cache_anchors: Vec<usize>,
    },
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Meta {
    pub turn: u64,
    pub t0: f64,
    pub elapsed_s: f64,
    pub status: SessionStatus,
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
    pub prior_cost_usd: f64,              // Cost of the sessions this one continues
    pub prior_cost_known: bool,
    pub usage_complete: bool,             // false once the usage of any response is unknown
    pub usage_pending: bool,              // true while a model call is in flight
    pub last_context_tokens: u64,
    pub last_cached_tokens: u64,
    pub last_cache_write_tokens: u64,
    pub last_call_ts: f64,
    pub last_cache_ttl_s: Option<u64>,    // Prompt-cache lifetime after the last accepted call
    pub last_request: Option<CachedRequest>, // Provider, model and prompt hash of that call
    pub cache_expiry_logged: Option<f64>, // The last_call_ts whose lost cache was logged
    pub model_latency_s: f64,
    pub throttle_waits: u64,
    pub throttle_wait_s: f64,
    pub tool_calls: u64,
    pub bash_calls: u64,
    pub uncovered_turn: u64,              // `turn` when a command last started without an undo snapshot
    pub transcript_edits: u64,
    pub crashes: u64,
    pub transcript_sha: String,
    pub transcript_edit_pending: bool,
    pub edit_grew_context: bool,
    pub rollback_tried_with_tail: bool,   // Stored in Meta only (single source of truth)
    pub cache_anchors: Vec<usize>,        // Transcript-item counts (not post-filter wire counts)
    pub prev_cache_anchors: Vec<usize>,   // Restored if a pending edit rolls back
    pub session_id: String,               // Directory slug: YYYYMMDD-HHMMSS-<6hex>
    pub cache_key: String,                // 32-hex UUID inherited on /fork
    pub auth: Option<String>,
    pub version: String,
}
```

Overlay `config.json` onto `Config::defaults()` field by field using `serde_json::Value` merge before deserializing into `Config`, so partial user configs preserve all defaults. Include `request_extra: BTreeMap<String, Value>`, `send_reasoning: Option<bool>`, `service_tier: Option<String>`, `image_max_bytes: Option<usize>`, `hooks: HooksConfig`, `mcp_servers: BTreeMap<String, McpServerConfig>`, and user-level `projects: BTreeMap<PathBuf, ProjectTrust>` on `Config`. Built-in pricing entries set per-model `long_above` tiers where applicable (`Some(100_000)` on Claude Haiku 5.5 and `Some(272_000)` on OpenAI GPT-5, with flat 1M pricing on Claude 4.6+ Opus, Sonnet, Fable, and Mythos models). Validate `bash_timeout_s` (`1..=86400`), `cache_stride` (`>= 1`), `request_max_retries` (`0..=100`), `stream_max_retries` (`0..=100`), and optional `compaction` budgets on load.

### Per-model minimum cacheable token table (`src/config.rs`)

Anthropic's minimum prefix length varies by model family. Encode a table with `config.min_cache_tokens` override:

- `claude-opus-5-6`, `claude-sonnet-5-6`, `claude-opus-5-5`, `claude-sonnet-5-5`, `claude-haiku-5-5`, `claude-opus-5`, `claude-fable-5*`, `claude-mythos*`: `512` tokens.
- `claude-sonnet-5`, `claude-opus-4-8`, `claude-sonnet-4-6`, `claude-sonnet-4-5`, `claude-3-7-sonnet`: `1024` tokens.
- `claude-opus-4-7`: `2048` tokens.
- `claude-opus-4-6`, `claude-opus-4-5`, `claude-haiku-4-5`: `4096` tokens.
- Unknown Claude model fallback: `2048` tokens (overridable via `config.min_cache_tokens`).

### Editable transcript store (`src/transcript.rs`)

```rust
pub struct TranscriptStore {
    pub path: PathBuf,
    pub last_good_path: PathBuf,
    pub inflight_path: PathBuf,           // .state/inflight.json written atomically before spawning bash
    pub images_dir: PathBuf,              // .state/images/ for immutable <sha256>.<ext> snapshots
    pub items: Vec<serde_json::Value>,
    pub transcript_sha: String,
    pub saved_len: usize,
    pub saved_bytes: usize,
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
        grew_context: bool,
        tokens_before: Option<u64>,
        tokens_after_est: Option<u64>,
        images_before: usize,
        images_after: usize,
        viewed: Option<Vec<ImageInfo>>,
    },
}
```

Key behaviors in `TranscriptStore` (passing `&mut Meta` for `transcript_edit_pending`, `edit_grew_context`, `rollback_tried_with_tail`, `cache_anchors`, and `prev_cache_anchors` so rollback state lives in one place):

1. (Superseded for persistence: there is no public `save`. Callers save only through `commit(good, meta, meta_path)`, including after `rollback_pending`, and through `confirm_accepted`, because they own the write orders in `docs/design-spec.md` §4; the `save()` and manual `meta.json` ordering below is the original sketch.) `save(good: bool, meta: &Meta)` serializes `json!({ "items": self.items })` with 1-space indentation plus trailing newline, writes to a sibling `NamedTempFile`, calls `file.sync_all()`, atomically renames via `persist(&self.path)`, updates `transcript_sha`, `saved_len`, and `saved_bytes`, and promotes `last_good_path` via a second atomic temp-file + `sync_all()` + `rename` (never a plain `fs::copy`, so a crash can never truncate `last_good_path`) only when `good && !meta.transcript_edit_pending`. Callers persist `meta.json` (with `transcript_edit_pending = true`) before calling `save()` whenever `meta.transcript_edit_pending` is true, and persist `meta.json` again afterward with the updated `transcript_sha`; on `start()`, if valid `transcript.json` differs from `meta.transcript_sha` and does not match `transcript.last_good.json`, set `meta.transcript_edit_pending = true` so a crash between atomic renames can never promote an unaccepted edit into `last_good_path`. Also expose `write_inflight(&self, items: &[Value])` (atomic temp-file + `sync_all()` + `rename` to `.state/inflight.json` before spawning `bash`) and `clear_inflight(&self)` (called after Step 10 finishes saving).
2. `load_if_edited(meta: &mut Meta, workdir: &Path, max_image_bytes: usize, when: &str)` checks SHA-256 of raw file bytes first. If changed, slices `tail = self.items[self.saved_len..].to_vec()`, parses either `{"items": [...]}` or bare `[...]` validating every element is a JSON object, and compares `parsed == self.items[..self.saved_len]`. Equal parsed items update `transcript_sha` and return `EditOutcome::NoOpReformat`. Otherwise compute `first_changed_idx`, snapshot `meta.prev_cache_anchors = meta.cache_anchors.clone()` only when `!meta.transcript_edit_pending` (preserving the pre-edit snapshot across consecutive unconfirmed edits), prune `meta.cache_anchors.retain(|&a| a <= first_changed_idx)`, snapshot any `{"type": "image", "path": p}` blocks where `block["snapshot"]["path"] != p` into `.state/images/<sha256>.<ext>` attaching `"snapshot": {"path": p, "sha256": "<64-hex>", "ext": "<ext>"}` (or `{"path": p, "error": "<reason>"}` on validation failure), append `tail` to the in-memory pending tail if `meta.transcript_edit_pending` is already true (rather than replacing it) or make `tail` the pending tail otherwise (it is never written to disk), adopt `parsed + tail`, compute `grew_context` (`tokens_after_est > tokens_before`, else `bytes_after > bytes_before`), set `meta.transcript_edit_pending = true`, `meta.edit_grew_context = grew_context`, and `meta.rollback_tried_with_tail = false`, compute `viewed_images()` (only when `when != "between turns"`, parsing PNG, JPEG, GIF, and WEBP dimensions), and compute `estimate_tokens()`. Also expose `append_pending_tail(item)` so interactive queued user messages appended while `meta.transcript_edit_pending == true` survive Stage 1 rollback.
3. `rollback_pending(meta: &mut Meta)` implements the two-stage rollback: restore `meta.cache_anchors = meta.prev_cache_anchors.clone()`. If `!meta.rollback_tried_with_tail` and the in-memory pending tail is non-empty, restore `last_good + pending_tail`, set `meta.rollback_tried_with_tail = true`, and return `kept_tail = true`. Otherwise restore bare `last_good`, clear `meta.transcript_edit_pending`, `meta.edit_grew_context`, `meta.rollback_tried_with_tail`, and `meta.prev_cache_anchors`, drop the pending tail, and return `kept_tail = false`.
4. `confirm_accepted(meta: &mut Meta, meta_path: &Path)` clears `meta.transcript_edit_pending`, `meta.edit_grew_context`, `meta.rollback_tried_with_tail`, and `meta.prev_cache_anchors`, drops the pending tail, and saves clean: `transcript.json`, then (only if an edit was pending) a clean `meta.json` with a blank SHA, then `last_good_path`, then `meta.json` with the new SHA. If the items in `transcript.json` changed since the store last wrote or read it (a detached job edited it during the request), it skips the `transcript.json` write, records the accepted SHA in `meta.json`, and counts the accepted items the file lacks as already outside the tail, so the next `load_if_edited` adopts the edit against the new `last_good` with those items after it. A restart before that loads only the edited file and loses those items, like the tail. A file equal to the serialized accepted items counts as the store's own write, so a retry after a failed save rewrites it.

### Crash recovery (Phase 2)

`TranscriptStore` implements the protocol in `docs/design-spec.md` §4, "Crash recovery": the pending tail lives only in memory, the two rules, every write order, and startup recovery. Phase 4 reads and extends the tail only through `TranscriptStore` (`pending_tail`, `append_pending_tail`) and calls `recover_on_start` from `start()`, turning the `interrupted` items it returns into a harness note.

### Provider dispatch, `SendContext`, and normalized response (`src/providers/mod.rs`)

Because Rust traits with `async fn` are not dyn-compatible in Rust 1.89, dispatch across the three providers via a static enum `pub enum AnyProvider { Responses(ResponsesProvider), Anthropic(AnthropicProvider), Chat(ChatProvider) }` implementing the shared provider methods (taking `ctx: &mut SendContext<'_>` in `send` so `ctx.trace` can be mutated) rather than `Box<dyn Provider>`.

```rust
pub struct SendContext<'a> {
    pub cfg: &'a Config,
    pub meta: &'a Meta,
    pub system_prompt: &'a str,
    pub tools: &'a [serde_json::Value],
    pub items: &'a [serde_json::Value],
    pub workdir: &'a Path,
    pub images_dir: &'a Path,
    pub trace: Option<&'a mut CallTrace>,
    pub observer: Option<&'a (dyn Fn(StreamEvent) + Send + Sync)>,
    pub cancel: CancellationToken,
}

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

Implement three mutually unambiguous error classifiers on `ModelError`:

- `is_non_history_config_error(&self) -> bool`: returns `true` only for HTTP 400 that does not match `\b(?:messages|input)(?:\[\d+\]|\.\d+)\b`, and where either (a) the parsed JSON `error.param` field equals one of `max_tokens`, `max_output_tokens`, `max_completion_tokens`, `model`, `reasoning.effort`, `reasoning_effort`, `output_config`, or `service_tier`, or (b) `error.param` is absent and the error text matches a leading parameter prefix (`^(?:max_tokens|model|output_config|thinking):`) or explicit parameter diagnostic (`invalid reasoning effort`, `model not found`, `model: .* does not exist`), or begins with `Publisher Model`, or `error.status` is `FAILED_PRECONDITION` and `is_context_overflow()` is `false` (both from Google, for a project or location that lacks something). Never match bare occurrences of the word `model` in free-form error text, so errors like `"this model does not support image input"` still reach `strip_images` (Step 5) or rollback (Step 3), while Anthropic `messages.3.content` errors still trigger rollback and `"invalid reasoning effort"` never leaks into Step 6 (`strip_reasoning`).
- `is_context_overflow(&self) -> bool`: matches HTTP 413, `context_length_exceeded`, and provider overflow diagnostics (excluding rate-limit messages).
- `rejects_transcript_edit(&self, edit_grew_context: bool) -> bool`: returns `false` if `is_non_history_config_error()`; returns `true` if `is_context_overflow() && edit_grew_context`; returns `false` if `is_context_overflow() && !edit_grew_context`; otherwise matches remaining HTTP 400s, content-schema HTTP 422s, and HTTP 200 stream validation errors for unpaired tool calls.

### Immutable image snapshotting and wire materializer (`src/images.rs`)

Consolidate all image helpers (magic-byte sniffing, dimension parsing, snapshotting, and wire materialization) in `src/images.rs` so overwriting or deleting a reused path like `screen.png` never mutates earlier turns or busts the prompt cache:

1. **Snapshot on adoption (`snapshot_path_images`):** When adopting a transcript edit (or user image attachment), walk `{"type": "image", "path": p}` blocks where `block["snapshot"]["path"] != p` (covering new blocks, blocks whose `"snapshot"` field was removed, and blocks the model copied and edited to point at a new path, including bare top-level image items). Reject NUL bytes, resolve relative paths against `workdir`, verify `std::fs::metadata(&resolved)?.is_file()`, sniff PNG, JPEG, GIF, or WEBP magic bytes from the first 12 bytes, enforce the active provider's byte cap (on Anthropic by API host, base64-encoded: 10 MB on the Claude API, 5 MB elsewhere; `image_max_bytes` configurable), copy bytes atomically to `.state/images/<sha256>.<ext>`, and attach `"snapshot": {"path": p, "sha256": "<64-hex>", "ext": "<ext>"}`. On validation failure, attach `"snapshot": {"path": p, "error": "<reason>"}` so future turns do not re-read disk and never break the cache if the file appears later; snapshots retry only when a subsequent edit changes `path` or removes `"snapshot"`.
2. **Wire materializer (`materialize_path_image`):** Called by all three providers during wire preparation. Auto-wrap any bare top-level `{"type": "image", ...}` item into a `{"role": "user", "content": [...]}` message on the wire clone. If `block["snapshot"]["error"]` is present, emit `[harness] image not sent: <error> (change path or remove the snapshot field to retry)` immediately without reading disk. If `block["snapshot"]` carries `"sha256"` and `"ext"`, read `.state/images/<sha256>.<ext>` directly (ignoring later edits or deletions of `block["path"]`), falling back to validating `block["path"]` only if the snapshot file is missing from `.state/images/`. Always re-check the active provider's `image_max_bytes` limit on send (since a mid-session provider switch can tighten the cap). Encode to the target provider's native block (`input_image`, Anthropic `source`, or Chat `image_url`, stripping `"snapshot"` from wire output), or replace with `[harness] image not sent: <reason> (change path or remove the snapshot field to retry)` preserving any `cache_control` key.
3. **Dimension parser:** Parse PNG (`IHDR`), JPEG (`0xFFC0..=0xFFCF` excluding non-SOF markers `0xFFC4` DHT, `0xFFC8` JPG, and `0xFFCC` DAC), GIF (`LSD`), and WEBP (`VP8 `, `VP8L`, and `VP8X` headers).

## 4. Provider wire protocols and SSE state machines

### Shared byte-line SSE parser (`src/providers/sse.rs`)

Write a dedicated ~60-line async SSE framer over `reqwest::Response::bytes_stream()`:

1. Maintain a `Vec<u8>` buffer with an advancing `cursor: usize` (compacting only when `cursor` passes a threshold rather than calling `Vec::drain` on every line, avoiding $O(N^2)$ shifts), reading chunks inside `tokio::select!` with `tokio::time::timeout(idle_timeout, stream.next())` and `cancel_token.cancelled()`.
2. Strip an optional leading UTF-8 BOM (`\xEF\xBB\xBF`) on the very first byte chunk. Split raw bytes on `b'\n'` (stripping trailing `b'\r'`) before decoding each line with `String::from_utf8_lossy` so multi-byte UTF-8 sequences split across TCP chunks never corrupt line framing. Ignore lines starting with `:`.
3. Track `current_event: Option<String>` and `data_lines: Vec<String>`. Parse `field:value` (stripping a single leading space from `value`).
4. On every empty line, call `let event = current_event.take();` unconditionally (so keepalive frames such as `event: ping\n\n` with no `data:` line never leak `"ping"` onto the next unnamed frame). If `data_lines` is non-empty, emit `SseFrame { event, data: data_lines.join("\n") }` and clear `data_lines`. At EOF, flush any remaining `data_lines`.
5. Never treat a closed stream without a provider terminal event as success.

### OpenAI Responses (`src/providers/responses.rs`)

- **Endpoint and headers:** `POST {api_base}/responses` with `Content-Type: application/json`, optional `Authorization: Bearer <token>`, and when `prompt_cache_key` is true, `session_id: <uuid-hyphenated(meta.cache_key)>` header plus `"prompt_cache_key": meta.cache_key` in the JSON body.
- **Wire sanitization (on cloned `items` only):** Materialize any `{"type": "image", "path": "..."}` blocks to `input_image` parts (auto-wrapping bare top-level image items), drop any item where `type == "reasoning"` and `encrypted_content` is missing or empty, remove `"id"` from items where `type` is `"message"`, `"reasoning"`, or `"function_call"`, and run `canonicalize_json` on each item in `input` (leaving `tools` and `instructions` untouched).
- **Effort mapping:** Map `"max"` to `"xhigh"` (OpenAI does not accept `"max"`).
- **Body fields:** `model`, `instructions`, `input`, `tools`, `parallel_tool_calls`, `reasoning: {"effort": ...}` (plus optional `"summary"`), `store: false`, `include: ["reasoning.encrypted_content"]`, `stream`, optional `max_output_tokens`, optional `service_tier`, optional `prompt_cache_retention`, plus `request_extra` merged last.
- **SSE state machine and cutoff protection:** Collect `(output_index, item)` from `response.output_item.done`; emit deltas to observer; on `response.completed` or `response.incomplete`, sort by `output_index` and return `NormalizedResponse`; on `response.failed` or `error`, parse `code`, `body`, and optional `retry_after_ms` into `StreamFailure`; EOF before terminal event returns `StreamInterrupted`. In `digest()`, whenever `resp.status == ResponseStatus::Incomplete`, tag only unfinished or truncated `function_call` items (those with `status != "completed"` or invalid JSON `arguments`) with `invalid_reason`, allowing earlier completed tool calls in the same response to run.
- **Non-stream JSON validation:** Reject non-object JSON or objects containing `"error"` (`StreamFailure`) or objects where `status` is neither `"completed"` nor `"incomplete"` or `output` is not an array (`StreamInterrupted`).
- **`pair_calls`:** Emit missing `function_call_output` items right after the contiguous run of `function_call` and `function_call_output` items.

### Anthropic Messages (`src/providers/anthropic.rs`)

- **Endpoint and headers:** `POST {api_base}/v1/messages` with `x-api-key: <token>` (never `Authorization: Bearer` for API keys), `anthropic-version: 2023-06-01`, `Content-Type: application/json`, and `User-Agent: barehand/<version>`. Always send an explicit integer `max_tokens` (Anthropic 400s if omitted), using `cfg.max_output_tokens` or `default_max_output_tokens(model, stream)`. Select adaptive thinking (`thinking: {"type": "adaptive"}` + `output_config.effort`, supporting `xhigh` where accepted) on Claude 4.6+ and 5.x, and legacy `thinking: {"type": "enabled", "budget_tokens": ...}` on Claude 3.7 and 4.5 (with `budget_tokens < max_tokens`). Do not emit `anthropic-beta` block-binding headers.
- **Cache-stable harness notes:** Always append harness notes and status lines as `{"role": "user", "content": [{"type": "text", "text": text}]}`. Never emit mid-conversation `role: "system"` messages.
- **Wire sanitization (on cloned `messages` only):** Normalize string `content` on `user` and `assistant` messages to `[{"type": "text", "text": s}]` so edited string messages remain breakpoint-eligible. While filtering `thinking` without `signature`, `redacted_thinking` without `data`, empty `text` blocks, and empty messages, build a coordinate map `transcript_to_wire: Vec<Option<usize>>` mapping each original `self.items` index to its surviving index in `wire_messages` (or `None` if dropped). Materialize `{"type": "image", "path": "..."}` blocks (auto-wrapping bare top-level image items and reading `.state/images/<sha256>.<ext>` when pinned, including inside `tool_result.content`); run `canonicalize_json` on each message in `wire_messages` (leaving `tools` and `system` untouched).
- **4-slot cache breakpoints (`cache_points`):**
  1. Always recursively strip any pre-existing `"cache_control"` keys from `wire_messages` (including nested `tool_result.content`) first so leftover markers can never trigger a 5-breakpoint or mixed-TTL 400. Count any remaining `"cache_control"` keys in `system` and `tools` as `used`. Let `add_top_level = used < 4`, and let `budget = 4usize.saturating_sub((add_top_level as usize) + used)`.
  2. If `wire_messages.len() < 2` or `budget == 0`, skip explicit message breakpoints (top-level `"cache_control"` already covers `wire_messages[0]` when `len == 1`, and avoiding `len - 1` prevents underflow on empty transcripts). Otherwise determine up to 3 candidate wire indices strictly less than `wire_messages.len() - 1`:
     - Slot 2 (sticky prefix anchor): wire index `0` if `estimate_tokens(system + tools + wire_messages[0]) >= min_cache_tokens(cfg, model)`.
     - Slot 3 (pinned stride milestone): let `stride = cfg.cache_stride.max(1)` (default `20`); if `wire_messages.len() > stride + 1`, let `milestone = (wire_messages.len() - 2) - ((wire_messages.len() - 2) % stride)` (pinned at 20 for messages `22..=41`, 40 for `42..=61`; catches collapses back to `>= milestone`, or back to the prior milestone only while still within TTL).
     - Slot 4 (surviving previous-turn anchor): take the largest `anchor` in `meta.cache_anchors` (already pruned past `first_changed_idx` in transcript-item coordinates), walk down from transcript index `anchor.saturating_sub(1)` via `transcript_to_wire` to find the nearest surviving wire index, and clamp to `<= wire_messages.len() - 2`.
  3. For each candidate index (ordered `[sticky, milestone, prev_anchor]`), walk `i` downward using `i.checked_sub(1)` if `wire_messages[i]` is not cacheable (`role` in `"user"` or `"assistant"`, `content` non-empty array whose last block is neither `"thinking"`, `"redacted_thinking"`, nor empty `"text"`, and no block anywhere inside `wire_messages[i]` already carries `"cache_control"`), dropping the candidate cleanly if no cacheable message exists at or before `i`. Deduplicate, cap at `budget`, sort ascending, and attach `cache_control_obj(cfg.cache_ttl)`. If TTLs are ever mixed across slots, validate that every `"1h"` breakpoint index is strictly less than every `"5m"` breakpoint index.
  4. When `add_top_level` is true, attach top-level `"cache_control": {"type": "ephemeral"}` (or `{"type": "ephemeral", "ttl": "1h"}` when `cache_ttl == CacheTtl::OneHour`). Record the final post-`cache_control`, post-canonicalization blobs in `CallTrace`.
  5. On accepted response (in Step 5, before Step 9 appends the assistant response), push `sent_item_count` (the `self.items.len()` of the request that was sent, not `wire_messages.len()` and not the post-response count) into `meta.cache_anchors` (deduplicated, sorted, persisted in `meta.json`).
- **`pair_calls`:** For each `assistant` message with dangling `tool_use` blocks, inspect the immediately following message first. If it is already a `role: "user"` message containing `tool_result` blocks for that turn (partial recovery after a crash or edit), append the missing synthetic `tool_result` blocks (`is_error: true`) into that existing `role: "user"` message so all `tool_result` blocks for the turn stay in the single immediately following `user` message; otherwise insert a new `role: "user"` message containing the missing `tool_result` blocks right after the `assistant` message.
- **SSE state machine, non-stream validation, and usage extraction:** Accumulate `message_start`, `content_block_start`, `content_block_delta` (`text_delta`, `thinking_delta`, `signature_delta`, `input_json_delta`), `content_block_stop`, `message_delta`, and `message_stop` (requiring non-empty `stop_reason`, else `StreamInterrupted`). Track per-block `stopped: bool` so `digest()` knows which `tool_use` blocks completed cleanly. For non-streamed HTTP 200 JSON responses, reject non-object bodies or objects containing `"error"` (`StreamFailure`) and require `type == "message"`, `content` array, and non-empty `stop_reason` (else `StreamInterrupted`). Read `usage.cache_creation.ephemeral_5m_input_tokens` and `ephemeral_1h_input_tokens` directly when present (falling back to `cache_creation_input_tokens` at configured TTL otherwise). Normalize `usage.input_tokens = raw_input + cache_read + cache_creation`.
- **Cutoff tool-use protection and refusals:** Map `stop_reason == "max_tokens"` to `ResponseStatus::Incomplete` and mark only unfinished or truncated `tool_use` blocks (missing `content_block_stop` or valid JSON object input) with `invalid_reason`, allowing earlier completed `tool_use` blocks in the same response to execute. Map `stop_reason == "refusal"` to `refusal: Some(...)` with `ResponseStatus::Completed` (never `Incomplete`), because Step 6 handles refusals before `digest()` runs.

### OpenAI Chat Completions (`src/providers/chat.rs`)

- **Endpoint and headers:** `POST {api_base}/chat/completions` with `Content-Type: application/json`, optional `Authorization: Bearer <token>`, and `x-session-id: <uuid(meta.cache_key)>` on `openrouter.ai`.
- **Wire sanitization (on cloned `messages` only):** Prepend `{"role": "system", "content": prompt}`; materialize `{"type": "image", "path": "..."}` (auto-wrapping bare top-level image items) and normalize malformed image wrappers; on `assistant` strip reasoning unless `send_reasoning` is active, drop empty assistant turns, coerce `content: null` to `""`, and backfill `reasoning_content: ""` for DeepSeek, Kimi, and GLM tool turns; on `tool` flatten non-string `content` to plain text; apply Mistral 9-char ID remapping and assistant bridge; mark OpenRouter Anthropic cache breakpoints; run `canonicalize_json` on each item in `messages` (leaving `tools` untouched).
- **SSE state machine and cutoff protection:** Accumulate `delta.content`, `delta.reasoning_content` (or `delta.reasoning`), indexed `delta.reasoning_details`, and indexed `delta.tool_calls`, copying any unknown keys on `tc` (such as Gemini `extra_content.google.thought_signature`). Require `[DONE]` or a non-null `finish_reason`. In `digest()`, whenever `finish_reason == "length"` (`resp.status == ResponseStatus::Incomplete`), tag only `tool_calls` whose accumulated `function.arguments` fails to parse as a complete JSON object with `invalid_reason`.
- **`stream_options` fallback:** If HTTP 400 mentions `stream_options`, flip `no_stream_options = true` and retry once.

### Single unified retry loop (`src/providers/retry.rs`)

Use one `loop` with independent counters (`request_retries`, `stream_retries`, `connection_retries`, and `json_retries`) rather than nested loops (avoiding multiplicative `4 x 5 = 25` retries), enforcing `retry_budget_s` across all retry classes and excluding retry sleep waits from `meta.model_latency_s`:

- Track `response_started: bool` per attempt.
- Pre-stream HTTP 5xx (non-overflow, non-fatal) or pre-stream transient network error increments `request_retries` (limit `request_max_retries`, default 4) with jittered exponential backoff `0.2s * 2^n * rng.random_range(0.9..=1.1)`. Walk `reqwest::Error::source()` to inspect underlying `rustls::Error` (TLS cert errors fail immediately) and `io::ErrorKind` (localhost `ConnectionRefused` capped at 3).
- Mid-stream drop (`StreamInterrupted`), retryable `StreamFailure`, HTTP 408, HTTP 409, HTTP 429 rate limits, or HTTP 5xx with `Retry-After` emits `StreamEvent::Reset` if `response_started` and increments `stream_retries` (limit `stream_max_retries`, default 5) with jittered exponential backoff `min(0.5s * 2^n, 30s) * rng.random_range(0.9..=1.1)` (overridden by `Retry-After` when larger). Fail fast if `Retry-After > 600s`.
- Malformed JSON body increments `json_retries` (limit 1, 0.2s sleep).
- Network-down or DNS error with `unbounded_connection_retries == true` emits `StreamEvent::Reset` if `response_started`, increments `connection_retries`, and sleeps `min(5.0 * 2^min(n, 4), 60.0)` seconds until recovered, cancelled, or `retry_budget_s` is exceeded.
- Parse `Retry-After` headers as positive floats or IMF-fixdate (RFC 9110) via `httpdate::parse_http_date`, plus JSON `retry_after_ms`.
- Unwrap nested gateway error strings recursively in `error_detail()`.

## 5. Phased implementation roadmap

Execute phases strictly in order. Do not advance until every test listed under the current phase passes with `cargo test` and `cargo clippy --all-targets -- -D warnings`.

### Phase 0: Workspace bootstrap, pure core, config, session storage, locking, and musl CI

- **Create:** `Cargo.toml`, `Cargo.lock`, `rust-toolchain.toml`, `.gitignore`, `clippy.toml`, `deny.toml`, `justfile`, `.github/workflows/ci.yml`, `crates/barehand-core/Cargo.toml`, `crates/barehand-core/src/{lib.rs,types.rs,pricing.rs}`, `src/lib.rs`, `src/prompt.md`, `src/config.rs`, `src/auth.rs`, `src/session.rs`.
- **Build:**
  - Crash-safe `write_json_atomic()` (`NamedTempFile::new_in` + `sync_all()` + `persist()`), and atomic `0600` creation for `$BAREHAND_HOME/auth.json` (`OpenOptionsExt::mode(0o600)` on Unix before writing secrets).
  - `SessionLock` wrapping `std::fs::File::try_lock()` returning `SessionBusy` on `TryLockError::WouldBlock` (never unlinking `.state/session.lock` on `Drop`).
  - `Session::sync(&mut self, _lock: &SessionLock)` requiring the lock in its type signature, checking `disk_meta.transcript_sha != self.transcript_sha` and `disk_meta.transcript_sha == sha256(disk_transcript_bytes)`. (`Agent::sync_with_disk` also says which saves of `meta.json`, by their `save_id`, are its own, see `docs/design-spec.md` §2.)
  - `Config` defaults (including `request_extra`, `send_reasoning`, `service_tier`, `image_max_bytes`, `hooks`, `mcp_servers`, `projects`), JSON overlay merging, validation, built-in pricing table with `base_model()`, per-model `long_above` tiers (Claude Haiku 5.5 `Some(100_000)`, OpenAI GPT-5 `Some(272_000)`, flat 1M pricing on Claude 4.6+ Opus/Sonnet/Fable/Mythos), 5m and 1h write billing (unrounded `f64`), updated per-model `min_cache_tokens` table (512 to 4096), `cache_stride`, `prompt_cache_hint`, and single-pass `{image_part}` then `{transcript_path}` template substitution.
  - `Session::create()` separating `session_id` (`YYYYMMDD-HHMMSS-<6hex>`) and `cache_key` (32-hex UUID), `Session::fork()` inheriting `cache_key` and copying `.state/images/`, and `context_block()` (using `git -c core.fsmonitor=false`).
  - CI job building static musl binaries via `cargo-zigbuild` (or `cross`) for `x86_64-unknown-linux-musl` and `aarch64-unknown-linux-musl`, failing if either binary is dynamically linked or has the wrong architecture, plus verifying `cargo tree -p rustls` resolves to a single `rustls` crate matching `reqwest` and that `"system-proxy"` compiles on the pinned `reqwest` release.
- **Exit tests (`tests/phase0_session.rs`):**
  - Atomic write calls `sync_all` and preserves prior file on simulated write failure; `auth.json` is created with `0600` mode.
  - Second `SessionLock::acquire` on same session returns `SessionBusy`; dropping `SessionLock` leaves `.state/session.lock` in place.
  - `/fork` creates a new `session_id`, inherits `cache_key`, and copies `.state/images/`.
  - Untrusted folder omits `AGENTS.md` and project skills; trusted folder includes them outermost-first.
  - `base_model()`, per-model `min_cache_tokens` (including Opus 4.6 = 4096, Sonnet 5 = 1024, Opus 4.7 = 2048, Opus 4.8 = 1024, and Opus 5.6, Sonnet 5.6, Opus 5.5, Fable, and Mythos = 512), per-model Anthropic pricing and `long_above` tiers (including Claude Haiku 5.5 `100_000` and flat Opus 4.8), unrounded `f64` cost accumulation with separate 5m and 1h write counts, `prompt_cache_hint` toggle, exact per-provider `{image_part}` rendering (including single-pass substitution when `transcript_path` contains literal `{image_part}`), and `cache_stride` default (`20`).

### Phase 1: Bash execution engine, truncation, shellenv, and hooks

- **Create:** `src/bash.rs`, `src/shellenv.rs`, `src/hooks.rs`.
- **Build:**
  - `filter_env()` implementing `inherit`, `ignore_default_excludes`, `exclude`, `include_only`, and `set`, always setting `BAREHAND_SESSION` afterward.
  - `BashExecutor::run()` in a process group of its own (`bash::own_group`), `sh -c` fallback when `bash` is absent from `PATH` (also updating the tool's `description` string to say `sh -c` instead of `bash -lc`), `ProcessGroupGuard` (`Drop` verifies `pid > 1` before calling `killpg(-pid, SIGKILL)` and disarms immediately when `child.wait()` resolves), file-backed stdout+stderr (`try_clone()`, dropping parent write FDs after spawn), reopening and seeking to `header.len()` before applying the 4 MB body read cap (recording `omitted_bytes`), UTF-8 char-safe 40 KB middle truncation reporting both truncated chars and skipped bytes, and `[exit RC, DURs]` or `[killed after Ns timeout]` trailer. Runtime toggle omits `bash.description` from both `properties` and `required` in headless runs.
  - `HookRunner::run_event()` using seeked temporary files for stdin, stdout, and stderr (never pipes), bounded by per-hook `timeout_s` (default 15s, clamped `1..=120`) with process-group kill on timeout.
- **Exit tests (`tests/phase1_bash.rs`):**
  - `timeout_s = 1` kills shell and grandchild `sleep 30`.
  - Dropping an in-flight `BashExecutor::run()` future kills the child process group via `ProcessGroupGuard` (and disarming after `child.wait()` never signals a reaped PID).
  - `nohup sleep 30 > bg.log 2>&1 &` returns in under 1s and does not hold `session.lock` after `SessionLock` drops.
  - Multi-line bash command (`"echo line1\necho line2"`) and oversized (>2 MB) command header seek past `header.len()` cleanly without slicing panics.
  - Output >40 KB (and >4 MB) truncates safely on multi-byte UTF-8 (emoji and CJK) boundaries, reports both truncated chars and omitted read bytes, and preserves full text in `log/outputs/t001_c1.txt`.
  - Invalid `timeout_s` returns error string without spawning a shell; `shell_environment_policy` scrubs secrets while preserving `BAREHAND_SESSION`.
  - `pre_bash` hook blocks with stderr (or stdout fallback), kills hung hooks on `timeout_s`, handles 1 MB unread stdin, and returns promptly when spawning a background process.

### Phase 2: Image utilities, editable transcript store, and external call trace

- **Create:** `src/images.rs`, `src/transcript.rs`, `src/calltrace.rs`.
- **Build:**
  - `src/images.rs`: magic-byte sniffing, dimension parser (PNG `IHDR`, JPEG `0xFFC0..=0xFFCF` excluding `0xFFC4`, `0xFFC8`, and `0xFFCC`, GIF `LSD`, WEBP `VP8 `, `VP8L`, `VP8X`), `snapshot_path_images()` (`.state/images/<sha256>.<ext>` storing `"snapshot": {"path", "sha256", "ext"}` or `{"path", "error"}`, re-snapshotting whenever `snapshot.path != block.path`), and `materialize_path_image()` (auto-wrapping bare top-level image items, falling back to `path` if the snapshot file is missing, never re-reading errored paths, and re-checking the active provider's byte cap on send).
  - `TranscriptStore` with `preserve_order` on disk, SHA-256 + structural no-op detection, `first_changed_idx` calculation (snapshotting `meta.prev_cache_anchors` only when `!meta.transcript_edit_pending` and pruning `meta.cache_anchors > first_changed_idx`), mid-turn `tail = items[saved_len..]` preservation (kept in memory and appended to when `edited_pending` is already true, so consecutive edits and queued user messages never wipe the tail), `edit_grew_context` tracking, two-stage rollback (`last_good + pending_tail` restoring `prev_cache_anchors`, fallback to bare `last_good`), `viewed_images()` classifier, and `estimate_tokens()`.
  - `CallTrace` writing outside `$BAREHAND_SESSION` (storing final post-`cache_control`, post-canonicalization wire blobs in `blobs.jsonl` + prefix-delta `requests.jsonl`), `TraceReader::body(n)`, `TraceReader::check(n)`, and `diff_without_cache_control(prev, curr)`.
- **Exit tests (`tests/phase2_transcript.rs`):**
  - Mid-turn edit preserves the tail in memory; a second edit before the API call (and a queued user message) appends to the pending tail without replacing it; atomic `transcript.last_good.json` writes and failpoint-injected crashes between `inflight.json`, `meta.json`, `transcript.json`, and `last_good.json` renames never truncate `last_good.json` or promote an unaccepted edit; model-based `proptest` state machine drives `TranscriptStore` on real temp directories; Stage 1 rollback restores `last_good + pending_tail` and `prev_cache_anchors`; Stage 2 rollback falls back to bare `last_good`.
  - Earlier edit prunes `cache_anchors > first_changed_idx` in transcript-item coordinates.
  - Snapshotting `{"type": "image", "path": "screen.png"}` copies bytes to `.state/images/<sha256>.png` and records `"snapshot": {"path", "sha256", "ext"}`; overwriting or deleting `screen.png` afterward still resolves the original bytes; copying that block and changing `"path"` to `"other.png"` (or removing `"snapshot"`) takes a fresh snapshot instead of reusing the old image; a failed path stores `snapshot.error`, emits the retry hint `(change path or remove the snapshot field to retry)`, and stays unsent even if the file is created later; deleting the cached `.state/images/<sha256>.png` falls back to `path`; switching to a provider with a tighter byte cap (such as Anthropic's) rejects an oversized snapshot cleanly on send.
  - Whitespace-only reformat returns `NoOpReformat`; invalid JSON warns once.
  - Dimension parsing verified for PNG, JPEG (including files with DHT `0xFFC4`, JPG `0xFFC8`, and DAC `0xFFCC` segments preceding `SOF0`), GIF, and WEBP (VP8, VP8L, VP8X).
  - `TraceReader::check(n)` verifies byte-exact SHA reconstruction across moving `cache_control` markers; `diff_without_cache_control` ignores moving `cache_control` keys while flagging real byte drift.

### Phase 3: SSE parser, unified retry loop, TLS builder, and OpenAI Responses provider

- **Create:** `src/providers/mod.rs`, `src/providers/sse.rs`, `src/providers/retry.rs`, `src/providers/responses.rs`, `tests/support/mock_server.rs`, `tests/fixtures/responses_*.sse`.
- **Build:**
  - TLS client builder using `rustls::ClientConfig::builder_with_provider(Arc::new(rustls::crypto::ring::default_provider()))` (pinned to `reqwest`'s exact `rustls` version), loading `rustls-native-certs` first and checking `root_store.add_parsable_certificates(res.certs).0 == 0` before falling back to `webpki-roots`, setting `User-Agent`, and calling `.no_proxy()` only when `api_base` is a loopback host (keeping `reqwest`'s env and `"system-proxy"` detection active for external hosts).
  - `AnyProvider` static enum dispatch (`send(&self, ctx: &mut SendContext<'_>)`), `SendContext` with `observer: Option<&'a (dyn Fn(StreamEvent) + Send + Sync)>`, shared `canonicalize_json` (for transcript items only), effort mapping, and custom ~60-line SSE parser (raw `b'\n'` split before UTF-8 lossy decode, BOM strip, read cursor, unconditional `current_event.take()` on every blank line).
  - Single unified retry loop with independent per-class counters, backoff for `stream_retries` and `json_retries`, fail-fast on `Retry-After > 600s`, `retry_budget_s` across all classes, `reqwest::Error::source()` walking for `rustls::Error` and `io::ErrorKind`, `StreamEvent::Reset` emission, IMF-fixdate (RFC 9110) + numeric `Retry-After` + SSE `retry_after_ms`, retry-sleep exclusion from `model_latency_s`, and `error_detail()`.
  - `ResponsesProvider` replaying recorded OpenAI Responses SSE fixtures and tagging only unfinished or truncated `function_call` items with `invalid_reason` whenever `status == Incomplete`.
- **Exit tests (`tests/phase3_responses.rs`):**
  - Replays recorded real-API Responses SSE fixture; preserves `encrypted_content`; strips wire `id`; sends `prompt_cache_key: cache_key` and `session_id` header; maps `"max"` effort to `"xhigh"`; materializes `{"type": "image", "path": "..."}` (including bare top-level image items) to `input_image` on wire only; on `response.incomplete`, invalidates only unfinished or truncated tool calls while keeping earlier completed tool calls runnable.
  - SSE parser clears `current_event` on keepalives (`event: ping\n\n`), strips leading UTF-8 BOM, and handles multi-byte UTF-8 split across chunks.
  - Canonical sorting applies to `input` items while preserving `tools[].parameters.properties` key order.
  - Non-streamed unfinished or error HTTP 200 replies retry; stream EOF before `response.completed` retries and emits `StreamEvent::Reset`.
  - Single retry loop caps request and stream retries independently (never 4 x 5 = 25), fails fast on `Retry-After > 600s`, respects `retry_budget_s` across all classes, excludes retry sleeps from `model_latency_s`, cancels in-flight HTTP calls in under 200ms, and honors numeric and IMF-fixdate `Retry-After` plus `retry_after_ms`.

### Phase 4: Core ReAct loop, meter, self-healing cascade, and headless CLI

- **Create:** `src/agent.rs`, `src/main.rs`, `tests/fixtures/provider_errors.json`.
- **Build:**
  - `Agent::start()` (clearing pending rollback state when falling back to `last_good.json`, setting `transcript_edit_pending = true` when valid `transcript.json` differs from both `meta.transcript_sha` and `last_good.json`, calling `TranscriptStore::recover_on_start`, which saves immediately and returns the commands recorded in `.state/inflight.json`, then, unless `last_good` already ends with the batch and its results, merging the batch items the transcript lacks into the items and the in-memory pending tail (where they stay until a request is accepted, so a rejected edit rolls back to `last_good` plus them), running `repair_tool_pairs()`, appending a harness note naming the commands left to report as possibly run, if any, to the items and the tail (for a batch `last_good` already holds with its results, nothing is merged or reported as lost, and a note that the calls finished is added only if an edit removed some of their results), and committing the note and repairs together, which removes `.state/inflight.json`), `Agent::run_headless()`, `Agent::run_turn()` implementing the 11-step loop with a bounded inner recovery and empty-reply loop around `call_model()` (recording `sent_item_count = self.items.len()` before each attempt and never double-incrementing `meta.turn`), persisting `.state/inflight.json` before spawning `bash` in Step 9 and deleting it after Step 10 saves, persisting `save_meta()` before `save_transcript(true)` whenever `meta.transcript_edit_pending` is true in Step 10, capping consecutive `status == "incomplete"` continuations without tool calls at 5 (`SessionStatus::StoppedIncomplete`, exit `2`), checking `tc.invalid_reason` before spawning `bash` in Step 9, runtime `debug_assert!` boundary checks before each API call (`open_calls(&items).is_empty()`, Anthropic `cache_control <= 4` and `1h` before `5m`), snapshotting `(prev_call_ts, prev_context, prev_cached, prev_write)` and `was_mutated_turn` before `account(resp)` and clearing `transcript_edit_pending`, pushing `sent_item_count` into `meta.cache_anchors` in Step 5 before Step 9 appends the response, computing `expected_prefix_tokens = prev_cached + prev_write` with provider TTL windows for `unexpected_cache_miss`, running observational `post_turn` hooks on turn completion, and handling `SIGINT` and `SIGTERM` via `interrupted()` + setting `SessionStatus::Interrupted` + saving `transcript.json`, `meta.json`, and `log/result.md`.
  - Hardened 8-step recovery cascade (structured `error.param` and leading-prefix non-history 400s, growth-aware context overflow, two-stage `edited_pending` rollback restoring `prev_cache_anchors`, unpaired calls, `strip_images`, `strip_reasoning`, quota, and generic error), `journal.jsonl` event writer, `log/result.md` writer, CLI exit codes (`0`, `1`, `2`, `130`, `143`), and per-turn cache meter.
  - Library embedding ergonomics: move `clap` behind `[features] default = ["cli"]` (`cli = ["dep:clap"]`) with `[[bin]] name = "barehand" required-features = ["cli"]` in `Cargo.toml`, add `cargo check --lib --no-default-features` to CI, and expose a top-level public facade in `src/lib.rs` re-exporting `Agent`, `AgentBuilder` (with `Agent::create` and `Agent::open`), `Config`, `Session`, `SessionLock`, `StreamEvent`, `SessionStatus`, `AnyProvider`, and `ModelError` so external Rust callers do not wire internal stores manually.
- **Exit tests (`tests/phase4_loop.rs`):**
  - `cargo check --lib --no-default-features` compiles cleanly without `clap` or `src/main.rs`.
  - Multi-turn loop (`0`), bounded stops (`max_turns`, `max_cost_usd`, `stopped_refusal`, `stopped_incomplete`, `context_full` exit `2`), `status == "incomplete"` blocks execution of truncated tool calls via `tc.invalid_reason`, continues up to 4 times with a cutoff note, and stops with `stopped_incomplete` on the 5th consecutive cutoff, crash mid-`bash` recovers started calls from `.state/inflight.json` and inserts synthetic tool results (even when `bash` edited `transcript.json` before crashing), recovery and empty-reply retries do not double-increment `meta.turn` or burn `max_turns` (1 or 2 empty replies recover, 3rd exits `1`), `post_turn` hook runs without failing turn, startup fallback to `last_good.json` clears `edited_pending` and saves after `repair_tool_pairs()`, and `SIGTERM` cancels, runs `interrupted()`, sets `status = "interrupted"`, persists `meta.json` and `log/result.md` (`# interrupted`), and exits `143`.
  - Table-driven `tests/fixtures/provider_errors.json` checks real error bodies from OpenAI Responses, Anthropic, Chat Completions, and OpenRouter against their exact expected recovery cascade step (1 through 8).
  - Recovery cascade: Anthropic `invalid_request_error` about `messages.3.content` triggers rollback (not caught by Step 1); HTTP 400 `"this model does not support image input"` is not caught by Step 1 and reaches `strip_images` (or rollback when `edited_pending`); structured `error.param` `max_tokens` or `"invalid reasoning effort"` 400 fails fast in Step 1 (never triggers rollback or Step 6); context overflow after a growth edit (`edit_grew_context == true`) rolls back instead of stopping with `context_full`, while overflow after a shrink edit returns `context_full` (exit `2`); bad mid-turn edit restores `last_good + pending_tail` keeping earlier bash outputs visible and falls back to bare `last_good` only if tail fails; bad user-attached image strips in place.
  - Unexpected append-only cache miss catches Turn 2 misses (`prev_cached == 0`, `prev_write > 0`), skips firing after edited turns, rollbacks, strips, repairs, or provider switches, strips `cache_control` before diffing `(model, system/instructions, tools, messages[0..prev_len])`, and logs `wire_prefix_identical: true` or the exact first diverging index.

### Phase 5: Anthropic Messages, OpenAI Chat Completions, and conversion

- **Create:** `src/providers/anthropic.rs`, `src/providers/chat.rs`, `src/providers/convert.rs`, `tests/fixtures/anthropic_*.sse`, `tests/fixtures/chat_*.sse`.
- **Build:**
  - `AnthropicProvider` with `x-api-key`, mandatory `max_tokens` (`default_max_output_tokens(model, stream)`), no `block_binding`, adaptive thinking on Claude 4.6+ and 5.x and `budget_tokens` on 3.7 and 4.5, `role: "user"` notes, wire string-content normalization, unified `path` image materializer, 4-slot breakpoints (always stripping pre-existing `cache_control` from `wire_messages` first so total breakpoints never reach 5 and stale TTLs never cause 400s, sticky `msg[0]` per model min-cache table, pinned `cache_stride` milestone, surviving pruned `cache_anchors` slot, whole-message `cache_control` scan, 1h-before-5m ordering check), `usage.cache_creation` 5m and 1h billing, SSE accumulator requiring non-empty `stop_reason` and tracking per-block `stopped`, non-stream HTTP 200 completeness validation, `max_tokens` invalidation of unfinished `tool_use` blocks only, and mapping `stop_reason == "refusal"` to `refusal: Some(...)` with `ResponseStatus::Completed` (never `Incomplete`).
  - `ChatProvider` with system prompt prepending, unified `path` image materializer, empty assistant dropping, `content: null` coercion, non-string tool-result flattening, `stream_options` 400 fallback, host and model effort mapping, interleaved reasoning and vendor extra-field preservation (`thought_signature`, `reasoning_details`), Mistral ID remapping and assistant bridge, OpenRouter cache markers, and cutoff `finish_reason == "length"` invalidation of truncated tool calls only.
  - Hub-and-spoke `convert(items, src, dst)` with deterministic bijection tool-ID remapping (no `call.1` vs `call:1` collisions), Anthropic `tool_result` image hoisting into a follow-up `user` message for Responses and Chat, Responses `role: "developer"` mapping to `role: "user"`, preserving `{"type": "image", "path": "..."}` blocks, and immediately overwriting `transcript.last_good.json` and removing `pending_tail.json` after switching APIs.
- **Exit tests (`tests/phase5_providers.rs`):**
  - Replays recorded real-API Anthropic and Chat SSE fixtures; validates non-stream HTTP 200 completeness across Anthropic and Chat.
  - Anthropic sends mandatory `max_tokens`, uses adaptive thinking on 4.6+ and 5.x and `budget_tokens` on 3.7 and 4.5, normalizes string-content messages on wire, strips pre-existing `cache_control` keys from `wire_messages` (preventing 5-breakpoint and mismatched-TTL 400s), skips explicit message breakpoints when `wire_messages.len() < 2` and walks downward with `checked_sub(1)` without underflow when no earlier message is cacheable, places 4-slot breakpoints across 45+ messages (testing 512, 1,024, 2,048, and 4,096 min-cache thresholds, stride `20` for `22..=41` and `40` for `42..=61`, `transcript_to_wire` mapping when empty or unsigned-thinking messages are dropped, edit pruning, rollback restore, resume persistence, 1h-before-5m ordering), bills 5m and 1h writes from `usage.cache_creation`, keeps `role: "user"` bytes identical across follow-ups, merges missing synthetic `tool_result` blocks into an existing partial `role: "user"` message in `pair_calls`, blocks only unfinished `max_tokens`-truncated `tool_use` blocks while allowing earlier completed calls to run, and maps `stop_reason == "refusal"` to `refusal` (not `Incomplete`).
  - Chat drops empty assistant turns, flattens array tool results on wire, preserves Gemini `thought_signature` and OpenRouter `reasoning_details`, retries once without `stream_options` on 400, blocks `length`-truncated tool calls, materializes `path` images, and yields byte-identical canonical wire prefixes even after a script shuffles JSON object key order inside `transcript.json` while keeping `tools` property order untouched.
  - Cross-provider conversion round-trips Responses, Anthropic, and Chat tool calls (verifying bijection ID remap on `call.1` + `call:1`), hoists `tool_result` images, maps `developer` to `user`, preserves `path` image blocks, and overwrites `last_good.json` on switch.

### Phase 6: Interactive CLI, bare-container TLS test, gated live smoke, and benchmarks

- **Create:** `src/cli.rs`, `tests/phase6_interactive.rs`, `src/rpc.rs` and `tests/phase6_rpc.rs` (`--rpc`, added after v1, see [rpc-and-frontends.md](rpc-and-frontends.md)), `tests/library_api.rs`, `tests/live_smoke.rs`, `contrib/harbor/barehand_agent.py`, `bench/overhead.sh`, `bench/prompt_tokens.py`, `bench/cache_replay.py`.
- **Build:**
  - Interactive terminal loop behind `#[cfg(feature = "cli")]` (including any future interactive terminal crates under the `cli` feature) with streaming output (handling `StreamEvent::Reset` cleanly on retries), `Ctrl-C` (`SIGINT`) wired to `CancellationToken` calling `agent.interrupted()` and returning to the prompt, `SIGTERM` calling `agent.interrupted()`, setting `status = SessionStatus::Interrupted`, saving state, and exiting `143` (`SIGHUP`: `129`), slash commands (`/model`, `/new`, `/resume`, `/fork`, `/context`, `/cost`), folder trust prompt, and lock-guarded `sync(&mut self, &SessionLock)`.
  - `tests/library_api.rs`: external-consumer smoke test proving a caller compiling with `--no-default-features` can create and open an `Agent` via the top-level `barehand` facade, drive a multi-turn session against a local mock server, subscribe to `StreamEvent`, and inspect `Meta` without pulling `clap` or the CLI binary.
  - `tests/live_smoke.rs` (`#[ignore]`, gated on `BAREHAND_LIVE_TESTS=1`): pads the initial prompt with a deterministic >4,500-token static context block (above OpenAI's 1,024 and Anthropic's 4,096 cache minimums) and validates real multi-turn streaming, reasoning and thinking round-trip, `path` image viewing, and non-zero `cached_tokens` on turn 2 against each configured provider.
  - Bare-container musl build verification script running the CI-built static `barehand` binary inside a minimal container with no `ca-certificates` package to prove `webpki-roots` fallback works end to end. This now runs in CI (`container-tls` job, `scripts/container-tls-check.sh`, via the hidden `barehand __tls-check` subcommand); it is not a required check because it needs external network access.
  - Tier 1 deterministic microbenchmarks (`bench/overhead.sh`, `bench/prompt_tokens.py`, `bench/cache_replay.py`) and thin Harbor adapter (`contrib/harbor/barehand_agent.py`) per [docs/benchmark-plan.md](benchmark-plan.md).
- **Exit tests (`tests/phase6_interactive.rs`, `tests/library_api.rs`, `tests/live_smoke.rs`):**
  - `cargo test --test library_api --no-default-features` passes without `clap` or `src/main.rs`.
  - `Ctrl-C` (`SIGINT`) calls `interrupted()`, closes open tool calls, returns to the interactive prompt, and leaves the session resumable; `SIGTERM` in interactive mode calls `interrupted()`, sets `status = "interrupted"`, saves state, and exits `143`; `SIGHUP` does the same with `129`. A new session that is not on disk yet is not saved by either.
  - Cross-process `sync(&mut self, &SessionLock)` reloads cleanly without logging a false edit.
  - Credential non-leakage check across `config.json`, `transcript.json`, `journal.jsonl`, `harness.log`, and external `trace/`.
  - Container TLS test passes without `ca-certificates`; Tier 1 overhead and wire-replay cache checks pass; `BAREHAND_LIVE_TESTS=1 cargo test -- --ignored` and Tier 2 Harbor dev slice (20 to 30 tasks vs FreeHand) pass before cutting v1.

### Phase 7: Optional extensions (post-v1)

Implement behind modular structs so core headless runs stay untouched.

1. **Compaction (done):** `src/extensions/compaction.rs`: Opt-in rolling summarization (`enabled: false` default) with tool-pair-safe boundary splitting, isolated no-tool summary call, concurrent-edit SHA guard, archive to `log/outputs/compaction-*.json`, and size-reduction check. The behavior is in [design-spec.md](design-spec.md#9-optional-extensions-outside-the-core-loop).
2. **Progress reminders (done):** `src/extensions/progress.rs`: Opt-in silence-budget reminders (5 tool-only turns or 60s, max 3 per user turn) riding existing requests.
3. **Undo snapshots (done):** `src/extensions/snapshots.rs` and `src/extensions/snapshots/restore.rs`: Private shared git store per `workdir` borrowing project objects via `objects/info/alternates`, excluding `.gitignore`, >1 MB files, and cache dirs, running pre-turn checkpoints asynchronously behind `tools_gate`, restoring files relative to open folders, and `/undo [--force]` in interactive mode. The behavior is in [design-spec.md](design-spec.md#9-optional-extensions-outside-the-core-loop).
4. **MCP client (done):** `src/extensions/mcp.rs` and `src/extensions/mcp/`: `barehand mcp tools|call|set-secret` over stdio (one server process for each call) and streamable HTTP, `${VAR}` expansion from the environment or `auth.json`, credentials taken out of the output, and `^[a-z0-9]{1,10}$` MIME extension sanitization. The behavior is in [design-spec.md](design-spec.md#9-optional-extensions-outside-the-core-loop). Servers that keep state between calls are a follow-up (#256).
5. **Claude on Vertex AI with Google sign-in (done):** `src/google_auth.rs` and `src/providers/vertex.rs`: access tokens from Application Default Credentials (user sign-in or service account key), kept in memory, renewed before they expire and once on HTTP 401, and sent only to Vertex AI. The behavior is in [design-spec.md](design-spec.md#9-optional-extensions-outside-the-core-loop). Still open: ChatGPT OAuth, plus optional WebSocket mid-turn steering inside `src/providers/responses.rs` via `tokio-tungstenite` with automatic HTTPS SSE fallback.
6. `bench/interactive_eval.py`: Tier 3 scripted multi-turn interactive caching benchmark (4K-token `AGENTS.md` prefix, pauses over 5 minutes, session resumes, and screenshot updates) comparing `barehand`, FreeHand, Pi, and Claude Code per [docs/benchmark-plan.md](benchmark-plan.md).

### Phase 8: Interactive UX polish and daily-driver ergonomics (post-v1)

Keep all Phase 8 crates and modules behind `#[cfg(feature = "cli")]` so library consumers (`--no-default-features`) and headless benchmark runs stay untouched:

1. **Multiline prompt editor and persistent history (done):** `src/input.rs` reads prompts with `reedline`: bracketed paste, `Shift+Enter` or `Ctrl+J` newlines, and prompt history shared by all sessions in `$BAREHAND_HOME/history`. Without a terminal it reads plain lines. To make prompts easy to find in the scrollback, a separator line as wide as the terminal goes in front of each prompt that follows other output (as the first line of the prompt, so `reedline` draws it again with the prompt), the `>` marker is bold green, and the text is bold. With `NO_COLOR` or `TERM=dumb`, the separator is made of `-` and nothing is styled.
2. **Concurrent type-ahead message queueing (done):** `TypeAhead` in `src/input.rs` keeps the editor on the screen during a turn, and `run_turns` in `src/cli.rs` feeds messages into the core loop's Step 2 drain through `Agent::message_queue`, as `--rpc` does (and pending-tail preservation through `append_pending_tail` when an edit is pending), so users can steer mid-turn without interrupting. The behavior is in [design-spec.md](design-spec.md) ("Typing during a turn"). The `ExternalPrinter` of `reedline` 0.49 is not used: it scrolls the screen away when it prints two or more lines at once over a one-line draft, and does not count the rows of a prompt with a separator. Instead, `Above` in `src/output.rs` collects the output, and the break signal stops the editor, which erases the prompt, prints the complete lines, and reads on with the same draft. `reedline` would then draw the prompt at its old place, over the output, so `take_down` first has it accept an empty message, which makes it forget that place.
3. **Interactive image attachment (done):** `UserMessage` in `src/message.rs` holds the text and the bytes of its images, which `ImageReader` reads and checks before anything is sent; the agent stores them in `.state/images/` and adds pinned `path` blocks. `src/attach.rs` finds `@path/to/image.png` and dropped paths in a prompt, and reads the clipboard (`Ctrl+V` or `/paste`) with `osascript`, `wl-paste`, or `xclip`. The behavior is in [design-spec.md](design-spec.md) ("Attaching images").
4. **Compact tool output and terminal rendering (done):** `src/output.rs` prints the events of a turn: one numbered line per tool call (`$ cmd`, exit code, and duration) with a collapsed output preview, and `/output [n]` for the full output. `src/markdown.rs` formats replies block by block (`pulldown-cmark` for the text inside a block) and removes control sequences. Printed text is never redrawn: held text is dropped on a retry, and a `[retrying]` line marks the break.
5. **Model aliases and presets (done):** User-defined `presets` in `$BAREHAND_HOME/config.json`, so that `barehand -m sonnet` or `/model opus` expands to `provider`, `model`, and `reasoning_effort`. The rules are in [Presets](design-spec.md#presets).
6. **Session picker and isolated background titles (done):** `/resume` without an argument opens a list with fuzzy search (`src/picker.rs`, which `Input::pick` in `src/input.rs` runs) showing title, `cwd`, last activity, and cost. With `auto_title` on, `src/title.rs` asks the model for a title while the prompt waits, isolated from the session per Section 1 rule 4 of [docs/design-spec.md](design-spec.md). The details are in [Session list and titles](design-spec.md#session-list-and-titles).
7. **Workflow shortcuts, completion, and notifications (done):** `/skill-name` commands (`find_skill` in `src/session.rs`), `!cmd` and `!!cmd` (`src/shell.rs`), `/edit` (`Input::run_program` in `src/input.rs`), tab completion of `/command` and `@path` (`src/complete.rs`, a `reedline` menu of its own, because `Enter` only acts on the menu in those of `reedline`), and notifications when long turns finish (`notify` in `src/cli.rs`); the behavior is in [design-spec.md](design-spec.md#crash-signal-and-interrupt-hygiene). On-demand `/compact` uses the compaction of Phase 7.
8. **Savepoints before the cache expires (done):** `src/savepoint.rs` decides and asks, `ExpiryWatch` in `src/cli.rs` runs it while the prompt waits and shows the countdown, and `src/digest.rs` prints `barehand transcript digest`. The design is in [cache-awareness.md](cache-awareness.md) ("Decision 1").
9. **Live cache entries and trace bodies (done):** `src/cache_entries.rs` derives the live entries from the call trace and the journal for `barehand cache points` and the `edit_cache_miss` event, and `barehand trace body` prints a request as it was sent. The live test, with its control, confirmed the assumption behind it on 2026-12-22 with `claude-sonnet-5-6`: reading a longer prefix refreshes the shorter entries inside it. The design is in [cache-awareness.md](cache-awareness.md) ("Live cache entries for edits").

## 6. Audit findings traceability matrix

Every gotcha uncovered during the `microsoft/FreeHand` (v0.1.3) audit and design review maps to its FreeHand reference, target module, mitigation, and verification test:

| Audit finding | FreeHand v0.1.3 reference | Owner module | Concrete mitigation | Verification test |
|---|---|---|---|---|
| Mid-turn rollback erases commands whose side effects already ran, or crashes between `transcript.json` and `meta.json` renames | `runtime/agent.py:1729` | `transcript.rs`, `session.rs`, `agent.rs` | Keep the pending tail in memory (appending on consecutive edits or queued user messages); persist `meta.json` (`transcript_edit_pending = true`) before writing edited `transcript.json` and guard `start()` against SHA mismatch vs `last_good.json`; Stage 1 rollback restores `last_good + pending_tail`, falling back to bare `last_good` only if tail fails. | `phase2_transcript` + `phase4_loop`: Stage 1 keeps bash tool output and queued user messages; mid-save crash never overwrites `last_good`; Stage 2 falls back cleanly. |
| `rejects_transcript_edit` catches unrelated HTTP 400s or blocks growth-edit overflow rollback | `runtime/agent.py:560, 1729` | `providers/mod.rs`, `agent.rs` | Match Step 1 via structured `error.param` or leading parameter prefix (never bare `model`, excluding `messages.N` and `input[N]`); roll back on overflow when `edit_grew_context == true`, stop with `context_full` (exit `2`) otherwise; run recovery retries in a bounded inner loop. | `phase4_loop`: `messages.3.content` `invalid_request_error`, `"this model does not support image input"`, and growth-edit overflow all avoid Step 1; `max_tokens` and shrink-edit overflow do not roll back. |
| Bare container TLS, `rustls` version mismatch, and proxy bypass | (Rust-specific) | `providers/mod.rs`, `.github/workflows/ci.yml` | Pin `rustls` to `reqwest`'s exact version (`cargo tree -p rustls`), use `ClientConfig::builder_with_provider(ring)`, check `add_parsable_certificates(res.certs).0 == 0` before `webpki-roots` 1.x fallback, call `.no_proxy()` only when `api_base` is loopback (keeping `reqwest` `"system-proxy"` active for external hosts), and build musl via `cargo-zigbuild` in CI. | Phase 6 container test without `ca-certificates`; `phase0_session` single-`rustls` tree check; `phase3_responses` TLS + proxy builder test. |
| Anthropic `system` to `user` role-flip cache bust | `runtime/providers.py:1176, 1395` | `providers/anthropic.rs` | Emit all Anthropic harness notes as `role: "user"` (no mid-conversation `system` downgrade). | `phase5_providers`: follow-up after status line keeps identical prefix bytes. |
| Anthropic `request_ends` lost on resume, stale after edits, or misaligned with wire filtering | `runtime/agent.py:749`, `providers.py:1209` | `session.rs`, `transcript.rs`, `providers/anthropic.rs` | Record `cache_anchors` as transcript-item counts in `meta.json`; snapshot `prev_cache_anchors` (preserving across consecutive unconfirmed edits) and restore on rollback; map surviving `anchor - 1` via `transcript_to_wire` for Slot 4. | `phase2_transcript` + `phase5_providers`: resume, wire-drop alignment, edit pruning, and rollback restore verified. |
| Anthropic `msg[0]` loss, `len < 2` breakpoint collision, min token table, mandatory `max_tokens`, partial `tool_result` pairing, and 5-breakpoint or mixed-TTL 400 | `runtime/providers.py:1209, 1400` | `config.rs`, `providers/anthropic.rs` | Send mandatory `max_tokens` and family-appropriate thinking (`adaptive` vs `budget_tokens`); normalize string `content` on wire; always strip pre-existing `cache_control` from `wire_messages` first; skip explicit message slots when `wire_messages.len() < 2` and walk downward with `checked_sub(1)`; 4-slot layout with per-model 512, 1024, 2048, 4096 table and 1h-before-5m ordering; `pair_calls` merges missing `tool_result` blocks into an existing partial `role: "user"` message. | `phase5_providers`: 0, 1, and 45+ message runs verify all 4 slots, stale `cache_control` stripping, no underflow, mandatory `max_tokens`, ordering, and partial `tool_result` merging. |
| 5-minute TTL expiry and exact 5m vs 1h write billing | `runtime/providers.py:1400` | `config.rs`, `providers/anthropic.rs`, `providers/responses.rs` | Support `cache_ttl: "1h"` and `prompt_cache_retention: "24h"`; bill from `usage.cache_creation.ephemeral_5m_input_tokens` and `ephemeral_1h_input_tokens`. | `phase0_session` + `phase5_providers`: wire TTL and split write billing verified. |
| Rust JSON key reordering without scrambling `tools` schema | (Rust-specific) | `transcript.rs`, `providers/mod.rs`, `providers/chat.rs` | Store raw `Vec<Value>` with `preserve_order` on disk; `BTreeMap`-canonicalize transcript items only on wire; leave `tools` and `system` key order intact; ban `HashMap` crate-wide via `clippy.toml`. | `phase3_responses` + `phase5_providers`: shuffled disk keys keep identical wire prefix; `tools` order untouched; Gemini `thought_signature` survives. |
| Formatting-only `transcript.json` rewrite churn | `runtime/agent.py:1006` | `transcript.rs` | Check structural JSON equality after SHA mismatch; ignore formatting-only writes. | `phase2_transcript`: re-indented file yields `NoOpReformat`. |
| Cumulative-only meter and silent append-only cache misses | `runtime/agent.py:1590` | `agent.rs`, `calltrace.rs` | Report last-turn cached % and writes; optional `prompt_cache_hint`; snapshot prior metrics and `was_mutated_turn` before `account(resp)` and clearing `edited_pending`; check `prev_cached + prev_write` against provider TTL window; strip `cache_control` before diffing. | `phase4_loop`: Turn 2 miss detection, skip conditions, and wire diff verified. |
| Base64 walls, reused-path (`screen.png`) or copied-block image bugs, and JPEG SOF parsing | `runtime/providers.py:1339` | `images.rs`, `transcript.rs` | Snapshot `{"type": "image", "path": p}` to `.state/images/<sha256>.<ext>` storing `"snapshot": {"path", "sha256", "ext"}` (or `{"path", "error"}` on failure), re-snapshot when `snapshot.path != p`, fall back to `path` if the snapshot file is missing, enforce per-provider byte caps on snapshot and send (on Anthropic by API host), and exclude `0xFFC4`, `0xFFC8`, `0xFFCC` from JPEG SOF scan. | `phase2_transcript` + `phase3_responses` + `phase5_providers`: overwriting `screen.png`, copying a block to a new path, failed-path stability, missing-snapshot fallback, provider-switch cap, and DHT and DAC JPEGs verified. |
| Non-streamed unfinished or error HTTP 200 replies and SSE keepalive leaks | `runtime/providers.py:127` | `providers/sse.rs`, `providers/responses.rs`, `providers/anthropic.rs`, `providers/chat.rs` | Validate terminal status, object shape, and absent `error` key on JSON 200 replies across all 3 providers; clear `current_event` on every blank SSE line and split raw bytes on `b'\n'`. | `phase3_responses` + `phase5_providers`: `in_progress`, 200-error bodies, and `event: ping\n\n` keepalives verified. |
| Cutoff tool calls (`status == "incomplete"`) executed with truncated JSON | (Cross-provider) | `providers/responses.rs`, `providers/anthropic.rs`, `providers/chat.rs`, `agent.rs` | Tag only unfinished or truncated `ToolCall`s with `invalid_reason` whenever `status == Incomplete` (leaving earlier completed calls runnable, and mapping Anthropic `refusal` to `Completed` + `refusal` rather than `Incomplete`); check `tc.invalid_reason` first in Step 9 before spawning `bash`. | `phase3_responses` + `phase4_loop` + `phase5_providers`: truncated tool calls never run `bash` while earlier completed calls still run; Anthropic refusals stop in Step 6. |
| Chat empty assistant turns and array tool results | `runtime/providers.py:920, 936` | `providers/chat.rs` | Drop empty assistant messages, coerce `content: null` to `""`, flatten non-string tool results on wire. | `phase5_providers`: wire body drops empties and flattens tool arrays without mutating disk. |
| Hook pipe deadlocks, missing timeouts, and bash cleanup | `hooks.py:26, 77` | `hooks.rs`, `bash.rs` | Seeked temporary files for hook stdio, enforced `timeout_s` with `killpg`, `ProcessGroupGuard` (`pid > 1`, disarmed on `wait()`), seek past `header.len()` before 4 MB body cap, `O_CLOEXEC` on `session.lock` (never unlinked on drop). | `phase1_bash`: 1 MB stdin, hung hook timeout, dropped future kill, multi-line and >2 MB header seek, and background `session.lock` non-inheritance verified. |
| Anthropic `x-api-key` and no `block_binding` | `runtime/providers.py:1085` | `providers/anthropic.rs` | Send `x-api-key` header and omit `anthropic-beta` block-binding headers. | `phase5_providers`: assert request headers match contract. |
| Multiplicative retry loops and duplicate UI deltas on retry | `runtime/agent.py:1156, 1244` | `providers/retry.rs` | Single retry loop with independent per-class counters, backoff on all classes, 600s `Retry-After` cap, `retry_budget_s` across all classes, `source()` walking, retry-sleep exclusion from `model_latency_s`, and `StreamEvent::Reset` before stream retries. | `phase3_responses`: counter caps, `Reset` event, 600s cap, latency exclusion, and all 3 `Retry-After` formats verified. |
| MCP MIME subtype path traversal | `mcp.py:45, 439` | `extensions/mcp.rs` | Validate extension against `^[a-z0-9]{1,10}$`, else `.bin`. | Phase 7 MCP test: `image/../../evil` writes `image-1.bin`. |
