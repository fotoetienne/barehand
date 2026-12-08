# Verification plan: barehand

This plan defines the formal verification and property-based testing layer for `barehand`, complementing the offline integration matrix in [docs/design-spec.md](design-spec.md) and the phased milestones in [docs/implementation-plan.md](implementation-plan.md). It follows the `pstack` formal verification workflow installed under `.agents/skills/`: use TLA+ (with TLC and `/statechart`) for multi-step state machines and crash interleavings, Kani for bounded symbolic proofs on pure Rust code, and `proptest` for JSON trees and arbitrary byte streams where symbolic execution is impractical.

## 1. Verification strategy and tool selection

Focus formal verification on promises where a failure harms users (corrupted transcripts, lost `bash` side effects, runaway API spend, silent cache busts, or harness panics) and where example-based tests rarely reach the breaking order or input. Start with the strongest target in the repository rather than the easiest one.

| Tool | Target class | Repository location | Runs at |
|---|---|---|---|
| TLA+ (TLC via `/statechart`) | Event ordering, four-file crash recovery, two-stage rollback, cross-process sync, ReAct turn loop, and the 8-step recovery cascade | `verification/tla/*.tla`, `*.cfg`, `*.view.mjs` | Before Phase 0 (design check), anchored to Rust code in Phases 2 and 4 |
| Kani (`cargo kani`) | Bounded symbolic checks on pure Rust code: cost accounting, header stripping, UTF-8 middle truncation, binary image parsers, unified retry decisions, and Anthropic 4-slot breakpoints | `#[cfg(kani)] mod proofs` inside each source module | Phases 0, 1, 2, 3, and 5 |
| Proptest (`proptest` dev-dependency) | Generated-input checks on heap-heavy `serde_json::Value` trees and arbitrary byte streams: SSE framing, `pair_calls`, `canonicalize_json`, `CallTrace`, `convert()`, and `filter_env` | `tests/phase*_*.rs` | Phases 1, 2, 3, 5, and 7 |
| Integration and container tests (no formal model) | OS and FFI contracts (`ProcessGroupGuard`, `killpg`, `O_CLOEXEC`, `File::try_lock`, `sync_all` plus `rename`, `rustls-native-certs` fallback), CLI flags, and config merging | `tests/phase*_*.rs`, `tests/live_smoke.rs` | Phases 0 through 6 |

### Why TLA+ with `/statechart`

TLA+ is the default choice for ordering and crash-interleaving models across languages, and it integrates directly with the project-local `/statechart` skill (`.agents/skills/statechart/SKILL.md`). On first run, `/statechart` installs TLC and Java via `mise`, runs TLC against the spec and config, prints the shortest counterexample path in plain words on failure, and renders a Mermaid statechart on pass (for models up to 500 states). Keeping state-machine verification in TLA+ removes the need for a separate Quint or Apalache toolchain while giving reviewers plain-language traces without reading TLA+ syntax.

### Verification quality rules

Every check and generated verify skill follows the seven criteria in `.agents/skills/create-formal-verification-skill/SKILL.md`:

1. **True to the code.** Every TLA+ action and Kani harness points to named files and functions in `src/`. An indivisible step in a TLA+ model must be an indivisible step in the code (for example, each atomic file rename is its own action). Pre-Phase-0 TLA+ models check the design specification; once Phases 2 and 4 land, map every action 1-to-1 to the Rust implementation before recording a sync commit.
2. **Able to fail.** Never accept a check that you have only seen pass. Before handing off a verify skill or advancing a phase gate, apply a scratch break to the real code (or design spec) that violates the property, follow the verify skill cold to confirm it catches the break, and revert the scratch break.
3. **Findings stay findings.** Never weaken a property or model to make a failing check pass. When a TLA+ model reports a violation against real code, replay the counterexample step by step against the code. If a step cannot occur in the code, fix the model. If every step can occur, report the bug with the counterexample in the code's words, and land verification updates in a commit separate from any product fix.
4. **Honest about scope.** State the exact property, the user harm, the bounds and assumptions, and what is excluded. A bounded pass proves the model or bound, not the whole system.
5. **Readable without the tool.** State every property and harm in one plain sentence each. Pair every TLA+ spec with a `--view` module that labels states and transitions in operator terms rather than variable or action names.
6. **Cheap to rerun.** Expose one reproducible command with a pinned tool version so agents run it on every change to covered files.
7. **Kept in step with the code.** Record covered files, covered functions, and the `sync_commit` SHA inside each generated verify skill. Move `sync_commit` forward only after confirming the verification describes the code at the new commit.

## 2. Patched design gaps and open decision

Four concrete edge cases identified during formal review are now patched in [docs/design-spec.md](design-spec.md) and [docs/implementation-plan.md](implementation-plan.md). Keep all four as explicit scratch-break regression cases in the Pre-0 TLA+ models, Phase 5 Kani harnesses, and `proptest` suites:

1. **Four-file crash window between `transcript.json` and `meta.json` (patched).** Step 10 now persists `meta.json` (with `transcript_edit_pending = true`) before writing the edited `transcript.json`, and `start()` sets `transcript_edit_pending = true` whenever valid on-disk `transcript.json` differs from both `meta.transcript_sha` and `.state/transcript.last_good.json`.
2. **Back-to-back edits overwriting `pending_tail.json` (patched).** Adopting an edit or appending a queued user message while `meta.transcript_edit_pending` is true now appends to `.state/pending_tail.json` instead of overwriting it with an empty array.
3. **Anthropic breakpoint placement when `wire_messages.len() < 2` (patched).** Breakpoint selection now skips Slots 2 through 4 whenever `wire_messages.len() < 2` or `budget == 0`, and walks downward with `checked_sub(1)` so uncacheable prefixes never underflow `usize`.
4. **Anthropic `pair_calls` on partial `tool_result` recovery (patched).** When the immediately following message after an `assistant` message with dangling `tool_use` blocks is already a `role: "user"` message containing partial `tool_result` blocks for that turn, `pair_calls` appends the missing synthetic `tool_result` blocks into that existing message instead of inserting a second `role: "user"` message.
5. **Open decision: unbounded `status == "incomplete"` loop in interactive mode.** In [docs/design-spec.md](design-spec.md) Section 6 (step 11), a response with `status == "incomplete"` and zero tool calls continues the loop so the model can finish. Because interactive mode sets `max_turns = null`, a misconfigured `max_output_tokens` cap can spin indefinitely until the user interrupts. Decide before Phase 4 whether to cap consecutive `incomplete` continuations (for example, at 5) like `empty_replies` is capped at 2.

## 3. Primary target: TLA+ state-machine models

The strongest verification target in `barehand` is the combined persistence, rollback, and error-recovery state machine. A bug here silently destroys user history, drops records of `bash` commands that already mutated disk, or traps the agent in a paid API loop.

Write both TLA+ models under `verification/tla/` before Phase 0. Follow the `/statechart` conventions in every spec: write `Next` as a disjunction of named actions (so TLC names every step), include a no-op terminal action (`Done == ... /\ UNCHANGED vars`) so valid end states satisfy `NoDeadlock`, keep constants small or add a `CONSTRAINT` (targeting at most 500 states when rendering a full statechart), and always pass a scratch `--out` directory outside the repository.

### 3.1 Transcript lifecycle, four-file crash recovery, and two-stage rollback

- **Files:** `verification/tla/TranscriptLifecycle.tla`, `TranscriptLifecycle.cfg`, `TranscriptLifecycle.view.mjs`
- **Covered Rust code (anchored in Phase 2 and Phase 4):** `src/transcript.rs` (`TranscriptStore::save`, `load_if_edited`, `rollback_pending`, `confirm_accepted`), `src/session.rs` (`Session::start`, `Session::sync`), and `src/agent.rs` (turn commit and rollback calls).
- **Property:** Unaccepted transcript edits never overwrite `.state/transcript.last_good.json`, mid-turn `bash` side effects survive Stage 1 rollback across restarts and follow-up edits, and cross-process sync never logs a false manual edit.
- **Harm:** Breaking this promise either leaves a session permanently unrecoverable after a bad edit or hides executed `bash` side effects from the model, causing duplicate or destructive commands on retry.
- **Indivisible steps modeled:** Each atomic file write (`WritePendingTail`, `WriteMeta`, `WriteTranscript`, `PromoteLastGood`) is a separate TLA+ action so `CrashAndRestart` can fire between any two renames. Other actions cover `RunBashWithSideEffects`, `EditMidTurn`, `EditBetweenTurns` (valid, no-op reformat, invalid JSON), `SyncOtherProcess`, `ApiAccept`, `ApiRejectHistory`, `ApiRejectOverflow`, and `ApiRejectConfig`.
- **Invariants:**
  - `LastGoodAlwaysAccepted`: `disk_last_good` always equals the initial transcript or a transcript version accepted by `ApiAccept`.
  - `SideEffectsSurviveStage1`: After a mid-turn edit with `bash` side effects, Stage 1 rollback restores `disk_last_good` plus that turn's `pending_tail`, even after a crash or an intervening between-turn edit.
  - `RollbackAtMostTwoStages`: Stage 1 runs at most once per pending edit; a second history rejection restores bare `disk_last_good`, clears `edited_pending` and `rollback_tried_with_tail`, and removes `disk_pending_tail`.
  - `NonHistoryErrorsPreserveEdit`: `ApiRejectConfig` and shrink-edit `ApiRejectOverflow` (`!edit_grew_context`) never revert `items` or clear `edited_pending`; growth-edit `ApiRejectOverflow` (`edited_pending && edit_grew_context`) routes into two-stage rollback and restores `prev_cache_anchors`.
  - `SyncNoFalseEdit`: Process B running `SyncOtherProcess` after Process A commits never increments `transcript_edits` or sets `edited_pending`.
  - `AnchorsPrunedPastEdit`: Every surviving anchor in `disk_meta.cache_anchors` is less than or equal to the earliest `first_changed_idx` since the last accepted call.
- **Bounds and exclusions:** Bounded to 2 processes, 2 concurrent turns, and small abstract transcript IDs (3 to 4 versions). Assumes `std::fs::rename` plus `sync_all()` is atomic per file and `File::try_lock()` provides mutual exclusion. Does not model JSON parsing details or OS filesystem corruption.
- **Scratch-break validation:** Swap `WriteTranscript` ahead of `WriteMeta` (confirm `CrashAndRestart` breaks `LastGoodAlwaysAccepted`), or let `EditBetweenTurns` overwrite `disk_pending_tail` with empty (confirm `SideEffectsSurviveStage1` fails).

### 3.2 Core ReAct turn loop and 8-step recovery cascade

- **Files:** `verification/tla/RecoveryCascade.tla`, `RecoveryCascade.cfg`, `RecoveryCascade.view.mjs`
- **Covered Rust code (anchored in Phase 4):** `src/agent.rs` (`Agent::run_turn`, error recovery cascade) and `src/providers/mod.rs` (`ModelError::is_non_history_config_error`, `is_context_overflow`, `rejects_transcript_edit`).
- **Property:** Every turn terminates within its configured budget without recovery cycles, honors exact recovery precedence, and never retries or executes tools after a safety refusal.
- **Harm:** Breaking this promise traps the agent in an unbounded paid API loop, reverts a valid transcript edit on context overflow, or executes tool calls from a refused response.
- **Invariants:**
  - `RefusalIsTerminalAndPure`: A refusal sets `status = "stopped_refusal"`, adds zero transcript items, runs zero tools, and performs zero retries.
  - `RecoveryStrictlyDecreases`: Every recovery retry inside a single turn strictly decreases the lexicographic tuple `(edited_pending, !rollback_tried_with_tail, !compacted_this_turn, has_unpaired_calls, has_images, has_reasoning)`.
  - `RecoveryPrecedence`: Top-level non-history 400 errors always fail fast without rollback; context overflow routes into `edited_pending` rollback when `edited_pending && edit_grew_context`, and otherwise compacts or stops without rollback; `edited_pending` rollback runs before `strip_images` when `edited_pending` is true; bad user-attached images (when `edited_pending` is false) reach `strip_images`; inner recovery retries cap at 6 iterations without double-incrementing `meta.turn`.
  - `EmptyReplyBound`: Consecutive empty replies retry at most twice without appending assistant items; the third sets `status = "error"`.
  - `BudgetStopsLoop`: No model call starts once `turn - start_turn >= max_turns` or `cost_usd >= max_cost_usd`.
  - `InteractiveIncompleteCheck`: Checks liveness and termination when `max_turns` is unset and the model repeatedly returns `status == "incomplete"` with zero tool calls.
- **Bounds and exclusions:** Bounded to `max_turns <= 3`, `max_cost_usd <= 3`, and abstract boolean flags for transcript contents. Does not model HTTP transport retries (covered by Kani in `src/providers/retry.rs`).
- **Scratch-break validation:** Reorder `edited_pending` rollback ahead of `is_context_overflow` (confirm `RecoveryPrecedence` fails), or omit resetting `rollback_tried_with_tail` guard (confirm `RecoveryStrictlyDecreases` fails).

## 4. Secondary targets: Kani proofs on pure Rust code

Factor every algorithm below into a pure Rust function taking slices, integers, or small enums with no I/O, async runtime, or `serde_json::Value` allocations. Place proofs inside `#[cfg(kani)] mod proofs` in each module so normal `cargo test` builds stay fast and dependency-free.

### Phase 0: Cost accounting (`src/config.rs`)

- **Pure function:** `compute_call_cost(usage: &Usage, rate: &PricingRate, ttl: CacheTtl) -> f64`
- **Property:** Cost computation never panics, underflows, produces `NaN` or negative values, or double-counts 5-minute and 1-hour cache writes for any token counts.
- **Harm:** A malformed provider usage payload crashes the harness mid-turn (`u64` subtraction panic) or corrupts `meta.cost_usd`, bypassing `max_cost_usd`.
- **Harnesses (`cargo kani --harness verify_cost_`):**
  - `verify_cost_no_underflow_or_nan`: Arbitrary `u64` token counts (including `cached_tokens + cache_write_tokens > input_tokens`) and finite non-negative rates yield finite cost `>= 0.0` with zero panics.
  - `verify_cost_split_write_billing`: When `cache_write_5m_tokens` or `cache_write_1h_tokens` is set, `cache_write_tokens` is not billed a second time.
  - `verify_cost_long_tier_switch`: Crossing `long_above` switches every rate component to `rate.long`.
- **Bounds and exclusions:** Exhaustive over `u64` counts and symbolic finite non-negative `f64` rates; excludes string model-prefix stripping (`base_model()`, covered by unit tests).
- **Scratch-break validation:** Replace `saturating_sub` with `-` in `plain_input` calculation and confirm `verify_cost_no_underflow_or_nan` fails.

### Phase 1: Command header strip and UTF-8 middle truncation (`src/bash.rs`)

- **Pure functions:** `strip_command_header(raw: &[u8], header_len: usize) -> &[u8]` and `middle_truncate_utf8(text: &str, max_chars: usize, marker: &str) -> String`
- **Property:** Stripping the `$ {cmd}\n` prefix and middle-truncating tool output never panics on slice bounds or multi-byte UTF-8 char boundaries.
- **Harm:** A multi-line command, empty output file, or CJK or emoji output at the 40 KB boundary crashes the agent mid-turn and loses the tool result.
- **Harnesses (`cargo kani --harness verify_bash_`):**
  - `verify_bash_header_strip_total`: Arbitrary slices up to 32 bytes and any `usize` `header_len` (including `header_len > raw.len()`) never panic and return a subslice of `raw`.
  - `verify_bash_middle_truncate_utf8`: Valid UTF-8 sequences up to 24 bytes (1-, 2-, 3-, and 4-byte codepoints) and any `max_chars` (including `0` and `1`) never panic, preserve `text` unchanged when `chars <= max_chars`, and keep `head + tail == max_chars` when truncated.
- **Bounds and exclusions:** Bounded to 32-byte raw slices and 24-byte UTF-8 strings; excludes the 4 MB file-seek I/O wrapper (covered by `tests/phase1_bash.rs`).
- **Scratch-break validation:** Slice `text` by byte index `max_chars / 2` instead of char boundary and confirm `verify_bash_middle_truncate_utf8` catches the UTF-8 boundary panic.

### Phase 2: Image header sniffing and dimension parsing (`src/images.rs`)

- **Pure functions:** `sniff_image_mime(bytes: &[u8]) -> Option<ImageMime>` and `parse_image_dimensions(bytes: &[u8]) -> Option<(u32, u32)>`
- **Property:** Sniffing MIME types and parsing PNG, JPEG (excluding non-SOF markers `0xFFC4`, `0xFFC8`, and `0xFFCC`), GIF, and WEBP dimensions never panics, indexes out of bounds, overflows, or loops infinitely on any byte sequence.
- **Harm:** A corrupt or crafted file referenced in `transcript.json` crashes or hangs the harness during wire preparation or edit classification.
- **Harnesses (`cargo kani --harness verify_image_`):**
  - `verify_image_sniff_mime_total`: Total panic-freedom over arbitrary byte slices up to 16 bytes; returns `Some` only on exact PNG, JPEG, GIF, or WEBP signatures.
  - `verify_image_parse_png_gif_webp_total`: Total panic- and overflow-freedom over arbitrary slices up to 48 bytes for PNG `IHDR`, GIF `LSD`, and WEBP `VP8 `, `VP8L`, and `VP8X`.
  - `verify_image_parse_jpeg_sof_terminates`: For arbitrary JPEG-prefixed slices up to 64 bytes with an explicit unwind bound, the TLV segment walker rejects segment lengths `< 2`, advances strictly forward, stays in bounds, and terminates.
- **Bounds and exclusions:** Bounded to 16 to 64 bytes; excludes filesystem `metadata.is_file()` checks and base64 encoding (covered by `tests/phase2_transcript.rs`).
- **Scratch-break validation:** Remove the `seg_len < 2` check in the JPEG walker and confirm `verify_image_parse_jpeg_sof_terminates` fails on unwinding or underflow.

### Phase 3: Unified retry decision state machine (`src/providers/retry.rs`)

- **Pure type:** `RetryState::on_error(&mut self, err: RetryErrorClass, response_started: bool, elapsed_ms: u64) -> RetryDecision`
- **Property:** Finite retry classes stay independently bounded without multiplicative nesting, non-retryable errors fail on attempt 1, `StreamEvent::Reset` fires if and only if a started stream retries, and `retry_budget_s` bounds unbounded connection waits.
- **Harm:** Retry bugs cause `4 * 5 = 25` request storms, duplicate streamed text in interactive UIs, or hang forever past `retry_budget_s`.
- **Harnesses (`cargo kani --harness verify_retry_`):**
  - `verify_retry_independent_bounds`: Over any error sequence, finite-class attempts never exceed `1 + request_max_retries + stream_max_retries + json_retries`.
  - `verify_retry_localhost_and_fail_fast`: Localhost `ConnectionRefused` stops at 3 attempts; TLS certificate errors and non-retryable codes fail on attempt 1 with zero sleep.
  - `verify_retry_reset_event_exact`: `RetryDecision::Retry { emit_reset, .. }` has `emit_reset == response_started` on every retry path; `RetryDecision::Fail` never emits a reset.
  - `verify_retry_backoff_and_budget`: `min(5_000 * 2^min(n, 4), 60_000)` never overflows for any `u32` counter, and `retry_budget_s = Some(b)` guarantees termination even when `unbounded_connection_retries` is true.
- **Bounds and exclusions:** Bounded to small retry caps (for example `0..=5`) for symbolic loop unrolling; excludes HTTP header parsing (`httpdate`) and `tokio::select!` cancellation timing (covered by `tests/phase3_responses.rs`).
- **Scratch-break validation:** Forget to set `emit_reset = response_started` on the `connection_retries` branch and confirm `verify_retry_reset_event_exact` fails.

### Phase 5: Anthropic 4-slot cache breakpoint selector (`src/providers/anthropic.rs`)

- **Pure functions:** `select_cache_breakpoints(len: usize, cacheable: &[bool], existing_count: usize, sticky_eligible: bool, stride: usize, anchors: &[usize]) -> Vec<usize>`, `prune_cache_anchors(anchors: &mut Vec<usize>, first_changed_idx: usize)`, and `validate_ttl_order(slots: &[(usize, CacheTtl)]) -> bool`
- **Property:** Total `cache_control` markers never exceed 4, every explicit breakpoint lands on a valid cacheable index strictly below `len - 1`, anchors past an edit are pruned, and 1-hour markers always precede 5-minute markers.
- **Harm:** Exceeding 4 markers, marking a `thinking` block, or inverting TTL order causes HTTP 400 errors on every turn; stale anchors silently bust the Anthropic prompt cache.
- **Harnesses (`cargo kani --harness verify_anthropic_`):**
  - `verify_anthropic_breakpoint_budget_cap`: For `len` in `0..=64`, arbitrary `cacheable` masks, `existing_count` in `0..=8`, `stride` in `1..=64`, and arbitrary `anchors`, `1 + existing_count + selected.len() <= 4` whenever `existing_count <= 3`, and `selected` is empty when `existing_count >= 3`.
  - `verify_anthropic_breakpoint_indices_valid`: `selected` is empty whenever `len < 2`; otherwise every `i` in `selected` satisfies `i < len - 1` and `cacheable[i] == true`, with strictly ascending unique indices and zero panics or underflows.
  - `verify_anthropic_anchor_pruning_and_ttl_order`: Every surviving anchor satisfies `a <= first_changed_idx` in sorted unique order; `validate_ttl_order` returns true if and only if every `CacheTtl::OneHour` index is strictly less than every `CacheTtl::FiveMin` index.
- **Bounds and exclusions:** Bounded to `len <= 64` messages; excludes recursive JSON walking to count `existing_count` (covered by `proptest` in `tests/phase5_providers.rs`).
- **Scratch-break validation:** Remove the `len < 2` guard and confirm `verify_anthropic_breakpoint_indices_valid` fails at `len == 1`.

## 5. Property-based tests for JSON and byte streams (`proptest`)

Per `create-formal-verification-skill`, when a code-level formal verifier is impractical for heap-allocated JSON trees or arbitrary byte streams, test the real Rust functions with generated inputs rather than hand-modeling them. Add `proptest = "1.6"` to `[dev-dependencies]` in `Cargo.toml` and run these properties inside the existing phase test binaries.

| Phase and test file | Covered code | Property, harm, and scratch-break test |
|---|---|---|
| Phase 1 (`tests/phase1_bash.rs`) | `src/shellenv.rs` (`filter_env`) | Property: default secret patterns (`*KEY*`, `*SECRET*`, `*TOKEN*`, case-insensitive) never survive unless listed in `set`, and `BAREHAND_SESSION` is always present afterward. Harm: leaks API keys into subprocesses or breaks `bash` transcript path discovery. Scratch break: skip case-folding on `exclude` globs. |
| Phase 2 (`tests/phase2_transcript.rs`) | `src/calltrace.rs`, `src/transcript.rs` | Property: `TraceReader::body(n)` reconstructs exact recorded SHA-256 across random append, edit, and truncate sequences; `diff_without_cache_control` ignores `cache_control` at any nesting depth; whitespace or key-order rewrites return `EditOutcome::NoOpReformat`. Harm: broken audit reconstruction or false cache-miss diagnostics. Scratch break: omit nested `tool_result.content` stripping in `diff_without_cache_control`. |
| Phase 3 (`tests/phase3_responses.rs`) | `src/providers/sse.rs`, `src/providers/mod.rs`, `src/providers/responses.rs` | Property: splitting any generated SSE stream at arbitrary byte boundaries (including inside `\r\n` and multi-byte UTF-8) produces identical `Vec<SseFrame>` to single-chunk delivery; `canonicalize_json` is idempotent, key-permutation invariant, lossless for unknown fields, and leaves `tools` order untouched; `ResponsesProvider::pair_calls` yields `open_calls(&items).is_empty()`, preserves item order, and is idempotent. Harm: lost stream frames, silent prefix cache busts, or HTTP 400 unpaired tool calls after crashes. Scratch break: drop trailing buffer flush on EOF or sort keys inside `tools`. |
| Phase 5 (`tests/phase5_providers.rs`) | `src/providers/anthropic.rs`, `src/providers/chat.rs`, `src/providers/convert.rs` | Property: `AnthropicProvider::pair_calls` (including partial `tool_result` recovery) and `ChatProvider::pair_calls` leave `open_calls(&items)` empty and are idempotent; Mistral 9-character ID remapping is collision-free and leaves no `user` message directly after a `tool` message; `convert(items, src, dst)` preserves `{"type": "image", "path": "..."}` blocks, produces valid collision-free destination IDs, and preserves closed pairing. Harm: unrecoverable sessions after crashes or mid-session provider switches. Scratch break: insert a second `user` message when a partial `tool_result` message already exists. |
| Phase 7 (`tests/phase7_extensions.rs`) | `src/extensions/mcp.rs`, `src/extensions/compaction.rs` | Property: MCP MIME subtype sanitization never emits `/`, `\`, `..`, or extensions outside `^[a-z0-9]{1,10}$` or `bin`; compaction cut boundaries never split a tool-call and tool-result group. Harm: path traversal on binary MCP output or HTTP 400 broken tool pairs after compaction. Scratch break: relax the `..` check in the MIME sanitizer. |

## 6. Generated project-local verify skills and maintenance workflow

The `pstack` skills are installed in `.agents/skills/`:

- `.agents/skills/create-formal-verification-skill/SKILL.md`: workflow for creating each project-local verify skill and validating it on a scratch break before handoff.
- `.agents/skills/maintain-formal-verification-skill/SKILL.md`: upkeep pass for catching drift after merges or refactors that skipped the verify skill.
- `.agents/skills/statechart/SKILL.md`: TLC runner and Mermaid visualizer for TLA+ models.

### Project-local verify skills to generate

Generate three focused project-local skills as their covered code lands, each written for an agent reading it cold mid-change:

1. **`.agents/skills/verify-transcript-and-recovery/SKILL.md`** (generated Pre-0, anchored in Phase 2 and Phase 4): Covers `TranscriptLifecycle.tla` and `RecoveryCascade.tla`, lists the exact functions in `src/transcript.rs`, `src/session.rs`, and `src/agent.rs`, records `sync_commit`, states bounds and exclusions, and instructs the agent to inspect every TLA+ result with `/statechart` (referring to `/statechart` by name without copying its internal paths or options).
2. **`.agents/skills/verify-pure-invariants/SKILL.md`** (created in Phase 0, expanded through Phase 5): Covers all `#[cfg(kani)]` proof harnesses across `src/config.rs`, `src/bash.rs`, `src/images.rs`, `src/providers/retry.rs`, and `src/providers/anthropic.rs`, with pinned `kani-verifier` version, per-module commands, bounds, and `sync_commit`.
3. **`.agents/skills/verify-wire-and-pairing/SKILL.md`** (created in Phase 2, expanded through Phase 5): Covers the `proptest` suites for `src/shellenv.rs`, `src/calltrace.rs`, `src/providers/sse.rs`, `src/providers/mod.rs`, `src/providers/responses.rs`, `src/providers/anthropic.rs`, `src/providers/chat.rs`, and `src/providers/convert.rs`, with covered functions and `sync_commit`.

### Maintenance pass after merges or refactors

When commits modify covered files without running the verify skill, run `/maintain-formal-verification-skill`:

1. Read each project-local verify skill and run every check once before editing anything.
2. Diff every covered file from `sync_commit` to `HEAD`, checking also for renamed, moved, or newly added functions that write the same guarded state.
3. Update models and harnesses from the code (never from what makes the check pass), preserving 1-to-1 atomicity with the code. Change a property only when commit messages, tests, or doc comments prove the promise changed on purpose.
4. Rerun each check. If it passes, prove it can still fail on a scratch break against the updated code. If it fails, replay the counterexample step by step against the real code to separate model drift from a product bug.
5. Classify every check as `in sync`, `updated`, `bug` (or `updated` and `bug` when a stale passing check fails after updating), or `blocked`. Update `sync_commit` only for non-blocked checks, and commit verification updates separately from product fixes.

## 7. Repository layout, setup, and phase gates

### Repository layout

```text
.agents/skills/
  create-formal-verification-skill/SKILL.md
  maintain-formal-verification-skill/SKILL.md
  statechart/SKILL.md
  verify-transcript-and-recovery/SKILL.md    # Generated Pre-0, anchored in Phases 2 and 4
  verify-pure-invariants/SKILL.md            # Generated Phase 0, expanded through Phase 5
  verify-wire-and-pairing/SKILL.md           # Generated Phase 2, expanded through Phase 5
verification/
  tla/
    TranscriptLifecycle.tla
    TranscriptLifecycle.cfg
    TranscriptLifecycle.view.mjs
    RecoveryCascade.tla
    RecoveryCascade.cfg
    RecoveryCascade.view.mjs
src/
  config.rs                                  # #[cfg(kani)] mod proofs (verify_cost_*)
  bash.rs                                    # #[cfg(kani)] mod proofs (verify_bash_*)
  images.rs                                  # #[cfg(kani)] mod proofs (verify_image_*)
  providers/
    retry.rs                                 # #[cfg(kani)] mod proofs (verify_retry_*)
    anthropic.rs                             # #[cfg(kani)] mod proofs (verify_anthropic_*)
```

### One-time local toolchain setup

- **TLA+ and TLC:** Run `/statechart` once against a `.tla` file (requires Node 22.18+ or Bun 1.1.5+ and network access on the first run to install TLC and Java via `mise`).
- **Kani:** Pin and install the verifier once:
  ```bash
  cargo install --locked kani-verifier
  cargo kani setup
  ```

### Per-phase verification gates

Run each phase's gate alongside `cargo test` and `cargo clippy --all-targets -- -D warnings` before advancing.

| Phase | Verification gate |
|---|---|
| Pre-0 (design gate) | Run `/statechart` on `TranscriptLifecycle.tla` and `RecoveryCascade.tla` (writing `--out` to a scratch directory outside the repo); confirm the Pre-0 design gaps fail before the fix and pass after; generate `.agents/skills/verify-transcript-and-recovery/SKILL.md` |
| Phase 0 | `cargo kani --harness verify_cost_`; validate on scratch break; generate `.agents/skills/verify-pure-invariants/SKILL.md` |
| Phase 1 | `cargo kani --harness verify_bash_` plus `cargo test --test phase1_bash` |
| Phase 2 | `cargo kani --harness verify_image_` plus `cargo test --test phase2_transcript`; anchor `TranscriptLifecycle.tla` actions to `src/transcript.rs` and `src/session.rs` and record `sync_commit`; generate `.agents/skills/verify-wire-and-pairing/SKILL.md` |
| Phase 3 | `cargo kani --harness verify_retry_` plus `cargo test --test phase3_responses` |
| Phase 4 | Anchor `RecoveryCascade.tla` and `TranscriptLifecycle.tla` to `src/agent.rs`, run `/statechart` on both, validate each on a real-code scratch break, update `sync_commit`, plus `cargo test --test phase4_loop` |
| Phase 5 | `cargo kani --harness verify_anthropic_` plus `cargo test --test phase5_providers`; validate `verify_anthropic_` on scratch break |
| Phase 6 | Full `cargo kani`, full `cargo test`, `/maintain-formal-verification-skill` pass confirming all three verify skills are `in sync`, bare-container TLS test, and `BAREHAND_LIVE_TESTS=1 cargo test -- --ignored` |
| Phase 7 | Add `proptest` suites for `mcp.rs` and `compaction.rs`; extend `RecoveryCascade.tla` with compaction transitions, run `/statechart`, and update `sync_commit` |
