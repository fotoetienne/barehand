# Verification plan: barehand

This plan defines the static-analysis, formal-verification, property-testing, mutation-testing, and runtime-assertion layers for `barehand`, complementing the offline integration matrix in [docs/design-spec.md](design-spec.md) and the phased milestones in [docs/implementation-plan.md](implementation-plan.md). It follows the `pstack` formal verification workflow installed under `.agents/skills/`: use TLA+ (with TLC and `/statechart`) for state-machine ordering and crash interleavings, Kani (`cargo kani -p barehand-core`) on a zero-dependency pure core crate, `proptest` and model-based tests for JSON trees, byte streams, and real files, `cargo-mutants` to automate mutation checks, and golden fixtures for provider error classification.

## 1. Layered defenses and tool selection

Enforce promises at the cheapest layer that catches the fault, reserving formal methods for invariants where a bug harms users (corrupted transcripts, lost `bash` side effects, runaway API spend, silent cache busts, or harness panics) and where example-based tests rarely reach the breaking interleaving or input.

| Layer and tool | Target class | Repository location | Runs at |
|---|---|---|---|
| Type system and workspace boundary | Zero-dependency `crates/barehand-core` crate, distinct newtypes (`TranscriptIdx`, `WireIdx`, `SessionId`, `CacheKey`, `CanonicalJson`), `EditState` enum, and `&SessionLock` capability tokens | `crates/barehand-core/src/types.rs`, `src/` | Every `cargo check` |
| Static analysis | `#![forbid(unsafe_code)]`, panic-free Clippy denies (`unwrap_used`, `expect_used`, `panic`) in `barehand-core`, crate-wide `HashMap` ban, `unexpected_cfgs` for `cfg(kani)`, `rustfmt --check`, and `cargo-deny` | `Cargo.toml`, `clippy.toml`, `deny.toml`, `rust-toolchain.toml` | Every `just check` and CI |
| TLA+ (TLC via `/statechart`) | `SessionLock` mutual exclusion, crash recovery across `inflight.json`, `meta.json`, `transcript.json`, and `transcript.last_good.json`, two-stage rollback, cross-process sync, ReAct turn loop, and the 8-step recovery cascade | `verification/tla/*.tla`, `*.cfg`, `*.view.mjs` | Before Phase 0 (design gate), anchored to Rust code in Phases 2 and 4 |
| Kani (`cargo kani -p barehand-core`) | Bounded symbolic checks on pure zero-dependency Rust functions: cost accounting, UTF-8 middle truncation, binary image parsers, unified retry decisions, and Anthropic 4-slot breakpoints (including `transcript_to_wire` mapping) | `#[cfg(kani)] mod proofs` inside `crates/barehand-core/src/` | Phases 0, 1, 2, 3, and 5 |
| Proptest, model-based tests, and golden tables | Generated-input checks on `serde_json::Value` trees and SSE byte streams (`LF` and `CRLF`), `proptest` state machine over real `TranscriptStore` files, crash failpoint injection between renames, and `tests/fixtures/provider_errors.json` error-classifier corpus | `tests/phase*_*.rs`, `tests/fixtures/provider_errors.json` | Phases 1, 2, 3, 4, 5, and 7 |
| Mutation testing (`cargo mutants -p barehand-core`) | Automated scratch-break validation across every pure branch in `barehand-core` | `crates/barehand-core/` | Phase 0 through Phase 6 |
| Runtime assertions and observability | `debug_assert!` boundary checks (`open_calls(&items).is_empty()`, Anthropic `cache_control <= 4` and `1h` before `5m`), lossless `CallTrace`, and `unexpected_cache_miss` wire diffing | `src/agent.rs`, `src/providers/`, `src/calltrace.rs` | Every debug and test run |
| Integration and container tests (no formal model) | OS and FFI contracts (`ProcessGroupGuard`, `killpg`, `O_CLOEXEC`, `File::try_lock`, `sync_all` plus `rename`, `rustls-native-certs` fallback), CLI flags, and config merging | `tests/phase*_*.rs`, `tests/live_smoke.rs` | Phases 0 through 6 |

### Why TLA+ with `/statechart` and a 2-crate workspace

TLA+ is the default choice for ordering and crash-interleaving models across languages, and it integrates directly with the project-local `/statechart` skill (`.agents/skills/statechart/SKILL.md`). `/statechart` runs TLC (using `TLA2TOOLS` and `JAVA`, or installing them via `mise`), prints the shortest counterexample path in plain words on failure, and renders a Mermaid statechart on pass (for models up to 500 states).

Separating pure algorithms into a zero-dependency `crates/barehand-core` workspace crate solves two problems at once: `cargo kani -p barehand-core` and `cargo mutants -p barehand-core` avoid compiling `tokio`, `reqwest`, and `ring`'s C assembly on Kani's pinned toolchain, and Cargo physically enforces that pure verified modules never pull in I/O or `HashMap`. Declare `[workspace.lints.rust] unexpected_cfgs = { level = "warn", check-cfg = ['cfg(kani)'] }` in the root `Cargo.toml` so `cargo clippy --all-targets -- -D warnings` accepts `#[cfg(kani)]` modules without warning.

### Verification quality rules

Every check and generated verify skill follows the seven criteria in `.agents/skills/create-formal-verification-skill/SKILL.md`:

1. **True to the code.** Every TLA+ action and Kani harness points to named files and functions in `crates/barehand-core/src/` or `src/`. An indivisible step in a TLA+ model must be an indivisible step in the code (every atomic file rename and every `SessionLock` acquire or release is its own action). Pre-Phase-0 TLA+ models verify the design specification; once Phases 2 and 4 land, map every action 1-to-1 to the Rust implementation before recording a sync commit.
2. **Able to fail.** Never accept a check that you have only seen pass. Before handing off a verify skill or advancing a phase gate, apply a scratch break to the real code (or design model) that violates the property, follow the verify skill cold to confirm it catches the break, and revert the scratch break.
3. **Findings stay findings.** Never weaken a property or model to make a failing check pass. When a TLA+ model reports a violation against real code, replay the counterexample step by step against the code. If a step cannot occur in the code, fix the model. If every step can occur, report the bug with the counterexample in the code's words, and land verification updates in a commit separate from any product fix.
4. **Honest about scope.** State the exact property, the user harm, the bounds and assumptions, and what is excluded. A bounded pass proves the model or bound, not the whole system.
5. **Readable without the tool.** State every property and harm in one plain sentence each. Pair every TLA+ spec with a `--view` module that labels states and transitions in operator terms rather than variable or action names.
6. **Cheap to rerun.** Expose fast tiered commands (`just check` under 5 seconds for inner loops; `just verify` for full verification) with pinned tool versions in `rust-toolchain.toml` and `Cargo.lock`.
7. **Kept in step with the code.** Record covered files, covered functions, and the `sync_commit` SHA inside each generated verify skill. Move `sync_commit` forward only after confirming the verification describes the code at the new commit.

## 2. Patched design gaps kept as regression targets

Seven concrete edge cases identified during formal review are patched in [docs/design-spec.md](design-spec.md) and [docs/implementation-plan.md](implementation-plan.md). Keep all seven as explicit scratch-break regression cases in the Pre-0 TLA+ models, Kani harnesses, and `proptest` suites:

1. **Crash during a `bash` command leaving no record of started calls (patched, verified in TLA+ and Phase 4).** Step 9 writes `new_items` atomically to `.state/inflight.json` before spawning any `bash` call, and Step 10 removes `.state/inflight.json` after saving `transcript.json` and `meta.json`. On `start()`, `TranscriptStore::recover_on_start` returns the calls from `.state/inflight.json`, and `Agent::start` merges those the transcript lacks into it (and into the pending tail when an edit is pending), closes them with `repair_tool_pairs()`, and adds a harness note naming the calls that may have run. One `commit(false)` saves all of this and only then removes the file, so a crash during recovery repeats the merge without losing or duplicating a call. Calls whose result `last_good` already holds are finished, so they are neither merged nor reported.
2. **Non-atomic `transcript.last_good.json` updates (patched, verified in TLA+ and Phase 2 failpoints).** `transcript.last_good.json` and `.state/inflight.json` now use the same sibling-tempfile, `sync_all()`, and `rename` path as `transcript.json`, `meta.json`, and `config.json`, making `PromoteLastGood` indivisible on disk.
3. **Four-file crash window between `transcript.json` and `meta.json` (patched, verified in TLA+ and Phase 2 failpoints).** Step 10 persists `meta.json` (with `transcript_edit_pending = true`) before writing the edited `transcript.json`, and `start()` sets `transcript_edit_pending = true` whenever valid on-disk `transcript.json` differs from both `meta.transcript_sha` and `.state/transcript.last_good.json`.
4. **Back-to-back edits overwriting the pending tail (patched, verified in TLA+ and Phase 2).** Adopting an edit or appending a queued user message while `meta.transcript_edit_pending` is true appends to the in-memory pending tail instead of replacing it. The tail is never written to disk, so a restart drops it. If recovery then adds calls or a harness note to the pending edit, they form a new tail, which Stage 1 restores after `last_good`; otherwise a later rejection falls back to bare `last_good`.
5. **Unbounded `status == "incomplete"` loop in interactive mode (patched, verified in `RecoveryCascade.tla` and Phase 4).** Consecutive `status == "incomplete"` responses without tool calls are capped at 5, terminating with `SessionStatus::StoppedIncomplete` (exit code `2`).
6. **Anthropic breakpoint placement when `wire_messages.len() < 2` (patched, verified in Phase 5 Kani).** Breakpoint selection skips Slots 2 through 4 whenever `wire_messages.len() < 2` or `budget == 0`, and walks downward with `checked_sub(1)` so uncacheable prefixes never underflow `usize`.
7. **Anthropic `pair_calls` on partial `tool_result` recovery (patched, verified in Phase 5 `proptest`).** When the immediately following message after an `assistant` message with dangling `tool_use` blocks is already a `role: "user"` message containing partial `tool_result` blocks for that turn, `pair_calls` appends the missing synthetic `tool_result` blocks into that existing message instead of inserting a second `role: "user"` message.

## 3. Primary target: TLA+ state-machine models

The strongest verification target in `barehand` is the combined locking, multi-file persistence, rollback, and error-recovery state machine. A bug here silently destroys user history, loses track of started `bash` commands, corrupts `transcript.last_good.json`, or traps the agent in a paid API loop.

Both models live under `verification/tla/` and follow `/statechart` conventions: `Next` is a disjunction of named actions, valid terminal states step via an explicit no-op `Done` action to satisfy `NoDeadlock`, state invariants sit under `INVARIANTS`, temporal action and liveness properties sit under `PROPERTIES` with fairness, and `--out` always writes to a scratch directory outside the repository.

### 3.1 Transcript lifecycle, locking, crash recovery, and two-stage rollback

- **Files:** `verification/tla/TranscriptLifecycle.tla`, `TranscriptLifecycle.cfg`, `TranscriptLifecycle.view.mjs`
- **Covered Rust code (anchored in Phase 2 and Phase 4):** `src/transcript.rs` (`TranscriptStore::{commit, write_inflight, clear_inflight, load_if_edited, recover_on_start, rollback_pending, confirm_accepted}`, the set-aside of an edit in an old provider's format, the copy of an edit made just before a save, and `replace_transcript` for a save that fails in a process that lives on), `src/session.rs` (`SessionLock`, `Session::sync`), and `src/agent.rs` (`Agent::start`, Step 9, Step 10, and recovery cascade Steps 2 and 3).
- **Property:** `SessionLock` enforces mutual exclusion, unaccepted transcript edits never overwrite `.state/transcript.last_good.json`, every started `bash` call is in the recovered transcript exactly once and is reported after a crash (unless `last_good` already holds its result), and stays visible through Stage 1 rollback within a process, and cross-process sync never logs a false manual edit.
- **Harm:** Breaking this promise either leaves a session unrecoverable after a bad edit or hides executed `bash` commands from the model, causing duplicate or destructive retries.
- **Indivisible steps modeled:** Explicit `AcquireLock` and `ReleaseLock` actions for Process A and Process B; separate atomic file actions (`WriteInflight`, `WritePendingMetaFirst`, `WritePendingTranscript`, `WritePendingMetaSha`, `WriteGoodTranscript`, `PromoteLastGood`, `WriteGoodMeta`, `ClearInflight`); `CrashMidTurn` (firing during `bash`, during a model call, or between any two file writes of a turn's save or of recovery); recovery as `StartResume`, `ResumeClassify`, `ResumeWriteMeta`, `ResumeMergeInflight`, `ResumeCommitPendingMeta`, `ResumeCommitTranscript`, `ResumeCommitMeta`, `ResumeClearInflight`, and `FinishResume`; `SyncOtherProcess`; `BetweenTurnEdit`; `CorruptTranscriptBeforeCrash`; `EditAfterCrash` (an edit between a crash and the restart); `StaleEdit`, `SaveStaleCopy`, `AsideBlankMeta`, `AsideWriteTranscript`, `AsideWriteMeta`, and in recovery `ResumeSaveStaleCopy` (an edit still in the format of the provider before a switch is copied, then the history is saved again); `LateEdit` and `CopyLateEdit` (an edit made between the last look and the write of a save, in one of two versions, is copied; the save, here `ReplaceTranscript`, compares again and replaces only the version it copied); `SaveFails`, `FirstMetaFails`, `PromotionFails` and `LastMetaFails` (the write of `transcript.json`, of `last_good`, or of either `meta.json` in a turn's save fails, before or after its rename, and the process lives on), `FinishAfterFailedSave` (the process saves its status in `meta.json`, with what fits the file; it may end right after), `EditAfterFailedSave` (someone edits the file then, or puts back the history from before), `LoadAfterFailedSave` (the error path of the agent loads such an edit), `AgainWriteTranscript` and `AgainWriteMeta` (and saves again, which may fail again); `ApiAccept`; `ApiRejectConfig`; `ApiRejectOverflowShrink`; `RollbackStage1`; and `RollbackStage2`.
- **Invariants (`INVARIANTS`):**
  - `MutualExclusion`: At most one process holds `SessionLock`, and Process B runs `SyncOtherProcess` only while holding `SessionLock` (never mid-save).
  - `LastGoodAlwaysAccepted`: `d_lg` always equals the initial transcript or a harness-committed or API-accepted version, never an unaccepted edit or corrupt file.
  - `StartedCallsReportedAfterRestart`: After a crash and recovery, the saved transcript has a harness note about every call that started, unless a finished save had already stored that call's result or `last_good` holds it.
  - `StartedCallsStayOnDisk`: Until its turn or its recovery is finished, a started call is in `inflight.json`, in `transcript.json` or, with its result, in `last_good`.
  - `RecoveredTranscriptHoldsStartedCalls`: Once recovery is finished, however many crashes it took, the recovered transcript holds every started call, except one that `last_good` holds with its result, which an edit may remove.
  - `RecoveryTailHoldsMerge`: The calls and the note that recovery adds are also in the tail, whether or not an edit is pending.
  - `StartedCallsNeverDuplicated`: No transcript ever holds a started call twice.
  - `FinishedCallsNeverReported`: Recovery adds no "results are lost" note about a call whose result `last_good` holds.
  - `SideEffectsSurviveStage1`: Within one process, any mid-turn `bash` turn with side effects passes through Stage 1 rollback (`last_good + pending_tail`) before Stage 2 can drop the tail, even across consecutive between-turn edits. The same holds for the calls and note that recovery adds, also when the edit is made only after a recovery that left none pending. The tail (`mem_pt`) is in memory, so a restart drops it by design.
  - `CleanTerminalState`: Reaching `done` leaves `d_meta_pending`, `mem_pt`, `d_inflight`, `d_report_all`, and `d_meta_tried_s1` all false or empty.
  - `NonHistoryErrorsPreserveEdit`: `ApiRejectConfig` and shrink-edit `ApiRejectOverflowShrink` (`!d_meta_grew`) leave `d_tr` and `d_meta_pending` unchanged; growth-edit overflow (`d_meta_pending && d_meta_grew`) routes into two-stage rollback and restores `prev_cache_anchors`.
  - `SyncNoFalseEdit`: Process B running `SyncOtherProcess` after Process A commits never logs a false manual edit.
  - `AnchorsConsistent`: Before rollback on a pending edit, `cache_anchors` is pruned and `prev_cache_anchors` preserves the pre-edit anchor across consecutive edits; after rollback, `cache_anchors` equals `prev_cache_anchors`. The anchor must be valid for `last_good`, not the newest: a crash between `last_good` and `meta.json` leaves the older one, which marks a prefix of the new `last_good`. No anchor at all is allowed only after a recovery that dropped them (`anchors_dropped`).
  - `AnchorSnapshotKept` (action property, under `PROPERTIES`): While an edit is pending, `prev_cache_anchors` stays the snapshot taken when it became pending, through later edits, crashes and recoveries, and Stage 2 restores exactly that one.
  - `EditKeepsTail` (action property, under `PROPERTIES`): Adopting an edit, or setting one aside, never removes anything from the tail.
  - `StaleEditKept` (action property, under `PROPERTIES`): An edit in an old format is replaced in `transcript.json` only once its copy is on disk.
  - `SetAsideKeepsHistory` (action property, under `PROPERTIES`): No step of setting such an edit aside changes `last_good`, `inflight.json` or the pending edit, and while an edit is pending `meta.json` gets a blank SHA before `transcript.json` is written.
  - `LateEditKept` (action property, under `PROPERTIES`): A save replaces an edit that it did not load only once a copy of exactly that edit is on disk, and it writes the history of the process, not the edit. If the save fails, the edit stays and is loaded next.
  - `FailedSaveIsNoEdit` (action property, under `PROPERTIES`): After a save that failed, the process takes the file for an edit exactly if someone else changed it, also by putting an older version back. The history is then the edit, with the call added only if the file never held it. What the process wrote itself is only saved again, and does not become a pending edit.
  - `StatusFitsFile`: Once the process has saved its status after a failed save, `meta.json` describes `transcript.json`, unless someone else changed that. So the next start does not take a file of the process for an edit.
  - `UnacceptedEditStaysPending`: `meta.json` never describes an edit that no accepted request included as anything but pending, whichever write fails.
  - `OwnSaveIsNoTurn`: After a failed save, the process does not take a `meta.json` that it saved itself for a turn of another one (the rule in `Session::sync`).
- **Bounds and exclusions:** Models 2 processes sharing 1 `SessionLock` (serialized by the lock, never overlapping turns), 1 active turn with optional consecutive between-turn edits, any number of crashes, and transcripts reduced to a version tag, the number of copies of the started call, and its last harness note. Assumes `std::fs::rename` plus `sync_all()` is atomic per file and `File::try_lock()` enforces mutual exclusion. Excludes JSON parsing syntax, OS filesystem corruption, the image snapshots that `recover_on_start` may add when it rewrites `transcript.json` (and a crash right after that write), and crashes inside the saves of `ApiAccept`, `RollbackStage1` and `RollbackStage2` (each is one step in the model). So a late edit before one of those saves, or before the first write of recovery, is covered only by Rust tests. So is a failed write of `transcript.json` in those saves, in recovery (`a_start_repeated_after_a_failed_write_keeps_the_recovered_call_for_a_rollback` and `a_start_repeated_after_a_failed_write_reports_once_what_it_found` in `src/agent.rs`, and `a_repeated_recovery_keeps_the_pending_edit_as_it_was`, `a_failed_recovery_of_another_file_does_not_change_what_belongs_to_this_one` and `a_repeated_recovery_does_not_question_what_the_first_one_saved` in `src/transcript.rs`), in the set-aside of a stale edit and in a compaction (`a_compaction_that_failed_is_not_an_edit` in `src/transcript.rs`). The tests in `src/agent.rs` whose names begin with `after_a_failed_save_` let every write of a save, an acceptance, a rollback or a compaction fail, and then those of the error path. A turn that another process saved after a failed save is only in these tests, since in the model the lock rules it out. After a failed save, the model has no edit that restores exactly `last_good`, and no unusable one. The process in the model always knows whether its rename took place. In the code a rename can report an error although it did, on a network file system. `settle_unclear_write` then decides from the content of the file, as soon as that can be read (`a_rename_that_took_place_although_it_failed_is_noticed`, `a_message_follows_an_edit_made_right_after_a_rename_that_failed` and `a_write_with_an_unknown_result_is_settled_once_the_file_can_be_read` in `src/transcript.rs`). If someone else has removed all messages of that write from the file by then, they are added again. The comparison and the rename are one step: in the code an edit made in the short gap between them is lost.
- **Scratch-break validation:** Drop `WriteInflight` before `bash` (breaks `StartedCallsStayOnDisk` first, then `StartedCallsReportedAfterRestart` and `RecoveredTranscriptHoldsStartedCalls`), drop the merge in `ResumeMergeInflight` (breaks `StartedCallsStayOnDisk` and, in the same state, `RecoveredTranscriptHoldsStartedCalls`), merge calls the transcript already holds, or that `last_good` holds (breaks `StartedCallsNeverDuplicated`), report calls that `last_good` holds (breaks `FinishedCallsNeverReported`), overwrite `mem_pt` with `{}` in `BetweenTurnEdit`, also only when no edit is pending (breaks `EditKeepsTail`), clobber `mem_prev_anchor` on a second edit (breaks `AnchorSnapshotKept`), promote `d_lg` inside `WritePendingTranscript` (breaks `LastGoodAlwaysAccepted`), keep the tail in `PromoteLastGood` (breaks `StartedCallsNeverDuplicated`), replace a stale edit without a copy (breaks `StaleEditKept`), remove `inflight.json` while setting one aside, or skip the blank `meta.json` there (breaks `SetAsideKeepsHistory`), or let a save replace a late edit without a copy, replace a second one after it copied only the first, or keep it in place as the history (each breaks `LateEditKept`). After the rename in `SaveFails`, keep `known` or `unsaved` as they were before the save, as the code once did, or set `known` to a version that no file has, or count the call as saved, or a late edit as known, when the save failed before the rename (each breaks `FailedSaveIsNoEdit`); save the status with the old hash after `transcript.json` was replaced, or with a blank one if it was not (`StatusFitsFile`), or with the hash of an edit that is not saved yet (`UnacceptedEditStaysPending`); forget the hash that `meta.json` had before a failed write, or the one that this write may have left (`OwnSaveIsNoTurn`).

### 3.2 Core ReAct turn loop and 8-step recovery cascade

- **Files:** `verification/tla/RecoveryCascade.tla`, `RecoveryCascade.cfg`, `RecoveryCascade.view.mjs`
- **Covered Rust code (anchored in Phase 4):** `src/agent.rs` (`Agent::run_turn`, 6-iteration inner recovery loop, 8-step recovery cascade) and `src/providers/mod.rs` (`ModelError::{is_non_history_config_error, is_context_overflow, rejects_transcript_edit}`).
- **Property:** Every turn terminates within its configured budget without recovery cycles (including interactive mode with `max_turns = null`), honors exact recovery precedence, caps consecutive `incomplete` cutoffs at 5, and never retries or executes tools after a safety refusal.
- **Harm:** Breaking this promise traps the agent in an unbounded paid API loop, reverts a valid transcript edit on non-growth overflow or config errors, or executes tool calls from a refused response.
- **Invariants (`INVARIANTS`):**
  - `RefusalIsTerminalAndPure`: A refusal sets `status = "stopped_refusal"`, adds zero transcript items, runs zero tools, and performs zero retries.
  - `RecoveryPrecedence`: Top-level non-history 400 errors fail fast without rollback; context overflow routes into rollback only when `edited_pending && edit_grew_context`; `edited_pending` rollback runs before `strip_images` when pending; bad user-attached images reach `strip_images`; inner recovery retries never exceed 6 per turn and never double-increment `turn`.
  - `EmptyReplyBound`: Consecutive empty replies retry at most twice without appending assistant items; the third sets `status = "error"`, or `stopped_max_cost` if it also reaches the cost cap.
  - `IncompleteContinuationsBound`: Consecutive `status == "incomplete"` responses with zero tool calls continue at most 4 times; the fifth sets `status = "stopped_incomplete"`.
  - `CompactionIsOptIn`: With `compaction.enabled = false` no compaction starts, and no turn ends while a summary is written.
  - `BudgetStopsLoop`: No new model call starts once `turn - start_turn >= max_turns` (when bounded) or the cost of the whole chain of sessions reaches `max_cost_usd`. The chain may have spent some or all of it before the turn starts. An empty reply is billed too, so it is not retried at the cap.
- **Temporal properties (`PROPERTIES`, under `FairSpec == Spec /\ WF_vars(Next)`):**
  - `RecoveryStrictlyDecreases`: Action property `[][RecoveryStep => RecoveryRank' < RecoveryRank]_vars` verifying that every recovery retry within a turn strictly decreases the recovery measure `(!compacted_this_turn, before, edited_pending, !rollback_tried_with_tail, has_unpaired_calls, has_images, has_reasoning)` and remaining inner-loop budget. Compaction comes first because a compacted history is itself a pending edit, and then `before`, what a rejection of that history brings back.
  - `CompactsOncePerTurn` and `CompactionKeepsNewEdit`: Action properties verifying that a turn asks for one summary at most, and that an edit made while the summary is written is kept and sent as it is.
  - `RejectedCompactionIsUndone` and `CompactionRespectsCost`: Action properties verifying that a rejection of the compacted history brings back the state from before, with an edit that was pending then, and that a summary which reaches the cost limit ends the turn for that reason, also when it failed.
  - `UnreadableKeepsEdit`: Action property. While `transcript.json` holds an edit that cannot be used, an accepted reply leaves an earlier pending edit and its tail as they are, so a later rejection can still roll it back, and no command runs.
  - `EventuallyTerminates`: Liveness property `<>(status \in TerminalStatuses)` proving termination even in interactive mode (`max_turns = null`) under repeated `incomplete`, `empty`, or recovery outcomes (excluding infinite productive tool-call turns via an explicit `max_tool_turns` bound for liveness).
- **Bounds and exclusions:** Bounded to small turn and cost limits (`max_turns \in {0, 2}` where `0` models interactive `null`, `max_cost_usd = 2`, `max_tool_turns = 2`) and abstract boolean flags for transcript state. Excludes HTTP transport retries (verified by Kani in `crates/barehand-core/src/retry.rs`).
- **Scratch-break validation:** Reorder `edited_pending` rollback ahead of `is_context_overflow` for shrink edits (breaks `RecoveryPrecedence`), remove the `incomplete_streak < 5` cap (breaks `IncompleteContinuationsBound` and `EventuallyTerminates`), allow a recovery step without advancing its guard (breaks `RecoveryStrictlyDecreases`), or settle a pending edit while `transcript.json` is unreadable (breaks `UnreadableKeepsEdit`).

## 4. Secondary targets: Kani proofs on `crates/barehand-core`

Every Kani target lives in the zero-dependency `crates/barehand-core` crate, guarded by `#[cfg(kani)] mod proofs`. Run all proofs with `cargo kani -p barehand-core` or target one phase via `--harness verify_<area>_`.

### Phase 0: Cost accounting (`crates/barehand-core/src/pricing.rs`)

- **Pure function:** `compute_call_cost(usage: &UsageTokens, rate: &PricingRate, ttl: CacheTtl) -> f64`
- **Property:** Cost computation never panics or underflows on `u64` subtraction, never returns `NaN` or negative values for any `u64` inputs, stays finite over realistic token and rate bounds, and never double-counts 5-minute and 1-hour cache writes.
- **Harm:** A malformed provider usage payload crashes the harness mid-turn (`u64` subtraction panic) or produces `NaN`, bypassing `max_cost_usd`.
- **Harnesses (`cargo kani -p barehand-core --harness verify_cost_`):**
  - `verify_cost_non_negative_never_nan`: For arbitrary `u64` token counts (including `cached_tokens + cache_write_tokens > input_tokens`) and finite non-negative rates, `compute_call_cost` never panics, never returns `NaN`, and always returns `>= 0.0`.
  - `verify_cost_finite_within_bounds`: For `tokens <= (1u64 << 53)` and `0.0 <= rate <= 1.0` USD per token, `compute_call_cost` is strictly finite (`is_finite()`).
  - `verify_cost_split_write_billing`: When `cache_write_5m_tokens` or `cache_write_1h_tokens` is populated, `cache_write_tokens` is not billed a second time.
  - `verify_cost_long_tier_switch`: Crossing `long_above` switches every rate component to `rate.long`.
- **Bounds and exclusions:** `verify_cost_non_negative_never_nan` is unbounded over `u64`; `verify_cost_finite_within_bounds` bounds tokens to `<= 2^53` and rates to `<= $1/token`. Excludes model string prefix stripping (`base_model()`, covered by unit tests).
- **Scratch-break validation:** Replace `saturating_sub` with `-` in `plain_input` and confirm `verify_cost_non_negative_never_nan` fails.

### Phase 1: UTF-8 middle truncation (`crates/barehand-core/src/truncate.rs`)

- **Pure function:** `middle_truncate_utf8(text: &str, max_chars: usize, marker: &str) -> String`
- **Property:** Middle-truncating decoded tool output never panics on multi-byte UTF-8 char boundaries and keeps `head + tail == max_chars` when truncated.
- **Harm:** CJK or emoji output crossing the 40 KB truncation limit crashes the agent mid-turn and loses the tool output.
- **Harnesses (`cargo kani -p barehand-core --harness verify_bash_`):**
  - `verify_bash_middle_truncate_utf8`: Valid UTF-8 sequences up to 24 bytes (covering 1-, 2-, 3-, and 4-byte codepoints) and any `max_chars` (including `0` and `1`) never panic, preserve `text` unchanged when `chars <= max_chars`, and preserve exact `head + tail == max_chars` when truncated.
- **Bounds and exclusions:** Bounded to 24-byte UTF-8 strings; excludes the file-seek `header.len()` and 4 MB body-cap I/O wrapper in `src/bash.rs` (covered by `tests/phase1_bash.rs`).
- **Scratch-break validation:** Slice `text` by byte index `max_chars / 2` instead of char boundary and confirm `verify_bash_middle_truncate_utf8` catches the panic.

### Phase 2: Image header sniffing and dimension parsing (`crates/barehand-core/src/images.rs`)

- **Pure functions:** `sniff_image_mime(bytes: &[u8]) -> Option<ImageMime>` and `parse_image_dimensions(bytes: &[u8]) -> Option<(u32, u32)>`
- **Property:** Sniffing MIME types and parsing PNG, JPEG (excluding non-SOF markers `0xFFC4`, `0xFFC8`, and `0xFFCC`), GIF, and WEBP dimensions never panics, indexes out of bounds, overflows, or loops infinitely on any byte slice.
- **Harm:** A corrupt or crafted image referenced in `transcript.json` crashes or hangs the harness during adoption or edit classification.
- **Harnesses (`cargo kani -p barehand-core --harness verify_image_`):**
  - `verify_image_sniff_mime_total`: Total panic-freedom over arbitrary byte slices up to 16 bytes; returns `Some` only on exact PNG, JPEG, GIF, or WEBP signatures.
  - `verify_image_parse_png_gif_webp_total`: Total panic- and overflow-freedom over arbitrary slices up to 48 bytes for PNG `IHDR`, GIF `LSD`, and WEBP `VP8 `, `VP8L`, and `VP8X`.
  - `verify_image_parse_jpeg_sof_terminates`: Proves one step of the JPEG walker (`jpeg_step`) over any buffer up to 64 bytes and any `pos`: `Continue(next)` implies `pos < next <= len`, `jpeg_segment_end` rejects lengths `< 2` (its end is `>= pos + 2` and `<= len`), and `0xFFC4`/`0xFFC8`/`0xFFCC` are never SOF markers. The proof itself is bounded to `len <= 64`. Termination for any length is the general forward-progress argument that follows from it, since `parse_jpeg` only ever continues through `jpeg_step` and every `Continue` strictly increases the position within `len`. A length-dependent regression above 64 bytes would not be caught by the harness.
  - `verify_image_parse_jpeg_walk_small`: Full `parse_jpeg` loop over JPEG-prefixed buffers up to 24 bytes with `#[kani::unwind(26)]`, checking that the loop around `jpeg_step` never panics.
- **Bounds and exclusions:** Bounded to 16 to 64 bytes (the full walk is bounded to 24; a fully symbolic 64-byte walk took about 220 s); excludes filesystem `metadata.is_file()` checks, `.state/images/` snapshotting, and base64 encoding in `src/images.rs` (covered by `tests/phase2_transcript.rs`).
- **Scratch-break validation:** Remove the `seg_len < 2` check in the JPEG walker and confirm `verify_image_parse_jpeg_sof_terminates` fails.

### Phase 3: Unified retry decision state machine (`crates/barehand-core/src/retry.rs`)

- **Pure type:** `RetryState::on_error(&mut self, err: RetryErrorClass, response_started: bool, elapsed_ms: u64) -> RetryDecision`
- **Property:** Finite retry classes stay independently bounded without multiplicative nesting, non-retryable errors fail on attempt 1, `StreamEvent::Reset` fires if and only if a started stream retries, and `retry_budget_s` bounds unbounded connection waits.
- **Harm:** Retry bugs cause `4 * 5 = 25` request storms, duplicate streamed text in interactive UIs, or hang forever past `retry_budget_s`.
- **Harnesses (`cargo kani -p barehand-core --harness verify_retry_`):**
  - `verify_retry_independent_bounds`: Over any error sequence, finite-class attempts never exceed `1 + request_max_retries + stream_max_retries + json_retries`.
  - `verify_retry_localhost_and_fail_fast`: Localhost `ConnectionRefused` stops at 3 attempts; TLS certificate errors, `Retry-After > 600s`, and non-retryable codes fail on attempt 1 with zero sleep.
  - `verify_retry_reset_event_exact`: `RetryDecision::Retry { emit_reset, .. }` has `emit_reset == response_started` on every retry path; `RetryDecision::Fail` never emits a reset.
  - `verify_retry_backoff_and_budget`: `min(5_000 * 2^min(n, 4), 60_000)` never overflows for any `u32` counter, and `retry_budget_s = Some(b)` guarantees termination even when `unbounded_connection_retries` is true.
- **Bounds and exclusions:** Bounded to small retry caps (`0..=5`) for symbolic loop unrolling, with `Retry-After` and jitter drawn from representative values (fully symbolic `u64` arithmetic exceeded 60 s per harness), the budget proof limited to `budget <= 300_000` ms, and request backoff capped at 60 s; excludes HTTP `Retry-After` header parsing and `tokio::select!` cancellation timing in `src/providers/retry.rs` (covered by `tests/phase3_responses.rs`).
- **Scratch-break validation:** Omit `emit_reset = response_started` on the `connection_retries` branch and confirm `verify_retry_reset_event_exact` fails.

### Phase 5: Anthropic 4-slot cache breakpoint selector (`crates/barehand-core/src/cache_points.rs`)

- **Pure functions:** `select_cache_breakpoints(wire_len: usize, cacheable: &[bool], existing_count: usize, sticky_eligible: bool, stride: usize, anchors: &[usize], transcript_to_wire: &[Option<usize>]) -> Vec<WireIdx>`, `prune_cache_anchors(anchors: &mut Vec<usize>, first_changed_idx: TranscriptIdx)`, and `validate_ttl_order(slots: &[(WireIdx, CacheTtl)]) -> bool`
- **Property:** Total `cache_control` markers never exceed 4 whenever `existing_count <= 4` (for `5..=8` the selector only adds none), every explicit breakpoint maps transcript anchors through `transcript_to_wire` onto a valid cacheable wire index strictly below `wire_len - 1`, anchors past an edit are pruned, and 1-hour markers always precede 5-minute markers.
- **Harm:** Exceeding 4 markers, misaligning transcript and wire indices when messages are dropped, marking a `thinking` block, or inverting TTL order causes HTTP 400 errors or silent cache busts.
- **Harnesses (`cargo kani -p barehand-core --harness verify_anthropic_`):**
  - `verify_anthropic_breakpoint_budget_cap`: For `wire_len` in `0..=3`, arbitrary `cacheable` masks, `existing_count` in `0..=8`, `stride` in `{1, 3}`, `anchors` of up to 2 values in `0..=255`, and valid monotonic `transcript_to_wire` maps (including `None` holes for dropped messages), for `existing_count <= 4`, `(if existing_count < 4 { 1 } else { 0 }) + existing_count + selected.len() <= 4`; `selected` is empty whenever `existing_count >= 3`. For `existing_count` in `5..=8` the selector cannot fix the total (the pre-existing markers already exceed 4), so the proof only shows that it adds no breakpoints.
  - `verify_anthropic_breakpoint_indices_valid`: `selected` is empty whenever `wire_len < 2`; otherwise every `WireIdx(i)` in `selected` satisfies `i < wire_len - 1` and `cacheable[i] == true`, with strictly ascending unique indices and zero panics or underflows (including when `transcript_to_wire` contains all `None` entries or anchors exceed `transcript_to_wire.len()`).
  - `verify_anthropic_anchor_pruning_and_ttl_order`: Every surviving anchor satisfies `a <= first_changed_idx.0` in sorted unique order; `validate_ttl_order` returns true if and only if every `CacheTtl::OneHour` index is strictly less than every `CacheTtl::FiveMin` index.
- **Bounds and exclusions:** Bounded to `wire_len <= 3` and `transcript_to_wire.len() <= 3` (not 64). The proofs target the allocation-free `select_into` core, and only two concrete strides are checked, because symbolic 64-bit `%` and `Vec` allocation/`sort` pushed one harness past 8 minutes at `wire_len <= 8`; at `wire_len <= 3` each harness takes about 35-45 s, and `wire_len <= 4` already took over 100 s for `verify_anthropic_breakpoint_indices_valid`. `verify_anthropic_anchor_pruning_and_ttl_order` bounds anchors to 3 values in `0..8` and slots to 3 entries with indices in `0..4`. With `wire_len <= 3`, the milestone branch is reachable only at stride 1 and `wire_len = 3` (stride 3 needs `wire_len > 4`), so milestone arithmetic with strides above 1 is covered by unit tests and proptests, not proved. `tests/cache_points_props.rs` (`proptest`) covers `wire_len <= 200` and strides up to 70 with the same validity properties. Excludes recursive JSON stripping of pre-existing `cache_control` keys (covered by `proptest` in `tests/phase5_providers.rs`).
- **Scratch-break validation:** Remove the `wire_len < 2` guard or index `wire_messages` directly with `anchor - 1` instead of walking `transcript_to_wire`, and confirm `verify_anthropic_breakpoint_indices_valid` fails.

## 5. Property-based tests, model-based tests, failpoints, and golden tables

Test heap-heavy `serde_json::Value` trees, SSE byte streams, real filesystem crash points, and provider error text with `proptest`, failpoints, and golden fixtures inside `tests/`.

| Phase and test file | Covered code | Checks, harm, and scratch-break test |
|---|---|---|
| Phase 1 (`tests/phase1_bash.rs`) | `src/shellenv.rs` (`filter_env`) | Property: default secret patterns (`*KEY*`, `*SECRET*`, `*TOKEN*`, `*CUSTOM_HEADERS*`, case-insensitive) never survive unless listed in `set`, and `BAREHAND_SESSION` is always present afterward. Harm: leaks API keys into subprocesses or breaks `bash` transcript path discovery. Scratch break: skip case-folding on `exclude` globs. |
| Phase 2 (`tests/phase2_transcript.rs`) | `src/transcript.rs`, `src/calltrace.rs` | Model-based `proptest` state machine driving real `TranscriptStore` operations on temp directories (mid-turn edits, consecutive edits, rollbacks, corrupt files, `inflight.json`), plus failpoint-injected crashes between every atomic rename (`inflight`, `meta`, `transcript`, `last_good`). `CallTrace` `proptest`: `TraceReader::body(n)` matches recorded SHA-256 across random append, edit, and truncate sequences; `diff_without_cache_control` ignores `cache_control` at any nesting depth; whitespace or key-order rewrites return `EditOutcome::NoOpReformat`. Scratch break: swap `save_transcript` ahead of `save_meta` on pending edit or use `fs::copy` for `last_good`. An edit made just before a save has example tests in `src/transcript.rs` (`late_edit_tests`) and `src/agent.rs`; the wire-and-pairing skill lists them with their scratch breaks. |
| Phase 3 (`tests/phase3_responses.rs`) | `src/providers/sse.rs`, `src/providers/mod.rs`, `src/providers/responses.rs` | Property: splitting any generated `LF` or `CRLF` SSE byte stream (excluding bare `CR`, which the parser intentionally does not support) at arbitrary byte boundaries (including inside `\r\n` and multi-byte UTF-8) yields identical `Vec<SseFrame>` to single-chunk delivery; `canonicalize_json` is idempotent, key-permutation invariant, and lossless for unknown vendor fields; Responses request builder preserves `tools[].parameters.properties` key order (golden wire snapshot); `ResponsesProvider::pair_calls` leaves `open_calls(&items)` empty, preserves item order, and is idempotent. Scratch break: drop EOF flush or canonicalize `tools`. |
| Phase 4 (`tests/phase4_loop.rs`, `tests/fixtures/provider_errors.json`) | `src/providers/mod.rs` (error classifiers), `src/agent.rs` | Table-driven golden fixture (`tests/fixtures/provider_errors.json`) mapping real captured error bodies from OpenAI Responses, Anthropic, Chat Completions, and OpenRouter (including `"this model does not support image input"`, Anthropic `messages.3.content`, structured `error.param`, growth vs shrink overflow, and unpaired tool calls) to their exact expected recovery cascade step (1 through 8). Scratch break: revert Step 1 to match bare `"model"` anywhere in error text. |
| Phase 5 (`tests/phase5_providers.rs`) | `src/providers/anthropic.rs`, `src/providers/chat.rs`, `src/providers/convert.rs` | Property: `AnthropicProvider::pair_calls` (including partial `tool_result` recovery) and `ChatProvider::pair_calls` leave `open_calls(&items)` empty and are idempotent; Anthropic and Chat request builders preserve `tools` key order (golden wire snapshots); Mistral 9-character ID remapping is collision-free and leaves no `user` message directly after a `tool` message; `convert(items, src, dst)` preserves `{"type": "image", "path": "..."}` blocks, produces valid collision-free destination IDs, hoists `tool_result` images, and preserves closed pairing. Scratch break: insert a second `user` message when a partial `tool_result` message already exists. |
| Phase 7 (`tests/phase7_extensions.rs`, `tests/phase7_mcp.rs`) | `src/extensions/mcp.rs`, `src/extensions/compaction.rs` | Property: MCP MIME subtype sanitization never emits `/`, `\`, `..`, or extensions outside `^[a-z0-9]{1,10}$` or `bin`; compaction cut boundaries never split a tool-call and tool-result group. Scratch break: relax the `..` check in the MIME sanitizer. |

## 6. Generated project-local verify skills and maintenance workflow

The `pstack` skills are installed in `.agents/skills/`:

- `.agents/skills/create-formal-verification-skill/SKILL.md`: workflow for creating each project-local verify skill and validating it on a scratch break before handoff.
- `.agents/skills/maintain-formal-verification-skill/SKILL.md`: upkeep pass for catching drift after merges or refactors that skipped the verify skill.
- `.agents/skills/statechart/SKILL.md`: TLC runner and Mermaid visualizer for TLA+ models.

### Project-local verify skills to generate

Generate three focused project-local skills as their covered code lands, each written for an agent reading it cold mid-change:

1. **`.agents/skills/verify-transcript-and-recovery/SKILL.md`** (generated Pre-0, anchored in Phase 2 and Phase 4): Covers `TranscriptLifecycle.tla` and `RecoveryCascade.tla`, lists the exact functions in `src/transcript.rs`, `src/session.rs`, and `src/agent.rs`, records `sync_commit`, states bounds and exclusions, and instructs the agent to inspect every TLA+ result with `/statechart` (referring to `/statechart` by name without copying its internal paths or options).
2. **`.agents/skills/verify-pure-invariants/SKILL.md`** (created in Phase 0, expanded through Phase 5): Covers all `#[cfg(kani)]` proof harnesses and `cargo mutants -p barehand-core` across `crates/barehand-core/src/`, with pinned `kani-verifier` version, per-module commands, bounds, and `sync_commit`.
3. **`.agents/skills/verify-wire-and-pairing/SKILL.md`** (created in Phase 2, expanded through Phase 5): Covers the `proptest` suites, model-based `TranscriptStore` tests, crash failpoints, and `tests/fixtures/provider_errors.json` golden table, with covered functions and `sync_commit`.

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
justfile                                     # just check (fast <5s), just verify (full gates)
rust-toolchain.toml                          # Pinned MSRV 1.89+
deny.toml                                    # cargo-deny license and advisory checks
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
crates/barehand-core/src/
  lib.rs                                     # #![forbid(unsafe_code)], panic-free Clippy denies
  types.rs                                   # TranscriptIdx, WireIdx, SessionId, CacheKey, EditState
  pricing.rs                                 # #[cfg(kani)] mod proofs (verify_cost_*)
  truncate.rs                                # #[cfg(kani)] mod proofs (verify_bash_*)
  images.rs                                  # #[cfg(kani)] mod proofs (verify_image_*)
  retry.rs                                   # #[cfg(kani)] mod proofs (verify_retry_*)
  cache_points.rs                            # #[cfg(kani)] mod proofs (verify_anthropic_*)
tests/fixtures/
  provider_errors.json                       # Table-driven real provider error -> cascade step corpus
```

### One-time local toolchain setup

- **TLA+ and TLC:** Run `/statechart` against a `.tla` file (requires Node 22.18 to 22.x, Node 23.6 or later, or Bun 1.1.5 or later; set `TLA2TOOLS` and `JAVA` for a local Java 11+ and `tla2tools.jar`, or let `/statechart` install them via `mise` on first run).
- **Kani, mutation testing, and dependency audit:**
  ```bash
  cargo install --locked kani-verifier
  cargo kani setup
  cargo install --locked cargo-mutants cargo-deny
  ```

### Per-phase verification gates

Run each phase's gate alongside `just check` (`cargo fmt --check`, `cargo clippy --all-targets -- -D warnings`, and `cargo test -p barehand-core`) before advancing.

| Phase | Verification gate |
|---|---|
| Pre-0 (design gate) | Run `/statechart` on `TranscriptLifecycle.tla` and `RecoveryCascade.tla` (writing `--out` to a scratch directory outside the repo); confirm scratch breaks trip each target invariant and temporal property; generate `.agents/skills/verify-transcript-and-recovery/SKILL.md` |
| Phase 0 | `cargo kani -p barehand-core --harness verify_cost_`, `cargo mutants -p barehand-core`, `cargo deny check`, `cargo test --test phase0_session`; generate `.agents/skills/verify-pure-invariants/SKILL.md` |
| Phase 1 | `cargo kani -p barehand-core --harness verify_bash_`, `cargo mutants -p barehand-core`, plus `cargo test --test phase1_bash` |
| Phase 2 | `cargo kani -p barehand-core --harness verify_image_`, `cargo mutants -p barehand-core`, `cargo test --test phase2_transcript` (including model-based `TranscriptStore` and crash failpoints); anchor `TranscriptLifecycle.tla` actions to `src/transcript.rs` and `src/session.rs` and record `sync_commit`; generate `.agents/skills/verify-wire-and-pairing/SKILL.md` |
| Phase 3 | `cargo kani -p barehand-core --harness verify_retry_`, `cargo mutants -p barehand-core`, plus `cargo test --test phase3_responses` |
| Phase 4 | Anchor `RecoveryCascade.tla` and `TranscriptLifecycle.tla` to `src/agent.rs`, run `/statechart` on both, validate each on a real-code scratch break, update `sync_commit`, plus `cargo test --test phase4_loop` (including `tests/fixtures/provider_errors.json`) |
| Phase 5 | `cargo kani -p barehand-core --harness verify_anthropic_`, `cargo mutants -p barehand-core`, plus `cargo test --test phase5_providers` |
| Phase 6 | `just verify` (full `cargo kani -p barehand-core`, `cargo mutants -p barehand-core`, full `cargo test`, `/statechart` on both TLA+ specs), `/maintain-formal-verification-skill` pass confirming all three verify skills are `in sync`, bare-container TLS test, and `BAREHAND_LIVE_TESTS=1 cargo test -- --ignored` |
| Phase 7 | `mcp.rs` and `compaction.rs` have a `proptest` suite, and `RecoveryCascade.tla` has the transitions of `compaction.rs`; run `/statechart`, and update `sync_commit` |
