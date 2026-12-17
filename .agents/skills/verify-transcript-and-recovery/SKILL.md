---
name: verify-transcript-and-recovery
description: "Verify barehand's SessionLock mutual exclusion, crash recovery (inflight.json, meta.json, transcript.json, transcript.last_good.json), two-stage rollback, cache anchor pruning, and 8-step ReAct error recovery cascade with TLA+. Use whenever editing src/transcript.rs, src/session.rs, src/agent.rs, src/providers/mod.rs error classifiers, or docs/design-spec.md Sections 2, 4, and 6."
---

# Verify transcript lifecycle and recovery cascade

This skill checks two TLA+ models under `verification/tla/` against `barehand`'s transcript persistence, crash-recovery, locking, and error-recovery rules.

## Covered code and sync record

- **Status:** Phase 2 transcript store implemented. `TranscriptLifecycle.tla` is anchored to `src/transcript.rs`; the `src/session.rs` and `src/agent.rs` actions anchor in Phase 4, and `RecoveryCascade.tla` stays a pre-implementation design gate until `src/agent.rs` lands.
- **sync_commit:** `726f0a2` (unchanged; the last commit where TLC and `/statechart` passed on every model). `TranscriptLifecycle.tla` was **edited but not re-checked** for the in-memory tail: `d_pt` became `mem_pt` (lost on `CrashMidTurn`), `WritePendingTail` is gone, `StartResume` reports `inflight.json` instead of merging it (`StartedCallsVisibleAfterRestart` became `StartedCallsReportedAfterRestart`), `WritePendingMetaFirst` writes a blank SHA (`BlankSha`) as the code does, the pending-edit branch of `StartResume` recomputes `d_meta_grew` from the recovered transcript (`e_grow`, `v1`, and `s1` are longer than `last_good`), and a restart sets `side_effects_live` to `FALSE` because Stage 1 can no longer reach the lost tail. TLC is not installed where this was written. The model also treats acceptance, Stage 1, and Stage 2 as single steps; the code splits each into the write orders below, and the "Refinement" section maps every intermediate crash state onto an existing `StartResume` branch. To advance `sync_commit`, run both checks, split those three actions if you want the mapping checked rather than argued, and confirm it. Issue #12's TLA+ verification criterion is **deferred** to Phase 4 and stays open until then.
- **Covered design sections:**
  - `docs/design-spec.md` Section 2 (Persistence invariants, `SessionLock`, `.state/inflight.json`, atomic `transcript.last_good.json`)
  - `docs/design-spec.md` Section 4 (Editable transcript lifecycle, in-memory pending tail, two-stage rollback, `prev_cache_anchors`)
  - `docs/design-spec.md` Section 6 (Turn lifecycle Steps 1 through 11, 6-iteration inner recovery loop, 8-step recovery cascade, `stopped_incomplete` cap of 5, and `start()` crash resume)
- **Implemented in `src/transcript.rs` (Phase 2), with the TLA+ action each one mirrors:**
  - `TranscriptStore::write_inflight`, `clear_inflight` (`WriteInflightAndStartBash`, the inflight clear in `WriteGoodMetaAndClearInflight` and `WritePendingMetaShaAndClearInflight`)
  - `TranscriptStore::load_if_edited`, `append_pending_tail` (`BashFinishWithEditShrink`, `BashFinishWithEditGrow`, `BetweenTurnEdit`; the tail is `mem_pt`, in memory only)
  - `TranscriptStore::commit`, `persist_meta` (there is no public `save`; `WriteGoodTranscript`, `PromoteLastGood`, `WriteGoodMetaAndClearInflight`, `WritePendingMetaFirst`, `WritePendingTranscript`, `WritePendingMetaShaAndClearInflight`). `commit` owns both orders: clean is `transcript.json` → `last_good` (when `good`) → `meta.json`; pending is `meta.json` (pending, blank `transcript_sha`) → `transcript.json` → `meta.json` (new SHA). Both then remove `inflight.json`.
  - `TranscriptStore::rollback_pending` (`RollbackStage1`, `RollbackStage2`), `confirm_accepted` (`ApiAccept`: clear the pending state and the tail, then a clean save: `transcript.json` → `meta.json` (clean, blank SHA; only if an edit was pending) → `last_good` → `meta.json`; the `transcript.json` step is skipped when a detached job edited the file during the request)
  - `TranscriptStore::recover_on_start` (the `StartResume` branches: corrupt, consistent, committed `last_good`, pending edit). It is the single rule Phase 4's `Agent::start()` calls; it saves what it recovers, never writes `last_good`, and returns the `inflight.json` items for Phase 4's harness note. It leaves `inflight.json` for the caller's next commit, which saves that note; the model folds that commit into `StartResume`, since a crash before it only repeats `StartResume` with `d_inflight` still set. On the committed-`last_good` branch the code clears `cache_anchors`, and on the corrupt and pending-edit branches it drops anchors that cannot fit `last_good` (a subset of valid anchors is still valid, where the model keeps its abstract valid value).
  - `TranscriptStore::{estimate_tokens, viewed_images}` carry no TLA+ action; they feed `grew_context` and the `transcript_edit` journal event.
- **Still to anchor in Phases 2 and 4:**
  - `src/session.rs`: `SessionLock`, `Session::{start, sync}` (`SessionLock` and `Session::sync` exist; `start` is Phase 4)
  - `src/agent.rs`: `Agent::run_turn`, inner recovery loop, 8-step recovery cascade
  - `src/providers/mod.rs`: `ModelError::{is_non_history_config_error, is_context_overflow, rejects_transcript_edit}`

### Refinement: code crash states onto `StartResume`

Recovery trusts the facts in `meta.json` (`rollback_tried_with_tail`, `cache_anchors`) only when `meta.transcript_sha` matches `transcript.json` (raw bytes or the canonical serialization saves write, so a whitespace-only reformat is not an edit); otherwise it takes the model's `d_tr # d_meta_sha` branches, which prune anchors and (added explicitly in code, unreachable in the model) clear the Stage 1 marker.

- Acceptance: `transcript.json` → clean `meta.json` (blank SHA) → `last_good` → `meta.json`. A crash after `transcript.json` leaves the old pending `meta.json`, still paired with the old `last_good`: the file either still matches it (`Consistent`, still pending) or differs (pending-edit branch, `prev_cache_anchors` kept). A crash after the clean `meta.json` is the pending-edit branch with anchors snapshotted from the pruned set, which is valid for either `last_good`. A crash after `last_good` leaves `transcript.json` equal to it (committed-`last_good` branch), or after an offline edit the pending-edit branch with a fresh snapshot. When the file was edited during the request, acceptance never writes it, so every crash point leaves that edit on the pending-edit branch, against the old or the new `last_good`; the accepted items the edited file lacks are lost on that restart, like the tail. The model has no action for an edit made while a request is in flight. `last_good` never changes while `meta.json` on disk is pending, so a pending `meta.json`'s `prev_cache_anchors` always describe the current `last_good`.
- Clean save after acceptance: a crash between `transcript.json` and `last_good` is the model's own pending-edit branch (`CrashMidTurn` in `saving_good_lg`). The accepted history is already in `last_good`, so rollback returns to it.
- Stage 1: the caller's pending commit writes the blank `meta.json` first, so a crash before or after `transcript.json` takes the pending-edit branch (Stage 1 marker cleared). The tail did not survive the restart, so the next rejection takes Stage 2.
- Stage 2: the caller's clean commit writes `transcript.json` (equal to `last_good`) first, so a crash after it is the committed-`last_good` branch, and a crash before it leaves the pending edit (Stage 2 again).

If your change touches any of the files or functions above, or adds a new code path that writes `.state/meta.json`, `transcript.json`, `.state/transcript.last_good.json`, or `.state/inflight.json`, run this skill before finishing.

## Properties and harm

### 1. `verification/tla/TranscriptLifecycle.tla` (config `TranscriptLifecycle.cfg`, view `TranscriptLifecycle.view.mjs`)
- **Property:** `SessionLock` enforces mutual exclusion, unaccepted transcript edits never overwrite `.state/transcript.last_good.json`, every started `bash` call is reported after a crash and stays visible through Stage 1 rollback within a process, cache anchors stay consistent across edits and rollbacks, and cross-process `sync()` never logs a false manual edit.
- **Harm:** Breaking this leaves a session unrecoverable after a bad edit or hides executed `bash` side effects from the model, causing duplicate or destructive commands on retry.
- **Rules checked (`INVARIANTS` + `NoDeadlock`):** `TypeOK`, `MutualExclusion`, `LastGoodAlwaysAccepted`, `StartedCallsReportedAfterRestart`, `SideEffectsSurviveStage1`, `CleanTerminalState`, `NonHistoryErrorsPreserveEdit`, `SyncNoFalseEdit`, `AnchorsConsistent`.

### 2. `verification/tla/RecoveryCascade.tla` (config `RecoveryCascade.cfg`, view `RecoveryCascade.view.mjs`)
- **Property:** Every turn terminates within its configured budget without recovery cycles (including interactive mode with `max_turns = null`), honors exact recovery precedence, caps consecutive `status == "incomplete"` continuations at 5, and never retries or executes tools after a safety refusal.
- **Harm:** Breaking this traps the agent in an unbounded paid API loop, reverts a valid transcript edit on non-growth overflow or config errors, or executes tool calls from a refused response.
- **Rules checked (`INVARIANTS`, `PROPERTIES`, + `NoDeadlock`):** `TypeOK`, `RefusalIsTerminalAndPure`, `RecoveryPrecedence`, `EmptyReplyBound`, `IncompleteContinuationsBound`, `BudgetStopsLoop`, `RecoveryStrictlyDecreases` (action property), and `EventuallyTerminates` (liveness under weak fairness).

## Bounds and exclusions

- **TranscriptLifecycle:** 2 processes serialized by 1 `SessionLock`, 1 active turn with optional consecutive between-turn edits, and abstract transcript version tags. Assumes `std::fs::rename` after `sync_all()` is atomic per file and `File::try_lock()` enforces mutual exclusion. Excludes JSON syntax details and OS filesystem corruption.
- **RecoveryCascade:** Bounded to `max_turns = 2` (headless) and `null` (interactive), `max_cost_usd = 2`, `tool_turns_left = 1` (for liveness), `MaxInnerRecoveries = 6`, `MaxEmptyRetries = 2`, and `MaxIncompleteContinuations = 5`. Excludes HTTP transport retries (covered by Kani in `crates/barehand-core/src/retry.rs`).

## Rust-side checks for `src/transcript.rs`

`cargo test --test phase2_transcript` drives the real store against these invariants; see `.agents/skills/verify-wire-and-pairing/SKILL.md` for the suite. Mapping: `LastGoodAlwaysAccepted` is the crash-injection test plus the state machine's `last_good ∈ accepted` check; `SideEffectsSurviveStage1` is the stage 1 tests; `AnchorsConsistent` is the anchor-pruning and stage 1 tests; `CleanTerminalState` is checked after every state machine step.
- **Scratch breaks that must fail a test:** dropping the pending `meta.json` write before `transcript.json` in `TranscriptStore::commit` (fails `crashes_between_every_pair_of_renames_never_truncate_or_promote`), promoting `last_good` with `fs::copy` instead of `write_bytes_atomic` (fails `last_good_is_replaced_by_rename_never_rewritten_in_place`), skipping acceptance's clean `meta.json` before `last_good` (fails `crashes_while_committing_rollback_or_accept_never_promote_the_edit`), and making acceptance always rewrite `transcript.json` (fails `acceptance_keeps_an_edit_made_while_the_request_was_in_flight` and `a_crash_while_accepting_never_presents_an_in_flight_edit_as_accepted`), and reading acceptance's own earlier write as an edit (fails `acceptance_retry_after_its_own_rename_is_not_an_edit`). All five re-run on the in-memory-tail design.

## How to run

Read every result using the pstack `/statechart` skill (located in `.agents/skills/statechart/SKILL.md`), pointing `--out` at a scratch directory outside the repo so generated charts stay out of the checkout:

1. Check `verification/tla/TranscriptLifecycle.tla` with `verification/tla/TranscriptLifecycle.cfg` and `verification/tla/TranscriptLifecycle.view.mjs` via `/statechart`.
2. Check `verification/tla/RecoveryCascade.tla` with `verification/tla/RecoveryCascade.cfg` and `verification/tla/RecoveryCascade.view.mjs` via `/statechart`.

## Judging failures and updating the models

1. **Never weaken a property or model to make a failing check pass.**
2. **Tell a real bug from model drift:** Replay every counterexample step by step against the real Rust code (or design spec). If a step in the trace cannot happen in the code, the model is wrong: fix the model so each indivisible code step is one TLA+ action, then rerun. If every step can happen in the code, it is a real bug: report the shortest counterexample in the code's words and state the harm in one sentence.
3. **Intended changes:** When a change intentionally alters behavior in covered files, update the affected TLA+ actions (and properties only if tests, docs, or commit messages confirm the promise changed on purpose). After updating, confirm the check still fails on a deliberate scratch break before trusting a pass.
4. **Moving `sync_commit`:** Update `sync_commit` at the top of this skill only after confirming both models accurately describe the code at the new commit and both `/statechart` checks pass. Commit verification updates separately from product code fixes.
