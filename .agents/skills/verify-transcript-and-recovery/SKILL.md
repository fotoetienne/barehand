---
name: verify-transcript-and-recovery
description: "Verify barehand's SessionLock mutual exclusion, five-file crash recovery (inflight.json, pending_tail.json, meta.json, transcript.json, transcript.last_good.json), two-stage rollback, cache anchor pruning, and 8-step ReAct error recovery cascade with TLA+. Use whenever editing src/transcript.rs, src/session.rs, src/agent.rs, src/providers/mod.rs error classifiers, or docs/design-spec.md Sections 2, 4, and 6."
---

# Verify transcript lifecycle and recovery cascade

This skill checks two TLA+ models under `verification/tla/` against `barehand`'s transcript persistence, crash-recovery, locking, and error-recovery rules.

## Covered code and sync record

- **Status:** Phase 2 transcript store implemented. `TranscriptLifecycle.tla` is anchored to `src/transcript.rs`; the `src/session.rs` and `src/agent.rs` actions anchor in Phase 4, and `RecoveryCascade.tla` stays a pre-implementation design gate until `src/agent.rs` lands.
- **sync_commit:** `726f0a2` (unchanged; the verified baseline for every model). The `src/transcript.rs` recovery design is an **unverified Rust anchor**: the model was not changed and TLC and `/statechart` were not re-run. The model treats acceptance, Stage 1, and Stage 2 as single steps; the code splits each into the write orders below, and the "Refinement" section maps every intermediate crash state onto an existing `StartResume` branch. To advance `sync_commit`, split those three actions in the model the same way, re-run both checks, and confirm the mapping. Issue #12's TLA+ verification criterion is **deferred** to Phase 4 and stays open until then.
- **Covered design sections:**
  - `docs/design-spec.md` Section 2 (Persistence invariants, `SessionLock`, `.state/inflight.json`, atomic `transcript.last_good.json`)
  - `docs/design-spec.md` Section 4 (Editable transcript lifecycle, `pending_tail.json` accumulation, two-stage rollback, `prev_cache_anchors`)
  - `docs/design-spec.md` Section 6 (Turn lifecycle Steps 1 through 11, 6-iteration inner recovery loop, 8-step recovery cascade, `stopped_incomplete` cap of 5, and `start()` crash resume)
- **Implemented in `src/transcript.rs` (Phase 2), with the TLA+ action each one mirrors:**
  - `TranscriptStore::write_inflight`, `clear_inflight` (`WriteInflightAndStartBash`, the inflight clear in `WriteGoodMetaAndClearInflight` and `WritePendingMetaShaAndClearInflight`)
  - `TranscriptStore::load_if_edited`, `append_pending_tail` (`BashFinishWithEditShrink`, `BashFinishWithEditGrow`, `WritePendingTail`, `BetweenTurnEdit`)
  - `TranscriptStore::commit`, `persist_meta`, `save` (`WriteGoodTranscript`, `PromoteLastGood`, `WriteGoodMetaAndClearInflight`, `WritePendingMetaFirst`, `WritePendingTranscript`, `WritePendingMetaShaAndClearInflight`). `commit` owns both orders: clean is `transcript.json` → `last_good` → `meta.json`; pending is `pending_tail.json` (SHA-tagged) → `meta.json` (pending, blank `transcript_sha`) → `transcript.json` → `meta.json` (new SHA), with the blank `meta.json` first when `meta.json` already names the new SHA.
  - `TranscriptStore::rollback_pending` (`RollbackStage1`, `RollbackStage2`), `confirm_accepted` (`ApiAccept`: a save unless the files already describe the accepted items → clean `meta.json` → remove `pending_tail.json` → `last_good` := the accepted items; `transcript.json` is not rewritten once `meta.json` is clean)
  - `TranscriptStore::recover_on_start` (the `StartResume` branches: corrupt, committed `last_good`, pending edit, inflight merge). It is the single rule Phase 4's `Agent::start()` calls; it saves what it recovers and never writes `last_good` (Phase 4 promotes after `repair_tool_pairs`, completing the inflight branch).
  - `TranscriptStore::{estimate_tokens, viewed_images}` carry no TLA+ action; they feed `grew_context` and the `transcript_edit` journal event.
- **Still to anchor in Phases 2 and 4:**
  - `src/session.rs`: `SessionLock`, `Session::{start, sync}` (`SessionLock` and `Session::sync` exist; `start` is Phase 4)
  - `src/agent.rs`: `Agent::run_turn`, inner recovery loop, 8-step recovery cascade
  - `src/providers/mod.rs`: `ModelError::{is_non_history_config_error, is_context_overflow, rejects_transcript_edit}`

### Refinement: code crash states onto `StartResume`

Recovery trusts the facts in `meta.json` (`rollback_tried_with_tail`, `cache_anchors`) only when `meta.transcript_sha` matches `transcript.json` (raw bytes or the canonical serialization saves write, so a whitespace-only reformat is not an edit); otherwise it takes the model's `d_tr # d_meta_sha` branches, which prune anchors and (added explicitly in code, unreachable in the model) clear the Stage 1 marker.

- Acceptance: before the clean `meta.json`, the edit is still pending (any unsaved items were saved by a pending commit first). After it, the state is `Consistent` and clean, with `last_good` lagging until the promotion, which is still accepted. `last_good` never changes while `meta.json` is pending.
- Clean save after acceptance: a crash between `transcript.json` and `last_good` is the model's own pending-edit branch (`CrashMidTurn` in `saving_good_lg`). The accepted history is already in `last_good`, so rollback returns to it.
- Stage 1: before the blank `meta.json`, the old pending `meta.json` (Stage 1 marker unset) still describes the file; between it and `transcript.json`, the blank SHA makes recovery take the pending-edit branch. Either way Stage 1 is retried, and queued entries not yet saved are replayed onto the old file. After `transcript.json`, the pending-edit branch again.
- Stage 2: `pending_tail.json` is removed first, so a crash before `transcript.json` leaves a pending edit with no tail (Stage 2 again), and a crash after it is the committed-`last_good` branch.
- Pending branch with `d_tr = d_lg`: unreachable in the model. The code appends the outstanding tail after `last_good` (what Stage 1 would restore) and stays pending, so a revert never drops executed `bash` results. The exception is a file the tagging pending commit wrote itself (the tail's `transcript_sha` equals it): that is the commit's own output, so nothing is replayed.

If your change touches any of the files or functions above, or adds a new code path that writes `.state/meta.json`, `transcript.json`, `.state/transcript.last_good.json`, `.state/pending_tail.json`, or `.state/inflight.json`, run this skill before finishing.

## Properties and harm

### 1. `verification/tla/TranscriptLifecycle.tla` (config `TranscriptLifecycle.cfg`, view `TranscriptLifecycle.view.mjs`)
- **Property:** `SessionLock` enforces mutual exclusion, unaccepted transcript edits never overwrite `.state/transcript.last_good.json`, every started `bash` call stays visible after a crash or Stage 1 rollback, cache anchors stay consistent across edits and rollbacks, and cross-process `sync()` never logs a false manual edit.
- **Harm:** Breaking this leaves a session unrecoverable after a bad edit or hides executed `bash` side effects from the model, causing duplicate or destructive commands on retry.
- **Rules checked (`INVARIANTS` + `NoDeadlock`):** `TypeOK`, `MutualExclusion`, `LastGoodAlwaysAccepted`, `StartedCallsVisibleAfterRestart`, `SideEffectsSurviveStage1`, `CleanTerminalState`, `NonHistoryErrorsPreserveEdit`, `SyncNoFalseEdit`, `AnchorsConsistent`.

### 2. `verification/tla/RecoveryCascade.tla` (config `RecoveryCascade.cfg`, view `RecoveryCascade.view.mjs`)
- **Property:** Every turn terminates within its configured budget without recovery cycles (including interactive mode with `max_turns = null`), honors exact recovery precedence, caps consecutive `status == "incomplete"` continuations at 5, and never retries or executes tools after a safety refusal.
- **Harm:** Breaking this traps the agent in an unbounded paid API loop, reverts a valid transcript edit on non-growth overflow or config errors, or executes tool calls from a refused response.
- **Rules checked (`INVARIANTS`, `PROPERTIES`, + `NoDeadlock`):** `TypeOK`, `RefusalIsTerminalAndPure`, `RecoveryPrecedence`, `EmptyReplyBound`, `IncompleteContinuationsBound`, `BudgetStopsLoop`, `RecoveryStrictlyDecreases` (action property), and `EventuallyTerminates` (liveness under weak fairness).

## Bounds and exclusions

- **TranscriptLifecycle:** 2 processes serialized by 1 `SessionLock`, 1 active turn with optional consecutive between-turn edits, and abstract transcript version tags. Assumes `std::fs::rename` after `sync_all()` is atomic per file and `File::try_lock()` enforces mutual exclusion. Excludes JSON syntax details and OS filesystem corruption.
- **RecoveryCascade:** Bounded to `max_turns = 2` (headless) and `null` (interactive), `max_cost_usd = 2`, `tool_turns_left = 1` (for liveness), `MaxInnerRecoveries = 6`, `MaxEmptyRetries = 2`, and `MaxIncompleteContinuations = 5`. Excludes HTTP transport retries (covered by Kani in `crates/barehand-core/src/retry.rs`).

## Rust-side checks for `src/transcript.rs`

`cargo test --test phase2_transcript` drives the real store against these invariants; see `.agents/skills/verify-wire-and-pairing/SKILL.md` for the suite. Mapping: `LastGoodAlwaysAccepted` is the crash-injection test plus the state machine's `last_good ∈ accepted` check; `SideEffectsSurviveStage1` is the stage 1 tests; `AnchorsConsistent` is the anchor-pruning and stage 1 tests; `CleanTerminalState` is checked after every state machine step.
- **Scratch breaks that must fail a test:** dropping the pending `meta.json` write before `transcript.json` in `TranscriptStore::commit` (fails `crashes_between_every_pair_of_renames_never_truncate_or_promote`), and promoting `last_good` with `fs::copy` instead of `write_bytes_atomic` (fails `last_good_is_replaced_by_rename_never_rewritten_in_place`). Both re-run on the redesign.

## How to run

Read every result using the pstack `/statechart` skill (located in `.agents/skills/statechart/SKILL.md`), pointing `--out` at a scratch directory outside the repo so generated charts stay out of the checkout:

1. Check `verification/tla/TranscriptLifecycle.tla` with `verification/tla/TranscriptLifecycle.cfg` and `verification/tla/TranscriptLifecycle.view.mjs` via `/statechart`.
2. Check `verification/tla/RecoveryCascade.tla` with `verification/tla/RecoveryCascade.cfg` and `verification/tla/RecoveryCascade.view.mjs` via `/statechart`.

## Judging failures and updating the models

1. **Never weaken a property or model to make a failing check pass.**
2. **Tell a real bug from model drift:** Replay every counterexample step by step against the real Rust code (or design spec). If a step in the trace cannot happen in the code, the model is wrong: fix the model so each indivisible code step is one TLA+ action, then rerun. If every step can happen in the code, it is a real bug: report the shortest counterexample in the code's words and state the harm in one sentence.
3. **Intended changes:** When a change intentionally alters behavior in covered files, update the affected TLA+ actions (and properties only if tests, docs, or commit messages confirm the promise changed on purpose). After updating, confirm the check still fails on a deliberate scratch break before trusting a pass.
4. **Moving `sync_commit`:** Update `sync_commit` at the top of this skill only after confirming both models accurately describe the code at the new commit and both `/statechart` checks pass. Commit verification updates separately from product code fixes.
