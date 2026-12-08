------------------------- MODULE TranscriptLifecycle -------------------------
(*
 * Models barehand's SessionLock mutual exclusion, five-file atomic persistence
 * (inflight.json, pending_tail.json, meta.json, transcript.json,
 * transcript.last_good.json), crash/restart recovery during bash or between
 * any two atomic renames, two-stage rollback, cache anchor snapshotting/pruning,
 * and lock-guarded cross-process sync.
 *
 * Design spec references:
 *   - docs/design-spec.md Section 2 (Persistence invariants & SessionLock)
 *   - docs/design-spec.md Section 4 (Editable transcript lifecycle & rollback)
 *   - docs/design-spec.md Section 6 (Steps 9-10 & Startup resume)
 *
 * Target Rust modules (to anchor at sync_commit in Phases 2 and 4):
 *   - src/transcript.rs: TranscriptStore::{save, write_inflight, clear_inflight,
 *       load_if_edited, rollback_pending, confirm_accepted}
 *   - src/session.rs: SessionLock, Session::{start, sync}
 *   - src/agent.rs: Agent::run_turn (Steps 9-10 and recovery cascade Steps 2-3)
 *)

EXTENDS Naturals

VARIABLES
    lock_holder,             \* Advisory SessionLock owner: "none" | "procA" | "procB"
    phase,                   \* Control state of Process A
    d_tr,                    \* On-disk transcript.json
    d_lg,                    \* On-disk .state/transcript.last_good.json (atomic write)
    d_pt,                    \* On-disk .state/pending_tail.json non-empty (BOOL)
    d_inflight,              \* On-disk .state/inflight.json present (BOOL)
    d_meta_sha,              \* On-disk .state/meta.json transcript_sha
    d_meta_pending,          \* On-disk .state/meta.json transcript_edit_pending
    d_meta_grew,             \* On-disk .state/meta.json edit_grew_context
    d_meta_tried_s1,         \* On-disk .state/meta.json rollback_tried_with_tail
    d_meta_anchor,           \* On-disk .state/meta.json max cache_anchor (0..2)
    d_meta_prev_anchor,      \* On-disk .state/meta.json prev_cache_anchors (0..2)
    mem_tr,                  \* Process A in-memory self.items version
    mem_grew,                \* Process A pending edit_grew_context before meta save
    mem_prev_anchor,         \* Process A pre-edit anchor snapshot before meta save
    call_started,            \* Ghost: bash tool call started and not yet saved to d_tr
    restarted_call_visible,  \* Ghost: TRUE unless crash lost a started bash call
    side_effects_live,       \* Ghost: turn has bash side effects not yet accepted/dropped
    s1_restored_side_fx,     \* Ghost: TRUE unless Stage 1 lost live side effects
    procB_sha,               \* Process B in-memory transcript_sha
    procB_false_edit,        \* Ghost: TRUE if Process B misclassified a committed turn
    accepted                 \* Ghost: set of transcript versions accepted by API or harness

vars == <<
    lock_holder, phase, d_tr, d_lg, d_pt, d_inflight,
    d_meta_sha, d_meta_pending, d_meta_grew, d_meta_tried_s1,
    d_meta_anchor, d_meta_prev_anchor,
    mem_tr, mem_grew, mem_prev_anchor,
    call_started, restarted_call_visible,
    side_effects_live, s1_restored_side_fx,
    procB_sha, procB_false_edit, accepted
>>

EditVersions == {"e_shrink", "e_grow", "e_2", "corrupt"}
AllVersions  == {"v0", "v1", "s1"} \cup EditVersions

Init ==
    /\ lock_holder = "none"
    /\ phase = "idle"
    /\ d_tr = "v0"
    /\ d_lg = "v0"
    /\ d_pt = FALSE
    /\ d_inflight = FALSE
    /\ d_meta_sha = "v0"
    /\ d_meta_pending = FALSE
    /\ d_meta_grew = FALSE
    /\ d_meta_tried_s1 = FALSE
    /\ d_meta_anchor = 1
    /\ d_meta_prev_anchor = 0
    /\ mem_tr = "v0"
    /\ mem_grew = FALSE
    /\ mem_prev_anchor = 0
    /\ call_started = FALSE
    /\ restarted_call_visible = TRUE
    /\ side_effects_live = FALSE
    /\ s1_restored_side_fx = TRUE
    /\ procB_sha = "v0"
    /\ procB_false_edit = FALSE
    /\ accepted = {"v0", "v1"}

\* ---------------------------------------------------------------------------
\* SessionLock acquisition / release (explicit mutual exclusion)
\* ---------------------------------------------------------------------------

AcquireLockProcA ==
    /\ lock_holder = "none"
    /\ phase = "idle"
    /\ lock_holder' = "procA"
    /\ UNCHANGED <<phase, d_tr, d_lg, d_pt, d_inflight,
                   d_meta_sha, d_meta_pending, d_meta_grew, d_meta_tried_s1,
                   d_meta_anchor, d_meta_prev_anchor,
                   mem_tr, mem_grew, mem_prev_anchor,
                   call_started, restarted_call_visible,
                   side_effects_live, s1_restored_side_fx,
                   procB_sha, procB_false_edit, accepted>>

ReleaseLockOnCommit ==
    /\ lock_holder = "procA"
    /\ phase = "committed"
    /\ lock_holder' = "none"
    /\ UNCHANGED <<phase, d_tr, d_lg, d_pt, d_inflight,
                   d_meta_sha, d_meta_pending, d_meta_grew, d_meta_tried_s1,
                   d_meta_anchor, d_meta_prev_anchor,
                   mem_tr, mem_grew, mem_prev_anchor,
                   call_started, restarted_call_visible,
                   side_effects_live, s1_restored_side_fx,
                   procB_sha, procB_false_edit, accepted>>

SyncOtherProcess ==
    \* Process B acquires SessionLock (when free), runs sync(&SessionLock), releases it.
    /\ lock_holder = "none"
    /\ phase = "committed"
    /\ procB_sha # d_meta_sha
    /\ IF d_meta_sha = d_tr
       THEN /\ procB_sha' = d_meta_sha
            /\ procB_false_edit' = FALSE
       ELSE /\ procB_sha' = d_tr
            /\ procB_false_edit' = TRUE
    /\ phase' = "done"
    /\ UNCHANGED <<lock_holder, d_tr, d_lg, d_pt, d_inflight,
                   d_meta_sha, d_meta_pending, d_meta_grew, d_meta_tried_s1,
                   d_meta_anchor, d_meta_prev_anchor,
                   mem_tr, mem_grew, mem_prev_anchor,
                   call_started, restarted_call_visible,
                   side_effects_live, s1_restored_side_fx, accepted>>

\* ---------------------------------------------------------------------------
\* Step 9: Checkpoint .state/inflight.json atomically BEFORE spawning bash
\* ---------------------------------------------------------------------------

WriteInflightAndStartBash ==
    /\ lock_holder = "procA"
    /\ phase = "idle"
    /\ ~d_meta_pending
    /\ d_tr = "v0"
    /\ d_inflight' = TRUE
    /\ call_started' = TRUE
    /\ phase' = "bash_running"
    /\ UNCHANGED <<lock_holder, d_tr, d_lg, d_pt,
                   d_meta_sha, d_meta_pending, d_meta_grew, d_meta_tried_s1,
                   d_meta_anchor, d_meta_prev_anchor,
                   mem_tr, mem_grew, mem_prev_anchor,
                   restarted_call_visible, side_effects_live,
                   s1_restored_side_fx, procB_sha, procB_false_edit, accepted>>

\* ---------------------------------------------------------------------------
\* Branch A: Bash finishes without editing transcript.json (normal save)
\* ---------------------------------------------------------------------------

BashFinishNoEdit ==
    /\ lock_holder = "procA"
    /\ phase = "bash_running"
    /\ mem_tr' = "v1"
    /\ phase' = "saving_good_tr"
    /\ UNCHANGED <<lock_holder, d_tr, d_lg, d_pt, d_inflight,
                   d_meta_sha, d_meta_pending, d_meta_grew, d_meta_tried_s1,
                   d_meta_anchor, d_meta_prev_anchor,
                   mem_grew, mem_prev_anchor,
                   call_started, restarted_call_visible,
                   side_effects_live, s1_restored_side_fx,
                   procB_sha, procB_false_edit, accepted>>

WriteGoodTranscript ==
    /\ lock_holder = "procA"
    /\ phase = "saving_good_tr"
    /\ d_tr' = mem_tr
    /\ call_started' = FALSE
    /\ phase' = "saving_good_lg"
    /\ UNCHANGED <<lock_holder, d_lg, d_pt, d_inflight,
                   d_meta_sha, d_meta_pending, d_meta_grew, d_meta_tried_s1,
                   d_meta_anchor, d_meta_prev_anchor,
                   mem_tr, mem_grew, mem_prev_anchor,
                   restarted_call_visible, side_effects_live,
                   s1_restored_side_fx, procB_sha, procB_false_edit, accepted>>

PromoteLastGood ==
    \* Atomic temp-file + sync_all + rename for .state/transcript.last_good.json.
    /\ lock_holder = "procA"
    /\ phase = "saving_good_lg"
    /\ ~d_meta_pending
    /\ d_lg' = d_tr
    /\ phase' = "saving_good_meta"
    /\ UNCHANGED <<lock_holder, d_tr, d_pt, d_inflight,
                   d_meta_sha, d_meta_pending, d_meta_grew, d_meta_tried_s1,
                   d_meta_anchor, d_meta_prev_anchor,
                   mem_tr, mem_grew, mem_prev_anchor,
                   call_started, restarted_call_visible,
                   side_effects_live, s1_restored_side_fx,
                   procB_sha, procB_false_edit, accepted>>

WriteGoodMetaAndClearInflight ==
    /\ lock_holder = "procA"
    /\ phase = "saving_good_meta"
    /\ d_meta_sha' = d_tr
    /\ d_meta_anchor' = 2
    /\ d_inflight' = FALSE
    /\ phase' = "committed"
    /\ UNCHANGED <<lock_holder, d_tr, d_lg, d_pt, d_meta_pending, d_meta_grew,
                   d_meta_tried_s1, d_meta_prev_anchor,
                   mem_tr, mem_grew, mem_prev_anchor,
                   call_started, restarted_call_visible,
                   side_effects_live, s1_restored_side_fx,
                   procB_sha, procB_false_edit, accepted>>

\* ---------------------------------------------------------------------------
\* Branch B: Bash edits transcript.json mid-turn (with side effects)
\* Step 10 writes pending_tail, then meta (pending=TRUE), then transcript.json,
\* then meta (updated sha) + clears inflight.json.
\* ---------------------------------------------------------------------------

BashFinishWithEditShrink ==
    /\ lock_holder = "procA"
    /\ phase = "bash_running"
    /\ d_tr' = "e_shrink"
    /\ mem_tr' = "e_shrink"
    /\ mem_grew' = FALSE
    /\ mem_prev_anchor' = d_meta_anchor
    /\ side_effects_live' = TRUE
    /\ phase' = "saving_pend_pt"
    /\ UNCHANGED <<lock_holder, d_lg, d_pt, d_inflight,
                   d_meta_sha, d_meta_pending, d_meta_grew, d_meta_tried_s1,
                   d_meta_anchor, d_meta_prev_anchor,
                   call_started, restarted_call_visible,
                   s1_restored_side_fx, procB_sha, procB_false_edit, accepted>>

BashFinishWithEditGrow ==
    /\ lock_holder = "procA"
    /\ phase = "bash_running"
    /\ d_tr' = "e_grow"
    /\ mem_tr' = "e_grow"
    /\ mem_grew' = TRUE
    /\ mem_prev_anchor' = d_meta_anchor
    /\ side_effects_live' = TRUE
    /\ phase' = "saving_pend_pt"
    /\ UNCHANGED <<lock_holder, d_lg, d_pt, d_inflight,
                   d_meta_sha, d_meta_pending, d_meta_grew, d_meta_tried_s1,
                   d_meta_anchor, d_meta_prev_anchor,
                   call_started, restarted_call_visible,
                   s1_restored_side_fx, procB_sha, procB_false_edit, accepted>>

WritePendingTail ==
    /\ lock_holder = "procA"
    /\ phase = "saving_pend_pt"
    /\ d_pt' = TRUE
    /\ phase' = "saving_pend_meta"
    /\ UNCHANGED <<lock_holder, d_tr, d_lg, d_inflight,
                   d_meta_sha, d_meta_pending, d_meta_grew, d_meta_tried_s1,
                   d_meta_anchor, d_meta_prev_anchor,
                   mem_tr, mem_grew, mem_prev_anchor,
                   call_started, restarted_call_visible, side_effects_live,
                   s1_restored_side_fx, procB_sha, procB_false_edit, accepted>>

WritePendingMetaFirst ==
    /\ lock_holder = "procA"
    /\ phase = "saving_pend_meta"
    /\ d_meta_pending' = TRUE
    /\ d_meta_grew' = mem_grew
    /\ d_meta_tried_s1' = FALSE
    /\ d_meta_anchor' = 0
    /\ d_meta_prev_anchor' = mem_prev_anchor
    /\ phase' = "saving_pend_tr"
    /\ UNCHANGED <<lock_holder, d_tr, d_lg, d_pt, d_inflight, d_meta_sha,
                   mem_tr, mem_grew, mem_prev_anchor,
                   call_started, restarted_call_visible, side_effects_live,
                   s1_restored_side_fx, procB_sha, procB_false_edit, accepted>>

WritePendingTranscript ==
    /\ lock_holder = "procA"
    /\ phase = "saving_pend_tr"
    /\ d_tr' = mem_tr
    /\ call_started' = FALSE
    /\ phase' = "saving_pend_sha"
    /\ UNCHANGED <<lock_holder, d_lg, d_pt, d_inflight,
                   d_meta_sha, d_meta_pending, d_meta_grew, d_meta_tried_s1,
                   d_meta_anchor, d_meta_prev_anchor,
                   mem_tr, mem_grew, mem_prev_anchor,
                   restarted_call_visible, side_effects_live,
                   s1_restored_side_fx, procB_sha, procB_false_edit, accepted>>

WritePendingMetaShaAndClearInflight ==
    /\ lock_holder = "procA"
    /\ phase = "saving_pend_sha"
    /\ d_meta_sha' = d_tr
    /\ d_inflight' = FALSE
    /\ phase' = "ready_api"
    /\ UNCHANGED <<lock_holder, d_tr, d_lg, d_pt, d_meta_pending, d_meta_grew,
                   d_meta_tried_s1, d_meta_anchor, d_meta_prev_anchor,
                   mem_tr, mem_grew, mem_prev_anchor,
                   call_started, restarted_call_visible, side_effects_live,
                   s1_restored_side_fx, procB_sha, procB_false_edit, accepted>>

\* ---------------------------------------------------------------------------
\* Branch C: Between-turn edit (initial or consecutive while edit is pending)
\* Preserves existing pending_tail.json and prev_cache_anchors when pending.
\* ---------------------------------------------------------------------------

BetweenTurnEdit ==
    /\ lock_holder = "procA"
    /\ phase \in {"idle", "ready_api"}
    /\ d_tr # "e_2"
    /\ ~d_meta_tried_s1
    /\ d_tr' = "e_2"
    /\ mem_tr' = "e_2"
    /\ mem_grew' = FALSE
    /\ mem_prev_anchor' = IF d_meta_pending THEN d_meta_prev_anchor ELSE d_meta_anchor
    \* Consecutive edit with empty tail preserves existing pending_tail.json.
    /\ d_pt' = IF d_meta_pending THEN d_pt ELSE FALSE
    /\ phase' = "saving_pend_meta"
    /\ UNCHANGED <<lock_holder, d_lg, d_inflight,
                   d_meta_sha, d_meta_pending, d_meta_grew,
                   d_meta_tried_s1, d_meta_anchor, d_meta_prev_anchor,
                   call_started, restarted_call_visible, side_effects_live,
                   s1_restored_side_fx, procB_sha, procB_false_edit, accepted>>

CorruptTranscriptBeforeCrash ==
    /\ lock_holder = "procA"
    /\ phase = "ready_api"
    /\ d_tr # "corrupt"
    /\ d_tr' = "corrupt"
    /\ lock_holder' = "none"
    /\ phase' = "crashed"
    /\ UNCHANGED <<d_lg, d_pt, d_inflight,
                   d_meta_sha, d_meta_pending, d_meta_grew,
                   d_meta_tried_s1, d_meta_anchor, d_meta_prev_anchor,
                   mem_tr, mem_grew, mem_prev_anchor,
                   call_started, restarted_call_visible, side_effects_live,
                   s1_restored_side_fx, procB_sha, procB_false_edit, accepted>>

\* ---------------------------------------------------------------------------
\* Branch D: Crash during bash or between any two atomic file renames.
\* OS releases the advisory SessionLock automatically on process death.
\* ---------------------------------------------------------------------------

CrashMidTurn ==
    /\ lock_holder = "procA"
    /\ phase \in {"bash_running", "saving_good_tr", "saving_good_lg",
                  "saving_good_meta", "saving_pend_pt", "saving_pend_meta",
                  "saving_pend_tr", "saving_pend_sha"}
    /\ lock_holder' = "none"
    /\ phase' = "crashed"
    /\ UNCHANGED <<d_tr, d_lg, d_pt, d_inflight,
                   d_meta_sha, d_meta_pending, d_meta_grew, d_meta_tried_s1,
                   d_meta_anchor, d_meta_prev_anchor,
                   mem_tr, mem_grew, mem_prev_anchor,
                   call_started, restarted_call_visible, side_effects_live,
                   s1_restored_side_fx, procB_sha, procB_false_edit, accepted>>

StartResume ==
    \* Process A re-acquires SessionLock and runs start() recovery.
    /\ lock_holder = "none"
    /\ phase = "crashed"
    /\ lock_holder' = "procA"
    /\ IF d_tr = "corrupt"
       THEN \* Fallback to transcript.last_good.json clears pending rollback state.
            /\ d_tr' = d_lg
            /\ mem_tr' = d_lg
            /\ d_meta_sha' = d_lg
            /\ d_meta_pending' = FALSE
            /\ d_meta_grew' = FALSE
            /\ d_meta_tried_s1' = FALSE
            /\ d_meta_prev_anchor' = 0
            /\ d_pt' = FALSE
            /\ d_inflight' = FALSE
            /\ call_started' = FALSE
            /\ side_effects_live' = FALSE
            /\ phase' = "done"
            /\ UNCHANGED <<d_lg, d_meta_anchor, mem_grew, mem_prev_anchor,
                           restarted_call_visible, s1_restored_side_fx,
                           procB_sha, procB_false_edit, accepted>>
       ELSE IF d_tr # d_meta_sha
            THEN IF d_tr = d_lg
                 THEN \* Crash happened after promoting last_good and before meta save.
                      /\ d_meta_sha' = d_tr
                      /\ mem_tr' = d_tr
                      /\ d_meta_anchor' = 2
                      /\ d_inflight' = FALSE
                      /\ call_started' = FALSE
                      /\ phase' = "committed"
                      /\ UNCHANGED <<d_tr, d_lg, d_pt, d_meta_pending, d_meta_grew,
                                     d_meta_tried_s1, d_meta_prev_anchor,
                                     mem_grew, mem_prev_anchor, restarted_call_visible,
                                     side_effects_live, s1_restored_side_fx,
                                     procB_sha, procB_false_edit, accepted>>
                 ELSE \* Unconfirmed transcript distinct from last_good: mark pending
                      \* and merge .state/inflight.json into pending_tail if present.
                      /\ restarted_call_visible' = (call_started => d_inflight)
                      /\ d_meta_pending' = TRUE
                      /\ mem_tr' = d_tr
                      /\ d_meta_sha' = d_tr
                      /\ d_meta_prev_anchor' = IF d_meta_pending THEN d_meta_prev_anchor ELSE d_meta_anchor
                      /\ d_meta_anchor' = 0
                      /\ d_pt' = (d_pt \/ d_inflight)
                      /\ d_inflight' = FALSE
                      /\ call_started' = FALSE
                      /\ phase' = "ready_api"
                      /\ UNCHANGED <<d_tr, d_lg, d_meta_grew, d_meta_tried_s1,
                                     mem_grew, mem_prev_anchor, side_effects_live,
                                     s1_restored_side_fx, procB_sha, procB_false_edit, accepted>>
            ELSE IF d_inflight
                 THEN \* Crash happened during bash before editing transcript.json:
                      \* merge .state/inflight.json + repair_tool_pairs() and commit.
                      /\ restarted_call_visible' = TRUE
                      /\ d_tr' = "v1"
                      /\ mem_tr' = "v1"
                      /\ d_lg' = IF d_meta_pending THEN d_lg ELSE "v1"
                      /\ d_meta_sha' = "v1"
                      /\ d_meta_anchor' = IF d_meta_pending THEN d_meta_anchor ELSE 2
                      /\ d_inflight' = FALSE
                      /\ call_started' = FALSE
                      /\ phase' = IF d_meta_pending THEN "ready_api" ELSE "committed"
                      /\ UNCHANGED <<d_pt, d_meta_pending, d_meta_grew, d_meta_tried_s1,
                                     d_meta_prev_anchor, mem_grew, mem_prev_anchor,
                                     side_effects_live, s1_restored_side_fx,
                                     procB_sha, procB_false_edit, accepted>>
                 ELSE \* Disk transcript matches meta_sha and no inflight.json.
                      /\ restarted_call_visible' = ~call_started
                      /\ mem_tr' = d_tr
                      /\ call_started' = FALSE
                      /\ phase' = IF d_meta_pending
                                  THEN "ready_api"
                                  ELSE IF d_meta_sha # procB_sha
                                       THEN "committed"
                                       ELSE "idle"
                      /\ UNCHANGED <<d_tr, d_lg, d_pt, d_inflight,
                                     d_meta_sha, d_meta_pending, d_meta_grew,
                                     d_meta_tried_s1, d_meta_anchor, d_meta_prev_anchor,
                                     mem_grew, mem_prev_anchor, side_effects_live,
                                     s1_restored_side_fx, procB_sha, procB_false_edit, accepted>>

\* ---------------------------------------------------------------------------
\* Branch E: API responses and two-stage rollback from ready_api
\* ---------------------------------------------------------------------------

ApiAccept ==
    /\ lock_holder = "procA"
    /\ phase = "ready_api"
    /\ accepted' = accepted \cup {mem_tr}
    /\ d_lg' = d_tr
    /\ d_meta_pending' = FALSE
    /\ d_meta_grew' = FALSE
    /\ d_meta_tried_s1' = FALSE
    /\ d_meta_prev_anchor' = 0
    /\ d_meta_anchor' = 2
    /\ d_pt' = FALSE
    /\ side_effects_live' = FALSE
    /\ lock_holder' = "none"
    /\ phase' = "done"
    /\ UNCHANGED <<d_tr, d_inflight, d_meta_sha, mem_tr, mem_grew, mem_prev_anchor,
                   call_started, restarted_call_visible, s1_restored_side_fx,
                   procB_sha, procB_false_edit>>

ApiRejectConfig ==
    /\ lock_holder = "procA"
    /\ phase = "ready_api"
    /\ lock_holder' = "none"
    /\ phase' = "stopped_error"
    /\ UNCHANGED <<d_tr, d_lg, d_pt, d_inflight, d_meta_sha, d_meta_pending,
                   d_meta_grew, d_meta_tried_s1, d_meta_anchor, d_meta_prev_anchor,
                   mem_tr, mem_grew, mem_prev_anchor, call_started,
                   restarted_call_visible, side_effects_live, s1_restored_side_fx,
                   procB_sha, procB_false_edit, accepted>>

ApiRejectOverflowShrink ==
    /\ lock_holder = "procA"
    /\ phase = "ready_api"
    /\ ~d_meta_grew
    /\ lock_holder' = "none"
    /\ phase' = "stopped_overflow"
    /\ UNCHANGED <<d_tr, d_lg, d_pt, d_inflight, d_meta_sha, d_meta_pending,
                   d_meta_grew, d_meta_tried_s1, d_meta_anchor, d_meta_prev_anchor,
                   mem_tr, mem_grew, mem_prev_anchor, call_started,
                   restarted_call_visible, side_effects_live, s1_restored_side_fx,
                   procB_sha, procB_false_edit, accepted>>

RollbackStage1 ==
    /\ lock_holder = "procA"
    /\ phase = "ready_api"
    /\ d_meta_pending
    /\ ~d_meta_tried_s1
    /\ d_pt
    /\ d_tr' = "s1"
    /\ mem_tr' = "s1"
    /\ d_meta_sha' = "s1"
    /\ d_meta_anchor' = d_meta_prev_anchor
    /\ d_meta_tried_s1' = TRUE
    /\ s1_restored_side_fx' = (side_effects_live => d_pt)
    /\ phase' = "ready_api"
    /\ UNCHANGED <<lock_holder, d_lg, d_pt, d_inflight, d_meta_pending,
                   d_meta_grew, d_meta_prev_anchor, mem_grew, mem_prev_anchor,
                   call_started, restarted_call_visible, side_effects_live,
                   procB_sha, procB_false_edit, accepted>>

RollbackStage2 ==
    /\ lock_holder = "procA"
    /\ phase = "ready_api"
    /\ d_meta_pending
    /\ (d_meta_tried_s1 \/ ~d_pt)
    /\ s1_restored_side_fx' = IF (side_effects_live /\ ~d_meta_tried_s1) THEN FALSE ELSE s1_restored_side_fx
    /\ d_tr' = d_lg
    /\ mem_tr' = d_lg
    /\ d_meta_sha' = d_lg
    /\ d_meta_anchor' = d_meta_prev_anchor
    /\ d_meta_pending' = FALSE
    /\ d_meta_grew' = FALSE
    /\ d_meta_tried_s1' = FALSE
    /\ d_meta_prev_anchor' = 0
    /\ d_pt' = FALSE
    /\ side_effects_live' = FALSE
    /\ lock_holder' = "none"
    /\ phase' = "done"
    /\ UNCHANGED <<d_lg, d_inflight, mem_grew, mem_prev_anchor,
                   call_started, restarted_call_visible,
                   procB_sha, procB_false_edit, accepted>>

Done ==
    /\ phase \in {"done", "stopped_error", "stopped_overflow"}
    /\ UNCHANGED vars

Next ==
    \/ AcquireLockProcA
    \/ ReleaseLockOnCommit
    \/ SyncOtherProcess
    \/ WriteInflightAndStartBash
    \/ BashFinishNoEdit
    \/ WriteGoodTranscript
    \/ PromoteLastGood
    \/ WriteGoodMetaAndClearInflight
    \/ BashFinishWithEditShrink
    \/ BashFinishWithEditGrow
    \/ WritePendingTail
    \/ WritePendingMetaFirst
    \/ WritePendingTranscript
    \/ WritePendingMetaShaAndClearInflight
    \/ BetweenTurnEdit
    \/ CorruptTranscriptBeforeCrash
    \/ CrashMidTurn
    \/ StartResume
    \/ ApiAccept
    \/ ApiRejectConfig
    \/ ApiRejectOverflowShrink
    \/ RollbackStage1
    \/ RollbackStage2
    \/ Done

Spec == Init /\ [][Next]_vars

\* ---------------------------------------------------------------------------
\* Safety invariants
\* ---------------------------------------------------------------------------

TypeOK ==
    /\ lock_holder \in {"none", "procA", "procB"}
    /\ phase \in {"idle", "bash_running", "saving_good_tr", "saving_good_lg",
                  "saving_good_meta", "committed", "saving_pend_pt",
                  "saving_pend_meta", "saving_pend_tr", "saving_pend_sha",
                  "ready_api", "crashed", "done", "stopped_error",
                  "stopped_overflow"}
    /\ d_tr \in AllVersions
    /\ d_lg \in AllVersions
    /\ d_pt \in BOOLEAN
    /\ d_inflight \in BOOLEAN
    /\ d_meta_pending \in BOOLEAN
    /\ d_meta_grew \in BOOLEAN
    /\ d_meta_tried_s1 \in BOOLEAN
    /\ d_meta_anchor \in 0..2
    /\ d_meta_prev_anchor \in 0..2

\* 1. Process A holds SessionLock during every active turn/save phase; never overlapping.
MutualExclusion ==
    /\ (phase \in {"bash_running", "saving_good_tr", "saving_good_lg",
                   "saving_good_meta", "saving_pend_pt", "saving_pend_meta",
                   "saving_pend_tr", "saving_pend_sha", "ready_api"}) =>
         (lock_holder = "procA")
    /\ (phase = "crashed") => (lock_holder = "none")

\* 2. transcript.last_good.json never holds an unaccepted edit or corrupt JSON.
LastGoodAlwaysAccepted ==
    d_lg \in accepted

\* 3. Every bash call that started is visible after a crash and restart.
StartedCallsVisibleAfterRestart ==
    restarted_call_visible

\* 4. Mid-turn bash side effects always reach Stage 1 rollback before Stage 2.
SideEffectsSurviveStage1 ==
    s1_restored_side_fx

\* 5. Reaching done clears pending rollback flags, pending_tail, and inflight.json.
CleanTerminalState ==
    (phase = "done") => (~d_meta_pending /\ ~d_pt /\ ~d_inflight /\ ~d_meta_tried_s1)

\* 6. Non-history config errors and shrink overflows preserve pending edits.
NonHistoryErrorsPreserveEdit ==
    (phase \in {"stopped_error", "stopped_overflow"}) => (d_meta_pending /\ d_tr # d_lg)

\* 7. Cross-process sync after a committed turn never logs a false manual edit.
SyncNoFalseEdit ==
    ~procB_false_edit

\* 8. Pending edits prune anchors and keep prev_cache_anchors; rollback restores them.
AnchorsConsistent ==
    /\ (phase = "ready_api" /\ d_meta_pending /\ ~d_meta_tried_s1) =>
         (d_meta_anchor = 0 /\ d_meta_prev_anchor = 1)
    /\ (phase = "ready_api" /\ d_meta_tried_s1) =>
         (d_meta_anchor = d_meta_prev_anchor /\ d_meta_anchor = 1)

=============================================================================
