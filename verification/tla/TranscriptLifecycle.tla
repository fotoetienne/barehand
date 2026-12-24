------------------------- MODULE TranscriptLifecycle -------------------------
(*
 * Models barehand's SessionLock mutual exclusion, atomic persistence of
 * meta.json, transcript.json and transcript.last_good.json, the inflight.json
 * checkpoint and its merge into the transcript on restart, crashes during bash,
 * during a model call or between any two file writes of a turn's save or of recovery
 * itself (any number of times),
 * edits left in the format of the provider used before a switch, which are set aside,
 * edits made between the last look at transcript.json and the save that replaces it,
 * a turn's save of which any write fails, before or after its rename, in a process that lives on,
 * saves its status in meta.json, and saves again, or ends,
 * two-stage rollback with an in-memory tail, cache anchor snapshotting/pruning,
 * and lock-guarded cross-process sync.
 *
 * What a recovery adds stays in the tail until a request is accepted, also when no edit is
 * pending: last_good lacks it, and an edit made before then may be rejected.
 *
 * The pending edit's tail lives only in process memory (mem_pt): a crash loses
 * it, so a rejection after a restart rolls back to last_good plus only what the
 * recovery itself added (the merged calls and the harness note). That is a design
 * choice (docs/design-spec.md Section 4), not an omission.
 *
 * Design spec references:
 *   - docs/design-spec.md Section 2 (Persistence invariants & SessionLock)
 *   - docs/design-spec.md Section 4 (Editable transcript lifecycle & rollback)
 *   - docs/design-spec.md Section 6 (Steps 9-10 & Startup resume)
 *
 * Target Rust modules (to anchor at sync_commit in Phases 2 and 4):
 *   - src/transcript.rs: TranscriptStore::{commit, write_inflight, clear_inflight,
 *       load_if_edited, recover_on_start, rollback_pending, confirm_accepted}
 *   - src/session.rs: SessionLock, Session::sync
 *   - src/agent.rs: Agent::start (StartResume to FinishResume), Agent::run_turn (Steps 9-10 and recovery cascade Steps 2-3)
 *)

EXTENDS Naturals

VARIABLES
    lock_holder,             \* Advisory SessionLock owner: "none" | "procA" | "procB"
    phase,                   \* Control state of Process A
    d_tr,                    \* On-disk transcript.json
    d_lg,                    \* On-disk .state/transcript.last_good.json (atomic write)
    mem_pt,                  \* Process A in-memory pending tail: subset of {"call", "note"} (lost on crash)
    d_inflight,              \* On-disk .state/inflight.json present (BOOL)
    d_report_all,            \* On-disk .state/inflight.report_all present (BOOL)
    d_meta_sha,              \* On-disk .state/meta.json transcript_sha
    d_meta_pending,          \* On-disk .state/meta.json transcript_edit_pending
    d_meta_grew,             \* On-disk .state/meta.json edit_grew_context
    d_meta_tried_s1,         \* On-disk .state/meta.json rollback_tried_with_tail
    d_meta_anchor,           \* On-disk .state/meta.json max cache_anchor (0..2)
    d_meta_prev_anchor,      \* On-disk .state/meta.json prev_cache_anchors (0..2)
    mem_tr,                  \* Process A in-memory self.items version
    mem_grew,                \* Process A pending edit_grew_context before meta save
    mem_prev_anchor,         \* Process A pre-edit anchor snapshot before meta save
    call_started,            \* Ghost: bash call started, and its turn or its recovery not yet finished
    call_in_doubt,           \* Ghost: a crash left that call unsaved, or in a file no finished save wrote
    side_effects_live,       \* Ghost: turn has bash side effects not yet accepted/dropped
    s1_restored_side_fx,     \* Ghost: TRUE unless Stage 1 lost live side effects
    procB_sha,               \* Process B in-memory transcript_sha
    procB_false_edit,        \* Ghost: TRUE if Process B misclassified a committed turn
    anchors_dropped,         \* Ghost: a recovery left meta.json without cache anchors
    accepted,                \* Ghost: set of transcript versions accepted by API or harness
    d_aside,                 \* On-disk .state/stale_edit.<hash>.json holds the last stale edit
    aside_next,              \* Where process A goes on once a stale edit is set aside ("none": no such edit)
    late,                    \* transcript.json holds an edit that the process has not loaded (BOOL)
    late_copy,               \* On-disk .state/replaced_edit.<hash>.json: the edit this save copied last, or BlankSha
    saved_result,            \* Ghost: the transcript with the call's result that a set-aside saved mid-turn, or
                             \* that a failed save left with a meta.json that describes it
    known,                   \* After a failed save: what process A takes transcript.json for (transcript_sha)
    unsaved,                 \* After a failed save: process A counts the call as not in the file yet (saved_len) (BOOL)
    mem_pending,             \* After a failed save: an edit is pending in process A's memory (BOOL)
    facts,                   \* What process A would save in meta.json about transcript.json while its memory is
                             \* ahead of that file (saved_facts), or NoFacts
    own_meta,                \* Process A knows that the meta.json that is there now may be from one of its own
                             \* saves (is_own_save) (BOOL)
    status_saved,            \* Ghost: after a failed save, the last write of meta.json was that of `finish` (BOOL)
    foreign                  \* Ghost: transcript.json holds an edit that no save has replaced yet (BOOL)

vars == <<
    lock_holder, phase, d_tr, d_lg, mem_pt, d_inflight, d_report_all,
    d_meta_sha, d_meta_pending, d_meta_grew, d_meta_tried_s1,
    d_meta_anchor, d_meta_prev_anchor,
    mem_tr, mem_grew, mem_prev_anchor,
    call_started, call_in_doubt,
    side_effects_live, s1_restored_side_fx,
    procB_sha, procB_false_edit, anchors_dropped, accepted, d_aside, aside_next, late, late_copy, saved_result,
    known, unsaved, mem_pending, facts, own_meta, status_saved, foreign
>>

metaVars   == <<d_meta_sha, d_meta_pending, d_meta_grew, d_meta_tried_s1,
                d_meta_anchor, d_meta_prev_anchor>>
memVars    == <<mem_tr, mem_grew, mem_prev_anchor>>
sideFxVars == <<side_effects_live, s1_restored_side_fx>>
procBVars  == <<procB_sha, procB_false_edit>>
failVars   == <<known, unsaved, mem_pending, facts, own_meta, status_saved>>
asideVars  == <<d_aside, aside_next, late, late_copy, saved_result, foreign, failVars>>

\* A transcript: where its history comes from, how many copies of the started bash call
\* it holds (2 means more than one), and which harness note about that call it ends with
\* (0: none). A repeated recovery appends another note, so the note number alternates
\* between 1 and 2: each saved transcript differs from the one saved before it, and any
\* number of crashes still gives a finite model.
T(base, calls, note) == [base |-> base, calls |-> calls, note |-> note]
V0 == T("v0", 0, 0)
V1 == T("v1", 1, 0)
Corrupt == T("corrupt", 0, 0)
\* After a provider switch: a file in the old provider's format, from a program that read
\* transcript.json before the switch (transcript.rs: parse_edit, UnusableEdit.stale).
Stale == T("stale", 0, 0)
\* meta.json's transcript_sha while a pending save is in progress: matches no transcript.
BlankSha == T("blank", 0, 0)

\* The part of meta.json that is about one version of transcript.json.
Facts(sha, pending, grew, tried, anchor, prev) ==
    [sha |-> sha, pending |-> pending, grew |-> grew, tried |-> tried, anchor |-> anchor, prev |-> prev]
NoFacts   == Facts(BlankSha, FALSE, FALSE, FALSE, 0, 0)
DiskFacts == Facts(d_meta_sha, d_meta_pending, d_meta_grew, d_meta_tried_s1, d_meta_anchor, d_meta_prev_anchor)

\* What a save may find instead of what the process last read or wrote. Two, so that a second
\* edit differs from one that was copied before.
LateVersions == {"late_1", "late_2"}
Edits       == {"e_shrink", "e_grow", "e_2", "e_crash"}
Transcripts == [base : {"v0", "v1", "s1", "corrupt", "stale"} \cup LateVersions \cup Edits, calls : 0..2, note : 0..2]

AddCall(tr)   == [tr EXCEPT !.calls = IF @ = 2 THEN 2 ELSE @ + 1]
AddNote(tr)   == [tr EXCEPT !.note = IF @ = 1 THEN 2 ELSE 1]
EditTo(tr, b) == [tr EXCEPT !.base = b]

\* The newest cache anchor of an accepted transcript.
AnchorOf(good) == IF good.base = "v0" THEN 1 ELSE 2
\* The anchors that fit an accepted transcript. v1 extends v0, so v0's anchor still marks a
\* prefix of it. A crash after last_good became v1 but before meta.json leaves that older
\* anchor, and an edit made then is rolled back to it: a shorter cached prefix, not a wrong one.
\* Without an anchor (0) the next request only misses the cache. That is allowed once a
\* recovery has dropped the anchors, and never as the result of an edit or a rollback.
ValidAnchors(good) == (1..AnchorOf(good)) \cup (IF anchors_dropped THEN {0} ELSE {})

\* edit_grew_context of an unconfirmed transcript, as recover_on_start compares its size
\* with last_good: v0 and v1 (merged or turn output appended) and s1 (last_good plus the
\* tail) are longer than it. A shorter edit with calls or notes appended may be either.
GrewContext(tr) ==
    IF tr.base \in {"e_grow", "v0", "v1", "s1"} THEN {TRUE}
    ELSE IF tr.calls = 0 /\ tr.note = 0 THEN {FALSE}
    ELSE BOOLEAN

Init ==
    /\ lock_holder = "none"
    /\ phase = "idle"
    /\ d_tr = V0
    /\ d_lg = V0
    /\ mem_pt = {}
    /\ d_inflight = FALSE
    /\ d_report_all = FALSE
    /\ d_meta_sha = V0
    /\ d_meta_pending = FALSE
    /\ d_meta_grew = FALSE
    /\ d_meta_tried_s1 = FALSE
    /\ d_meta_anchor = 1
    /\ d_meta_prev_anchor = 0
    /\ mem_tr = V0
    /\ mem_grew = FALSE
    /\ mem_prev_anchor = 0
    /\ call_started = FALSE
    /\ call_in_doubt = FALSE
    /\ side_effects_live = FALSE
    /\ s1_restored_side_fx = TRUE
    /\ procB_sha = V0
    /\ procB_false_edit = FALSE
    /\ anchors_dropped = FALSE
    /\ accepted = {V0, V1}
    /\ d_aside = FALSE
    /\ aside_next = "none"
    /\ late = FALSE
    /\ late_copy = BlankSha
    /\ saved_result = BlankSha
    /\ known = BlankSha
    /\ unsaved = FALSE
    /\ mem_pending = FALSE
    /\ facts = NoFacts
    /\ own_meta = TRUE
    /\ status_saved = FALSE
    /\ foreign = FALSE

\* ---------------------------------------------------------------------------
\* SessionLock acquisition / release (explicit mutual exclusion)
\* ---------------------------------------------------------------------------

AcquireLockProcA ==
    /\ lock_holder = "none"
    /\ phase = "idle"
    /\ lock_holder' = "procA"
    /\ UNCHANGED <<phase, d_tr, d_lg, mem_pt, d_inflight, d_report_all,
                   d_meta_sha, d_meta_pending, d_meta_grew, d_meta_tried_s1,
                   d_meta_anchor, d_meta_prev_anchor,
                   mem_tr, mem_grew, mem_prev_anchor,
                   call_started, call_in_doubt,
                   side_effects_live, s1_restored_side_fx,
                   procB_sha, procB_false_edit, anchors_dropped, accepted, asideVars>>

ReleaseLockOnCommit ==
    /\ lock_holder = "procA"
    /\ phase = "committed"
    /\ lock_holder' = "none"
    \* The agent holds the lock as long as it exists, so its memory goes with it.
    /\ mem_pt' = {}
    /\ side_effects_live' = FALSE
    /\ UNCHANGED <<phase, d_tr, d_lg, d_inflight, d_report_all,
                   d_meta_sha, d_meta_pending, d_meta_grew, d_meta_tried_s1,
                   d_meta_anchor, d_meta_prev_anchor,
                   mem_tr, mem_grew, mem_prev_anchor,
                   call_started, call_in_doubt,
                   s1_restored_side_fx,
                   procB_sha, procB_false_edit, anchors_dropped, accepted, asideVars>>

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
    /\ UNCHANGED <<lock_holder, d_tr, d_lg, mem_pt, d_inflight, d_report_all,
                   d_meta_sha, d_meta_pending, d_meta_grew, d_meta_tried_s1,
                   d_meta_anchor, d_meta_prev_anchor,
                   mem_tr, mem_grew, mem_prev_anchor,
                   call_started, call_in_doubt,
                   side_effects_live, s1_restored_side_fx, anchors_dropped, accepted, asideVars>>

\* ---------------------------------------------------------------------------
\* An edit made after the last look at transcript.json and before a save replaces it
\* (TranscriptStore::write_transcript). The save compares the file right before the rename,
\* copies an edit to .state/replaced_edit.<hash>.json, compares again, and goes on. The edit
\* is not adopted. ReplaceTranscript is the comparison and the rename in one step: the short
\* gap between the two in the code is not modelled.
\* ---------------------------------------------------------------------------

BeforeTranscriptWrite ==
    {"saving_good_tr", "saving_pend_meta", "saving_pend_tr", "aside_blank", "aside_tr",
     "again_tr", "resume_commit_meta", "resume_commit_tr"}

LateEdit ==
    \* Any program, also again before or after an earlier one was copied. Like BetweenTurnEdit, it
    \* keeps what the file says about the call.
    /\ lock_holder = "procA"
    /\ phase \in BeforeTranscriptWrite
    /\ \E version \in LateVersions :
          /\ d_tr.base # version
          /\ d_tr' = EditTo(d_tr, version)
    /\ late' = TRUE
    /\ foreign' = TRUE
    /\ UNCHANGED <<lock_holder, phase, d_lg, mem_pt, d_inflight, d_report_all, metaVars, memVars,
                   call_started, call_in_doubt, sideFxVars, procBVars, anchors_dropped,
                   accepted, d_aside, aside_next, late_copy, saved_result, failVars>>

CopyLateEdit ==
    /\ lock_holder = "procA"
    /\ phase \in {"saving_good_tr", "saving_pend_tr", "aside_tr", "again_tr", "resume_commit_tr"}
    /\ late
    /\ late_copy # d_tr
    /\ late_copy' = d_tr
    /\ UNCHANGED <<lock_holder, phase, d_tr, d_lg, mem_pt, d_inflight, d_report_all, metaVars,
                   memVars, call_started, call_in_doubt, sideFxVars, procBVars, anchors_dropped,
                   accepted, d_aside, aside_next, late, saved_result, foreign, failVars>>

ReplaceTranscript ==
    \* The comparison finds what the process last read or wrote, or the very edit it copied.
    /\ late => late_copy = d_tr
    /\ d_tr' = mem_tr
    /\ late' = FALSE
    /\ late_copy' = BlankSha
    /\ foreign' = FALSE

\* ---------------------------------------------------------------------------
\* Step 9: Checkpoint .state/inflight.json atomically BEFORE spawning bash
\* ---------------------------------------------------------------------------

WriteInflightAndStartBash ==
    /\ lock_holder = "procA"
    /\ phase = "idle"
    /\ ~d_meta_pending
    /\ d_tr = V0
    /\ d_inflight' = TRUE
    /\ call_started' = TRUE
    /\ phase' = "bash_running"
    /\ UNCHANGED <<lock_holder, d_tr, d_lg, mem_pt, d_report_all,
                   d_meta_sha, d_meta_pending, d_meta_grew, d_meta_tried_s1,
                   d_meta_anchor, d_meta_prev_anchor,
                   mem_tr, mem_grew, mem_prev_anchor,
                   call_in_doubt, side_effects_live,
                   s1_restored_side_fx, procB_sha, procB_false_edit, anchors_dropped, accepted, asideVars>>

\* ---------------------------------------------------------------------------
\* Branch A: Bash finishes without editing transcript.json (normal save)
\* ---------------------------------------------------------------------------

BashFinishNoEdit ==
    /\ lock_holder = "procA"
    /\ phase = "bash_running"
    /\ mem_tr' = V1
    \* Every save first records what it saves in the tail (record_tail), pending edit or not.
    /\ mem_pt' = mem_pt \cup {"call"}
    /\ phase' = "saving_good_tr"
    /\ UNCHANGED <<lock_holder, d_tr, d_lg, d_inflight, d_report_all,
                   d_meta_sha, d_meta_pending, d_meta_grew, d_meta_tried_s1,
                   d_meta_anchor, d_meta_prev_anchor,
                   mem_grew, mem_prev_anchor,
                   call_started, call_in_doubt,
                   side_effects_live, s1_restored_side_fx,
                   procB_sha, procB_false_edit, anchors_dropped, accepted, asideVars>>

WriteGoodTranscript ==
    /\ lock_holder = "procA"
    /\ phase = "saving_good_tr"
    /\ ReplaceTranscript
    /\ phase' = "saving_good_lg"
    /\ UNCHANGED <<lock_holder, d_lg, mem_pt, d_inflight, d_report_all,
                   d_meta_sha, d_meta_pending, d_meta_grew, d_meta_tried_s1,
                   d_meta_anchor, d_meta_prev_anchor,
                   mem_tr, mem_grew, mem_prev_anchor,
                   call_started, call_in_doubt, side_effects_live,
                   s1_restored_side_fx, procB_sha, procB_false_edit, anchors_dropped, accepted, d_aside, aside_next, saved_result, failVars>>

PromoteLastGood ==
    \* Atomic temp-file + sync_all + rename for .state/transcript.last_good.json.
    /\ lock_holder = "procA"
    /\ phase = "saving_good_lg"
    /\ ~d_meta_pending
    /\ d_lg' = d_tr
    /\ mem_pt' = {}  \* last_good holds the tail's items now: Stage 1 must not add them again
    /\ phase' = "saving_good_meta"
    /\ UNCHANGED <<lock_holder, d_tr, d_inflight, d_report_all,
                   d_meta_sha, d_meta_pending, d_meta_grew, d_meta_tried_s1,
                   d_meta_anchor, d_meta_prev_anchor,
                   mem_tr, mem_grew, mem_prev_anchor,
                   call_started, call_in_doubt,
                   side_effects_live, s1_restored_side_fx,
                   procB_sha, procB_false_edit, anchors_dropped, accepted, asideVars>>

WriteGoodMeta ==
    /\ lock_holder = "procA"
    /\ phase = "saving_good_meta"
    /\ d_meta_sha' = d_tr
    /\ d_meta_anchor' = 2
    /\ phase' = "saving_good_clear"
    /\ UNCHANGED <<lock_holder, d_tr, d_lg, mem_pt, d_inflight, d_report_all, d_meta_pending, d_meta_grew,
                   d_meta_tried_s1, d_meta_prev_anchor,
                   mem_tr, mem_grew, mem_prev_anchor,
                   call_started, call_in_doubt,
                   side_effects_live, s1_restored_side_fx,
                   procB_sha, procB_false_edit, anchors_dropped, accepted, asideVars>>

\* ---------------------------------------------------------------------------
\* Branch B: Bash edits transcript.json mid-turn (with side effects)
\* The turn's output joins the in-memory tail. Step 10 writes meta
\* (pending=TRUE, blank sha), then transcript.json, then meta (updated sha) and
\* removes inflight.json.
\* ---------------------------------------------------------------------------

BashFinishWithEditShrink ==
    /\ lock_holder = "procA"
    /\ phase = "bash_running"
    /\ d_tr' = EditTo(d_tr, "e_shrink")           \* the edited file lacks the running call
    /\ mem_tr' = AddCall(EditTo(d_tr, "e_shrink")) \* adopted, plus the turn's output
    /\ mem_grew' = FALSE
    /\ mem_prev_anchor' = d_meta_anchor
    /\ side_effects_live' = TRUE
    /\ mem_pt' = {"call"}
    /\ foreign' = TRUE
    /\ phase' = "saving_pend_meta"
    /\ UNCHANGED <<lock_holder, d_lg, d_inflight, d_report_all,
                   d_meta_sha, d_meta_pending, d_meta_grew, d_meta_tried_s1,
                   d_meta_anchor, d_meta_prev_anchor,
                   call_started, call_in_doubt,
                   s1_restored_side_fx, procB_sha, procB_false_edit, anchors_dropped, accepted, d_aside, aside_next, late, late_copy, saved_result, failVars>>

BashFinishWithEditGrow ==
    /\ lock_holder = "procA"
    /\ phase = "bash_running"
    /\ d_tr' = EditTo(d_tr, "e_grow")           \* the edited file lacks the running call
    /\ mem_tr' = AddCall(EditTo(d_tr, "e_grow")) \* adopted, plus the turn's output
    /\ mem_grew' = TRUE
    /\ mem_prev_anchor' = d_meta_anchor
    /\ side_effects_live' = TRUE
    /\ mem_pt' = {"call"}
    /\ foreign' = TRUE
    /\ phase' = "saving_pend_meta"
    /\ UNCHANGED <<lock_holder, d_lg, d_inflight, d_report_all,
                   d_meta_sha, d_meta_pending, d_meta_grew, d_meta_tried_s1,
                   d_meta_anchor, d_meta_prev_anchor,
                   call_started, call_in_doubt,
                   s1_restored_side_fx, procB_sha, procB_false_edit, anchors_dropped, accepted, d_aside, aside_next, late, late_copy, saved_result, failVars>>

\* leave_file: before the memory gets ahead of the file. After a failed save, it may be already.
FactsOfFile == IF facts = NoFacts THEN DiskFacts ELSE facts

WritePendingMetaFirst ==
    /\ lock_holder = "procA"
    /\ phase = "saving_pend_meta"
    /\ d_meta_pending' = TRUE
    /\ d_meta_grew' = mem_grew
    /\ d_meta_tried_s1' = FALSE
    /\ d_meta_anchor' = 0
    /\ d_meta_prev_anchor' = mem_prev_anchor
    /\ d_meta_sha' = BlankSha
    /\ facts' = FactsOfFile
    /\ own_meta' = TRUE
    /\ phase' = "saving_pend_tr"
    /\ UNCHANGED <<lock_holder, d_tr, d_lg, mem_pt, d_inflight, d_report_all,
                   mem_tr, mem_grew, mem_prev_anchor,
                   call_started, call_in_doubt, side_effects_live,
                   s1_restored_side_fx, procB_sha, procB_false_edit, anchors_dropped, accepted,
                   d_aside, aside_next, late, late_copy, saved_result, foreign,
                   known, unsaved, mem_pending, status_saved>>

WritePendingTranscript ==
    /\ lock_holder = "procA"
    /\ phase = "saving_pend_tr"
    /\ ReplaceTranscript
    /\ facts' = NoFacts
    /\ phase' = "saving_pend_sha"
    /\ UNCHANGED <<lock_holder, d_lg, mem_pt, d_inflight, d_report_all,
                   d_meta_sha, d_meta_pending, d_meta_grew, d_meta_tried_s1,
                   d_meta_anchor, d_meta_prev_anchor,
                   mem_tr, mem_grew, mem_prev_anchor,
                   call_started, call_in_doubt, side_effects_live,
                   s1_restored_side_fx, procB_sha, procB_false_edit, anchors_dropped, accepted, d_aside, aside_next, saved_result,
                   known, unsaved, mem_pending, own_meta, status_saved>>

WritePendingMetaSha ==
    /\ lock_holder = "procA"
    /\ phase = "saving_pend_sha"
    /\ d_meta_sha' = d_tr
    /\ phase' = "saving_pend_clear"
    /\ UNCHANGED <<lock_holder, d_tr, d_lg, mem_pt, d_inflight, d_report_all, d_meta_pending, d_meta_grew,
                   d_meta_tried_s1, d_meta_anchor, d_meta_prev_anchor,
                   mem_tr, mem_grew, mem_prev_anchor,
                   call_started, call_in_doubt, side_effects_live,
                   s1_restored_side_fx, procB_sha, procB_false_edit, anchors_dropped, accepted, asideVars>>

\* The last step of either save. A crash before it leaves inflight.json next to a
\* transcript that already holds its calls.
ClearInflight ==
    /\ lock_holder = "procA"
    /\ phase \in {"saving_good_clear", "saving_pend_clear", "again_clear"}
    /\ d_inflight' = FALSE
    \* Only a finished save settles the call, so removing the file too early would show.
    /\ call_started' = (call_started /\ ~(d_tr.calls > 0 /\ d_meta_sha = d_tr))
    /\ saved_result' = IF call_started' THEN saved_result ELSE BlankSha
    /\ phase' = IF phase = "saving_pend_clear" THEN "ready_api" ELSE "committed"
    /\ UNCHANGED <<lock_holder, d_tr, d_lg, mem_pt, d_report_all, metaVars, memVars,
                   call_in_doubt, sideFxVars, procBVars, anchors_dropped, accepted, d_aside, aside_next,
                   late, late_copy, foreign, failVars>>

\* ---------------------------------------------------------------------------
\* Branch C: Between-turn edit (initial, after a finished turn or a clean recovery, or
\* consecutive while an edit is pending). Preserves the in-memory tail, and
\* prev_cache_anchors when pending.
\* ---------------------------------------------------------------------------

BetweenTurnEdit ==
    /\ lock_holder = "procA"
    /\ phase \in {"idle", "committed", "ready_api"}
    /\ d_tr.base # "e_2"
    /\ ~d_meta_tried_s1
    /\ d_tr' = EditTo(d_tr, "e_2")
    /\ mem_tr' = EditTo(d_tr, "e_2")
    /\ mem_grew' = FALSE
    /\ mem_prev_anchor' = IF d_meta_pending THEN d_meta_prev_anchor ELSE d_meta_anchor
    \* The edit adds nothing to the tail and keeps what is there: that of an earlier pending
    \* edit, or what a clean recovery added.
    /\ mem_pt' = mem_pt
    /\ foreign' = TRUE
    /\ phase' = "saving_pend_meta"
    /\ UNCHANGED <<lock_holder, d_lg, d_inflight, d_report_all,
                   d_meta_sha, d_meta_pending, d_meta_grew,
                   d_meta_tried_s1, d_meta_anchor, d_meta_prev_anchor,
                   call_started, call_in_doubt, side_effects_live,
                   s1_restored_side_fx, procB_sha, procB_false_edit, anchors_dropped, accepted, d_aside, aside_next, late, late_copy, saved_result, failVars>>

\* ---------------------------------------------------------------------------
\* Branch C2: After a provider switch, load_if_edited finds transcript.json in the old
\* provider's format (EditOutcome::SetAside). It saves the file as
\* .state/stale_edit.<hash>.json, then writes the history in memory back with save_files(false):
\* a commit that neither writes last_good nor removes inflight.json. Mid-turn, the turn's own
\* save (commit(true)) follows.
\* ---------------------------------------------------------------------------

AsidePhases == {"aside_copy", "aside_blank", "aside_tr", "aside_meta"}

StaleEdit ==
    \* The other program's write. From here a crash leaves the stale file to recovery.
    /\ lock_holder = "procA"
    /\ phase \in {"idle", "bash_running", "committed", "ready_api"}
    /\ d_tr' = Stale
    /\ d_aside' = FALSE  \* another edit than any that was set aside before
    \* self.items: after a batch, with the calls and their results. They are not in the tail yet.
    /\ mem_tr' = IF phase = "bash_running" THEN V1 ELSE mem_tr
    /\ aside_next' = IF phase = "bash_running" THEN "saving_good_tr" ELSE phase
    /\ phase' = "aside_copy"
    /\ UNCHANGED <<lock_holder, d_lg, mem_pt, d_inflight, d_report_all, metaVars, mem_grew,
                   mem_prev_anchor, call_started, call_in_doubt, sideFxVars, procBVars,
                   anchors_dropped, accepted, late, late_copy, saved_result, foreign, failVars>>

\* record_tail, with which save_files starts: only after the copy, before the first write.
TailWithUnsaved == IF aside_next = "saving_good_tr" THEN mem_pt \cup {"call"} ELSE mem_pt

SaveStaleCopy ==
    \* set_edit_aside. (Its list of unreported edits, written just before, is not modelled.)
    /\ lock_holder = "procA"
    /\ phase = "aside_copy"
    /\ d_aside' = TRUE
    /\ phase' = IF d_meta_pending THEN "aside_blank" ELSE "aside_tr"
    /\ UNCHANGED <<lock_holder, d_tr, d_lg, mem_pt, d_inflight, d_report_all, metaVars,
                   memVars, call_started, call_in_doubt, sideFxVars, procBVars,
                   anchors_dropped, accepted, aside_next, late, late_copy, saved_result, foreign, failVars>>

AsideBlankMeta ==
    \* Only while an edit is pending. That edit stays pending, as it was.
    /\ lock_holder = "procA"
    /\ phase = "aside_blank"
    /\ d_meta_sha' = BlankSha
    /\ mem_pt' = TailWithUnsaved
    /\ phase' = "aside_tr"
    /\ UNCHANGED <<lock_holder, d_tr, d_lg, d_inflight, d_report_all,
                   d_meta_pending, d_meta_grew, d_meta_tried_s1, d_meta_anchor,
                   d_meta_prev_anchor, memVars, call_started, call_in_doubt, sideFxVars,
                   procBVars, anchors_dropped, accepted, asideVars>>

AsideWriteTranscript ==
    /\ lock_holder = "procA"
    /\ phase = "aside_tr"
    /\ ReplaceTranscript
    /\ mem_pt' = TailWithUnsaved
    /\ phase' = "aside_meta"
    /\ UNCHANGED <<lock_holder, d_lg, d_inflight, d_report_all, metaVars, memVars,
                   call_started, call_in_doubt, sideFxVars, procBVars, anchors_dropped,
                   accepted, d_aside, aside_next, saved_result, failVars>>

AsideWriteMeta ==
    /\ lock_holder = "procA"
    /\ phase = "aside_meta"
    /\ d_meta_sha' = d_tr
    /\ phase' = aside_next
    /\ aside_next' = "none"
    /\ saved_result' = IF aside_next = "saving_good_tr" THEN d_tr ELSE saved_result
    /\ UNCHANGED <<lock_holder, d_tr, d_lg, mem_pt, d_inflight, d_report_all,
                   d_meta_pending, d_meta_grew, d_meta_tried_s1, d_meta_anchor,
                   d_meta_prev_anchor, memVars, call_started, call_in_doubt, sideFxVars,
                   procBVars, anchors_dropped, accepted, d_aside, late, late_copy, foreign, failVars>>

\* ---------------------------------------------------------------------------
\* Branch C3: A write of a turn's save fails, and the process lives on. The rename may have taken
\* place: then only making it durable failed. The error path of the agent (Agent::note_failure)
\* loads transcript.json if that was edited, saves again with commit(false), which may fail, too,
\* and saves the status in meta.json (Agent::finish, TranscriptStore::persist_meta).
\* ---------------------------------------------------------------------------

AgainPhases == {"save_failed", "again_tr", "again_meta", "again_clear"}

\* The transcript_sha of the saves that process A may have left in meta.json (meta_saves), as far as
\* it is there, once it has tried to write `shas`. Until such a write works, the one from before
\* counts as well. The process tells saves apart by their save_id. The hash is enough here, where
\* nobody else saves anything after a failed save.
OwnShas(shas) == shas \cup (IF own_meta THEN {d_meta_sha} ELSE {})

\* What the memory of process A says from a failed save on. `replaced`: transcript.json holds its
\* history, so what the process says about that is about the file (describe_file). An edit that is
\* pending in memory but not on disk has not got as far as that.
FailWith(replaced) ==
    /\ mem_pending' = (phase \in {"saving_pend_meta", "saving_pend_tr", "saving_pend_sha"})
    /\ facts' = IF replaced THEN [DiskFacts EXCEPT !.sha = mem_tr] ELSE FactsOfFile
    /\ status_saved' = FALSE
    /\ phase' = "save_failed"

SaveFails ==
    /\ lock_holder = "procA"
    /\ phase \in {"saving_good_tr", "saving_pend_tr", "again_tr"}
    /\ \/ \* Before the rename. A late edit is not what the process takes the file for.
          /\ known' = IF late THEN BlankSha ELSE d_tr
          /\ unsaved' = (mem_tr.calls > d_tr.calls)
          /\ FailWith(FALSE)
          /\ UNCHANGED <<d_tr, late, late_copy, foreign>>
       \/ \* After the rename: the file is the process's own.
          /\ ReplaceTranscript
          /\ known' = mem_tr
          /\ unsaved' = FALSE
          /\ FailWith(TRUE)
    /\ UNCHANGED <<lock_holder, d_lg, mem_pt, d_inflight, d_report_all, metaVars, memVars,
                   call_started, call_in_doubt, sideFxVars, procBVars, anchors_dropped,
                   accepted, d_aside, aside_next, saved_result, own_meta>>

FirstMetaFails ==
    \* The blank meta.json of a pending save, before transcript.json is touched.
    /\ lock_holder = "procA"
    /\ phase = "saving_pend_meta"
    /\ \/ UNCHANGED metaVars
       \/ /\ d_meta_sha' = BlankSha
          /\ d_meta_pending' = TRUE
          /\ d_meta_grew' = mem_grew
          /\ d_meta_tried_s1' = FALSE
          /\ d_meta_anchor' = 0
          /\ d_meta_prev_anchor' = mem_prev_anchor
    /\ known' = IF late THEN BlankSha ELSE d_tr
    /\ unsaved' = (mem_tr.calls > d_tr.calls)
    /\ own_meta' = (d_meta_sha' \in OwnShas({BlankSha}))
    /\ FailWith(FALSE)
    /\ UNCHANGED <<lock_holder, d_tr, d_lg, mem_pt, d_inflight, d_report_all, memVars,
                   call_started, call_in_doubt, sideFxVars, procBVars, anchors_dropped,
                   accepted, d_aside, aside_next, late, late_copy, saved_result, foreign>>

LastMetaFails ==
    \* After transcript.json was replaced, and last_good.
    /\ lock_holder = "procA"
    /\ phase \in {"saving_good_meta", "saving_pend_sha", "again_meta"}
    /\ d_meta_sha' \in {d_meta_sha, mem_tr}
    /\ saved_result' = IF call_started /\ d_meta_sha' = mem_tr /\ mem_tr.calls > 0 THEN mem_tr ELSE saved_result
    /\ known' = mem_tr
    /\ unsaved' = FALSE
    /\ own_meta' = (d_meta_sha' \in OwnShas({mem_tr}))
    /\ FailWith(TRUE)
    /\ UNCHANGED <<lock_holder, d_tr, d_lg, mem_pt, d_inflight, d_report_all, d_meta_pending,
                   d_meta_grew, d_meta_tried_s1, d_meta_anchor, d_meta_prev_anchor, memVars,
                   call_started, call_in_doubt, sideFxVars, procBVars, anchors_dropped,
                   accepted, d_aside, aside_next, late, late_copy, foreign>>

PromotionFails ==
    \* The write of last_good. If it took place, last_good holds what the tail had.
    /\ lock_holder = "procA"
    /\ phase = "saving_good_lg"
    /\ \/ UNCHANGED <<d_lg, mem_pt>>
       \/ d_lg' = d_tr /\ mem_pt' = {}
    /\ known' = mem_tr
    /\ unsaved' = FALSE
    /\ FailWith(TRUE)
    /\ UNCHANGED <<lock_holder, d_tr, d_inflight, d_report_all, metaVars, memVars,
                   call_started, call_in_doubt, sideFxVars, procBVars, anchors_dropped,
                   accepted, d_aside, aside_next, late, late_copy, saved_result, foreign, own_meta>>

FinishAfterFailedSave ==
    \* persist_meta: the status, with what fits transcript.json as this process left it. A crash
    \* may follow at once (CrashMidTurn), or the process goes on.
    /\ lock_holder = "procA"
    /\ phase = "save_failed"
    /\ ~status_saved
    /\ d_meta_sha' = facts.sha
    /\ d_meta_pending' = facts.pending
    /\ d_meta_grew' = facts.grew
    /\ d_meta_tried_s1' = facts.tried
    /\ d_meta_anchor' = facts.anchor
    /\ d_meta_prev_anchor' = facts.prev
    /\ saved_result' = IF call_started /\ facts.sha.calls > 0 THEN facts.sha ELSE saved_result
    /\ own_meta' = TRUE
    /\ status_saved' = TRUE
    /\ UNCHANGED <<lock_holder, phase, d_tr, d_lg, mem_pt, d_inflight, d_report_all, memVars,
                   call_started, call_in_doubt, sideFxVars, procBVars, anchors_dropped,
                   accepted, d_aside, aside_next, late, late_copy, foreign,
                   known, unsaved, mem_pending, facts>>

EditAfterFailedSave ==
    \* Any program. It keeps or drops the call, or puts back the history from before the call
    \* was saved. Not if that is last_good: a pending edit always differs from it here.
    /\ lock_holder = "procA"
    /\ phase = "save_failed"
    /\ ~late
    /\ d_tr' \in {T(version, c, d_tr.note) : version \in LateVersions, c \in 0..d_tr.calls}
                   \cup ({[mem_tr EXCEPT !.calls = 0]} \ {d_lg})
    /\ d_tr' # d_tr
    /\ late' = TRUE
    /\ foreign' = TRUE
    \* Whoever removes the call from a file that has it edits ordinary history, as in
    \* EditAfterCrash.
    /\ call_started' = (call_started /\ ~(d_tr.calls > 0 /\ d_tr'.calls = 0))
    /\ UNCHANGED <<lock_holder, phase, d_lg, mem_pt, d_inflight, d_report_all, metaVars, memVars,
                   call_in_doubt, sideFxVars, procBVars, anchors_dropped, accepted, d_aside,
                   aside_next, late_copy, saved_result, failVars>>

LoadAfterFailedSave ==
    \* load_if_edited, which only knows `known` and `unsaved`.
    /\ lock_holder = "procA"
    /\ phase = "save_failed"
    /\ IF d_tr = known
       THEN /\ phase' = IF mem_pending THEN "saving_pend_meta" ELSE "again_tr"
            /\ UNCHANGED memVars
       ELSE /\ mem_tr' = IF unsaved THEN AddCall(d_tr) ELSE d_tr
            /\ mem_grew' \in GrewContext(mem_tr')
            /\ mem_prev_anchor' = IF mem_pending THEN mem_prev_anchor ELSE d_meta_anchor
            /\ phase' = "saving_pend_meta"
    \* No request with the call was accepted, so a rollback has to keep it.
    /\ side_effects_live' = (side_effects_live \/ "call" \in mem_pt)
    /\ late' = FALSE
    /\ late_copy' = BlankSha
    /\ known' = BlankSha
    /\ unsaved' = FALSE
    /\ mem_pending' = FALSE
    /\ status_saved' = FALSE
    /\ UNCHANGED <<lock_holder, d_tr, d_lg, mem_pt, d_inflight, d_report_all, metaVars,
                   call_started, call_in_doubt, s1_restored_side_fx, procBVars,
                   anchors_dropped, accepted, d_aside, aside_next, saved_result, foreign,
                   facts, own_meta>>

\* commit(false) without a pending edit: transcript.json and meta.json, but not last_good. With
\* one, it is the pending save of Branch B.

AgainWriteTranscript ==
    /\ lock_holder = "procA"
    /\ phase = "again_tr"
    /\ ReplaceTranscript
    /\ facts' = NoFacts
    /\ phase' = "again_meta"
    /\ UNCHANGED <<lock_holder, d_lg, mem_pt, d_inflight, d_report_all, metaVars, memVars,
                   call_started, call_in_doubt, sideFxVars, procBVars, anchors_dropped,
                   accepted, d_aside, aside_next, saved_result,
                   known, unsaved, mem_pending, own_meta, status_saved>>

AgainWriteMeta ==
    /\ lock_holder = "procA"
    /\ phase = "again_meta"
    /\ d_meta_sha' = d_tr
    /\ own_meta' = TRUE
    /\ phase' = "again_clear"
    /\ UNCHANGED <<lock_holder, d_tr, d_lg, mem_pt, d_inflight, d_report_all,
                   d_meta_pending, d_meta_grew, d_meta_tried_s1, d_meta_anchor,
                   d_meta_prev_anchor, memVars, call_started, call_in_doubt, sideFxVars,
                   procBVars, anchors_dropped, accepted, d_aside, aside_next, late, late_copy,
                   saved_result, foreign, known, unsaved, mem_pending, facts, status_saved>>

ResumePhases ==
    {"resume_classify", "resume_restore", "resume_fallback_meta", "resume_sha", "resume_merge",
     "resume_commit_meta", "resume_commit_tr", "resume_commit_sha", "resume_clear",
     "resume_finish"}

\* Process A dies while transcript.json holds `file`: its lock and memory are gone.
LoseProcess(file) ==
    /\ lock_holder' = "none"
    /\ phase' = "crashed"
    /\ mem_pt' = {}
    /\ side_effects_live' = FALSE  \* the tail that recorded them is gone
    /\ mem_tr' = file
    /\ mem_grew' = FALSE
    /\ mem_prev_anchor' = 0
    /\ aside_next' = "none"
    /\ late' = FALSE  \* recovery reads whatever is there
    /\ late_copy' = BlankSha
    /\ known' = BlankSha
    /\ unsaved' = FALSE
    /\ mem_pending' = FALSE
    /\ facts' = NoFacts
    /\ own_meta' = TRUE
    /\ status_saved' = FALSE
    /\ foreign' = FALSE
    \* Decided by the crash that ends the turn. It stays until a recovery finishes: a crash
    \* during recovery says nothing new about whether the call ran.
    /\ call_in_doubt' = IF phase \in ResumePhases THEN call_in_doubt
                        ELSE call_started /\ (file.calls = 0 \/ file # d_meta_sha)

CorruptTranscriptBeforeCrash ==
    \* A running command, or anything else after the save, leaves transcript.json unusable.
    /\ lock_holder = "procA"
    /\ phase \in {"bash_running", "ready_api"}
    /\ d_tr' = Corrupt
    /\ LoseProcess(Corrupt)
    /\ UNCHANGED <<d_lg, d_inflight, d_report_all, metaVars, call_started,
                   s1_restored_side_fx, procBVars, anchors_dropped, accepted, d_aside, saved_result>>

\* ---------------------------------------------------------------------------
\* Branch D: Crash during bash, during a model call, or between any two file writes of
\* a turn's save or of recovery. (ApiAccept, RollbackStage1 and RollbackStage2 each fold
\* their save into one step; the verify skill maps the crash states inside those saves.)
\* OS releases the advisory SessionLock automatically on process death.
\* ---------------------------------------------------------------------------

CrashMidTurn ==
    /\ lock_holder = "procA"
    /\ phase \in {"bash_running", "saving_good_tr", "saving_good_lg",
                  "saving_good_meta", "saving_good_clear", "saving_pend_meta",
                  "saving_pend_tr", "saving_pend_sha", "saving_pend_clear",
                  "ready_api"}
                 \cup AsidePhases \cup AgainPhases \cup ResumePhases
    /\ LoseProcess(d_tr)
    /\ UNCHANGED <<d_tr, d_lg, d_inflight, d_report_all, metaVars, call_started,
                   s1_restored_side_fx, procBVars, anchors_dropped, accepted, d_aside, saved_result>>

\* An edit between a crash and the restart: someone, or a job the dead process left behind,
\* replaces transcript.json. The new file keeps or drops the call and the note, or equals
\* last_good or the transcript that meta.json describes, or is unusable, or is in the format of
\* the provider used before a switch.
EditAfterCrash ==
    /\ phase = "crashed"
    /\ d_tr' \in {T("e_crash", c, n) : c \in 0..d_tr.calls, n \in {0, d_tr.note}}
                   \cup {d_lg, Corrupt, Stale} \cup ({d_meta_sha} \ {BlankSha})
    /\ mem_tr' = d_tr'
    /\ d_aside' = (d_aside /\ d_tr' # Stale)  \* a new stale edit has no copy yet
    \* Recovery removes inflight.json only once its save is finished, with the call and the
    \* note. What an edit does to them afterwards is an edit of ordinary history.
    /\ LET settled == ~d_inflight /\ d_tr.calls > 0
       IN /\ call_started' = (call_started /\ ~settled)
          /\ call_in_doubt' = (call_in_doubt /\ ~settled)
    /\ UNCHANGED <<lock_holder, phase, d_lg, mem_pt, d_inflight, d_report_all, metaVars,
                   mem_grew, mem_prev_anchor, sideFxVars, procBVars, anchors_dropped, accepted, aside_next, late, late_copy, saved_result, foreign, failVars>>

\* ---------------------------------------------------------------------------
\* Agent::start: recovery, one action per file write. CrashMidTurn can fire between
\* any two of them, and recovery then starts over from what is on disk.
\*
\* A write that leaves its file as it was has no action: recover_on_start rewrites
\* transcript.json with the content it just read, except after the corrupt fallback.
\* Not modelled: that rewrite also adds snapshots of path images the file did not have yet,
\* so then it does change the file (see the verify skill's bounds).
\* ---------------------------------------------------------------------------

StartResume ==
    \* Take SessionLock. If inflight.json waits on a transcript that meta.json does not
    \* describe, first write the marker inflight.report_all: recover_on_start makes
    \* meta.json match, so a second start could no longer tell that a result in the file
    \* may not be real.
    /\ lock_holder = "none"
    /\ phase = "crashed"
    /\ lock_holder' = "procA"
    /\ d_report_all' = (d_report_all \/ (d_inflight /\ d_tr # d_meta_sha))
    /\ phase' = "resume_classify"
    \* A late edit made the call doubtful, but the file is again what the set-aside or the failed
    \* save left, with the real result.
    /\ call_in_doubt' = (call_in_doubt /\ ~(d_tr = saved_result /\ d_tr.calls > 0))
    /\ UNCHANGED <<d_tr, d_lg, mem_pt, d_inflight, metaVars, memVars, call_started,
                   sideFxVars, procBVars, anchors_dropped, accepted, asideVars>>

ResumeSaveStaleCopy ==
    \* recover_on_start: a file in the old provider's format is as unusable as a corrupt one,
    \* but is saved in a file of its own before last_good replaces it.
    /\ lock_holder = "procA"
    /\ phase = "resume_classify"
    /\ d_tr = Stale
    /\ d_aside' = TRUE
    /\ phase' = "resume_restore"
    /\ UNCHANGED <<lock_holder, d_tr, d_lg, mem_pt, d_inflight, d_report_all, metaVars,
                   memVars, call_started, call_in_doubt, sideFxVars, procBVars,
                   anchors_dropped, accepted, aside_next, late, late_copy, saved_result, foreign, failVars>>

ResumeClassify ==
    \* recover_on_start: pick the branch and make its first write (its second for a stale file).
    /\ lock_holder = "procA"
    /\ \/ phase = "resume_classify" /\ d_tr # Stale
       \/ phase = "resume_restore"
    /\ IF d_tr \in {Corrupt, Stale}
       THEN \* Restore transcript.last_good.json; meta.json follows.
            /\ d_tr' = d_lg
            /\ mem_tr' = d_lg
            /\ phase' = "resume_fallback_meta"
            /\ UNCHANGED metaVars
       ELSE /\ mem_tr' = d_tr
            /\ UNCHANGED d_tr
            /\ IF d_tr = d_meta_sha
               THEN \* meta.json describes transcript.json: keep it. A pending save still
                    \* goes through a blank sha.
                    /\ d_meta_sha' = IF d_meta_pending THEN BlankSha ELSE d_meta_sha
                    /\ phase' = IF d_meta_pending THEN "resume_sha" ELSE "resume_merge"
                    /\ UNCHANGED <<d_meta_pending, d_meta_grew, d_meta_tried_s1,
                                   d_meta_anchor, d_meta_prev_anchor>>
               ELSE IF d_tr = d_lg
               THEN \* A save, Stage 2 or the corrupt fallback wrote last_good's content,
                    \* then crashed before meta.json.
                    /\ d_meta_sha' = d_tr
                    /\ d_meta_pending' = FALSE
                    /\ d_meta_grew' = FALSE
                    /\ d_meta_tried_s1' = FALSE
                    /\ d_meta_prev_anchor' = 0
                    /\ d_meta_anchor' = 0  \* it described another transcript
                    /\ phase' = "resume_merge"
               ELSE \* Unconfirmed transcript distinct from last_good: mark pending.
                    /\ d_meta_sha' = BlankSha
                    /\ d_meta_pending' = TRUE
                    /\ d_meta_grew' \in GrewContext(d_tr)
                    /\ d_meta_tried_s1' = FALSE
                    /\ d_meta_prev_anchor' = IF d_meta_pending THEN d_meta_prev_anchor ELSE d_meta_anchor
                    /\ d_meta_anchor' = 0
                    /\ phase' = "resume_sha"
    /\ anchors_dropped' = (anchors_dropped \/ (d_tr \notin {Corrupt, Stale} /\ d_tr # d_meta_sha /\ d_tr = d_lg))
    /\ UNCHANGED <<lock_holder, d_lg, mem_pt, d_inflight, d_report_all, mem_grew,
                   mem_prev_anchor, call_started, call_in_doubt, sideFxVars,
                   procBVars, accepted, asideVars>>

ResumeWriteMeta ==
    \* recover_on_start's last write: meta.json describes the recovered transcript. The
    \* corrupt fallback also clears the pending rollback state.
    /\ lock_holder = "procA"
    /\ phase \in {"resume_fallback_meta", "resume_sha"}
    /\ d_meta_sha' = d_tr
    /\ IF phase = "resume_fallback_meta"
       THEN /\ d_meta_pending' = FALSE
            /\ d_meta_grew' = FALSE
            /\ d_meta_tried_s1' = FALSE
            /\ d_meta_prev_anchor' = 0
       ELSE UNCHANGED <<d_meta_pending, d_meta_grew, d_meta_tried_s1, d_meta_prev_anchor>>
    \* A pending edit had pruned the anchors, and the fallback does not bring them back.
    /\ anchors_dropped' = (anchors_dropped \/ (phase = "resume_fallback_meta" /\ d_meta_anchor = 0))
    /\ phase' = "resume_merge"
    /\ UNCHANGED <<lock_holder, d_tr, d_lg, mem_pt, d_inflight, d_report_all,
                   d_meta_anchor, memVars, call_started, call_in_doubt, sideFxVars,
                   procBVars, accepted, asideVars>>

ResumeMergeInflight ==
    \* In memory only: append the calls of inflight.json that the transcript lacks, then
    \* the harness note, both also to the tail, pending edit or not. The note is due
    \* for calls that were missing, and for all of them if the marker exists. (The code
    \* also reports on every branch but Consistent; those always have the marker.)
    \* A call that last_good holds is finished (Agent::batch_finished): its turn's save died
    \* after it wrote last_good. It is neither merged nor reported, whatever an edit did.
    /\ lock_holder = "procA"
    /\ phase = "resume_merge"
    /\ LET finished == d_lg.calls > 0
           missing == d_inflight /\ ~finished /\ mem_tr.calls = 0
           report  == d_inflight /\ ~finished /\ (missing \/ d_report_all)
           merged  == IF missing THEN AddCall(mem_tr) ELSE mem_tr
       IN /\ mem_tr' = IF report THEN AddNote(merged) ELSE merged
          /\ mem_pt' = mem_pt \cup (IF missing THEN {"call"} ELSE {})
                              \cup (IF report THEN {"note"} ELSE {})
          \* The merged calls may have run: Stage 1 has to keep a record of them.
          /\ side_effects_live' = report
    /\ phase' = IF ~d_inflight THEN "resume_finish"
                ELSE IF d_meta_pending THEN "resume_commit_meta" ELSE "resume_commit_tr"
    /\ UNCHANGED <<lock_holder, d_tr, d_lg, d_inflight, d_report_all, metaVars,
                   mem_grew, mem_prev_anchor, call_started, call_in_doubt,
                   s1_restored_side_fx, procBVars, anchors_dropped, accepted, asideVars>>

\* The one commit(false) of Agent::start. Pending: meta.json (blank sha), transcript.json,
\* meta.json. Clean: transcript.json, meta.json. Then inflight.json is removed.

ResumeCommitPendingMeta ==
    /\ lock_holder = "procA"
    /\ phase = "resume_commit_meta"
    /\ d_meta_sha' = BlankSha
    /\ phase' = "resume_commit_tr"
    /\ UNCHANGED <<lock_holder, d_tr, d_lg, mem_pt, d_inflight, d_report_all,
                   d_meta_pending, d_meta_grew, d_meta_tried_s1, d_meta_anchor,
                   d_meta_prev_anchor, memVars, call_started, call_in_doubt, sideFxVars,
                   procBVars, anchors_dropped, accepted, asideVars>>

ResumeCommitTranscript ==
    /\ lock_holder = "procA"
    /\ phase = "resume_commit_tr"
    /\ ReplaceTranscript
    /\ phase' = "resume_commit_sha"
    /\ UNCHANGED <<lock_holder, d_lg, mem_pt, d_inflight, d_report_all, metaVars, memVars,
                   call_started, call_in_doubt, sideFxVars, procBVars, anchors_dropped, accepted, d_aside, aside_next, saved_result, failVars>>

ResumeCommitMeta ==
    /\ lock_holder = "procA"
    /\ phase = "resume_commit_sha"
    /\ d_meta_sha' = d_tr
    /\ phase' = "resume_clear"
    /\ UNCHANGED <<lock_holder, d_tr, d_lg, mem_pt, d_inflight, d_report_all,
                   d_meta_pending, d_meta_grew, d_meta_tried_s1, d_meta_anchor,
                   d_meta_prev_anchor, memVars, call_started, call_in_doubt, sideFxVars,
                   procBVars, anchors_dropped, accepted, asideVars>>

ResumeClearInflight ==
    /\ lock_holder = "procA"
    /\ phase = "resume_clear"
    /\ d_inflight' = FALSE
    /\ phase' = "resume_finish"
    /\ UNCHANGED <<lock_holder, d_tr, d_lg, mem_pt, d_report_all, metaVars, memVars,
                   call_started, call_in_doubt, sideFxVars, procBVars, anchors_dropped, accepted, asideVars>>

FinishResume ==
    \* Remove the marker. The session goes on with the pending edit, or is committed.
    /\ lock_holder = "procA"
    /\ phase = "resume_finish"
    /\ d_report_all' = FALSE
    /\ call_started' = FALSE
    /\ call_in_doubt' = FALSE
    /\ phase' = IF d_meta_pending THEN "ready_api"
                ELSE IF d_meta_sha # procB_sha THEN "committed" ELSE "done"
    /\ lock_holder' = IF phase' = "done" THEN "none" ELSE lock_holder
    /\ UNCHANGED <<d_tr, d_lg, mem_pt, d_inflight, metaVars, memVars, sideFxVars,
                   procBVars, anchors_dropped, accepted, asideVars>>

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
    /\ mem_pt' = {}
    /\ side_effects_live' = FALSE
    /\ lock_holder' = "none"
    /\ phase' = "done"
    /\ UNCHANGED <<d_tr, d_inflight, d_report_all, d_meta_sha, mem_tr, mem_grew, mem_prev_anchor,
                   call_started, call_in_doubt, s1_restored_side_fx,
                   procB_sha, procB_false_edit, anchors_dropped, asideVars>>

ApiRejectConfig ==
    /\ lock_holder = "procA"
    /\ phase = "ready_api"
    /\ lock_holder' = "none"
    /\ phase' = "stopped_error"
    /\ UNCHANGED <<d_tr, d_lg, mem_pt, d_inflight, d_report_all, d_meta_sha, d_meta_pending,
                   d_meta_grew, d_meta_tried_s1, d_meta_anchor, d_meta_prev_anchor,
                   mem_tr, mem_grew, mem_prev_anchor, call_started,
                   call_in_doubt, side_effects_live, s1_restored_side_fx,
                   procB_sha, procB_false_edit, anchors_dropped, accepted, asideVars>>

ApiRejectOverflowShrink ==
    /\ lock_holder = "procA"
    /\ phase = "ready_api"
    /\ ~d_meta_grew
    /\ lock_holder' = "none"
    /\ phase' = "stopped_overflow"
    /\ UNCHANGED <<d_tr, d_lg, mem_pt, d_inflight, d_report_all, d_meta_sha, d_meta_pending,
                   d_meta_grew, d_meta_tried_s1, d_meta_anchor, d_meta_prev_anchor,
                   mem_tr, mem_grew, mem_prev_anchor, call_started,
                   call_in_doubt, side_effects_live, s1_restored_side_fx,
                   procB_sha, procB_false_edit, anchors_dropped, accepted, asideVars>>

RollbackStage1 ==
    /\ lock_holder = "procA"
    /\ phase = "ready_api"
    /\ d_meta_pending
    /\ ~d_meta_tried_s1
    /\ mem_pt # {}
    /\ LET kept == IF "call" \in mem_pt THEN AddCall(d_lg) ELSE d_lg
           s1   == EditTo(IF "note" \in mem_pt THEN AddNote(kept) ELSE kept, "s1")
       IN /\ d_tr' = s1
          /\ mem_tr' = s1
          /\ d_meta_sha' = s1
    /\ d_meta_anchor' = d_meta_prev_anchor
    /\ d_meta_tried_s1' = TRUE
    \* Judged by the restored transcript: it holds each tail item on top of last_good.
    /\ s1_restored_side_fx' = (side_effects_live =>
                                 /\ ("call" \in mem_pt => d_tr'.calls > d_lg.calls)
                                 /\ ("note" \in mem_pt => d_tr'.note # d_lg.note))
    /\ phase' = "ready_api"
    /\ UNCHANGED <<lock_holder, d_lg, mem_pt, d_inflight, d_report_all, d_meta_pending,
                   d_meta_grew, d_meta_prev_anchor, mem_grew, mem_prev_anchor,
                   call_started, call_in_doubt, side_effects_live,
                   procB_sha, procB_false_edit, anchors_dropped, accepted, asideVars>>

RollbackStage2 ==
    /\ lock_holder = "procA"
    /\ phase = "ready_api"
    /\ d_meta_pending
    /\ (d_meta_tried_s1 \/ mem_pt = {})
    /\ s1_restored_side_fx' = IF (side_effects_live /\ ~d_meta_tried_s1) THEN FALSE ELSE s1_restored_side_fx
    /\ d_tr' = d_lg
    /\ mem_tr' = d_lg
    /\ d_meta_sha' = d_lg
    /\ d_meta_anchor' = d_meta_prev_anchor
    /\ d_meta_pending' = FALSE
    /\ d_meta_grew' = FALSE
    /\ d_meta_tried_s1' = FALSE
    /\ d_meta_prev_anchor' = 0
    /\ mem_pt' = {}
    /\ side_effects_live' = FALSE
    /\ lock_holder' = "none"
    /\ phase' = "done"
    /\ UNCHANGED <<d_lg, d_inflight, d_report_all, mem_grew, mem_prev_anchor,
                   call_started, call_in_doubt,
                   procB_sha, procB_false_edit, anchors_dropped, accepted, asideVars>>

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
    \/ WriteGoodMeta
    \/ BashFinishWithEditShrink
    \/ BashFinishWithEditGrow
    \/ WritePendingMetaFirst
    \/ WritePendingTranscript
    \/ WritePendingMetaSha
    \/ ClearInflight
    \/ BetweenTurnEdit
    \/ LateEdit
    \/ CopyLateEdit
    \/ StaleEdit
    \/ SaveStaleCopy
    \/ AsideBlankMeta
    \/ AsideWriteTranscript
    \/ AsideWriteMeta
    \/ SaveFails
    \/ FirstMetaFails
    \/ LastMetaFails
    \/ PromotionFails
    \/ FinishAfterFailedSave
    \/ EditAfterFailedSave
    \/ LoadAfterFailedSave
    \/ AgainWriteTranscript
    \/ AgainWriteMeta
    \/ CorruptTranscriptBeforeCrash
    \/ CrashMidTurn
    \/ EditAfterCrash
    \/ StartResume
    \/ ResumeSaveStaleCopy
    \/ ResumeClassify
    \/ ResumeWriteMeta
    \/ ResumeMergeInflight
    \/ ResumeCommitPendingMeta
    \/ ResumeCommitTranscript
    \/ ResumeCommitMeta
    \/ ResumeClearInflight
    \/ FinishResume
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
                  "saving_good_meta", "saving_good_clear", "committed",
                  "saving_pend_meta", "saving_pend_tr", "saving_pend_sha",
                  "saving_pend_clear", "ready_api", "crashed", "done",
                  "stopped_error", "stopped_overflow"}
                 \cup AsidePhases \cup AgainPhases \cup ResumePhases
    /\ d_tr \in Transcripts
    /\ d_lg \in Transcripts
    /\ mem_tr \in Transcripts
    /\ d_meta_sha \in Transcripts \cup {BlankSha}
    /\ mem_pt \subseteq {"call", "note"}
    /\ d_inflight \in BOOLEAN
    /\ d_report_all \in BOOLEAN
    /\ d_aside \in BOOLEAN
    /\ late \in BOOLEAN
    /\ late_copy \in Transcripts \cup {BlankSha}
    /\ saved_result \in Transcripts \cup {BlankSha}
    /\ known \in Transcripts \cup {BlankSha}
    /\ unsaved \in BOOLEAN
    /\ mem_pending \in BOOLEAN
    /\ facts.sha \in Transcripts \cup {BlankSha}
    /\ own_meta \in BOOLEAN
    /\ status_saved \in BOOLEAN
    /\ foreign \in BOOLEAN
    /\ aside_next \in {"none", "saving_good_tr", "idle", "committed", "ready_api"}
    /\ call_started \in BOOLEAN
    /\ call_in_doubt \in BOOLEAN
    /\ anchors_dropped \in BOOLEAN
    /\ d_meta_pending \in BOOLEAN
    /\ d_meta_grew \in BOOLEAN
    /\ d_meta_tried_s1 \in BOOLEAN
    /\ d_meta_anchor \in 0..2
    /\ d_meta_prev_anchor \in 0..2

\* 1. Process A holds SessionLock during every active turn/save phase; never overlapping.
MutualExclusion ==
    /\ (phase \in {"bash_running", "saving_good_tr", "saving_good_lg",
                   "saving_good_meta", "saving_good_clear", "saving_pend_meta",
                   "saving_pend_tr", "saving_pend_sha", "saving_pend_clear",
                   "ready_api"} \cup AsidePhases \cup AgainPhases \cup ResumePhases) =>
         (lock_holder = "procA")
    /\ (phase = "crashed") => (lock_holder = "none")

\* 2. transcript.last_good.json never holds an unaccepted edit or corrupt JSON.
LastGoodAlwaysAccepted ==
    d_lg \in accepted

\* 3. After a crash and restart, the saved transcript has a harness note about every bash
\*    call that started, unless a finished save had already stored that call's result, or
\*    last_good holds it (it is written only once the turn's results are in).
StartedCallsReportedAfterRestart ==
    (phase = "resume_finish" /\ call_in_doubt /\ d_lg.calls = 0) => (d_tr.note # 0)

\* 4. Within one process, mid-turn bash side effects, and the calls and note that this
\*    process's own recovery added, always reach Stage 1 rollback before Stage 2, also when
\*    the edit is made only after a recovery that left none pending, and Stage 1 restores
\*    each of them (a restart drops the in-memory tail by design).
SideEffectsSurviveStage1 ==
    s1_restored_side_fx

\* 5. Reaching done clears pending rollback flags, the tail, inflight.json and its marker.
CleanTerminalState ==
    (phase = "done") => (~d_meta_pending /\ mem_pt = {} /\ ~d_inflight /\ ~d_report_all /\ ~d_meta_tried_s1)

\* 6. Non-history config errors and shrink overflows preserve pending edits.
NonHistoryErrorsPreserveEdit ==
    (phase \in {"stopped_error", "stopped_overflow"}) => (d_meta_pending /\ d_tr # d_lg)

\* 7. Cross-process sync after a committed turn never logs a false manual edit.
SyncNoFalseEdit ==
    ~procB_false_edit

\* 8. Pending edits prune anchors and keep prev_cache_anchors; rollback restores them. They
\*    must be valid for last_good, not the newest: see ValidAnchors.
AnchorsConsistent ==
    /\ (phase = "ready_api" /\ d_meta_pending /\ ~d_meta_tried_s1) =>
         (d_meta_anchor = 0 /\ d_meta_prev_anchor \in ValidAnchors(d_lg))
    /\ (phase = "ready_api" /\ d_meta_tried_s1) =>
         (d_meta_anchor = d_meta_prev_anchor /\ d_meta_anchor \in ValidAnchors(d_lg))

\*    The first snapshot stays while the edit is pending, whatever edits, crashes and
\*    recoveries follow, and Stage 2 restores exactly that one (Stage 1: see above).
AnchorSnapshotKept ==
    [][ /\ d_meta_pending' =>
             d_meta_prev_anchor' = IF d_meta_pending THEN d_meta_prev_anchor ELSE d_meta_anchor
        /\ (phase = "ready_api" /\ d_meta_pending /\ ~d_meta_pending' /\ d_tr' = d_lg) =>
             d_meta_anchor' = d_meta_prev_anchor
      ]_vars

\* 9. A started call never loses its last record on disk: until its turn or its recovery
\*    is finished, it is in inflight.json, in transcript.json or, with its result, in
\*    last_good. In particular, a crash at any point of recovery leaves the next recovery
\*    something to restore it from.
StartedCallsStayOnDisk ==
    call_started => (d_inflight \/ d_tr.calls > 0 \/ d_lg.calls > 0)

\* 10. Once recovery is finished, however many crashes it took, the recovered transcript,
\*     on disk and in memory, holds every started call, except one that last_good holds with
\*     its result: an edit may remove that, as any finished call. For a later rollback, see
\*     SideEffectsSurviveStage1, RecoveryTailHoldsMerge and EditKeepsTail.
RecoveredTranscriptHoldsStartedCalls ==
    (phase = "resume_finish" /\ call_started /\ d_lg.calls = 0) =>
        (d_tr.calls > 0 /\ mem_tr.calls > 0)

\* 11. What recovery adds is also in the tail, whether or not an edit is pending, so Stage 1
\*     restores it.
RecoveryTailHoldsMerge ==
    (phase \in {"resume_commit_meta", "resume_commit_tr"}) =>
        /\ (mem_tr.calls > d_tr.calls => "call" \in mem_pt)
        /\ (mem_tr.note # d_tr.note => "note" \in mem_pt)

\* 12. No transcript ever holds a started call twice.
StartedCallsNeverDuplicated ==
    d_tr.calls <= 1 /\ d_lg.calls <= 1 /\ mem_tr.calls <= 1

\* 13. Recovery never tells the model that a result is lost while last_good holds it.
FinishedCallsNeverReported ==
    (phase = "resume_finish" /\ d_lg.calls > 0) => (mem_tr.note = 0 /\ "note" \notin mem_pt)

\* 14. Neither adopting an edit nor setting a stale one aside removes anything from the tail, and
\*     a call that ran before a stale edit was found joins it in the save that writes the
\*     history back.
EditKeepsTail ==
    [][/\ (\/ phase' \in {"saving_pend_meta"} \cup AsidePhases
           \/ phase \in AsidePhases /\ phase' # "crashed") => mem_pt \subseteq mem_pt'
       /\ (phase = "aside_tr" /\ phase' = "aside_meta" /\ aside_next = "saving_good_tr") => "call" \in mem_pt']_vars

\* 15. The harness never replaces a file that it found in the old provider's format before a copy
\*     of it is on disk. (Whoever made the edit may replace it: EditAfterCrash.)
StaleEditKept ==
    [][(d_tr = Stale /\ d_tr' # Stale /\ phase # "crashed") => d_aside]_vars

\* 16. Setting a stale edit aside puts back the history the process holds, and leaves a pending
\*     edit, its rollback stage and its anchors as they were at every step. While an edit is
\*     pending, meta.json has a blank SHA before transcript.json is written.
SetAsideKeepsHistory ==
    [][/\ (phase \in AsidePhases /\ phase' # "crashed") =>
              UNCHANGED <<d_lg, d_inflight, d_meta_pending, d_meta_grew, d_meta_tried_s1,
                          d_meta_anchor, d_meta_prev_anchor>>
       /\ (phase = "aside_tr" /\ phase' = "aside_meta" /\ d_meta_pending) =>
              d_meta_sha = BlankSha
       /\ (phase = "aside_meta" /\ phase' = aside_next) =>
              d_tr' = mem_tr /\ d_meta_sha' = mem_tr]_vars

\* 17. A save never replaces an edit that it did not load before a copy of exactly that edit is on
\*     disk, and never adopts it: what it writes is the history the process holds. Only whoever
\*     made the edit may replace it by another one. If the save fails, the edit stays, and is
\*     loaded next.
LateEditKept ==
    [][(late /\ phase' # "crashed") =>
          \/ late' /\ d_tr' = d_tr
          \/ late' /\ d_tr'.base \in LateVersions /\ UNCHANGED <<phase, late_copy>>
          \/ ~late' /\ late_copy = d_tr /\ d_tr' = mem_tr
          \/ ~late' /\ phase = "save_failed" /\ d_tr' = d_tr /\ mem_tr'.base = d_tr.base]_vars

\* 18. After a save that failed, the process takes the file for an edit exactly if someone else
\*     changed it, also if that put an older version back. Its history is then the edit, with the
\*     call added only if the file never held that. What it wrote itself, it just saves again.
FailedSaveIsNoEdit ==
    [][(phase = "save_failed" /\ phase' \notin {"save_failed", "crashed"}) =>
          IF late
          THEN /\ mem_tr' = IF call_started /\ d_tr.calls = 0 THEN AddCall(d_tr) ELSE d_tr
               /\ phase' = "saving_pend_meta"
          ELSE /\ UNCHANGED memVars
               /\ phase' = IF mem_pending THEN "saving_pend_meta" ELSE "again_tr"]_vars

\* 19. Once the process has saved its status after a failed save, the next start finds what
\*     transcript.json holds described in meta.json, unless someone else changed the file. So it
\*     does not take a file of the process for an edit.
StatusFitsFile ==
    (phase = "save_failed" /\ status_saved /\ ~foreign) => (d_meta_sha = d_tr)

\* 20. Whatever fails, meta.json never describes an edit that no request was accepted with as
\*     anything but pending: a rejection could not be rolled back.
UnacceptedEditStaysPending ==
    (d_meta_sha = d_tr /\ d_tr.base \in Edits \cup LateVersions /\ d_tr # d_lg) => d_meta_pending

\* 21. Session::sync takes the files for a turn of another process if they fit together and this
\*     process did not leave meta.json like that. Nobody else can save one while it holds the
\*     lock, and loading the files then loses what it could not save.
OwnSaveIsNoTurn ==
    ~(phase = "save_failed" /\ d_meta_sha = d_tr /\ ~own_meta)

=============================================================================
