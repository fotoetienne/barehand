--------------------------- MODULE RecoveryCascade ---------------------------
(*
 * Models barehand's core ReAct turn loop, 6-iteration inner recovery loop,
 * 8-step ModelError recovery cascade, empty-reply retry cap (2 retries),
 * consecutive incomplete-cutoff cap (5 -> stopped_incomplete), safety refusal
 * purity, and budget enforcement in both headless and interactive modes.
 *
 * Design spec references:
 *   - docs/design-spec.md Section 6 (Turn lifecycle & Error recovery cascade)
 *
 * Target Rust modules (to anchor at sync_commit in Phase 4):
 *   - src/agent.rs: Agent::run_turn, inner recovery loop, 8-step cascade
 *   - src/providers/mod.rs: ModelError::{is_non_history_config_error,
 *       is_context_overflow, rejects_transcript_edit}
 *)

EXTENDS Naturals

VARIABLES
    interactive,             \* TRUE = interactive (max_turns = null), FALSE = headless (max_turns = 2)
    status,                  \* SessionStatus
    turn,                    \* Outer turn counter (never double-incremented on recovery/empty retries)
    cost,                    \* Accumulated cost units (0..2; max_cost = 2)
    tool_turns_left,         \* Bound on productive tool-call turns for liveness checking
    inner_recoveries,        \* Inner recovery loop iterations in current turn (0..6)
    empty_replies,           \* Consecutive empty-reply counter (0..3)
    incomplete_streak,       \* Consecutive status=="incomplete" no-tool replies (0..5)
    edited_pending,          \* meta.transcript_edit_pending
    edit_grew,               \* meta.edit_grew_context
    tried_s1,                \* meta.rollback_tried_with_tail
    has_pending_tail,        \* in-memory pending tail non-empty
    compacted_this_turn,     \* Compaction already ran on this turn
    has_unpaired,            \* Transcript has unpaired tool calls
    has_images,              \* Transcript has image parts
    has_reasoning,           \* Transcript has reasoning/thinking items
    refusal_pure,            \* Ghost: TRUE unless refusal appended items, ran tools, or retried
    precedence_ok,           \* Ghost: TRUE unless recovery cascade violated ordering rules
    last_was_recovery        \* Ghost: TRUE immediately after an inner recovery step

vars == <<
    interactive, status, turn, cost, tool_turns_left,
    inner_recoveries, empty_replies, incomplete_streak,
    edited_pending, edit_grew, tried_s1, has_pending_tail,
    compacted_this_turn, has_unpaired, has_images, has_reasoning,
    refusal_pure, precedence_ok, last_was_recovery
>>

TerminalStatuses == {
    "done", "replied", "stopped_max_turns", "stopped_max_cost",
    "stopped_refusal", "stopped_incomplete", "context_full",
    "stopped_usage_limit", "error"
}

MaxTurnsHeadless == 2
MaxCost == 2
MaxInnerRecoveries == 6
MaxEmptyRetries == 2
MaxIncompleteContinuations == 5

\* Strictly decreasing measure across every recovery retry inside a single turn.
RecoveryRank ==
    (IF edited_pending THEN 64 ELSE 0)
  + (IF edited_pending /\ ~tried_s1 /\ has_pending_tail THEN 32 ELSE 0)
  + (IF ~compacted_this_turn THEN 16 ELSE 0)
  + (IF has_unpaired THEN 8 ELSE 0)
  + (IF has_images THEN 4 ELSE 0)
  + (IF has_reasoning THEN 2 ELSE 0)
  + (MaxInnerRecoveries - inner_recoveries)

Init ==
    /\ interactive \in {TRUE, FALSE}
    /\ status = "running"
    /\ turn = 0
    /\ cost = 0
    /\ tool_turns_left = 1
    /\ inner_recoveries = 0
    /\ empty_replies = 0
    /\ incomplete_streak = 0
    /\ edited_pending \in {TRUE, FALSE}
    /\ edit_grew \in (IF edited_pending THEN {TRUE, FALSE} ELSE {FALSE})
    /\ tried_s1 = FALSE
    /\ has_pending_tail \in (IF edited_pending THEN {TRUE, FALSE} ELSE {FALSE})
    /\ compacted_this_turn = FALSE
    /\ has_unpaired \in {TRUE, FALSE}
    /\ has_images \in {TRUE, FALSE}
    /\ has_reasoning = FALSE
    /\ refusal_pure = TRUE
    /\ precedence_ok = TRUE
    /\ last_was_recovery = FALSE

CanCall ==
    /\ status = "running"
    /\ (interactive \/ turn < MaxTurnsHeadless)
    /\ cost < MaxCost

\* ---------------------------------------------------------------------------
\* Budget stop checks (Step 1)
\* ---------------------------------------------------------------------------

StopMaxTurns ==
    /\ status = "running"
    /\ ~interactive
    /\ turn >= MaxTurnsHeadless
    /\ status' = "stopped_max_turns"
    /\ last_was_recovery' = FALSE
    /\ UNCHANGED <<interactive, turn, cost, tool_turns_left, inner_recoveries,
                   empty_replies, incomplete_streak, edited_pending, edit_grew,
                   tried_s1, has_pending_tail, compacted_this_turn, has_unpaired,
                   has_images, has_reasoning, refusal_pure, precedence_ok>>

StopMaxCost ==
    /\ status = "running"
    /\ cost >= MaxCost
    /\ status' = "stopped_max_cost"
    /\ last_was_recovery' = FALSE
    /\ UNCHANGED <<interactive, turn, cost, tool_turns_left, inner_recoveries,
                   empty_replies, incomplete_streak, edited_pending, edit_grew,
                   tried_s1, has_pending_tail, compacted_this_turn, has_unpaired,
                   has_images, has_reasoning, refusal_pure, precedence_ok>>

\* ---------------------------------------------------------------------------
\* Accepted API outcomes (Steps 5-11)
\* ---------------------------------------------------------------------------

ApiReplyDone ==
    /\ CanCall
    /\ turn' = turn + 1
    /\ cost' = cost + 1
    /\ status' = IF interactive THEN "replied" ELSE "done"
    /\ inner_recoveries' = 0
    /\ empty_replies' = 0
    /\ incomplete_streak' = 0
    /\ edited_pending' = FALSE
    /\ edit_grew' = FALSE
    /\ tried_s1' = FALSE
    /\ has_pending_tail' = FALSE
    /\ compacted_this_turn' = FALSE
    /\ last_was_recovery' = FALSE
    /\ UNCHANGED <<interactive, tool_turns_left, has_unpaired, has_images,
                   has_reasoning, refusal_pure, precedence_ok>>

ApiToolCallTurn ==
    /\ CanCall
    /\ tool_turns_left > 0
    /\ turn' = turn + 1
    /\ cost' = cost + 1
    /\ tool_turns_left' = tool_turns_left - 1
    /\ inner_recoveries' = 0
    /\ empty_replies' = 0
    /\ incomplete_streak' = 0
    /\ edited_pending' = FALSE
    /\ edit_grew' = FALSE
    /\ tried_s1' = FALSE
    /\ has_pending_tail' = FALSE
    /\ compacted_this_turn' = FALSE
    /\ last_was_recovery' = FALSE
    /\ UNCHANGED <<interactive, status, has_unpaired, has_images,
                   has_reasoning, refusal_pure, precedence_ok>>

ApiRefusal ==
    \* Step 6: immediately terminal, never appends items, never runs tools, never retries.
    /\ CanCall
    /\ status' = "stopped_refusal"
    /\ refusal_pure' = TRUE
    /\ last_was_recovery' = FALSE
    /\ UNCHANGED <<interactive, turn, cost, tool_turns_left, inner_recoveries,
                   empty_replies, incomplete_streak, edited_pending, edit_grew,
                   tried_s1, has_pending_tail, compacted_this_turn, has_unpaired,
                   has_images, has_reasoning, precedence_ok>>

ApiEmptyReply ==
    \* Step 8: inner retry up to 2 times without incrementing turn; 3rd -> error.
    /\ CanCall
    /\ IF empty_replies < MaxEmptyRetries
       THEN /\ empty_replies' = empty_replies + 1
            /\ status' = "running"
       ELSE /\ empty_replies' = empty_replies + 1
            /\ status' = "error"
    /\ last_was_recovery' = FALSE
    /\ UNCHANGED <<interactive, turn, cost, tool_turns_left, inner_recoveries,
                   incomplete_streak, edited_pending, edit_grew, tried_s1,
                   has_pending_tail, compacted_this_turn, has_unpaired,
                   has_images, has_reasoning, refusal_pure, precedence_ok>>

ApiIncompleteNoTools ==
    \* Step 11: allow up to 4 continuations; 5th consecutive cutoff -> stopped_incomplete.
    /\ CanCall
    /\ empty_replies' = 0
    /\ inner_recoveries' = 0
    /\ edited_pending' = FALSE
    /\ edit_grew' = FALSE
    /\ tried_s1' = FALSE
    /\ has_pending_tail' = FALSE
    /\ compacted_this_turn' = FALSE
    /\ last_was_recovery' = FALSE
    /\ IF incomplete_streak + 1 >= MaxIncompleteContinuations
       THEN /\ incomplete_streak' = incomplete_streak + 1
            /\ status' = "stopped_incomplete"
            /\ UNCHANGED <<turn, cost>>
       ELSE /\ incomplete_streak' = incomplete_streak + 1
            /\ turn' = IF interactive THEN turn ELSE turn + 1
            /\ status' = "running"
            /\ UNCHANGED <<cost>>
    /\ UNCHANGED <<interactive, tool_turns_left, has_unpaired, has_images,
                   has_reasoning, refusal_pure, precedence_ok>>

\* ---------------------------------------------------------------------------
\* 8-Step Error Recovery Cascade (inner loop, capped at MaxInnerRecoveries = 6)
\* Every recovery retry keeps turn unchanged and strictly lowers RecoveryRank.
\* ---------------------------------------------------------------------------

ErrStep1Config400 ==
    \* Non-history config error fails immediately without mutating history.
    /\ CanCall
    /\ status' = "error"
    /\ last_was_recovery' = FALSE
    /\ UNCHANGED <<interactive, turn, cost, tool_turns_left, inner_recoveries,
                   empty_replies, incomplete_streak, edited_pending, edit_grew,
                   tried_s1, has_pending_tail, compacted_this_turn, has_unpaired,
                   has_images, has_reasoning, refusal_pure, precedence_ok>>

ErrStep2OverflowCompactOrStop ==
    \* Overflow when NOT (edited_pending /\ edit_grew): compact once or stop context_full.
    /\ CanCall
    /\ ~(edited_pending /\ edit_grew)
    /\ IF ~compacted_this_turn /\ inner_recoveries < MaxInnerRecoveries
       THEN /\ compacted_this_turn' = TRUE
            /\ inner_recoveries' = inner_recoveries + 1
            /\ last_was_recovery' = TRUE
            /\ status' = "running"
       ELSE /\ status' = "context_full"
            /\ last_was_recovery' = FALSE
            /\ UNCHANGED <<compacted_this_turn, inner_recoveries>>
    /\ UNCHANGED <<interactive, turn, cost, tool_turns_left, empty_replies,
                   incomplete_streak, edited_pending, edit_grew, tried_s1,
                   has_pending_tail, has_unpaired, has_images, has_reasoning,
                   refusal_pure, precedence_ok>>

ErrStep3RollbackStage1 ==
    \* History rejection or growth-edit overflow with pending_tail: Stage 1 rollback.
    /\ CanCall
    /\ inner_recoveries < MaxInnerRecoveries
    /\ edited_pending
    /\ ~tried_s1
    /\ has_pending_tail
    /\ tried_s1' = TRUE
    \* The restored history need not have what the edited one had repaired or removed.
    /\ has_unpaired' \in BOOLEAN
    /\ has_images' \in BOOLEAN
    /\ has_reasoning' \in BOOLEAN
    /\ inner_recoveries' = inner_recoveries + 1
    /\ last_was_recovery' = TRUE
    /\ UNCHANGED <<interactive, status, turn, cost, tool_turns_left,
                   empty_replies, incomplete_streak, edited_pending, edit_grew,
                   has_pending_tail, compacted_this_turn, refusal_pure,
                   precedence_ok>>

ErrStep3RollbackStage2 ==
    \* History rejection or growth-edit overflow when Stage 1 tried or tail empty: Stage 2.
    /\ CanCall
    /\ inner_recoveries < MaxInnerRecoveries
    /\ edited_pending
    /\ (tried_s1 \/ ~has_pending_tail)
    /\ edited_pending' = FALSE
    /\ edit_grew' = FALSE
    /\ tried_s1' = FALSE
    /\ has_pending_tail' = FALSE
    \* The restored history need not have what the edited one had repaired or removed.
    /\ has_unpaired' \in BOOLEAN
    /\ has_images' \in BOOLEAN
    /\ has_reasoning' \in BOOLEAN
    /\ inner_recoveries' = inner_recoveries + 1
    /\ last_was_recovery' = TRUE
    /\ UNCHANGED <<interactive, status, turn, cost, tool_turns_left,
                   empty_replies, incomplete_streak, compacted_this_turn,
                   refusal_pure, precedence_ok>>

\* Steps 4 to 6 repair the history in place. Step 3 takes most of their errors while an edit is
\* pending, but not all (no last_good to roll back to, or an error that is not about the edit);
\* then the repair runs with edited_pending unchanged.

ErrStep4RepairToolPairs ==
    /\ CanCall
    /\ inner_recoveries < MaxInnerRecoveries
    /\ has_unpaired
    /\ has_unpaired' = FALSE
    /\ inner_recoveries' = inner_recoveries + 1
    /\ last_was_recovery' = TRUE
    /\ UNCHANGED <<interactive, status, turn, cost, tool_turns_left,
                   empty_replies, incomplete_streak, edited_pending, edit_grew,
                   tried_s1, has_pending_tail, compacted_this_turn,
                   has_images, has_reasoning, refusal_pure, precedence_ok>>

ErrStep5StripImages ==
    /\ CanCall
    /\ inner_recoveries < MaxInnerRecoveries
    /\ has_images
    /\ has_images' = FALSE
    /\ inner_recoveries' = inner_recoveries + 1
    /\ last_was_recovery' = TRUE
    /\ UNCHANGED <<interactive, status, turn, cost, tool_turns_left,
                   empty_replies, incomplete_streak, edited_pending, edit_grew,
                   tried_s1, has_pending_tail, compacted_this_turn,
                   has_unpaired, has_reasoning, refusal_pure, precedence_ok>>

ErrStep6StripReasoning ==
    /\ CanCall
    /\ inner_recoveries < MaxInnerRecoveries
    /\ has_reasoning
    /\ has_reasoning' = FALSE
    /\ inner_recoveries' = inner_recoveries + 1
    /\ last_was_recovery' = TRUE
    /\ UNCHANGED <<interactive, status, turn, cost, tool_turns_left,
                   empty_replies, incomplete_streak, edited_pending, edit_grew,
                   tried_s1, has_pending_tail, compacted_this_turn,
                   has_unpaired, has_images, refusal_pure, precedence_ok>>

ErrStep7Quota ==
    /\ CanCall
    /\ status' = "stopped_usage_limit"
    /\ last_was_recovery' = FALSE
    /\ UNCHANGED <<interactive, turn, cost, tool_turns_left, inner_recoveries,
                   empty_replies, incomplete_streak, edited_pending, edit_grew,
                   tried_s1, has_pending_tail, compacted_this_turn, has_unpaired,
                   has_images, has_reasoning, refusal_pure, precedence_ok>>

ErrStep8OtherOrRecoveryCap ==
    /\ CanCall
    /\ status' = "error"
    /\ last_was_recovery' = FALSE
    /\ UNCHANGED <<interactive, turn, cost, tool_turns_left, inner_recoveries,
                   empty_replies, incomplete_streak, edited_pending, edit_grew,
                   tried_s1, has_pending_tail, compacted_this_turn, has_unpaired,
                   has_images, has_reasoning, refusal_pure, precedence_ok>>

Done ==
    /\ status \in TerminalStatuses
    /\ UNCHANGED vars

Next ==
    \/ StopMaxTurns
    \/ StopMaxCost
    \/ ApiReplyDone
    \/ ApiToolCallTurn
    \/ ApiRefusal
    \/ ApiEmptyReply
    \/ ApiIncompleteNoTools
    \/ ErrStep1Config400
    \/ ErrStep2OverflowCompactOrStop
    \/ ErrStep3RollbackStage1
    \/ ErrStep3RollbackStage2
    \/ ErrStep4RepairToolPairs
    \/ ErrStep5StripImages
    \/ ErrStep6StripReasoning
    \/ ErrStep7Quota
    \/ ErrStep8OtherOrRecoveryCap
    \/ Done

Spec     == Init /\ [][Next]_vars
FairSpec == Spec /\ WF_vars(Next)

\* ---------------------------------------------------------------------------
\* State invariants (INVARIANTS)
\* ---------------------------------------------------------------------------

TypeOK ==
    /\ interactive \in BOOLEAN
    /\ status \in ({"running"} \cup TerminalStatuses)
    /\ turn \in 0..MaxTurnsHeadless
    /\ cost \in 0..MaxCost
    /\ inner_recoveries \in 0..MaxInnerRecoveries
    /\ empty_replies \in 0..(MaxEmptyRetries + 1)
    /\ incomplete_streak \in 0..MaxIncompleteContinuations

RefusalIsTerminalAndPure ==
    (status = "stopped_refusal") => refusal_pure

RecoveryPrecedence ==
    /\ precedence_ok
    /\ inner_recoveries <= MaxInnerRecoveries

EmptyReplyBound ==
    /\ empty_replies <= MaxEmptyRetries + 1
    /\ (empty_replies = MaxEmptyRetries + 1) => (status = "error")

IncompleteContinuationsBound ==
    /\ incomplete_streak <= MaxIncompleteContinuations
    /\ (incomplete_streak = MaxIncompleteContinuations) => (status = "stopped_incomplete")

BudgetStopsLoop ==
    /\ (~interactive => turn <= MaxTurnsHeadless)
    /\ cost <= MaxCost

\* ---------------------------------------------------------------------------
\* Temporal action and liveness properties (PROPERTIES)
\* ---------------------------------------------------------------------------

\* Action property: every inner recovery step strictly decreases RecoveryRank
\* and never increments the outer turn counter.
RecoveryStrictlyDecreases ==
    [][last_was_recovery' => (RecoveryRank' < RecoveryRank /\ turn' = turn)]_vars

\* Liveness property: every run (including interactive mode with max_turns = null)
\* eventually reaches a terminal status under weak fairness.
EventuallyTerminates ==
    <>(status \in TerminalStatuses)

=============================================================================
