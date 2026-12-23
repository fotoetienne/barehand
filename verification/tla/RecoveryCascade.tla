--------------------------- MODULE RecoveryCascade ---------------------------
(*
 * Models barehand's core ReAct turn loop, 6-iteration inner recovery loop,
 * 8-step ModelError recovery cascade, empty-reply retry cap (2 retries),
 * consecutive incomplete-cutoff cap (5 -> stopped_incomplete), safety refusal
 * purity, opt-in compaction, and budget enforcement in both headless and interactive modes.
 *
 * Design spec references:
 *   - docs/design-spec.md Section 6 (Turn lifecycle & Error recovery cascade)
 *
 * Target Rust modules (to anchor at sync_commit in Phase 4):
 *   - src/agent.rs: Agent::run_turn, inner recovery loop, 8-step cascade
 *   - src/providers/mod.rs: ModelError::{is_non_history_config_error,
 *       is_context_overflow, rejects_transcript_edit}
 *   - src/extensions/compaction.rs: Agent::compact_context (a compaction is a phase of its own
 *       here, between BeginThresholdCompaction or ErrStep2OverflowCompactOrStop and one of the
 *       EndCompaction* actions; /compact between turns is a pending edit in Init)
 *)

EXTENDS Naturals

VARIABLES
    interactive,             \* TRUE = interactive (max_turns = null), FALSE = headless (max_turns = 2)
    status,                  \* SessionStatus
    turn,                    \* Outer turn counter (never double-incremented on recovery/empty retries)
    cost,                    \* Cost units spent by the chain of sessions this one continues
                             \* (Meta::chain_cost_usd), not by this session alone (0..2; max_cost = 2)
    tool_turns_left,         \* Bound on productive tool-call turns for liveness checking
    inner_recoveries,        \* Inner recovery loop iterations in current turn (0..6)
    empty_replies,           \* Consecutive empty-reply counter (0..3)
    incomplete_streak,       \* Consecutive status=="incomplete" no-tool replies (0..5)
    edited_pending,          \* meta.transcript_edit_pending
    edit_grew,               \* meta.edit_grew_context
    tried_s1,                \* meta.rollback_tried_with_tail
    has_pending_tail,        \* in-memory pending tail non-empty
    unreadable,              \* transcript.json still holds an edit found to be unusable
                             \* (Agent::holding_unreadable_edit)
    edit_unsent,             \* The edit was adopted after the rejected request went out
    err_bound,               \* The request failed because thinking lost its prefix ("bound to a
                             \* different conversation"), and no step has handled that yet
    compaction_on,           \* compaction.enabled
    compacting,              \* "no", or what started the summary request that is running
    compacted_this_turn,     \* Compaction already ran on this turn
    before,                  \* What a rejection of the compacted history brings back, in memory only:
                             \* "none" (nothing was compacted), "clean", or an edit that was pending
                             \* before it, "edit" or "edit_tried" (with the Stage 1 marker)
    has_unpaired,            \* Transcript has unpaired tool calls
    has_images,              \* Transcript has image parts
    has_reasoning,           \* Transcript has reasoning/thinking items
    refusal_pure,            \* Ghost: TRUE unless refusal appended items, ran tools, or retried
    precedence_ok,           \* Ghost: TRUE unless recovery cascade violated ordering rules
    last_was_recovery        \* Ghost: TRUE immediately after an inner recovery step

vars == <<
    interactive, status, turn, cost, tool_turns_left,
    inner_recoveries, empty_replies, incomplete_streak,
    edited_pending, edit_grew, tried_s1, has_pending_tail, unreadable, edit_unsent, err_bound,
    compaction_on, compacting, compacted_this_turn, before, has_unpaired, has_images,
    has_reasoning, refusal_pure, precedence_ok, last_was_recovery
>>

\* Only the compaction actions change what is running.
compaction == <<compaction_on, compacting>>

TerminalStatuses == {
    "done", "replied", "stopped_max_turns", "stopped_max_cost",
    "stopped_refusal", "stopped_incomplete", "context_full",
    "stopped_usage_limit", "error", "interrupted"
}

MaxTurnsHeadless == 2
MaxCost == 2
MaxInnerRecoveries == 6
MaxEmptyRetries == 2
MaxIncompleteContinuations == 5

\* Strictly decreasing measure across every recovery retry inside a single turn. Only an edit
\* adopted in flight can raise it, which is why the retries also need a budget. The Stage 1 term
\* does not depend on has_pending_tail: the note of any retry can fill an empty tail.
\* Compaction outweighs the edit, since a compacted history is an edit that is still to be accepted,
\* and so does undoing it, which can bring back an edit from before.
RecoveryRank ==
    (IF edit_unsent THEN 512 ELSE 0)
  + (IF ~compacted_this_turn THEN 256 ELSE 0)
  + (IF before # "none" THEN 128 ELSE 0)
  + (IF edited_pending THEN 64 ELSE 0)
  + (IF edited_pending /\ ~tried_s1 THEN 32 ELSE 0)
  + (IF has_unpaired THEN 8 ELSE 0)
  + (IF has_images THEN 4 ELSE 0)
  + (IF has_reasoning THEN 2 ELSE 0)

Init ==
    /\ interactive \in {TRUE, FALSE}
    /\ status = "running"
    /\ turn = 0
    /\ cost \in 0..MaxCost  \* spent before this turn, by this session or earlier ones of its chain
    /\ tool_turns_left = 1
    /\ inner_recoveries = 0
    /\ empty_replies = 0
    /\ incomplete_streak = 0
    /\ edited_pending \in {TRUE, FALSE}
    /\ edit_grew \in (IF edited_pending THEN {TRUE, FALSE} ELSE {FALSE})
    /\ tried_s1 = FALSE
    /\ has_pending_tail \in (IF edited_pending THEN {TRUE, FALSE} ELSE {FALSE})
    /\ unreadable \in BOOLEAN
    /\ edit_unsent = FALSE
    /\ compaction_on \in BOOLEAN
    /\ compacting = "no"
    /\ compacted_this_turn = FALSE
    /\ before \in (IF edited_pending THEN {"none", "clean", "edit", "edit_tried"} ELSE {"none"})
    /\ has_unpaired \in {TRUE, FALSE}
    /\ has_images \in {TRUE, FALSE}
    /\ has_reasoning = FALSE
    /\ refusal_pure = TRUE
    /\ precedence_ok = TRUE
    /\ last_was_recovery = FALSE
    /\ err_bound = FALSE

CanCall ==
    /\ status = "running"
    /\ compacting = "no"
    /\ (interactive \/ turn < MaxTurnsHeadless)
    /\ cost < MaxCost

\* A request whose edits, if any, were all in it.
CanReply == CanCall /\ ~edit_unsent /\ ~err_bound

\* Agent::confirm_accepted: an accepted request settles the edit in it. While transcript.json holds
\* an unusable edit, that is skipped, since it would replace the file. An earlier pending edit then
\* stays pending, and a later rejection can still roll it back.
SettleEdit ==
    IF unreadable
    THEN UNCHANGED <<edited_pending, edit_grew, tried_s1, before>>
    ELSE edited_pending' = FALSE /\ edit_grew' = FALSE /\ tried_s1' = FALSE /\ before' = "none"

\* The look at transcript.json after a reply or a failed request may find an unusable edit.
MayFindUnreadable == unreadable' \in {unreadable, TRUE}

RepairUnreadable ==
    \* Someone repairs or replaces the file. (If it is an edit, see AdoptEditInFlight.)
    /\ status = "running"
    /\ compacting = "no"
    /\ unreadable
    /\ unreadable' = FALSE
    /\ last_was_recovery' = FALSE
    /\ UNCHANGED <<compaction, before,
                   interactive, status, turn, cost, tool_turns_left, inner_recoveries,
                   empty_replies, incomplete_streak, edited_pending, edit_grew,
                   tried_s1, has_pending_tail, edit_unsent, err_bound, compacted_this_turn,
                   has_unpaired, has_images, has_reasoning, refusal_pure, precedence_ok>>

\* ---------------------------------------------------------------------------
\* Budget stop checks (Step 1)
\* ---------------------------------------------------------------------------

StopMaxTurns ==
    /\ status = "running"
    /\ compacting = "no"
    /\ edit_unsent' = FALSE
    /\ err_bound' = FALSE
    /\ ~interactive
    /\ turn >= MaxTurnsHeadless
    /\ status' = "stopped_max_turns"
    /\ last_was_recovery' = FALSE
    /\ UNCHANGED <<compaction, before,
                   interactive, turn, cost, tool_turns_left, inner_recoveries,
                   empty_replies, incomplete_streak, edited_pending, edit_grew,
                   tried_s1, has_pending_tail, compacted_this_turn, has_unpaired,
                   has_images, has_reasoning, refusal_pure, precedence_ok, unreadable>>

StopMaxCost ==
    /\ status = "running"
    /\ compacting = "no"
    /\ edit_unsent' = FALSE
    /\ err_bound' = FALSE
    /\ cost >= MaxCost
    /\ status' = "stopped_max_cost"
    /\ last_was_recovery' = FALSE
    /\ UNCHANGED <<compaction, before,
                   interactive, turn, cost, tool_turns_left, inner_recoveries,
                   empty_replies, incomplete_streak, edited_pending, edit_grew,
                   tried_s1, has_pending_tail, compacted_this_turn, has_unpaired,
                   has_images, has_reasoning, refusal_pure, precedence_ok, unreadable>>

\* ---------------------------------------------------------------------------
\* Accepted API outcomes (Steps 5-11)
\* ---------------------------------------------------------------------------

ApiReplyDone ==
    /\ CanReply
    /\ edit_unsent' = FALSE
    /\ err_bound' = FALSE
    /\ turn' = turn + 1
    /\ cost' = cost + 1
    /\ status' = IF interactive THEN "replied" ELSE "done"
    /\ inner_recoveries' = 0
    /\ empty_replies' = 0
    /\ incomplete_streak' = 0
    /\ SettleEdit
    /\ has_pending_tail' = (unreadable /\ has_pending_tail)
    /\ compacted_this_turn' = FALSE
    /\ last_was_recovery' = FALSE
    /\ UNCHANGED <<compaction, interactive, tool_turns_left, has_unpaired, has_images,
                   has_reasoning, refusal_pure, precedence_ok, unreadable>>

ApiToolCallTurn ==
    /\ CanReply
    /\ edit_unsent' = FALSE
    /\ err_bound' = FALSE
    /\ tool_turns_left > 0
    /\ turn' = turn + 1
    /\ cost' = cost + 1
    \* While the history cannot be saved, no command runs: the turn ends here.
    /\ IF unreadable
       THEN status' = "error" /\ UNCHANGED tool_turns_left
       ELSE status' = status /\ tool_turns_left' = tool_turns_left - 1
    /\ inner_recoveries' = 0
    /\ empty_replies' = 0
    /\ incomplete_streak' = 0
    /\ SettleEdit
    /\ has_pending_tail' = (unreadable /\ has_pending_tail)
    /\ MayFindUnreadable
    /\ compacted_this_turn' = FALSE
    /\ last_was_recovery' = FALSE
    /\ UNCHANGED <<compaction, interactive, has_unpaired, has_images,
                   has_reasoning, refusal_pure, precedence_ok>>

ApiRefusal ==
    \* Step 6: immediately terminal, never appends items, never runs tools, never retries.
    /\ CanReply
    /\ edit_unsent' = FALSE
    /\ err_bound' = FALSE
    /\ status' = "stopped_refusal"
    /\ refusal_pure' = TRUE
    /\ SettleEdit
    /\ has_pending_tail' = (unreadable /\ has_pending_tail)
    /\ cost' \in {cost, cost + 1}
    /\ last_was_recovery' = FALSE
    /\ UNCHANGED <<compaction, interactive, turn, tool_turns_left, inner_recoveries,
                   empty_replies, incomplete_streak, compacted_this_turn, has_unpaired,
                   has_images, has_reasoning, precedence_ok, unreadable>>

ApiEmptyReply ==
    \* Step 8: inner retry up to 2 times without incrementing turn; 3rd -> error.
    \* The reply is billed, and the cost cap is checked first. (cost may stay: it is a coarse
    \* count, and one reply need not raise it.)
    /\ CanReply
    /\ edit_unsent' = FALSE
    /\ err_bound' = FALSE
    /\ empty_replies' = empty_replies + 1
    /\ SettleEdit
    /\ has_pending_tail' = (unreadable /\ has_pending_tail)
    /\ MayFindUnreadable
    /\ cost' \in {cost, cost + 1}
    /\ status' = IF cost' >= MaxCost THEN "stopped_max_cost"
                  ELSE IF empty_replies < MaxEmptyRetries THEN "running"
                  ELSE "error"
    /\ last_was_recovery' = FALSE
    /\ UNCHANGED <<compaction, interactive, turn, tool_turns_left, inner_recoveries,
                   incomplete_streak, compacted_this_turn, has_unpaired,
                   has_images, has_reasoning, refusal_pure, precedence_ok>>

ApiIncompleteNoTools ==
    \* Step 11: allow up to 4 continuations; 5th consecutive cutoff -> stopped_incomplete.
    /\ CanReply
    /\ edit_unsent' = FALSE
    /\ err_bound' = FALSE
    /\ empty_replies' = 0
    /\ inner_recoveries' = 0
    /\ SettleEdit
    \* The output kept from the reply joins the tail of an edit that stays pending.
    /\ has_pending_tail' \in (IF unreadable THEN {has_pending_tail, edited_pending} ELSE {FALSE})
    /\ MayFindUnreadable
    /\ compacted_this_turn' = FALSE
    /\ last_was_recovery' = FALSE
    /\ cost' \in {cost, cost + 1}
    /\ IF incomplete_streak + 1 >= MaxIncompleteContinuations
       THEN /\ incomplete_streak' = incomplete_streak + 1
            /\ status' = "stopped_incomplete"
            /\ UNCHANGED turn
       ELSE /\ incomplete_streak' = incomplete_streak + 1
            /\ turn' = IF interactive THEN turn ELSE turn + 1
            /\ status' = "running"
    /\ UNCHANGED <<compaction, interactive, tool_turns_left, has_unpaired, has_images,
                   has_reasoning, refusal_pure, precedence_ok>>

\* ---------------------------------------------------------------------------
\* 8-Step Error Recovery Cascade (inner loop, capped at MaxInnerRecoveries = 6)
\* Every recovery retry keeps turn unchanged and strictly lowers RecoveryRank.
\* At the cap no step retries: the turn ends without touching the history.
\* ---------------------------------------------------------------------------

ErrStep1Config400 ==
    \* Non-history config error fails immediately without mutating history.
    /\ CanCall
    /\ ~err_bound
    /\ edit_unsent' = FALSE
    /\ err_bound' = FALSE
    /\ status' = "error"
    /\ last_was_recovery' = FALSE
    /\ UNCHANGED <<compaction, before,
                   interactive, turn, cost, tool_turns_left, inner_recoveries,
                   empty_replies, incomplete_streak, edited_pending, edit_grew,
                   tried_s1, has_pending_tail, compacted_this_turn, has_unpaired,
                   has_images, has_reasoning, refusal_pure, precedence_ok, unreadable>>

ErrStep2OverflowCompactOrStop ==
    \* Overflow when NOT (edited_pending /\ edit_grew): compact once, if that is enabled, or stop
    \* context_full.
    /\ CanCall
    /\ MayFindUnreadable
    /\ ~err_bound
    /\ ~edit_unsent
    /\ err_bound' = FALSE
    /\ ~(edited_pending /\ edit_grew)
    /\ IF compaction_on /\ ~compacted_this_turn /\ inner_recoveries < MaxInnerRecoveries
       THEN compacting' = "overflow" /\ status' = "running"
       ELSE compacting' = "no" /\ status' = "context_full"
    /\ last_was_recovery' = FALSE
    /\ UNCHANGED <<compaction_on, before,
                   interactive, turn, cost, tool_turns_left, empty_replies,
                   incomplete_streak, edited_pending, edit_grew, tried_s1, edit_unsent,
                   has_pending_tail, has_images, has_reasoning, compacted_this_turn,
                   inner_recoveries, has_unpaired, refusal_pure, precedence_ok>>

\* ---------------------------------------------------------------------------
\* Compaction (Agent::compact_context): one request for a summary, without tools
\* ---------------------------------------------------------------------------

BeginThresholdCompaction ==
    \* Step 3: before the first request of a turn, after open calls were closed.
    /\ CanCall
    /\ compaction_on
    /\ ~compacted_this_turn
    /\ inner_recoveries = 0 /\ empty_replies = 0
    /\ ~edit_unsent /\ ~err_bound /\ ~has_unpaired
    /\ compacting' = "threshold"
    /\ last_was_recovery' = FALSE
    /\ UNCHANGED <<compaction_on, before,
                   interactive, status, turn, cost, tool_turns_left,
                   inner_recoveries, empty_replies, incomplete_streak, edited_pending, edit_grew,
                   tried_s1, has_pending_tail, unreadable, edit_unsent, err_bound,
                   compacted_this_turn, has_unpaired, has_images, has_reasoning, refusal_pure,
                   precedence_ok>>

EditDuringCompaction ==
    \* transcript.json gets a usable edit while the summary is written.
    /\ status = "running"
    /\ compacting # "no"
    /\ ~edit_unsent
    /\ edit_unsent' = TRUE
    /\ edited_pending' = TRUE
    /\ unreadable' = FALSE
    /\ edit_grew' \in BOOLEAN
    /\ tried_s1' = FALSE
    /\ before' = "none"
    /\ has_pending_tail' \in BOOLEAN
    /\ has_unpaired' \in BOOLEAN
    /\ has_images' \in BOOLEAN
    /\ has_reasoning' \in BOOLEAN
    /\ last_was_recovery' = FALSE
    /\ UNCHANGED <<compaction, interactive, status, turn, cost, tool_turns_left,
                   inner_recoveries, empty_replies, incomplete_streak, compacted_this_turn,
                   refusal_pure, precedence_ok, err_bound>>

\* The turn goes on. After an overflow that is a retry. The summary is billed.
GoOnAfterCompaction ==
    /\ cost' \in {cost, cost + 1}
    /\ status' = IF cost' >= MaxCost THEN "stopped_max_cost" ELSE "running"
    /\ last_was_recovery' = (compacting = "overflow" /\ status' = "running")
    /\ inner_recoveries' = inner_recoveries + (IF compacting = "overflow" THEN 1 ELSE 0)

EndCompactionReplaced ==
    \* TranscriptStore::replace_items: the shorter history is a pending edit that did not grow
    \* the context. What no request had joins the tail.
    /\ status = "running"
    /\ compacting # "no"
    /\ ~edit_unsent
    /\ ~unreadable
    /\ GoOnAfterCompaction
    /\ compacting' = "no"
    /\ compacted_this_turn' = TRUE
    /\ edited_pending' = TRUE
    \* A second one keeps what was there before the first.
    /\ before' = IF before # "none" THEN before
                  ELSE IF ~edited_pending THEN "clean"
                  ELSE IF tried_s1 THEN "edit_tried" ELSE "edit"
    /\ edit_grew' \in {FALSE, edit_grew}
    /\ has_pending_tail' \in {TRUE, has_pending_tail}
    /\ has_unpaired' = FALSE  \* a cut never separates a call from its result
    /\ has_images' \in {FALSE, has_images}
    /\ has_reasoning' \in {FALSE, has_reasoning}
    /\ UNCHANGED <<compaction_on, interactive, turn, tool_turns_left, empty_replies,
                   incomplete_streak, tried_s1, unreadable, edit_unsent, err_bound,
                   refusal_pure, precedence_ok>>

EndCompactionEditWon ==
    \* The edit was found before the history was replaced. It is sent instead.
    /\ status = "running"
    /\ compacting # "no"
    /\ edit_unsent
    /\ GoOnAfterCompaction
    /\ compacting' = "no"
    /\ compacted_this_turn' = TRUE
    /\ edit_unsent' = FALSE
    /\ has_unpaired' = FALSE  \* Agent::close_and_save closes every open call
    /\ has_pending_tail' = TRUE  \* the note joins the tail
    /\ UNCHANGED <<compaction_on, before,
                   interactive, turn, tool_turns_left, empty_replies,
                   incomplete_streak, edited_pending, edit_grew, tried_s1, unreadable, err_bound,
                   has_images, has_reasoning, refusal_pure, precedence_ok>>

EndCompactionFailed ==
    \* No usable or smaller summary, or an unusable edit. After an overflow nothing else is left.
    \* The summary was billed, so the cost limit comes first.
    /\ status = "running"
    /\ compacting # "no"
    /\ ~edit_unsent
    /\ MayFindUnreadable
    /\ cost' \in {cost, cost + 1}
    /\ status' = IF cost' >= MaxCost THEN "stopped_max_cost"
                  ELSE IF compacting = "overflow" THEN "context_full" ELSE "running"
    /\ compacting' = "no"
    /\ compacted_this_turn' = TRUE
    /\ last_was_recovery' = FALSE
    /\ UNCHANGED <<compaction_on, before,
                   interactive, turn, tool_turns_left, inner_recoveries,
                   empty_replies, incomplete_streak, edited_pending, edit_grew, tried_s1,
                   has_pending_tail, edit_unsent, err_bound, has_unpaired, has_images,
                   has_reasoning, refusal_pure, precedence_ok>>

EndCompactionCancelled ==
    \* Agent::interrupted saves the history, and an edit made meanwhile.
    /\ status = "running"
    /\ compacting # "no"
    /\ compacting' = "no"
    /\ status' = "interrupted"
    /\ edit_unsent' = FALSE
    /\ has_unpaired' = FALSE
    /\ last_was_recovery' = FALSE
    /\ UNCHANGED <<compaction_on, before,
                   interactive, turn, cost, tool_turns_left, inner_recoveries,
                   empty_replies, incomplete_streak, edited_pending, edit_grew, tried_s1,
                   has_pending_tail, unreadable, err_bound, compacted_this_turn, has_images,
                   has_reasoning, refusal_pure, precedence_ok>>

ApiBoundThinkingError ==
    \* Something before a thinking block changed, so the API refuses the block. Only step 6 may
    \* handle this while there is reasoning to strip. With none, it is an ordinary rejection.
    /\ CanReply
    /\ has_reasoning
    /\ err_bound' = TRUE
    /\ last_was_recovery' = FALSE
    /\ UNCHANGED <<compaction, before,
                   interactive, status, turn, cost, tool_turns_left, inner_recoveries,
                   empty_replies, incomplete_streak, edited_pending, edit_grew,
                   tried_s1, has_pending_tail, edit_unsent, compacted_this_turn,
                   has_unpaired, has_images, has_reasoning, refusal_pure, precedence_ok, unreadable>>

AdoptEditInFlight ==
    \* A request failed, and transcript.json was edited while it ran: the cascade adopts the
    \* edit before it picks a step. At most once per request, but on any number of requests.
    /\ CanCall
    /\ ~edit_unsent
    /\ edit_unsent' = TRUE
    /\ edited_pending' = TRUE
    /\ unreadable' = FALSE
    /\ edit_grew' \in BOOLEAN
    /\ tried_s1' = FALSE
    /\ before' = "none"
    /\ has_pending_tail' \in BOOLEAN
    /\ has_unpaired' \in BOOLEAN
    /\ has_images' \in BOOLEAN
    /\ has_reasoning' \in BOOLEAN
    /\ last_was_recovery' = FALSE
    /\ UNCHANGED <<compaction, interactive, status, turn, cost, tool_turns_left,
                   inner_recoveries, empty_replies, incomplete_streak,
                   compacted_this_turn, refusal_pure, precedence_ok, err_bound>>

ErrStep3SendNewEdit ==
    \* The rejected request did not hold the edit, so it is sent before steps 2 to 6 may stop
    \* for, roll back or repair anything.
    /\ CanCall
    /\ inner_recoveries < MaxInnerRecoveries
    /\ edit_unsent
    /\ edit_unsent' = FALSE
    /\ err_bound' = FALSE
    /\ has_unpaired' = FALSE  \* finish_recovery closes every open call
    /\ has_pending_tail' = TRUE  \* the note joins the tail
    /\ inner_recoveries' = inner_recoveries + 1
    /\ last_was_recovery' = TRUE
    /\ UNCHANGED <<compaction, before,
                   interactive, status, turn, cost, tool_turns_left,
                   empty_replies, incomplete_streak, edited_pending, edit_grew,
                   tried_s1, compacted_this_turn, has_images, has_reasoning,
                   refusal_pure, precedence_ok, unreadable>>

ErrStep3UndoCompaction ==
    \* The compacted history is rejected, but not for its size: what was there before comes back
    \* (TranscriptStore::undo_compaction), also an edit that was pending then.
    /\ CanCall
    /\ MayFindUnreadable
    /\ ~err_bound
    /\ edit_unsent' = FALSE
    /\ err_bound' = FALSE
    /\ inner_recoveries < MaxInnerRecoveries
    /\ edited_pending
    /\ ~edit_unsent
    /\ before # "none"
    /\ before' = "none"
    /\ edited_pending' = (before # "clean")
    /\ edit_grew' \in (IF before = "clean" THEN {FALSE} ELSE BOOLEAN)
    /\ tried_s1' = (before = "edit_tried")
    /\ has_pending_tail' = edited_pending'  \* the note joins the tail
    /\ has_unpaired' = FALSE  \* finish_recovery closes every open call
    /\ has_images' \in BOOLEAN
    /\ has_reasoning' \in BOOLEAN
    /\ inner_recoveries' = inner_recoveries + 1
    /\ last_was_recovery' = TRUE
    /\ UNCHANGED <<compaction, interactive, status, turn, cost, tool_turns_left,
                   empty_replies, incomplete_streak, compacted_this_turn, refusal_pure,
                   precedence_ok>>

ErrStep3RollbackStage1 ==
    \* History rejection or growth-edit overflow with pending_tail: Stage 1 rollback.
    /\ CanCall
    /\ MayFindUnreadable
    /\ ~err_bound
    /\ edit_unsent' = FALSE
    /\ err_bound' = FALSE
    /\ inner_recoveries < MaxInnerRecoveries
    /\ edited_pending
    /\ (before = "none" \/ edit_grew)  \* else ErrStep3UndoCompaction
    /\ before' = "none"
    /\ ~edit_unsent
    /\ ~tried_s1
    /\ has_pending_tail
    /\ tried_s1' = TRUE
    \* The restored history need not have what the edited one had repaired or removed.
    /\ has_unpaired' = FALSE  \* finish_recovery closes every open call
    /\ has_images' \in BOOLEAN
    /\ has_reasoning' \in BOOLEAN
    /\ inner_recoveries' = inner_recoveries + 1
    /\ last_was_recovery' = TRUE
    /\ UNCHANGED <<compaction, interactive, status, turn, cost, tool_turns_left,
                   empty_replies, incomplete_streak, edited_pending, edit_grew,
                   has_pending_tail, compacted_this_turn, refusal_pure,
                   precedence_ok>>

ErrStep3RollbackStage2 ==
    \* History rejection or growth-edit overflow when Stage 1 tried or tail empty: Stage 2.
    /\ CanCall
    /\ MayFindUnreadable
    /\ ~err_bound
    /\ edit_unsent' = FALSE
    /\ err_bound' = FALSE
    /\ inner_recoveries < MaxInnerRecoveries
    /\ edited_pending
    /\ (before = "none" \/ edit_grew)  \* else ErrStep3UndoCompaction
    /\ before' = "none"
    /\ ~edit_unsent
    /\ (tried_s1 \/ ~has_pending_tail)
    /\ edited_pending' = FALSE
    /\ edit_grew' = FALSE
    /\ tried_s1' = FALSE
    /\ has_pending_tail' = FALSE
    \* The restored history need not have what the edited one had repaired or removed.
    /\ has_unpaired' = FALSE  \* finish_recovery closes every open call
    /\ has_images' \in BOOLEAN
    /\ has_reasoning' \in BOOLEAN
    /\ inner_recoveries' = inner_recoveries + 1
    /\ last_was_recovery' = TRUE
    /\ UNCHANGED <<compaction, interactive, status, turn, cost, tool_turns_left,
                   empty_replies, incomplete_streak, compacted_this_turn,
                   refusal_pure, precedence_ok>>

\* Steps 4 to 6 repair the history in place. Step 3 takes most of their errors while an edit is
\* pending, but not all (no last_good to roll back to, or an error that is not about the edit);
\* then the repair runs with edited_pending unchanged.

ErrStep4RepairToolPairs ==
    /\ CanCall
    /\ MayFindUnreadable
    /\ ~err_bound
    /\ ~edit_unsent
    /\ edit_unsent' = FALSE
    /\ err_bound' = FALSE
    /\ inner_recoveries < MaxInnerRecoveries
    /\ has_unpaired
    /\ has_unpaired' = FALSE
    /\ has_pending_tail' = edited_pending  \* the note joins the tail
    /\ inner_recoveries' = inner_recoveries + 1
    /\ last_was_recovery' = TRUE
    /\ UNCHANGED <<compaction, before,
                   interactive, status, turn, cost, tool_turns_left,
                   empty_replies, incomplete_streak, edited_pending, edit_grew,
                   tried_s1, compacted_this_turn,
                   has_images, has_reasoning, refusal_pure, precedence_ok>>

ErrStep5StripImages ==
    /\ CanCall
    /\ MayFindUnreadable
    /\ ~err_bound
    /\ ~edit_unsent
    /\ edit_unsent' = FALSE
    /\ err_bound' = FALSE
    /\ inner_recoveries < MaxInnerRecoveries
    /\ has_images
    /\ has_images' = FALSE
    /\ has_unpaired' = FALSE  \* finish_recovery closes every open call
    /\ has_pending_tail' = edited_pending  \* the note joins the tail
    /\ inner_recoveries' = inner_recoveries + 1
    /\ last_was_recovery' = TRUE
    /\ UNCHANGED <<compaction, before,
                   interactive, status, turn, cost, tool_turns_left,
                   empty_replies, incomplete_streak, edited_pending, edit_grew,
                   tried_s1, compacted_this_turn,
                   has_reasoning, refusal_pure, precedence_ok>>

ErrStep6StripReasoning ==
    /\ CanCall
    /\ MayFindUnreadable
    /\ ~edit_unsent
    /\ edit_unsent' = FALSE
    /\ err_bound' = FALSE
    /\ inner_recoveries < MaxInnerRecoveries
    /\ has_reasoning
    /\ has_reasoning' = FALSE
    /\ has_unpaired' = FALSE  \* finish_recovery closes every open call
    /\ has_pending_tail' = edited_pending  \* the note joins the tail
    /\ inner_recoveries' = inner_recoveries + 1
    /\ last_was_recovery' = TRUE
    /\ UNCHANGED <<compaction, before,
                   interactive, status, turn, cost, tool_turns_left,
                   empty_replies, incomplete_streak, edited_pending, edit_grew,
                   tried_s1, compacted_this_turn,
                   has_images, refusal_pure, precedence_ok>>

ErrStep7Quota ==
    /\ CanCall
    /\ ~err_bound
    /\ edit_unsent' = FALSE
    /\ err_bound' = FALSE
    /\ status' = "stopped_usage_limit"
    /\ last_was_recovery' = FALSE
    /\ UNCHANGED <<compaction, before,
                   interactive, turn, cost, tool_turns_left, inner_recoveries,
                   empty_replies, incomplete_streak, edited_pending, edit_grew,
                   tried_s1, has_pending_tail, compacted_this_turn, has_unpaired,
                   has_images, has_reasoning, refusal_pure, precedence_ok, unreadable>>

ErrStep8OtherOrRecoveryCap ==
    /\ CanCall
    /\ err_bound => inner_recoveries = MaxInnerRecoveries
    /\ edit_unsent' = FALSE
    /\ err_bound' = FALSE
    /\ status' = "error"
    /\ last_was_recovery' = FALSE
    /\ UNCHANGED <<compaction, before,
                   interactive, turn, cost, tool_turns_left, inner_recoveries,
                   empty_replies, incomplete_streak, edited_pending, edit_grew,
                   tried_s1, has_pending_tail, compacted_this_turn, has_unpaired,
                   has_images, has_reasoning, refusal_pure, precedence_ok, unreadable>>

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
    \/ BeginThresholdCompaction
    \/ EditDuringCompaction
    \/ EndCompactionReplaced
    \/ EndCompactionEditWon
    \/ EndCompactionFailed
    \/ EndCompactionCancelled
    \/ ApiBoundThinkingError
    \/ AdoptEditInFlight
    \/ RepairUnreadable
    \/ ErrStep3SendNewEdit
    \/ ErrStep3UndoCompaction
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
    /\ err_bound \in BOOLEAN
    /\ unreadable \in BOOLEAN
    /\ compaction_on \in BOOLEAN
    /\ compacting \in {"no", "threshold", "overflow"}
    /\ before \in {"none", "clean", "edit", "edit_tried"}
    /\ before # "none" => edited_pending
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

\* Every recovery retry sends a history in which each tool call has its result.
RecoveryRetriesArePaired ==
    last_was_recovery => ~has_unpaired

EmptyReplyBound ==
    /\ empty_replies <= MaxEmptyRetries + 1
    /\ (empty_replies = MaxEmptyRetries + 1) => (status \in {"error", "stopped_max_cost"})

IncompleteContinuationsBound ==
    /\ incomplete_streak <= MaxIncompleteContinuations
    /\ (incomplete_streak = MaxIncompleteContinuations) => (status = "stopped_incomplete")

BudgetStopsLoop ==
    /\ (~interactive => turn <= MaxTurnsHeadless)
    /\ cost <= MaxCost
    \* Also no retry of an empty reply, which stays in the same turn.
    /\ (empty_replies > 0 /\ cost >= MaxCost) => status # "running"

\* With compaction off, none ever starts. No turn ends while a summary is written.
CompactionIsOptIn ==
    /\ ~compaction_on => (compacting = "no" /\ ~compacted_this_turn)
    /\ (compacting # "no") => status = "running"

\* ---------------------------------------------------------------------------
\* Temporal action and liveness properties (PROPERTIES)
\* ---------------------------------------------------------------------------

\* Action property: every inner recovery step strictly decreases RecoveryRank
\* and never increments the outer turn counter.
RecoveryStrictlyDecreases ==
    [][last_was_recovery' => (RecoveryRank' < RecoveryRank /\ turn' = turn)]_vars

\* Action property: every recovery retry uses one unit of the turn's budget, so retries stay
\* bounded even when a new edit arrives during every request, and adopting one costs nothing
\* back.
RecoverySpendsBudget ==
    [][/\ (last_was_recovery' => inner_recoveries' = inner_recoveries + 1)
       /\ (edit_unsent' => inner_recoveries' = inner_recoveries)]_vars

\* Action property: thinking that lost its prefix is stripped, and the edit and the images are
\* kept, unless the budget is spent or an edit the server has not seen goes first.
BoundThinkingKeepsEdit ==
    [][(err_bound /\ ~edit_unsent /\ ~err_bound' /\ inner_recoveries < MaxInnerRecoveries)
         => /\ last_was_recovery'
            /\ ~has_reasoning'
            /\ UNCHANGED <<edited_pending, edit_grew, tried_s1, has_images>>]_vars

\* Action property: while transcript.json holds an unusable edit, only a recovery step changes an
\* earlier pending edit (a rollback), and no command runs.
UnreadableKeepsEdit ==
    [][(unreadable /\ unreadable') =>
          /\ tool_turns_left' = tool_turns_left
          /\ ~last_was_recovery' => UNCHANGED <<edited_pending, edit_grew, tried_s1>>
          /\ (~last_was_recovery' /\ has_pending_tail) => has_pending_tail']_vars

\* Action property: a turn compacts at most once, whatever starts it.
CompactsOncePerTurn ==
    [][(compacting = "no" /\ compacting' # "no") => ~compacted_this_turn]_vars

\* Action property: the end of a compaction starts no turn and runs no tool, and an edit made while
\* the summary was written is kept as it is.
CompactionKeepsNewEdit ==
    [][(compacting # "no" /\ compacting' = "no") =>
          /\ UNCHANGED <<turn, tool_turns_left>>
          /\ edit_unsent => UNCHANGED <<edited_pending, edit_grew, tried_s1, has_images,
                                       has_reasoning>>]_vars

\* Action property: a rejection of the compacted history brings back what was there before, with the
\* edit that was pending then, unless the edit grew the context, so that an overflow reverts it.
RejectedCompactionIsUndone ==
    [][(before # "none" /\ ~edit_grew /\ last_was_recovery' /\ before' = "none") =>
          /\ edited_pending' = (before # "clean")
          /\ tried_s1' = (before = "edit_tried")]_vars

\* Action property: a summary that reaches the cost limit ends the turn for that reason.
CompactionRespectsCost ==
    [][(compacting # "no" /\ compacting' = "no" /\ cost' >= MaxCost /\ status' # "interrupted") =>
          status' = "stopped_max_cost"]_vars

\* Liveness property: every run (including interactive mode with max_turns = null)
\* eventually reaches a terminal status under weak fairness.
EventuallyTerminates ==
    <>(status \in TerminalStatuses)

=============================================================================
