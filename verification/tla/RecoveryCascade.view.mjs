export const title = "barehand: ReAct turn loop and 8-step recovery cascade";

export const colors = {
  Running: "blue",
  Recovering: "orange",
  BoundedStop: "yellow",
  Done: "teal",
  Error: "pink",
};

export const group = (v) => {
  if (v.status === "running") {
    return v.inner_recoveries > 0 || v.empty_replies > 0 || v.incomplete_streak > 0
      ? "Recovering"
      : "Running";
  }
  if (v.status === "done" || v.status === "replied") return "Done";
  if (v.status === "error" || v.status === "stopped_usage_limit") return "Error";
  return "BoundedStop";
};

export const state = (v) => {
  if (v.status === "running") {
    if (v.compacting !== "no") return "Waiting for a summary";
    if (v.empty_replies > 0) return "Retrying empty reply";
    if (v.incomplete_streak > 0) return "Continuing cutoff reply";
    if (v.edit_unsent) return "Failed request, unsent edit";
    if (v.err_bound) return "Failed request, refused thinking";
    if (v.inner_recoveries > 0) return "Inner recovery retry";
    return v.edited_pending ? "Calling model (edit pending)" : "Calling model (clean)";
  }
  switch (v.status) {
    case "done":
    case "replied":
      return "Completed reply";
    case "stopped_refusal":
      return "Stopped (refusal)";
    case "stopped_incomplete":
      return "Stopped (5 cutoffs)";
    case "stopped_max_turns":
    case "stopped_max_cost":
    case "context_full":
      return "Stopped (budget or context limit)";
    case "interrupted":
      return "Interrupted";
    case "stopped_usage_limit":
    case "error":
      return "Failed (error or quota)";
    default:
      return v.status;
  }
};

export const step = (action, from, to) => {
  switch (action) {
    case "StopMaxTurns":
      return "max_turns reached";
    case "StopMaxCost":
      return "max_cost_usd reached";
    case "ApiReplyDone":
      return "model finishes cleanly";
    case "ApiToolCallTurn":
      return to.status === "error"
        ? "tool call refused: transcript.json is unreadable"
        : "model runs bash tool";
    case "ApiRefusal":
      return "safety refusal (terminal)";
    case "ApiEmptyReply":
      if (to.status === "stopped_max_cost") return "empty reply reaches max_cost_usd";
      return to.status === "error" ? "3rd empty reply fails" : "retry empty reply";
    case "ApiIncompleteNoTools":
      return to.status === "stopped_incomplete"
        ? "5th cutoff stops cleanly"
        : "continue after cutoff";
    case "ErrStep1Config400":
      return "Step 1: top-level config 400";
    case "ErrStep2OverflowCompactOrStop":
      return to.status === "context_full"
        ? "Step 2: context overflow stops"
        : "Step 2: context overflow, ask for a summary";
    case "BeginThresholdCompaction":
      return "context over the limit: ask for a summary";
    case "EditDuringCompaction":
      return "transcript.json is edited while the summary is written";
    case "EndCompactionReplaced":
      return "older history is replaced with the summary";
    case "EndCompactionEditWon":
      return "the edit wins: throw the summary away";
    case "EndCompactionFailed":
      if (to.status === "stopped_max_cost") return "no usable summary, max_cost_usd reached";
      return to.status === "context_full"
        ? "no usable summary: context_full"
        : "no usable summary: go on as before";
    case "EndCompactionCancelled":
      return "cancelled while the summary is written";
    case "ApiBoundThinkingError":
      return "request fails: thinking lost its prefix";
    case "AdoptEditInFlight":
      return "request fails; edit made meanwhile is adopted";
    case "RepairUnreadable":
      return "unreadable transcript.json is repaired";
    case "ErrStep3SendNewEdit":
      return "Step 3: send the edit the server has not seen";
    case "ErrStep3UndoCompaction":
      return "Step 3: undo the compaction";
    case "ErrStep3RollbackStage1":
      return "Step 3: Stage 1 rollback (keep tail)";
    case "ErrStep3RollbackStage2":
      return "Step 3: Stage 2 rollback (bare last_good)";
    case "ErrStep4RepairToolPairs":
      return "Step 4: repair unpaired tool calls";
    case "ErrStep5StripImages":
      return "Step 5: strip rejected images";
    case "ErrStep6StripReasoning":
      return "Step 6: strip rejected reasoning";
    case "ErrStep7Quota":
      return "Step 7: usage limit";
    case "ErrStep8OtherOrRecoveryCap":
      return "Step 8: unrecoverable error";
    case "Done":
      return null;
    default:
      return action;
  }
};
