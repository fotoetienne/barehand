export const title = "barehand: SessionLock, five-file crash recovery, and two-stage rollback";

export const colors = {
  Normal: "blue",
  Running: "purple",
  Saving: "yellow",
  Pending: "orange",
  Crash: "pink",
  Done: "teal",
};

export const group = (v) => {
  switch (v.phase) {
    case "idle":
    case "committed":
      return "Normal";
    case "bash_running":
      return "Running";
    case "saving_good_tr":
    case "saving_good_lg":
    case "saving_good_meta":
    case "saving_pend_pt":
    case "saving_pend_meta":
    case "saving_pend_tr":
    case "saving_pend_sha":
      return "Saving";
    case "ready_api":
      return "Pending";
    case "crashed":
      return "Crash";
    default:
      return "Done";
  }
};

export const state = (v) => {
  switch (v.phase) {
    case "idle":
      return v.lock_holder === "procA" ? "Locked idle (v0)" : "Unlocked idle (v0)";
    case "bash_running":
      return "Bash running (inflight checkpointed)";
    case "saving_good_tr":
    case "saving_good_lg":
    case "saving_good_meta":
      return "Normal turn saving";
    case "committed":
      return "Committed (Process B stale)";
    case "saving_pend_pt":
    case "saving_pend_meta":
    case "saving_pend_tr":
    case "saving_pend_sha":
      return "Pending edit saving";
    case "ready_api":
      return v.d_meta_tried_s1
        ? "Stage 1 rolled back (tail kept)"
        : v.d_pt
          ? "Edit pending (with bash tail)"
          : "Edit pending (no tail)";
    case "crashed":
      return v.d_tr === "corrupt" ? "Crashed (corrupt transcript)" : "Crashed mid-turn";
    case "stopped_error":
    case "stopped_overflow":
      return "Stopped (edit preserved)";
    case "done":
      return "Done";
    default:
      return v.phase;
  }
};

export const step = (action, from, to) => {
  switch (action) {
    case "AcquireLockProcA":
      return "Process A acquires SessionLock";
    case "ReleaseLockOnCommit":
      return "Process A releases SessionLock";
    case "SyncOtherProcess":
      return "Process B syncs under SessionLock";
    case "WriteInflightAndStartBash":
      return "checkpoint inflight.json and run bash";
    case "BashFinishNoEdit":
      return "bash finishes (no edit)";
    case "WriteGoodTranscript":
      return "write transcript.json";
    case "PromoteLastGood":
      return "atomically promote last_good.json";
    case "WriteGoodMetaAndClearInflight":
      return "commit meta.json and clear inflight.json";
    case "BashFinishWithEditShrink":
    case "BashFinishWithEditGrow":
      return "bash edits transcript mid-turn";
    case "WritePendingTail":
      return "write pending_tail.json";
    case "WritePendingMetaFirst":
      return "write meta.json (pending = true)";
    case "WritePendingTranscript":
      return "write edited transcript.json";
    case "WritePendingMetaShaAndClearInflight":
      return "update meta sha and clear inflight.json";
    case "BetweenTurnEdit":
      return from.d_meta_pending ? "second edit preserves pending tail" : "user edits between turns";
    case "CorruptTranscriptBeforeCrash":
      return "transcript corrupted on disk";
    case "CrashMidTurn":
      return "process crashes (OS drops lock)";
    case "StartResume":
      return to.phase === "done"
        ? "resume falls back to last_good"
        : to.phase === "idle"
          ? "resume recovers idle v0"
          : to.phase === "committed"
            ? "resume repairs inflight or commits last_good"
            : "resume preserves pending edit and inflight call";
    case "ApiAccept":
      return "API accepts transcript";
    case "ApiRejectConfig":
    case "ApiRejectOverflowShrink":
      return "API rejects (non-history or shrink overflow)";
    case "RollbackStage1":
      return "Stage 1 rollback (keep tail)";
    case "RollbackStage2":
      return "Stage 2 rollback (bare last_good)";
    case "Done":
      return null;
    default:
      return action;
  }
};
