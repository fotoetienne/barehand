export const title = "barehand: SessionLock, crash recovery, and two-stage rollback";

export const colors = {
  Normal: "blue",
  Running: "purple",
  Saving: "yellow",
  Pending: "orange",
  Crash: "pink",
  Recovering: "tan",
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
    case "saving_good_clear":
    case "saving_pend_meta":
    case "saving_pend_tr":
    case "saving_pend_sha":
    case "saving_pend_clear":
    case "aside_copy":
    case "aside_blank":
    case "aside_tr":
    case "aside_meta":
    case "save_failed":
    case "again_tr":
    case "again_meta":
    case "again_clear":
      return "Saving";
    case "ready_api":
      return "Pending";
    case "crashed":
      return "Crash";
    case "resume_classify":
    case "resume_restore":
    case "resume_fallback_meta":
    case "resume_sha":
    case "resume_merge":
    case "resume_commit_meta":
    case "resume_commit_tr":
    case "resume_commit_sha":
    case "resume_clear":
    case "resume_finish":
      return "Recovering";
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
    case "saving_good_clear":
      return "Normal turn saving";
    case "committed":
      return "Committed (Process B stale)";
    case "saving_pend_meta":
    case "saving_pend_tr":
    case "saving_pend_sha":
    case "saving_pend_clear":
      return "Pending edit saving";
    case "aside_copy":
      return "Edit in the old provider's format";
    case "aside_blank":
    case "aside_tr":
    case "aside_meta":
      return "Stale edit set aside, history being written back";
    case "save_failed":
      if (v.late) return "Save failed (transcript.json edited)";
      return sameTranscript(v.d_tr, v.mem_tr)
        ? "Save failed (history on disk)"
        : "Save failed (history not on disk)";
    case "again_tr":
    case "again_meta":
    case "again_clear":
      return "Saving again after a failed save";
    case "ready_api":
      return v.d_meta_tried_s1
        ? "Stage 1 rolled back (tail kept)"
        : v.mem_pt.length > 0
          ? "Edit pending (with tail)"
          : "Edit pending (no tail)";
    case "crashed":
      if (v.d_tr.base === "corrupt") return "Crashed (corrupt transcript)";
      if (v.d_tr.base === "stale") return "Crashed (edit in the old provider's format)";
      return v.d_inflight ? "Crashed (inflight.json left)" : "Crashed (no inflight.json)";
    case "resume_classify":
    case "resume_restore":
    case "resume_fallback_meta":
    case "resume_sha":
    case "resume_merge":
      return "Recovering (reading and settling the files)";
    case "resume_commit_meta":
    case "resume_commit_tr":
      return "Recovering (calls merged in memory)";
    case "resume_commit_sha":
    case "resume_clear":
      return "Recovering (merged transcript written)";
    case "resume_finish":
      return "Recovering (inflight.json gone)";
    case "stopped_error":
    case "stopped_overflow":
      return "Stopped (edit preserved)";
    case "done":
      return "Done";
    default:
      return v.phase;
  }
};

const sameTranscript = (a, b) => a.base === b.base && a.calls === b.calls && a.note === b.note;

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
    case "WriteGoodMeta":
      return "write meta.json";
    case "ClearInflight":
      return "remove inflight.json";
    case "BashFinishWithEditShrink":
    case "BashFinishWithEditGrow":
      return "bash edits transcript mid-turn";
    case "WritePendingMetaFirst":
      return "write meta.json (pending = true)";
    case "WritePendingTranscript":
      return "write edited transcript.json";
    case "WritePendingMetaSha":
      return "write meta.json (new sha)";
    case "BetweenTurnEdit":
      if (from.d_meta_pending) return "second edit preserves pending tail";
      return from.mem_pt.length > 0
        ? "user edits after recovery (recovered calls kept in the tail)"
        : "user edits between turns";
    case "LateEdit":
      return "transcript.json is edited just before a save replaces it";
    case "CopyLateEdit":
      return "copy the edit the save is about to replace";
    case "StaleEdit":
      return "transcript.json is replaced by one in the old provider's format";
    case "SaveStaleCopy":
      return "save the stale edit in a file of its own";
    case "AsideBlankMeta":
      return "write meta.json (still pending, blank sha)";
    case "AsideWriteTranscript":
      return "write the history back to transcript.json";
    case "AsideWriteMeta":
      return "write meta.json for the restored history";
    case "SaveFails":
      return sameTranscript(to.d_tr, to.mem_tr)
        ? "the save fails after it replaced transcript.json"
        : "the save fails before it replaces transcript.json";
    case "FirstMetaFails":
      return "the save fails at its first meta.json";
    case "LastMetaFails":
      return "the save fails at its last meta.json";
    case "PromotionFails":
      return "the save fails at last_good";
    case "FinishAfterFailedSave":
      return "save the status, with what fits transcript.json";
    case "EditAfterFailedSave":
      return "transcript.json is edited after the failed save";
    case "LoadAfterFailedSave":
      return from.late ? "load the edit" : "find no edit, and save again";
    case "AgainWriteTranscript":
      return "write transcript.json again";
    case "AgainWriteMeta":
      return "write meta.json for the history";
    case "CorruptTranscriptBeforeCrash":
      return "transcript corrupted on disk";
    case "CrashMidTurn":
      return "process crashes (OS drops lock)";
    case "EditAfterCrash":
      return "transcript.json is edited before the restart";
    case "StartResume":
      return to.d_report_all && !from.d_report_all
        ? "restart takes the lock and marks the calls as in doubt"
        : "restart takes the lock";
    case "ResumeSaveStaleCopy":
      return "save the stale edit in a file of its own";
    case "ResumeClassify":
      if (from.d_tr.base === "corrupt" || from.d_tr.base === "stale") return "restore transcript.json from last_good";
      if (to.phase === "resume_merge") {
        return sameTranscript(from.d_meta_sha, to.d_meta_sha)
          ? "keep transcript.json and meta.json"
          : "transcript.json equals last_good: write clean meta.json";
      }
      return "transcript.json is a pending edit: write meta.json (blank sha)";
    case "ResumeWriteMeta":
      return "write meta.json for the recovered transcript";
    case "ResumeMergeInflight":
      if (!from.d_inflight) return "no inflight.json: nothing to merge";
      if (to.mem_tr.calls > from.mem_tr.calls) return "merge the missing calls and add the note";
      return to.mem_tr.note !== from.mem_tr.note
        ? "calls already saved: only add the note"
        : "calls and results already saved: nothing to add";
    case "ResumeCommitPendingMeta":
      return "write meta.json (pending, blank sha)";
    case "ResumeCommitTranscript":
      return "write the merged transcript.json";
    case "ResumeCommitMeta":
      return "write meta.json for the merged transcript";
    case "ResumeClearInflight":
      return "remove inflight.json after the merge is saved";
    case "FinishResume":
      return "remove the marker and finish recovery";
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
