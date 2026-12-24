---
name: verify-wire-and-pairing
description: "Verify barehand's proptest suites, model-based TranscriptStore state machine, and crash failpoints (and, as later phases land, SSE framing, tool-call pairing, and the provider error golden table). Use whenever editing src/transcript.rs, tests/phase*_*.rs, or anything that writes transcript.json, .state/meta.json, or the .state/ transcript files."
---

# Verify wire formats, pairing, and transcript persistence with tests

This skill runs the generated-input and failpoint tests under `tests/`. It starts with the Phase 2 transcript suites and grows through Phase 5 (see `docs/verification-plan.md`, section 5 and "Skills" list item 3).

## Covered code and sync record

- **Status:** Phase 2 transcript store and Phase 3 SSE framing, `canonicalize_json`, the Responses wire builder, and `pair_calls` active. Phase 4's provider error golden table is active. Phase 5's Anthropic Messages provider (wire builder, cache breakpoints, SSE, `pair_calls`), cross-provider conversion (`src/providers/convert.rs`), and provider-switch persistence are active, as is the Chat Completions provider (`src/providers/chat.rs`).
- **sync_commit:** `69438b9` (the workspace tests pass, the state machine also with `PROPTEST_CASES=2000`, and every scratch break below was rerun at this commit and fails its named tests), except for the Phase 7 section, which was checked at `308d55a`, and the section about an edit made just before a save, which was checked at `33d9aee`
- **Covered files and functions:**
  - `src/transcript.rs`: `TranscriptStore::{commit, persist_meta, write_inflight, clear_inflight, load_if_edited, pending_tail, append_pending_tail, rewrite_items, rollback_pending, confirm_accepted, recover_on_start, estimate_tokens}`, `save_files` and `commit_clean` (the two save orders), `record_tail` (every save, and acceptance), `parse_edit`, `check_edit`, `set_edit_aside` and `EditOutcome::SetAside` (an edit in the format of the provider before a switch), `viewed_images`, and the `CrashPoint` hook (`checkpoint`, `set_crash_hook`)
  - An edit made just before a save: `TranscriptStore::{write_transcript, edit_to_keep, look, read_live, settle_failed_write, loaded, transcript_written}`, `on_disk` and `MAX_REPLACED_EDITS`, with `late_edit_tests` in the same file; `Agent::{commit, confirm_accepted}` and `report_edits` in `src/agent.rs`, with `an_edit_right_before_a_save_is_kept_and_reported`, `a_replaced_edit_is_reported_when_the_save_fails_afterwards` and `only_a_change_of_an_unusable_file_is_kept_by_a_save`
  - Compaction: `TranscriptStore::{compact, replace_items, undo_compaction}` and `before_compaction`, with `compaction_tests` in the same file; `cut_point`, `splits_group`, `result_ids`, `conversation` in `src/extensions/compaction.rs`, with its unit tests; `tests/phase7_extensions.rs`
  - `tests/phase2_transcript.rs`: unit tests, the crash-injection test, and the model-based `proptest`
  - `src/providers/sse.rs`: `SseReader::{next_frame, drain_lines, flush_eof, process_line}`
  - `src/providers/mod.rs`: `canonicalize_json`, `map_effort`, `send_once` and `send_with` (a single request)
  - `src/providers/responses.rs`: `build_body`, `wire_items`, `ResponsesProvider::{send, digest, pair_calls}`, `open_calls`, `parse_non_stream`, `StreamState`
  - `src/providers/mod.rs`: `ModelError::{is_non_history_config_error, is_context_overflow, rejects_transcript_edit, blames_history, names_request_parameter, reports_unpaired_tool_calls, rejects_image, rejects_reasoning, thinking_lost_its_prefix, is_request_too_large, is_quota_exhausted}`, `is_unretryable_quota`; `src/providers/retry.rs`: `classify`; `src/providers/responses.rs`: `strip_images`, `strip_reasoning`; `src/agent.rs`: `cascade_step`
  - `src/providers/convert.rs`: `convert`, `bijective_ids`, `foreign_item`, `foreign_format`, `unconvertible`; `src/transcript.rs`: `TranscriptStore::switch_api`; `src/agent.rs`: `Agent::switch_api`; `tests/phase5_providers.rs` (`conversion` and `switching` modules: round trips across all three schemas, `call.1` vs `call:1` bijection, `tool_result` image hoisting, `developer` to `user`, `path` image preservation, `last_good` overwrite on switch)
  - `tests/fixtures/provider_errors.json` and `provider_error_table` in `tests/phase4_loop.rs`
  - `src/providers/anthropic.rs`: `build_body`, `wire_messages`, `wire_message`, `apply_cache_points`, `thinking_mode`, `is_effort_off`, `always_thinks`, `thinks_unless_disabled`, `AnthropicProvider::{send, digest, pair_calls}`, `open_calls`, `insert_tool_result`, `StreamState`, `parse_non_stream`, `parse_usage`; `src/config.rs`: `default_max_output_tokens`, `claude_version`; `crates/barehand-core/src/cache_points.rs` (as called)
  - `tests/phase5_providers.rs` (`anthropic` module) and `tests/fixtures/anthropic_*.sse`
  - `src/providers/chat.rs`: `build_body`, `wire_messages`, `wire_message`, `wire_part`, `wire_assistant`, `flatten_tool_content`, `effort_fields`, `mistral_ids`, `bridge_tool_to_user`, `mark_cache_breakpoints`, `sends_cache_markers`, `rejects_stream_options`, `ChatProvider::{send, digest, pair_calls}`, `open_calls`, `insert_tool_result`, `strip_images`, `strip_reasoning`, `StreamState`, `parse_non_stream`, `parse_usage`; `src/providers/mod.rs`: `first_tool_item`; `src/agent.rs`: `calls_of`, `strip_known_tool_uses`
  - `tests/phase5_providers.rs` (`chat` module), the Chat Completions tests in `tests/phase4_loop.rs`, and `tests/fixtures/chat_*.sse`
  - `tests/phase3_responses.rs`: SSE unit tests, the chunking `proptest`, and the `responses` module (fixture replay against `tests/support/mock_server.rs`, golden wire snapshot, and the `canonicalize_json` / `pair_calls` proptests)

## Properties and harm

### Phase 2: model-based `TranscriptStore` state machine
- **Property:** `transcript_state_machine_preserves_lifecycle_invariants` generates sequences of turns, mid-turn and between-turn edits (object and bare-array forms), consecutive edits, queued user messages, items that crash recovery adds without a pending edit (`Recovered`), reformats, corrupt files, harness repairs (`Rewrite`: items dropped or inserted through `rewrite_items`, with or without unsaved turn output, then a note), stage 1 and stage 2 rollbacks, accepts, restarts (with and without `inflight.json`), and edits interrupted by a crash. After each step it compares memory, `meta.json`, `transcript.json`, `last_good`, and the in-memory tail with a model, and checks the `TranscriptLifecycle.tla` invariants: `LastGoodAlwaysAccepted`, `CleanTerminalState`, an unaccepted transcript is always pending unless crash recovery made it, and `AnchorsConsistent`. For a restart the model predicts the `StartResume` branch (corrupt, consistent, committed `last_good`, pending edit) and its result, and checks that `recover_on_start` reports exactly the `inflight.json` items and starts with an empty tail, and that the next commit (Phase 4's note) removes the file. After a crash mid-edit it checks that `meta.json` was pending before the edited transcript was written, and that recovery keeps the transcript on disk (or `last_good` if that is unusable).
- **Harm:** Breaking this loses the turn's `bash` side effects on rollback, promotes an unaccepted edit into `last_good`, or leaves a session that cannot start.
  Repairs outside the state machine: `pairing_calls_across_the_saved_boundary_keeps_the_tail_for_every_provider` runs the real `pair_calls` of each provider with an open call last in the saved part, and `a_repair_moves_the_saved_boundary_with_the_items` checks the boundary and anchors without a save.
- **Scratch breaks (each verified to fail, then reverted; a failing run adds seeds to `tests/phase2_transcript.proptest-regressions`, so restore that file too):**
  - In `TranscriptStore::rewrite_items`, drop `rewrite(&mut self.tail)`. The state machine, `state_machine_smoke_sequences`, and `pairing_calls_across_the_saved_boundary_keeps_the_tail_for_every_provider` fail.
  - In `TranscriptStore::rewrite_items`, run `rewrite(&mut self.tail)` only while an edit is pending. `state_machine_smoke_sequences` and `a_repair_without_a_pending_edit_also_repairs_the_tail_and_survives_a_rollback` fail. The state machine can miss this with the default 32 cases; it fails with `PROPTEST_CASES=500`.
  - In `TranscriptStore::rewrite_items`, drop the `self.saved_len = ...` update. The state machine, `state_machine_smoke_sequences`, `pairing_calls_across_the_saved_boundary_keeps_the_tail_for_every_provider`, and `a_repair_moves_the_saved_boundary_with_the_items` fail.
- **Bounds and exclusions:** 32 cases by default (run with `PROPTEST_CASES=2000` after changing recovery) of up to 19 steps over a 3-letter item alphabet and a 3-item base transcript. Excludes image blocks (covered by `tests/phase2_images.rs` and the unit tests), edits in the format of another provider (next section), and concurrent processes (`SessionLock`, Phase 4).

### Phase 2: the tail of every save, and edits in the old format
- **Property:** Every save adds what it saves to the tail, and so does acceptance, until a request is accepted. So a message whose request failed survives the rollback of a later edit, and accepted items are never restored twice. After a provider switch, an edit still in the old provider's format is not adopted: once it is found, it is copied to `.state/stale_edit.<hash>.json`, and the store's own history is saved again. `inflight.json` and the pending edit stay as they are, and the tail loses nothing. What the store saved itself is never taken for such an edit.
- **Harm:** A rollback loses a user message or a started call, or a request goes out in a mix of two formats, or a user's edit disappears.
- **Bounds and exclusions:** For the tail, the state machine generates saves, recoveries and acceptances (`Saved`, `Recovered`, `Accept`), but no acceptance that fails; the example tests below cover that. Edits in an old format have only example tests, since the state machine has no operation for them; `TranscriptLifecycle.tla` covers their crash states (`StaleEditKept`, `SetAsideKeepsHistory`).
- **Scratch breaks (each verified to fail, then reverted):**
  - In the save, run `record_tail` only while an edit is pending. The state machine, `items_saved_since_the_last_acceptance_survive_the_rollback_of_a_later_edit`, and `a_rejected_edit_keeps_a_user_message_whose_request_failed` fail.
  - In `TranscriptStore::confirm_accepted`, skip `record_tail`. `items_saved_since_the_last_acceptance_survive_the_rollback_of_a_later_edit` fails.
  - Keep the tail when `last_good` is promoted. `an_acceptance_that_fails_after_last_good_leaves_nothing_to_restore_twice`, the state machine, and two tests in `tests/phase4_loop.rs` fail.
  - Let `SetAside` remove `inflight.json`, or skip the copy. `an_edit_in_the_old_format_is_set_aside_and_the_history_is_saved_again` fails.
  - Check the store's own save for an old format too. `a_restart_does_not_question_what_was_saved` fails.
  - Make `foreign_item` find nothing. `a_restart_sets_an_edit_in_the_old_format_aside`, `an_edit_in_the_old_format_is_not_adopted_after_a_switch`, and `items_of_another_schema_are_recognized` fail.
  - Make `unconvertible` find nothing. `an_image_only_the_old_provider_knows_stops_the_switch` and `content_only_one_provider_can_look_up_is_found` fail.

### Phase 2: crash failpoints between atomic renames
- **Property:** `crashes_between_every_pair_of_renames_never_truncate_or_promote` runs four scenarios (clean turn, mid-turn edit, between-turn edit, edit while pending) once per checkpoint, crashing after each of `inflight`, `meta`, `transcript`, and `last_good`. Then it checks that `last_good` always parses and never holds an unaccepted edit, that `meta.json` already says `transcript_edit_pending = true` whenever `transcript.json` or `last_good` was just written for an edit, and that `recover_on_start` keeps the transcript on disk, reports the `inflight.json` items and leaves the file for the next commit, marks every unaccepted transcript pending, and is idempotent (it reports the same items until a commit removes the file). `crashes_while_committing_rollback_or_accept_never_promote_the_edit` does the same for Stage 1, Stage 2, and acceptance, and checks that an interrupted acceptance never leaves `last_good` holding the accepted transcript while `meta.json` is still pending. `a_crash_while_accepting_never_presents_an_in_flight_edit_as_accepted` crashes acceptance at each checkpoint while a detached job's edit sits in `transcript.json`, and checks that recovery keeps the edit as pending.
- **Harm:** A crash promotes an unaccepted edit or truncates `last_good`, so rollback has nothing safe to return to.
- **Bounds and exclusions:** The hook fires after each rename, not inside a write. In-place truncation is caught instead by `last_good_is_replaced_by_rename_never_rewritten_in_place` (hard-link and inode check, Unix only). The `crash-injection` feature is a self dev-dependency in `Cargo.toml`, so `cargo test` enables it and release builds do not.
- **Scratch breaks (each verified to fail, then reverted):**
  - In `TranscriptStore::save_files`, remove the pending `save_meta` (blank `transcript_sha`) that runs before `transcript.json`. `crashes_between_every_pair_of_renames_never_truncate_or_promote` fails (so do the state machine and `crash_during_stage1_commit_recovers_pending_and_rolls_back_to_last_good`).
  - In `TranscriptStore::commit_clean`, replace the `write_bytes_atomic(&self.last_good_path, ...)` promotion with `std::fs::copy`. `last_good_is_replaced_by_rename_never_rewritten_in_place` fails (most other tests fail too, because `fs::copy` does not create `.state/`).
  - In `TranscriptStore::commit_clean`, skip the clean blank-SHA `save_meta` that acceptance writes before `last_good`. `crashes_while_committing_rollback_or_accept_never_promote_the_edit` and three acceptance-crash regressions fail (`failed_acceptance_retry_still_writes_clean_meta_before_last_good`, `interrupted_acceptance_with_unchanged_transcript_is_reconciled`, `recovered_edit_acceptance_crash_keeps_pruned_anchors`).
  - In `TranscriptStore::confirm_accepted`, pass `true` instead of `!edited_in_flight` as `write_live`. `acceptance_keeps_an_edit_made_while_the_request_was_in_flight` and `a_crash_while_accepting_never_presents_an_in_flight_edit_as_accepted` fail.
  - In `TranscriptStore::confirm_accepted`, drop the `raw != Self::serialize_items(&self.items)?` clause, so a retry reads the store's own earlier write as an edit. `acceptance_retry_after_its_own_rename_is_not_an_edit` fails.

### Phase 2: an edit made just before a save
- **Property:** Right before a save replaces `transcript.json`, it reads the file and compares it with what the store last read or wrote. An edit is copied to `.state/replaced_edit.<hash>.json`, the file is compared again, and the save goes on. The user is told where the copy is, also when the save fails after the rename. What the store wrote itself is not taken for an edit: a save that failed after its rename, a reformat (also of an adoption whose snapshots are not saved yet), or an unusable file that was reported. An older version that someone puts back is an edit, also if the store once wrote it or tried to. The save fails and leaves the file if it cannot read it, cannot copy the edit, or finds a sixth edit after five copies.
- **Harm:** A user's edit disappears without a message, or the user is told about an edit nobody made, or a save never ends.
- **Bounds and exclusions:** Example tests only: the state machine in `tests/phase2_transcript.rs` has no operation for such an edit. `TranscriptLifecycle.tla` covers the crash states (`LateEditKept`). An edit in the short gap between the comparison and the rename is lost, and the copy of a file that is being written in place can be incomplete. `load_if_edited` still takes what a failed save left for an edit. `an_edit_through_a_memory_mapping_is_found` runs on Unix only. It is there because a check of the size and times of the file misses that edit; it waits three seconds, so that such a check would trust them. `a_file_that_may_not_be_read_is_not_replaced` does nothing as root.
- **Scratch breaks (each verified to fail, then reverted):**
  - In `write_transcript`, skip `edit_to_keep`, or skip the copy. `an_edit_right_before_a_save_is_kept_and_reported` and most of `late_edit_tests` fail.
  - In `write_transcript`, compare only before the first copy. `an_edit_right_before_a_save_is_kept_and_reported` and `a_save_gives_up_on_a_file_that_keeps_changing` fail.
  - In `write_transcript`, drop the limit. `a_save_gives_up_on_a_file_that_keeps_changing` fails.
  - In `write_transcript`, do not add the hash to `on_disk` before the rename. `what_a_failed_save_left_is_not_an_edit` fails.
  - Make `settle_failed_write` do nothing, or let `read_live` keep the hashes of what the file does not hold. `an_older_version_that_is_put_back_is_an_edit` fails.
  - In `edit_to_keep`, pass `false` instead of `self.pins_unsaved`. `unsaved_adoption_reformat_keeps_pinned_snapshot` fails.
  - In `look`, read a pipe too. `a_signal_during_the_save_after_sighup_ends_the_process_once_saved` in `tests/phase6_rpc.rs` fails.
  - In `Agent::commit`, report only after a save that worked. `a_replaced_edit_is_reported_when_the_save_fails_afterwards` fails.
  - Skip the read if the size, inode and times of the file are those from the last read. `an_edit_through_a_memory_mapping_is_found` fails (seen with the store at `32d333e`, which did that).

### Phase 3: SSE chunking equivalence
- **Property:** `chunking_never_changes_frames` generates LF or CRLF SSE byte streams (optional BOM, `data`, `event`, `id`, comment, blank, and `event: ping` lines, multi-byte UTF-8, with or without a trailing newline) and splits them at arbitrary byte offsets, including inside `\r\n`, inside multi-byte characters, and inside the BOM. The `Vec<SseFrame>` must equal single-chunk delivery. Unit tests cover keepalive `ping` not leaking, BOM stripping, byte-by-byte UTF-8, EOF flush, and distinct idle-timeout and cancel errors.
- **Harm:** A split-sensitive framer corrupts or drops provider events depending on TCP chunking, or tags a frame with a stale event name.
- **Bounds and exclusions:** Default 256 proptest cases, up to 20 lines of up to 6 text atoms. Bare `CR` is out of scope (the parser does not support it).
- **Scratch break (verified to fail, then reverted):** In `SseReader::flush_eof`, return `None` instead of flushing `data_lines`. `data_at_eof_without_blank_line_is_flushed` fails.

### Phase 3: `canonicalize_json` and `pair_calls`
- **Property:** `canonicalize_is_idempotent_permutation_invariant_and_lossless` generates nested JSON (objects, arrays, scalars) and checks that canonicalizing twice equals once, that rotating or reversing every object's keys first gives byte-identical output, and that the result equals the input as a value (nothing dropped or changed). `canonicalize_keeps_unknown_vendor_fields` inserts a random `*_vendor` field and checks it survives intact with sorted top-level keys. `pair_calls_closes_every_call_in_order_and_is_idempotent` generates item lists mixing `function_call` (ids `c0` to `c3`), `function_call_output`, `message`, and `reasoning` items, and checks that `open_calls(&pair_calls(items))` is empty, the original items remain an in-order subsequence, and a second pass changes nothing.
- **Harm:** A non-canonical or lossy `input` busts the prompt cache or drops vendor fields; an open call makes the API reject the request (HTTP 400, "No tool output found").
- **Bounds and exclusions:** Default 256 cases, JSON depth 4 with at most 4 keys per object from a 10-key alphabet, up to 13 items and 4 call ids. `canonicalize_json` sorts by UTF-8 byte order of keys. The Anthropic and Chat `pair_calls` are covered under Phase 5 below.
- **Scratch break (verified to fail, then reverted):** In `build_body`, map `ctx.tools` through `canonicalize_json`. `golden_wire_sorts_input_but_not_tools` fails (`tools[].parameters.properties` reorders).

### Phase 7: where compaction cuts, and how it is saved and undone
- **Property (cut):** `a_cut_never_splits_a_group_and_keeps_the_recent_part` generates histories in all three wire formats (reasoning, texts, up to 3 parallel calls, ids that are used again, status lines, user messages) and a size to keep. `cut_point` never separates a call from its result or splits the output items of one response, keeps at least that size and the last thing the model said, and keeps no more than needed.
- **Property (save and undo):** The compacted history is saved as a pending edit, `meta.json` first. `prev_cache_anchors` and the Stage 1 marker of an edit that was pending already stay, and `edit_grew_context` stays only above the accepted size. An edit that lands before the final rename wins. `a_crash_while_a_compacted_history_is_saved_loses_nothing` (`src/agent.rs`) and `a_crash_while_an_undo_is_saved_loses_nothing` stop after each write: a restart finds the history from before or the compacted one, and `last_good` is unchanged. An undo restores the items, the flags and the anchors from before, plus what was added since.
- **Harm:** An orphaned tool result makes the API reject the request, or a rejected compaction loses the user's edit or messages, or an overflow reverts a wrong edit, or stale anchors mark a prefix that is not cached.
- **Bounds and exclusions:** 256 cases, up to 11 responses of up to 600 characters per part. The state machine in `tests/phase2_transcript.rs` has no compaction; the cases above are example tests, and `RecoveryCascade.tla` covers the order of the recovery steps. Between the comparison and the rename a very short moment remains in which an edit is lost.
- **Scratch breaks (each verified to fail at `308d55a`, then reverted):**
  - In `cut_point`, skip `splits_group`. The property test fails (and adds a seed to `proptest-regressions/extensions/compaction.txt`; restore that file).
  - In `replace_items`, drop the `self.saved_len = ...` update. `a_compaction_that_cannot_be_saved_keeps_the_boundary_of_the_tail` fails. Only this one, because a save that works sets `saved_len` again.
  - In `replace_items`, always take the current anchors, clear the Stage 1 marker, or keep `edit_grew_context` whatever the size. `a_compacted_edit_grew_the_context_only_above_the_accepted_size` fails each time.
  - In `compact`, skip the first `save_meta`. `a_crash_while_a_compacted_history_is_saved_loses_nothing` fails.
  - In `compact`, skip the comparison before the rename. `an_edit_right_before_the_compacted_history_is_written_wins` fails.
  - In `undo_compaction`, always end clean. `undoing_a_compaction_brings_back_the_pending_edit` and `a_crash_while_an_undo_is_saved_loses_nothing` fail.
  - In `rewrite_items`, leave `before_compaction` as it is. `a_repair_also_reaches_what_an_undo_brings_back` fails.

## How to run

```bash
cargo test --test phase2_transcript
cargo test --test phase3_responses
cargo test --test phase5_providers
cargo test --lib late_edit
cargo test --lib replaced_edit
cargo test --lib right_before
cargo test --lib unusable_file
cargo test --lib compact
cargo test --lib undo
cargo test --lib a_cut_never
cargo test --test phase7_extensions
# Replay a shrunk failure: proptest writes tests/phase2_transcript.proptest-regressions
cargo test --test phase2_transcript transcript_state_machine
```

### Phase 4: provider error golden table
- **Property:** `provider_error_table` (`tests/phase4_loop.rs`) feeds every entry of `tests/fixtures/provider_errors.json` (OpenAI Responses, Anthropic, Chat Completions, and OpenRouter error bodies, each with its `source` and the session facts around it) to `cascade_step` and requires the entry's `expected_step` (1 to 8). It also requires an entry for every step and for every provider. Near misses are entries too: `"this model does not support image input"` is not step 1, an overflow after a shrink edit is step 2 not 3, a TPM rate limit is step 8 not 2, and a spent quota is step 7 even with an edit pending. The loop tests in the same file run the steps end to end against the mock server (rollback in two stages, growth-aware overflow, in-place image strip, fail-fast config errors, the stop on contradictory errors).
- **Harm:** Breaking this sends a parameter error to rollback (reverting a valid edit), sends an image rejection to step 1 (killing a recoverable run), or treats a history rejection as a config error.
- **Bounds and exclusions:** The bodies are reconstructed from the documented error shapes and widely reported wording, not captured from live calls (see `tests/fixtures/README.md`). The Anthropic and Chat bodies exercise the classifiers, not provider code.
- **Scratch breaks (each verified to fail, then reverted):**
  - In `ModelError::is_non_history_config_error`, also match any message containing `model`. `provider_error_table`, `image_input_unsupported_reaches_strip_images_not_step_one`, and `image_input_unsupported_rolls_back_when_an_edit_is_pending` fail.
  - Make `thinking_lost_its_prefix` always false. `provider_error_table` and `an_edit_before_a_thinking_block_is_kept_and_the_thinking_removed` fail.
  - Make `is_unretryable_quota` always false. `classify_never_retries_quota_exhaustion_but_retries_rate_limits` fails.
  - Make `is_request_too_large` also match a token overflow. `only_a_request_with_too_many_bytes_counts_its_images` fails.
  - Let a single request retry. `a_single_request_is_never_followed_by_another` fails.

### Phase 5: Anthropic wire, cache breakpoints, SSE, and pairing
- **Property:** `tests/phase5_providers.rs` (`anthropic` module) checks, against `build_body` and the mock server: the headers (`x-api-key`, never `Authorization`, no `anthropic-beta`) and an explicit integer `max_tokens`; adaptive thinking on 4.6+ and 5.x and `budget_tokens < max_tokens` on 3.7 and 4.5; string-content normalization and the drop of unsigned `thinking`, empty `redacted_thinking`, blank `text`, and empty messages; recursive removal of stale `cache_control` (so at most 4 markers and no mixed TTLs); no explicit breakpoints under 2 messages and no underflow in the downward walk; sticky, stride (`20` for 22 to 41 messages, `40` for 42 to 61), and previous-anchor slots across 45+ messages for the 512, 1024, 2048, and 4096 token minimums, with anchors mapped through dropped items, pruned on edit, and restored on rollback and resume; one-hour TTL ordering; byte-identical `user` prefixes across follow-ups; `usage.cache_creation` billing; the SSE replays (text, thinking with signature, `tool_use`, `max_tokens`, `refusal`, error) and non-stream completeness checks; `pair_calls` merging into a partial `user` message; `max_tokens` blocking only unfinished `tool_use` blocks; and `refusal` staying `Completed`.
- **Harm:** A stale or extra `cache_control` marker, an unsigned `thinking` block, or an unpaired `tool_use` makes the API answer HTTP 400. A misplaced breakpoint silently loses the prompt cache. A cut-off `tool_use` that runs executes a command with truncated input.
- **Bounds and exclusions:** Fixtures are synthetic (see `tests/fixtures/README.md`), so request shapes are checked against the documented API, not a live call. The estimated token count for the sticky slot is characters / 4. Chat Completions is covered in the next section.
- **Scratch breaks (each verified to fail, then reverted):**
  - In `wire_message`, skip `strip_cache_control_keys`. `pre_existing_cache_control_is_stripped_so_markers_never_exceed_four` fails.
  - Skip the `always_thinks` check when the effort is off, or the `thinks_unless_disabled` one. `effort_off_disables_thinking_only_on_models_that_need_and_accept_it` fails.
  - In `AnthropicProvider::pair_calls`, never merge into the following `user` message (`Some(user) if false && ...`). `pair_calls_merges_into_a_partial_user_message` fails.

### Phase 5: Chat Completions wire, SSE, and pairing
- **Property:** `tests/phase5_providers.rs` (`chat` module) checks, against `build_body` and the mock server: the headers (`Authorization: Bearer`, and `x-session-id` on `openrouter.ai` only); the SSE replays (text, interleaved `tool_calls` with a Gemini `thought_signature`, OpenRouter `reasoning_details`, `length`, a mid-stream error) and the non-stream completeness checks; that a stream needs `[DONE]` or a `finish_reason`, and that one which drops or hangs after `finish_reason` still counts; `length` blocking only calls whose arguments are not a complete JSON object; the single retry without `stream_options`, which later requests remember and the trace records; dropped empty `assistant` turns, `content: null` sent as `""`, `tool` content flattened to text, and `reasoning_content` backfill; `path` images and malformed image wrappers; two cache markers for Claude on OpenRouter; and byte-identical `messages` after every object's keys are reversed, with `tools` untouched (`golden_wire_sorts_messages_but_not_tools`, `shuffled_transcript_keys_and_follow_ups_keep_the_wire_prefix`). Two proptests check that `ChatProvider::pair_calls` closes every call, keeps the original order and is idempotent, that no `user` message directly follows a `tool` message on Mistral, and that `mistral_ids` is collision-free. `tests/phase4_loop.rs` runs the loop, the `no_tools` guard and `inflight.json` recovery with Chat messages.
  Also checked: a call id an earlier turn used is renamed, a bad chunk after `finish_reason` does not lose the reply, calls in one array without an `index` stay separate, an in-stream `413` is an overflow and is not resent, and `reasoning_effort` is `none` with tools from GPT-5.4 on and absent for unrecognized models on unknown hosts.
- **Harm:** An open call, a `null` content or an unknown field makes the host answer HTTP 400 on every later request. A lost `thought_signature` or `reasoning_details` breaks the tool turn on Gemini or Claude. A cut-off call that runs executes a truncated command. Unstable key order silently loses the prompt cache.
- **Bounds and exclusions:** Fixtures are synthetic, and the per-host rules (effort fields, strict hosts, backfill) follow documentation, not live calls. Default 256 proptest cases, up to 12 items and 5 call ids. `pair_calls` does not remove a `tool` message that answers no call.
- **Scratch breaks (each verified to fail, then reverted):**
  - In `wire_messages`, return `messages` without `canonicalize_json`. `golden_wire_sorts_messages_but_not_tools` and `shuffled_transcript_keys_and_follow_ups_keep_the_wire_prefix` fail.
  - In `ChatProvider::digest`, tag every call when the status is `Incomplete`. `length_blocks_only_the_truncated_call` fails.
  - In `wire_messages`, skip `bridge_tool_to_user`. `mistral_gets_short_ids_and_a_bridge` and `pair_calls_closes_every_call_in_order_and_is_idempotent` fail.
  - In `unanswered`, let any later `tool` message answer a call (`items[start + 1..]`). `results_pair_with_their_own_turn` fails.
  - In `ChatProvider::send`, do not set `no_stream_options`. `stream_options_are_dropped_after_one_400_and_stay_dropped` fails.

## Judging failures and updating the suites

1. **Never weaken an assertion to make a failing test pass.** Shrunk proptest output is the shortest op sequence; replay it by hand against `docs/design-spec.md` section 4.
2. **Real bug or model drift:** If the sequence can happen against the real code, it is a bug (state the harm in one sentence). If the model's expectation contradicts the design spec, fix the model.
3. **Moving `sync_commit`:** Advance it only after `cargo test --test phase2_transcript` passes and you re-ran the scratch breaks above against the new code and saw each fail. Commit verification updates separately from product code.
4. **Adding later phases:** Add a section per phase with its test file, property, harm, bounds, and scratch break, matching the Phase 3 to 7 rows of `docs/verification-plan.md`.
