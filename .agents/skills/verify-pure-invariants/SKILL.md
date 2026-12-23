---
name: verify-pure-invariants
description: "Verify barehand-core pure Rust invariants with Kani bounded symbolic proofs and cargo-mutants. Use whenever editing crates/barehand-core/src/ (pricing, truncation, image parsing, retry decisions, or Anthropic cache breakpoints)."
---

# Verify pure Rust invariants (`barehand-core`)

This skill runs Kani bounded proofs and mutation tests against the zero-dependency `crates/barehand-core` crate.

## Covered code and sync record

- **Status:** Phase 3 retry and Phase 5 cache breakpoints active. CI runs `cargo kani -p barehand-core` on every push and pull request.
- **sync_commit:** `69438b9` (all 18 harnesses pass with Kani 0.68.0; the five files with proofs have not changed since `3050c0c`)
- **Covered files and functions:**
  - `crates/barehand-core/src/pricing.rs`: `compute_call_cost` (`verify_cost_non_negative_never_nan`, `verify_cost_finite_within_bounds`, `verify_cost_split_write_billing`, `verify_cost_long_tier_switch`)
  - `crates/barehand-core/src/images.rs`: `sniff_image_mime`, `parse_image_dimensions`, `jpeg_step`, `jpeg_segment_end` (`verify_image_sniff_mime_total`, `verify_image_parse_png_gif_webp_total`, `verify_image_parse_jpeg_sof_terminates`, `verify_image_parse_jpeg_walk_small`)
  - `crates/barehand-core/src/truncate.rs`: `split_middle_utf8_bounds`, `split_middle_utf8`, `split_halves_utf8`, `middle_truncate_utf8` (`verify_bash_middle_truncate_utf8_bounds`, `verify_bash_middle_truncate_utf8`, `verify_split_halves_utf8`)

  - `crates/barehand-core/src/retry.rs`: `RetryState::on_error` and the backoff functions (`verify_retry_independent_bounds`, `verify_retry_localhost_and_fail_fast`, `verify_retry_reset_event_exact`, `verify_retry_backoff_and_budget`)
  - `crates/barehand-core/src/cache_points.rs`: `select_cache_breakpoints` (proved through its allocation-free core `select_into`), `prune_cache_anchors`, `validate_ttl_order` (`verify_anthropic_breakpoint_budget_cap`, `verify_anthropic_breakpoint_indices_valid`, `verify_anthropic_anchor_pruning_and_ttl_order`)
- **In the crate, without a Kani proof:** `cache_state.rs` (unit tests and `tests/cache_state_props.rs`), `resume.rs` and `savepoint.rs` (unit tests). `just mutants` covers all three.
- **Callers:** `classify` in `src/providers/retry.rs` picks the `RetryErrorClass` that `RetryState` gets. A spent quota and an error that failed validation are `Fatal`. A single request (`SendContext::retry_config`) runs the same loop with a budget of 0, so `on_error` refuses every retry: the budget test matters to savepoint and title requests too. `tests/phase3_responses.rs` and `tests/phase5_providers.rs` cover these callers.

## Properties and harm

### Phase 0: Cost accounting (`crates/barehand-core/src/pricing.rs`)
- **Property:** `compute_call_cost` never panics or underflows on `u64` subtraction, never returns `NaN` or negative cost for any `u64` usage counts and finite non-negative rates, stays finite for tokens up to `2^53` and rates up to `$1` per token, bills 5-minute and 1-hour cache writes without double-counting `cache_write_tokens`, and switches all rate components above `long_above`.
- **Harm:** A malformed provider usage payload crashes the harness mid-turn on integer underflow or corrupts `meta.cost_usd` with `NaN`, bypassing `max_cost_usd`.
- **Bounds and exclusions:** `verify_cost_non_negative_never_nan` is unbounded over `u64` counts; `verify_cost_finite_within_bounds` bounds token counts to `<= 2^53` and rates to `<= 1.0`. `verify_cost_long_tier_switch` proves the table choice in `active_rates` with concrete rates and `#[kani::unwind(3)]`, which bounds the recursive `Clone` and `Drop` of `Option<Box<CostRates>>`. That end-to-end comparison is not repeated with symbolic rates, because symbolic `f64` arithmetic plus unbounded recursion ran for over 10 minutes. Excludes model string prefix stripping (`base_model()` in `src/config.rs`, covered by integration tests).
- **Scratch break:** Replacing the two `saturating_sub` calls in `plain_input` with `-` makes `verify_cost_non_negative_never_nan` fail.

### Phase 1: UTF-8 middle truncation (`crates/barehand-core/src/truncate.rs`)
- **Property:** `split_middle_utf8_bounds`, `split_middle_utf8`, and `split_halves_utf8` land exclusively on UTF-8 char boundaries, never panic, preserve input verbatim when `chars <= max_chars`, preserve the seam between pre-split head/tail halves, and preserve exact `head_chars + tail_chars == max_chars` when truncated.
- **Harm:** Multi-byte CJK or emoji command output crossing the truncation limit crashes the harness mid-turn and loses tool output, or byte-capped output places its omission marker at EOF instead of the byte-skip seam.
- **Bounds and exclusions:** `verify_bash_middle_truncate_utf8_bounds` checks all combinations of 0..=6 characters across 1-, 2-, 3-, and 4-byte UTF-8 widths (up to 24 bytes) with `max_chars <= 8`; `verify_bash_middle_truncate_utf8` checks `&str` slicing across empty, single-char, and mixed multi-byte literals with `max_chars <= 10`; `verify_split_halves_utf8` checks all pairs of representative halves with `max_chars <= 12`. Excludes the 4 MB file-seek I/O wrapper in `src/bash.rs` (covered by `tests/phase1_bash.rs`).
- **Scratch breaks:** Using `head_chars` as a byte offset in `split_middle_utf8_bounds` makes `verify_bash_middle_truncate_utf8_bounds` fail. Dropping `tail_surplus` from `kept_head` in `split_halves_utf8` makes `verify_split_halves_utf8` fail.

### Phase 2: Image header sniffing and dimension parsing (`crates/barehand-core/src/images.rs`)
- **Property:** `sniff_image_mime` returns `Some` only on exact PNG, JPEG, GIF, or WEBP signatures. `parse_image_dimensions` (PNG `IHDR`, GIF LSD, WEBP `VP8 `/`VP8L`/`VP8X`, JPEG SOF `0xFFC0..=0xFFCF` minus `0xFFC4`, `0xFFC8`, `0xFFCC`) never panics, indexes out of bounds, overflows, or loops forever, and returns only non-zero dimensions. The JPEG walker rejects segment lengths `< 2` (`jpeg_segment_end` returns at least `pos + 2`, at most `len`), so every iteration advances.
- **Harm:** A corrupt or crafted image referenced in `transcript.json` crashes or hangs the harness during adoption or edit classification.
- **Bounds and exclusions:** Slices up to 16 (`verify_image_sniff_mime_total`) and 48 bytes (`verify_image_parse_png_gif_webp_total`). `verify_image_parse_jpeg_sof_terminates` proves a single `jpeg_step` over any buffer up to 64 bytes (each step moves strictly forward within bounds; the proof is bounded to `len <= 64`, and termination for any length is the general forward-progress argument, not something the harness checks above 64 bytes); `verify_image_parse_jpeg_walk_small` runs the full loop over up to 24 bytes with `#[kani::unwind(26)]`. A fully symbolic 64-byte walk took about 220 s, so do not go back to it. Signature matching uses a byte-wise loop instead of slice `==`, because the `memcmp` lowering did not finish in 10 minutes. The PNG/GIF/WEBP harness forces the signature prefix onto the symbolic buffer so each parser is reached. Excludes filesystem checks, snapshotting, and base64 in `src/images.rs` (covered by `tests/phase2_images.rs`).
- **Scratch break:** Removing the `seg_len < 2` check in `jpeg_segment_end` makes `verify_image_parse_jpeg_sof_terminates` fail.

### Phase 3: Retry decisions (`crates/barehand-core/src/retry.rs`)
- **Property:** `RetryState::on_error` keeps the request, stream, and JSON counters independently bounded (finite-class retries never exceed `request_max + stream_max + 1`), fails TLS certificate errors, non-retryable errors, and `Retry-After > 600s` without consuming any counter, stops localhost `ConnectionRefused` at 3 attempts, sets `emit_reset == response_started` on every retry, and ends unbounded connection retries once `retry_budget_s` is spent. The backoff functions are total over `u32`.
- **Harm:** Nested retry loops cause `4 x 5 = 25` request storms, duplicate streamed text in interactive UIs, or hangs past `retry_budget_s`.
- **Bounds and exclusions:** Caps are `0..=5`; error sequences are at most 14 steps. `Retry-After` and jitter are drawn from representative values (none, 0, 10 s, 600 s, 600 s + 1 ms; 900/1000/1100 per mille) because fully symbolic `u64` multiplication in the jitter arithmetic pushed two harnesses past 60 s. The budget proof assumes `budget <= 300_000` ms. Excludes header parsing, error-chain walking, and `tokio::select!` cancellation in `src/providers/retry.rs` (covered by `tests/phase3_responses.rs`). Request backoff is capped at 60 s, which the plan leaves unbounded.
- **Scratch break:** Replacing `emit_reset: response_started` with `false` on the `NetworkDown` unbounded branch makes `verify_retry_reset_event_exact` fail.

### Phase 5: Anthropic cache breakpoints (`crates/barehand-core/src/cache_points.rs`)
- **Property:** Total `cache_control` markers never exceed 4 when `existing_count <= 4` (no explicit breakpoints once `existing_count >= 3`; for `existing_count` in `5..=8` the pre-existing markers already exceed 4 and the proof only shows none are added), every selected index is strictly below `wire_len - 1`, cacheable, and strictly ascending, nothing is selected when `wire_len < 2`, anchor pruning leaves sorted unique anchors `<= first_changed_idx`, and `validate_ttl_order` is true iff every 1h index is below every 5m index.
- **Harm:** More than 4 markers, markers on the wrong wire message after drops, or inverted TTL order cause HTTP 400 errors or silent cache busts.
- **Bounds and exclusions:** `verify_anthropic_breakpoint_budget_cap` and `verify_anthropic_breakpoint_indices_valid` use `wire_len <= 3` (`N` in the proof module), `existing_count <= 8`, strides 1 and 3 only, 2 anchors in `0..=255`, and monotonic maps with `None` holes (~35-45 s each). `verify_anthropic_anchor_pruning_and_ttl_order` uses up to 3 anchors in `0..8` and 3 slots with indices in `0..4` (~43 s). Milestone arithmetic with strides above 1 is unreachable at this bound, so it is covered only by unit tests and proptests. Larger sizes are not proved: `wire_len <= 4` took over 100 s, `<= 8` over 10 minutes. Symbolic stride (64-bit `%`), `Vec` output, and `sort` were the cost drivers, so the proofs call the array-based `select_into` and `insertion_sort`; do not go back to `Vec`/`sort_unstable` in that path. `tests/cache_points_props.rs` covers `wire_len <= 200`. Excludes JSON stripping of pre-existing `cache_control` keys.
- **Scratch breaks:** Removing the `wire_len < 2` guard, or replacing the `nearest_surviving_wire` call with `transcript_to_wire[a - 1]`, makes `verify_anthropic_breakpoint_indices_valid` fail.

## Mutants that the unit tests miss

`just mutants` runs only the unit tests of the crate, so it exits with an error while mutants are missed. At `69438b9` it misses 25 of 366 mutants (322 caught, 5 timeouts, 14 that do not build):

- **Same behaviour as the code (8):** `|` replaced by `^` in `be16`, `le16`, `be32`, `le24` and `parse_webp`, where the bits never overlap.
- **Caught by another check (6):** The three in `insertion_sort` (`verify_anthropic_anchor_pruning_and_ttl_order`), `<` for `>` in the budget test of `on_error` (`verify_retry_backoff_and_budget`), the guard on `unbounded_connection` (`verify_retry_independent_bounds`), and `wire_len <= 2` in `select_into` (`short_transcripts_skip_explicit_breakpoints_without_underflow` in `tests/phase5_providers.rs`).
- **Getters (8):** The four retry counters replaced by `0` or `1`. Not checked against other tests.
- **Caught by nothing (3):** `>=` for `>` in the budget test of `on_error` (a retry that ends exactly at the budget), the top four bits of the height in `VP8L` images, and `<=` for `<` on the length of a JPEG SOF segment (exactly 7 bytes).

## How to run

```bash
# Run all Kani proof harnesses on the zero-dependency core crate
cargo kani -p barehand-core

# Target Phase 0 cost proofs only
cargo kani -p barehand-core --harness verify_cost_

# Run automated mutation testing on barehand-core
just mutants

# Fast unit tests and strict Clippy (with cfg(kani) allowed via workspace lints)
just fmt-check && just lint && just test-core
```

## Judging failures and updating proofs

1. **Never weaken a proof assertion or shrink bounds to make a failing check pass.**
2. **Distinguish bugs from harness assumptions:** Inspect the concrete counterexample inputs Kani prints. If the inputs violate a real caller precondition that the function explicitly documents, tighten `kani::assume` and record the assumption above. Otherwise treat it as a real bug in `crates/barehand-core`, fix the bug in its own commit, and confirm the proof passes.
3. **Prove updated harnesses can still fail:** After modifying a covered function or proof, introduce a deliberate scratch break (for example replacing `saturating_sub` with `-` in `plain_input`), confirm Kani catches it, and revert the scratch break.
4. **Update `sync_commit`:** Advance `sync_commit` only after confirming all harnesses describe the code at the new commit and pass cleanly.
