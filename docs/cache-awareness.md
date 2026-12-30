# Cache timing: savepoint before expiry, resume fresh when cold

Status: accepted, 2026-12-20. The cache clock, the `cache_expired` event, both decisions, `transcript digest`, `trace body`, the idle countdown, the interactive 1h TTL, and the live cache entries are built and described in [design-spec.md](design-spec.md#cold-sessions); the rest is not yet built (keep-alive is deferred) and not yet reflected there or in [implementation-plan.md](implementation-plan.md). A live test has confirmed the assumption behind the live entries, see [Live cache entries for edits](#live-cache-entries-for-edits-optional).

**Summary.** Barehand tracks when each session's prompt cache expires and makes two decisions with it. Shortly before an idle session's cache expires, it decides whether to ask the model for a savepoint. When the user prompts into a session whose cache has expired, it decides whether to resend the session as usual or continue in a fresh session that reads the old transcript with `bash`. Both decisions are plain code over numbers barehand already records. The only model call they add is the savepoint turn itself.

## What exists today

The spec's caching work keeps the request prefix byte-stable and places breakpoints so each turn reads the previous one from cache. Most of it is standard prefix caching that any harness does. The parts specific to barehand exist because the model can edit `transcript.json`: breakpoint anchors that survive edits, extra breakpoints for tail edits and collapses, sorted JSON keys on the wire, and diffing of unexpected misses. All of it assumes the next request arrives within the TTL. Nothing in the spec looks at the time between requests, and returning to a session always resends the whole transcript.

## Why time between requests matters

On Anthropic, the first request after the cache expires writes the whole context again at the write rate: 2x input for the 1h TTL, 1.25x for 5m. A 300k-token session costs about 600k input-token equivalents on its first message back, before the model does anything. Measured over 40 interactive Claude Code sessions of one user (December 2026, main thread, deduplicated by message ID):

- 92% of cache-write tokens (124M of 135M) were misses where an earlier prefix was not reused.
- 83M of those followed gaps of 5 minutes to 1 hour, caused by a 5-minute TTL. A 1h TTL removes this group.
- 41M followed gaps over 1 hour. No TTL setting removes this group. The two decisions below target it.

## The cache clock

Both decisions read one estimate.

- Add `last_cache_ttl_s` to `.state/meta.json`, set after each accepted call from the TTL the request wrote (the `usage.cache_creation` breakdown on Anthropic, `prompt_cache_retention` on OpenAI), falling back to the configured TTL when the call wrote nothing.
- Every cache read resets the provider's timer, so expiry is `last_call_ts + last_cache_ttl_s`. A running turn keeps the cache warm, so the clock only matters while the session is idle.
- A pure function in `barehand-core`, `cache_state(now, last_call_ts, ttl_s) -> Warm { secs_left } | Cold { secs_since } | Unknown`.
- The clock returns `Cold` when the next request would use another provider, model, or `prompt.md`, or on Vertex AI another project or location, than the last accepted call, which `.state/meta.json` records as `last_request`. Without that record it is `Unknown`. A fork copies the clock and the record, so the same rule decides whether it can use the parent's cache.
- The clock returns `Cold` when `meta.version` differs from the running binary, because a changed tool schema or `prompt.md` template breaks the byte match regardless of time.
- OpenAI's in-memory retention has no published TTL, so OpenAI sessions without `24h` retention report `Unknown` once a few minutes pass. Both decisions do nothing on `Unknown`.

One clock is enough for an idle session. Anthropic keeps one cache entry per breakpoint, each with its own timer that resets when a request reads that entry or a longer one that contains it. But every breakpoint in the last request (the end of the conversation, `msg[0]`, the stride milestone, the previous-turn anchor) was read or written at `last_call_ts`, so every entry that matters expires at the same moment. Older entries that the last request did not read, such as those of an edited history, expire sooner and cannot help a return anyway. Per-entry timing matters only for edits during a session (see "Live cache entries for edits").

This is an estimate. A provider can evict early, which shows up afterward as a `cache_expired` or `unexpected_cache_miss` journal event.

Costs below use `C` for the session's context in tokens, `S` for a fresh session's startup (system prompt, tools, and `msg[0]`), and `w` for the cost of a cache write as a multiple of the input rate. `w` comes from the model's pricing entry (`cache_write` or `cache_write_1h` divided by `input`), so it follows the provider: 2.0 for Anthropic's 1h TTL, 1.25 for its 5m TTL, and 1.0 for OpenAI, which bills cache writes at the uncached input rate.

## Decision 1: at expiry, savepoint or let it lapse

While an interactive session is idle, barehand schedules a check at `expiry - savepoint_lead` (default 3 minutes, early enough that the request lands while warm). The check asks for a savepoint only when all of these hold:

1. The session would resume fresh if it went cold, by the rule in decision 2 (`C > resume_fresh_tokens_with_savepoint`, since a savepoint would then exist). A savepoint exists to make the fresh path cheap and accurate, so when a cold return would reopen anyway, it isn't worth writing.
2. The session is idle, not `done` or stopped.
3. There has been activity since the last savepoint attempt. Barehand records `savepoint_attempt_turn` in `meta.json`, the value of the monotonic `meta.turn` counter right after each attempt (whether the model wrote a savepoint, declined, or returned a truncated, empty, or rejected reply), and the condition is `meta.turn > savepoint_attempt_turn`. Transcript length would not work: the model can shrink its own transcript, so new work can leave it shorter than at the last attempt. Recording the counter after the attempt excludes the attempt's own turn, so a decline does not qualify the session again at the next expiry. Without this, a declined savepoint would refresh the cache and the next check would fire again, turning declines into repeated paid refreshes.
4. No user input is queued.

When they hold, barehand sends a harness note as a user message (kept in the transcript only with a usable reply, so that a note without an answer does not confuse the next turn) and runs a dedicated single-request savepoint path (not the normal `run_turn` loop):

```text
[harness] the prompt cache for this session expires in about 3 min. If this work could be picked up later, reply with a savepoint and no tool calls. Start with the line <!-- savepoint -->, then: goal, current state, decisions and why, what was ruled out, next step, open questions, key paths. If there is nothing worth saving, reply "no savepoint".
```

The harness decides whether asking is worth the cost. The model decides whether there is anything to save, since it knows whether the work is finished. The savepoint path keeps `tools` and thinking configuration unchanged on the wire so the prefix hits the cache, never dispatches tool calls (discarding any response that emits tool calls instead of appending unpaired calls), and disables `incomplete` and empty-reply continuations so the check makes at most one request. Each attempt still updates `savepoint_attempt_turn`, so a rejected, empty, or truncated reply does not re-fire at the next expiry. The request reads about `0.1 * C` plus a few thousand output tokens, against `w * C` for a cold return. For a 300k session on the 1h TTL that is roughly 45k equivalents against 600k.

A user prompt that arrives during the savepoint turn waits for it.

This is a model turn the user did not type, which design constraint 4 limits. It is visible in the transcript and the meter, and it is governed by `auto_savepoint` in `config.json`: off by default, so barehand spends nothing while the user is away unless asked to, and always off in headless runs, where sessions do not sit idle. The `savepoint_check` and `resume_decision` events show whether a different default would pay off.

**Deferred third choice: keep-alive.** Not planned for now: the 1h TTL and fresh resume cover most cases, and `cache_expired` events will show whether short absences still cost much. The design, if it is needed: with `keep_alive.max_idle` set (for example `"4h"`, off by default), barehand can refresh the cache instead of letting it lapse: it resends the last accepted wire body plus a one-line user message and discards the response. The refresh keeps the thinking configuration unchanged, since changing it invalidates cached messages, and sets `max_tokens` to the smallest value that configuration accepts. Adaptive thinking (Claude 4.6+ and 5.x) and requests without thinking can use a small value. Legacy `budget_tokens` thinking (Claude 3.7 and 4.5) requires `max_tokens` above the budget, which would let a refresh think at full cost, so keep-alive is disabled for those configurations. Phase 7 verifies, per provider, that a refresh reads the cache (`cached_tokens` near `C`) before enabling it. Each refresh reads about `0.1 * C`. On the 1h TTL that breaks even against a cold return after about 20 hours of idling, assuming the user returns. Refreshes never touch `transcript.json`, each is logged as a `keep_alive` journal event and counted in `cost_usd`, and they stop at `max_idle`, at `--max-cost`, or when the process exits. When both are enabled, the savepoint comes first and refreshes follow.

## Decision 2: prompting into a cold session, reopen or resume fresh

The check runs when the user submits a prompt to a session whose `cache_state` is `Cold`: an interactive session left open overnight, `barehand -c`, or `barehand --resume <prefix>`. It compares two estimates:

- **Reopen:** `w * C`. Exact, since the model sees everything it saw before.
- **Fresh:** `w * (S + R)`, where `R` is what the model reads from the old session before it can act. With a savepoint, the Claude Code version of this measured `R` at about 18k tokens; without one it is larger, and the estimate assumes 40k.

Fresh wins when `C` is above a limit that depends on whether the old session has a savepoint: `resume_fresh_tokens_with_savepoint` (default 100,000) or `resume_fresh_tokens` (default 150,000). Without a savepoint, a fresh session reads more and can miss detail, so the saving has to be larger. Both defaults are assumptions to tune from the `resume_decision` events below.

When reopen wins, the prompt goes to the old session as usual.

When fresh wins, barehand swaps sessions in place (unless the old session has already reached `max_cost_usd`, in which case it stays stopped):

1. It creates a new session whose first-message `<context>` block gains one section, fixed at creation so the prefix stays immutable:

   ```xml
   <prior_session id="..." dir="..." transcript="..." journal="..." trace="..." items="412" context_tokens="310000" last_active="...">
   the latest savepoint, verbatim, if one exists
   </prior_session>
   ```

2. The user's prompt becomes the new session's first user message, after the context block.
3. The new session's `session.json` records `resumed_from`, and the old session's records `continued_in`, so `-c` and the session list follow the chain. The new session's `meta.json` also records `prior_cost_usd` carried from the old session's total chain spend (`prior_cost_usd + cost_usd`), and `--max-cost` checks `prior_cost_usd + cost_usd >= max_cost_usd` so an automatic switch never resets the cost budget.
4. The meter reports the switch: `[harness] cache expired 3h ago; continued in a fresh session (reopen ~620k tok, fresh ~40k tok)`. Typing `/reopen` before the fresh session has run any tool call returns to the old session, adds any `cost_usd` already spent by the fresh session to the old session's `prior_cost_usd`, and resends the prompt there at the reopen cost. `/reopen` does not work while a turn runs, so a running turn is interrupted with `Ctrl-C` first. Once the fresh session has run a tool call, `/reopen` is refused: the old transcript has no record of that work, so replaying the prompt there could repeat actions that are not idempotent, and cancelling a turn does not undo commands that already ran. The user can still open the old session explicitly with `--resume --full`.

The model reads the old session with `bash`, the same way it reads its own transcript. `transcript.json` alone is not a full record, because the old session may have edited or collapsed it, and the file holds only the latest version. Two other sources cover what is missing. `log/journal.jsonl` is append-only and keeps every user text message, assistant reply, tool call, tool result, and `transcript_edit` summary, with full tool output in `log/outputs/`, though it records only counts and size estimates for transcript edits and image attachments. The external call trace stores every request exactly as sent, so it is the lossless source needed to reconstruct earlier conversation states, including edited text and images that were later collapsed. A read-only `barehand trace body <session> <n>` subcommand prints request `n` through `TraceReader::body`. `<prior_session>` names all three paths so a fresh session can recover what a collapse removed. Two published results back searching raw history over building a memory layer. In "MemoryTax: The Bitter Lesson of Agent Memory" (Zedong Peng), coding agents searching raw history with a strong model beat pre-built memory systems on LoCoMo at under half the cost of full context. In ["The bitter lesson for agent memory"](https://hatchery.build/blog/the-bitter-lesson-for-agent-memory), an agent with SQL and full-text search over its raw event log matched or beat specialized memory products, with the gap growing as history grew. Both measured recall rather than task resumption.

To keep reads small on large transcripts, the binary adds `barehand transcript digest <session> [--from <idx>]`. It prints user prompts, assistant text capped at 2,000 characters, tool calls as command lines, and tool errors, each prefixed with its item index, and is built at read time, never stored. In the Claude Code version, the digest came to 2 to 4% of the transcript.

In headless runs, `--on-cold <reopen|fresh|fail>` makes this decision, defaulting to `reopen` so existing scripts behave the same. `--fresh` and `--full` force either path in any mode. This differs from `--fork`, which copies the whole transcript. A fork reads the parent's cache while that is warm if its provider, model, and `prompt.md` are unchanged, and pays the full write otherwise. The built-in prompt (with tools) and the `prompt_cache_hint` note contain the path of `transcript.json`, which differs in a fork, so with either a fork always pays the full write.

## How the decisions fit together

Decision 1 uses decision 2's limit for sessions with a savepoint, so a savepoint is written only for sessions that will resume fresh. Decision 2 then starts from that savepoint, which is the cheapest and most accurate starting point a fresh session can have: it was written by the session itself, with its full context, while the cache was warm. A session that went cold without one still resumes fresh, with a larger `R`.

## Live cache entries for edits (optional)

The model can edit its own transcript, and what an edit costs depends on the nearest live cache entry before the first changed item: the provider reads up to that entry and writes everything after it. Knowing which entries are live tells the model which edit points are cheap, such as collapsing back to the 20-message milestone instead of item 23.

This needs no new state. The call trace already records each request's `cache_points`, and `model_call` journal entries record which requests the provider accepted, and when. Because the trace writes each request before transmission, it also contains rejected calls that never refreshed the provider's cache. A pure function, `live_entries(trace, accepted, now)`, considers only confirmed successful calls (ignoring rejected requests), takes for each prefix the last time an accepted request placed a breakpoint there or read a longer prefix while the entry was alive, adds the TTL the entry was made with, and returns the entries still within it, with item index, prefix tokens, and seconds left. Deriving it on demand avoids a second copy in `meta.json` that could drift from the trace.

Two uses:

- **For the model:** a read-only `barehand cache points` subcommand prints the live entries, so the model can check before an edit which boundary will hit the cache.
- **For diagnostics:** an edit turn is excluded from `unexpected_cache_miss` today. With `live_entries`, the harness can log whether the miss was expected (the entry before the edit had expired, or none existed within the 20-block lookback) or a real surprise.

The result is an estimate, like the clock: early eviction and the lookback window both blur it. It rests on one assumption: that reading a prefix also refreshes every shorter entry inside it that is still alive. Anthropic's prompt caching guide says so about blocks that were marked on an earlier turn, and the live test (see [Verification](#verification)) confirmed it on 2026-12-22 with `claude-sonnet-5-6`: an entry was read more than 5 minutes after its last direct read, with a TTL of 5 minutes, while only longer prefixes were read in between. A control entry that nothing read had expired by then, so entries do not simply outlive their TTL. If this ever changes, `live_entries` reports too many live entries.

How far a request read is only known in tokens. An entry counts as refreshed if it is certainly inside that: if a request of the same frame that starts with its prefix had no more input tokens than were read.

## Supporting changes

- **1h TTL by default in interactive mode.** Headless stays at `"5m"` for FreeHand parity. This removes the 5-minute to 1-hour group of misses and widens the window for decision 1.
- **Idle countdown in the interactive prompt** for sessions over their fresh-resume limit, such as `cache warm 12 min | 310k (31%) | $1.10`. UI only, no model call.
- **Journal events.** `cache_expired` (`gap_s`, `ttl_s`, `rewrite_tokens`, `rewrite_usd`), `savepoint_check` (which condition stopped it, or that it ran), and `resume_decision` (both estimates, the choice, and whether `/reopen` overrode it). Together they let the thresholds be tuned from real use.
- **`barehand sessions [--json]`** lists each session's status, context size, `cache_state`, and both estimates, reading only `meta.json`, `session.json`, and what `cache_state` compares with the last call: the configuration and `prompt.md`.

## Phases

| Item | Phase |
|---|---|
| Cache clock, `cache_state`, version check, `cache_expired` event | 4 (loop and meter) |
| Decision 2: cold-prompt check, in-place swap, `<prior_session>`, `/reopen`, `--on-cold`, `--fresh`; interactive 1h default; `barehand sessions` | 6 (interactive CLI) |
| Decision 1: idle timer and savepoint turn; `transcript digest`; idle countdown | 8 (UX) |
| Keep-alive | Deferred |
| `live_entries`, `barehand cache points`, expected-miss classification, `barehand trace body` | 8 (UX) |

## Verification

- `cache_state`: proptests that `Warm` becomes `Cold` exactly at `last_call_ts + ttl_s`, that `secs_left` never increases as `now` advances, and that a version mismatch is always `Cold`. Tests for another model, provider, or prompt, for switching back, and for forks.
- Decision functions as pure code in `barehand-core`, with table tests over `(C, S, w, cache_state, status, turns since the last savepoint attempt)`.
- `live_entries`: unit tests over recorded traces, and one live staged rollback on Anthropic to confirm the assumption above: 13 quick turns on the 5m TTL, then 4 turns 100 seconds apart, which read the stride milestone at message 20 directly, but the turn-level entry at message 22 only inside longer prefixes, for longer than its TTL. The test checks that each of these 4 turns read beyond message 22. It then rolls back to the first 24 items (a complete turn, so that the new user message is not merged with message 22) and checks that the request reads up to message 22. (With more turns, the milestone would move on to 40.) The control is a second session, whose entry is made after the last direct read of the one at 22 and which nothing reads: it must have expired by then. It passed on 2026-12-22 with `claude-sonnet-5-6` (commit f419cf8): the control read 0 tokens, and the last request read 19,744, where message 20 ends at 19,188 and message 22 at 19,748. A person has to run it, because it costs API credit and takes about 8 minutes:

  ```sh
  BAREHAND_LIVE_TESTS=1 cargo test --test live_smoke \
    live_anthropic_reading_a_longer_prefix -- --ignored --nocapture
  ```
- Savepoint turn: one request, `cached_tokens` near `C`, and no tool calls.
- Cross-process prefix stability: record a turn's wire body, restart the process, and assert the next request's prefix (with `cache_control` stripped) is byte-identical.
- Tier 3 benchmark: add a 70-minute gap to the scripted session and compare total spend and pass rate for reopen, fresh without a savepoint, and fresh with an automatic savepoint.

## Decisions (2026-12-20)

1. **Automatic savepoints** will be built, off by default (`auto_savepoint: false`). A turn the user did not start needs their consent.
2. **Fresh-resume limits** are 100,000 tokens with a savepoint and 150,000 without.
3. **Keep-alive** is deferred until logged `cache_expired` events show a need for it.
