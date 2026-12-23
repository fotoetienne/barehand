# Benchmark plan: barehand

This plan defines how to evaluate `barehand` empirically against [microsoft/FreeHand](https://github.com/microsoft/FreeHand), Pi, and Claude Code on real coding tasks, token efficiency, prompt-cache hit rates, and runtime overhead. It complements [docs/design-spec.md](design-spec.md) (architecture and wire contracts), [docs/implementation-plan.md](implementation-plan.md) (Rust modules and offline tests), and [docs/verification-plan.md](verification-plan.md) (formal models, Kani proofs, and property tests).

## 1. Why benchmarks are separate from verification

Unit tests, recorded SSE fixtures, TLA+ models, and Kani proofs confirm that `barehand` obeys its specification. They do not confirm that the harness performs as well as FreeHand, Pi, or Claude Code when driving a frontier model on real repositories. Subtle differences in `prompt.md`, tool descriptions, output truncation, or cache-breakpoint placement rarely trigger test failures, yet they shift pass rate, turn count, and dollar spend noticeably.

Run empirical benchmarks in three tiers so fast, free checks run on every commit while paid model evaluations stay bounded, controlled, and statistically meaningful.

## 2. Three-tier evaluation architecture

| Tier | What it measures | Harnesses compared | Cost and cadence |
|---|---|---|---|
| Tier 1: Deterministic harness and cache replay | Binary size, startup latency, container bootstrap time, RSS memory, Turn-1 prompt tokens, and wire-level cache-prefix preservation | `barehand`, FreeHand, Pi, Claude Code (overhead); `barehand` vs FreeHand (wire replay) | Free; runs in CI and before Phase 6 exit |
| Tier 2: Head-to-head Harbor task benchmarks | Real pass rate, cost per solved task, token usage, turns, wall-clock time, and crash rate in identical task containers | `barehand`, FreeHand, Pi, Claude Code | Dev slice (20 to 30 tasks, roughly $15 to $50 per run) at v1 candidate; full suite (`n = 3` repeats) at v1 release |
| Tier 3: Interactive and long-horizon cache eval | Multi-turn cost and cache-hit retention with large `AGENTS.md` prefixes, pauses over 5 minutes, session resumes, and screenshot inspection | `barehand`, FreeHand, Pi, Claude Code | 10 scripted multi-turn tasks (roughly $20 to $40 per run) after Phase 6 |

### Tier 1: Deterministic harness and cache-replay microbenchmarks

Measure everything that does not depend on model sampling variance:

1. **Runtime footprint (`bench/overhead.sh`).** Record static musl binary size, cold process startup (`barehand --version` vs `python3` FreeHand startup vs Node-based Pi and Claude Code), container bootstrap time inside a minimal Debian or Alpine image without Python or Node preinstalled (`barehand` copies one binary with zero package installs, whereas FreeHand runs `apt-get install python3` and Node harnesses install a JS runtime), and peak RSS during a 50-turn mock-server run.
2. **Turn-1 fixed token overhead (`bench/prompt_tokens.py`).** Tokenize the exact first request sent by `barehand`, FreeHand, Pi, and Claude Code for an identical one-sentence task, comparing fixed system prompt plus tool-schema tokens (`barehand` and FreeHand target roughly 350 tokens).
3. **Deterministic wire-replay cache comparison (`bench/cache_replay.py`).** Drive `barehand` and FreeHand's Python runtime through the same scripted multi-turn scenarios against a local scoring mock server that computes exact longest-common-prefix (LCP) cache hits using Anthropic's and OpenAI's documented rules. Include five stress traces:
   - Append-only 40-turn run with no edits.
   - Mid-session restart and resume after turn 15.
   - User follow-up message immediately after a harness status line (catching FreeHand's Anthropic `system` to `user` role-flip bust).
   - Reused `screen.png` overwritten between turns 10 and 20 (catching disk re-read cache busts).
   - Model `jq -S` key-reordering edit on `transcript.json` and formatting-only pretty-print rewrites.

### Tier 2: Head-to-head Harbor task benchmarks

FreeHand evaluates through [Harbor](https://github.com/laude-institute/harbor) (`src/freehand/integrations/harbor.py`), which runs agents inside standardized Docker task containers with uniform grading. Harbor already supports Claude Code, Codex, FreeHand, and custom Python adapters, making it the cleanest apples-to-apples harness for comparing `barehand`, FreeHand, Pi, and Claude Code.

1. **Harbor adapter (`contrib/harbor/barehand_agent.py`).** Write a thin (~150-line) `BarehandAgent(BaseAgent)` adapter modeled on FreeHand's `harbor.py`:
   - Upload the prebuilt static musl `barehand` binary (matching container architecture, `x86_64` or `aarch64`), `prompt.md`, `config.json`, and `task.md` into the first writable session directory candidate (`/barehand`, `$HOME/.barehand/session`, `/tmp/.barehand/session`, or `/var/tmp/.barehand/session`). Skip Python or CA-bundle bootstrapping completely.
   - Launch `barehand --session <root>` inside the container, passing API credentials through container environment variables only.
   - Read `.state/meta.json`, `log/result.md`, `log/journal.jsonl`, and `transcript.json` back into Harbor's trial directory and populate Harbor's `AgentContext` token and cost fields.
2. **Two-stage benchmark suites.**
   - **Dev slice (20 to 30 tasks):** A fixed, stratified subset drawn from Terminal-Bench 2.0 (shell, build, debugging, and systems tasks well matched to a single-tool bash harness) plus 10 tasks from SWE-bench Verified (multi-file repository fixes). Use this fixed slice during late Phase 6 to detect regressions and run ablations cheaply.
   - **Release suite:** Full Terminal-Bench 2.0 (89 tasks) and a 100-task stratified sample of SWE-bench Verified, each run with `n = 3` independent repeats per harness so 3% to 5% single-run variance does not obscure real differences.
3. **Comparable competitor setups.** Run FreeHand via its official Harbor adapter, Claude Code via Harbor's built-in Claude Code adapter, and Pi via a thin Harbor adapter pinned to a recorded commit or npm version. Pin exact versions of every harness in `bench/manifest.json`.

### Tier 3: Interactive and long-horizon caching benchmark

Single-shot Harbor runs mask interactive caching regressions for four reasons: containers never resume, `msg[0]` has only a two-line `<environment>` header without `AGENTS.md` or skills, automated runs have zero human think-time pauses between turns, and headless runs have no human follow-up messages after a status line.

Build a 10-task scripted multi-turn benchmark (`bench/interactive_eval.py`) running on real repositories to test the interactive workload directly:

- Seed every repository with a realistic 4,000-token `AGENTS.md` and two local skills in `msg[0]`.
- Drive each task across 3 scripted user follow-up prompts (initial feature or bug fix, follow-up requirement change after inspecting output, and final cleanup or test hardening).
- Inject one simulated 6-minute pause between user turns (exercising `cache_ttl: "1h"` vs `"5m"` and OpenAI `prompt_cache_retention: "24h"`), one process restart and `--resume`, and one local screenshot inspection (`screen.png` updated between turns).
- Compare `barehand`, FreeHand, Pi, and Claude Code on pass rate, effective cache-hit percentage, and total dollar spend across the full multi-turn session.

The script is built; the comparison itself has not been run. `bench/interactive_eval.py run` prints the plan, and needs `--spend` to make paid calls. Its help text has the setup, and `ARMS` in the script the configurations: each harness with a 5m and a 1h cache where it has both, `barehand` with FreeHand's breakpoints, and the 70-minute pause from [cache-awareness.md](cache-awareness.md) with its three ways to go on. The choices that matter when reading its results:

- **One proxy counts for all harnesses.** Each session talks to the API through a local proxy, which reads the usage from the API's answers, applies `bench/prices.json`, and enforces the cost limit of the session. It also sees calls that a harness does not log, such as cache refreshes. The agents are not given the API key, but they run as the same user as the script, so use a key with a spending limit. The proxy also adds a session ID to the first tool description, so that parallel sessions cannot read or refresh each other's cache.
- **FreeHand's breakpoints are set by the proxy** (`barehand-5m-rolling`), since `barehand` has no such setting. It forgets them on a restart, as FreeHand does.
- **Harnesses stay open between prompts:** `barehand --rpc`, `freehand acp`, `pi --mode rpc`, and `claude -p` with streamed input. The one restart is therefore the only one. Claude Code runs without background commands, whose end would start a turn that no prompt asked for.
- **The ways to go on after 70 minutes are forced** with `--full` and `--fresh`, because these sessions are far below the size at which `barehand` would switch by itself. For the same reason, the arm with the automatic savepoint lowers `resume_fresh_tokens_with_savepoint`. The savepoint call also refreshes the cache, so after 70 minutes a real session could still be reopened warm; the arm measures the fresh session nonetheless. Its first prompt also runs in the interactive mode on a pipe instead of `--rpc`, because only that mode writes automatic savepoints, so the savepoint is not its only difference from `gap-fresh`.
- **Anthropic models only.** Claude Code has no others, and the TTL and the breakpoints exist only there.
- **The tasks** are in `bench/interactive_tasks.py`. A hidden check runs after the last prompt. `interactive_eval.py mock` goes through all steps with the installed harnesses and a mock model that applies a reference solution, without paid calls.

## 3. Experimental controls and ablations

Uncontrolled agent benchmarks are easy to misread. Enforce these six controls on every Tier 2 and Tier 3 run:

1. **Identical model and effort.** Lock the exact model snapshot ID (for example `claude-sonnet-4-6` or a pinned OpenAI snapshot) and identical reasoning effort (`high`) across all harnesses in a comparison batch.
2. **Identical containers, timeouts, and graders.** Use the exact same Docker images, per-task timeouts, and Harbor verification scripts for every harness.
3. **Normalized cost accounting.** Compute headline cost comparisons using one shared flat price table applied to each harness's logged token counts (plain input, cached input, 5m cache write, 1h cache write, and output), matching FreeHand's Harbor normalization so built-in price-table drift never skews results. Report actual API-billed cost alongside normalized cost. The table is `bench/prices.json`. It leaves out long-context rates, and `bench/dev_slice.py report` says so for each model that has them.
4. **Strict parity mode vs production mode.** Benchmark `barehand` in two explicit configurations on Tier 2:
   - **FreeHand parity mode:** `stream: false`, `prompt_cache_key: false`, `prompt_cache_hint: false`, `bash.description` omitted, matching FreeHand's Harbor adapter settings. This isolates whether the Rust implementation introduces any behavioral regression relative to FreeHand.
   - **Default mode:** `stream: true`, `prompt_cache_key: true`, `cache_ttl: "1h"` (Anthropic), `prompt_cache_hint: false` (headless default) or `true` (interactive default). This measures real-world cost and latency.
5. **Planned A/B ablations on the Tier 2 dev slice.** Measure each `barehand` design addition individually against FreeHand parity mode before making it default:
   - `prompt_cache_hint: false` vs `true`.
   - `bash.description` omitted vs included.
   - `cache_ttl: "5m"` vs `"1h"` on Tier 3 interactive pauses.
   - 4-slot Anthropic breakpoints vs FreeHand's rolling `request_ends[-3:]` on Tier 3 long sessions.
6. **Zero silent retries hiding infra noise.** Log API rate limits, transport errors, and container timeouts separately from model task failures so a provider outage during one harness's run is flagged rather than counted as a task failure.

## 4. Metrics, reporting, and failure analysis

Record one machine-readable summary per run under `bench/results/<run_id>/summary.json` (excluded from git; check in only curated milestone scoreboards under `bench/reports/`). Track these seven metrics for every harness:

| Metric | Definition | Why it matters |
|---|---|---|
| Pass rate (`pass@1`, mean and 95% CI) | Resolved tasks divided by total tasks across `n` repeats (bootstrap 95% CI) | Primary capability measure |
| Cost per solved task | Total batch USD divided by resolved task count | Captures both token efficiency and wasted spend on failed runs |
| Mean and median cost per task | Per-task USD (normalized and actual) | Prevents one runaway task from hiding typical spend |
| Effective cache-hit ratio | `cached_tokens / input_tokens` across turns 2 through N | Directly validates prompt-caching engineering |
| Token breakdown | Plain input, cached input, 5m write, 1h write, output, and reasoning tokens | Distinguishes cheaper caching from simply thinking less |
| Turns and wall-clock duration | Median and p90 turns and seconds per task | Captures batching efficiency and transport overhead |
| Harness error rate | Fraction of trials ending in `error`, crash, or unhandled timeout | Separates runtime bugs from model limits |

After every Tier 2 comparison, generate a paired task diff table listing tasks solved by FreeHand, Pi, or Claude Code that `barehand` missed (and vice versa). Inspect `log/journal.jsonl`, `transcript.json`, and the external `CallTrace` for every task in the regression bucket to classify whether the gap came from a harness bug (truncation, rollback, SSE drop, escaping, or cache miss) or ordinary model variance.

## 5. Success criteria

Define "as good as" concretely before running experiments so results are judged honestly:

- **Against FreeHand (parity plus interactive edge):**
  - Tier 1: Faster container bootstrap (zero Python install), lower RSS memory, identical Turn-1 token overhead (within 20 tokens), and equal or higher LCP cache hit rate across all five replay stress traces.
  - Tier 2 (FreeHand parity mode, `n = 3` repeats): Pass rate within the 95% confidence interval of FreeHand on the exact same model (no systematic deficit larger than 2 percentage points), cost per solved task within 5% or lower, and zero harness-crash trials.
  - Tier 3 (interactive): Measurably higher effective cache-hit ratio (target +15 percentage points or more across pauses, resumes, and status-line follow-ups) and lower cost per solved task than FreeHand.
- **Against Pi and Claude Code (competitive efficiency):**
  - Tier 1: Lower Turn-1 fixed token overhead and faster container startup than Node-based harnesses.
  - Tier 2 and Tier 3: Competitive pass rate on Terminal-Bench 2.0 and SWE-bench Verified at equal or lower cost per solved task on the same model. Document honestly any task classes where specialized file-editing tools or subagent delegation still give Claude Code or Pi an advantage, rather than hiding those slices.

## 6. Deliverables and schedule

Keep benchmarking lightweight so it does not delay Core v1:

- **Phase 6 (before tagging v1):**
  - Add `bench/overhead.sh`, `bench/prompt_tokens.py`, and `bench/cache_replay.py` (Tier 1 deterministic checks).
  - Add `contrib/harbor/barehand_agent.py` and run a 20-to-30-task Tier 2 dev slice comparing `barehand` (parity mode) against FreeHand on at least one OpenAI model and one Anthropic model.
- **v1 release gate:**
  - Run the full Tier 2 release suite (`n = 3` repeats) comparing `barehand`, FreeHand, Pi, and Claude Code, and check in the summarized scoreboard and paired-diff notes under `bench/reports/v1.md`.
- **Post-v1 (Phase 7):**
  - Add `bench/interactive_eval.py` (Tier 3) to validate `cache_ttl: "1h"`, 4-slot breakpoints, session resume, and optional Phase 7 extensions (such as opt-in compaction and WebSocket steering) against interactive baselines.
