#!/usr/bin/env python3
"""Tier 2 dev slice: barehand in parity mode and FreeHand on the tasks of bench/manifest.json.

    dev_slice.py smoke --model anthropic/claude-sonnet-5-5 --spend    # one task, barehand only
    dev_slice.py run --agent freehand --model openai/gpt-5.4 --spend  # the whole slice
    dev_slice.py report RUN_DIR RUN_DIR                               # paired results, free

`smoke` and `run` make paid model calls. Without --spend they print the command and stop. Needs
Docker, `harbor` on the PATH, and the provider's API key in the environment. BAREHAND_MUSL_BIN is
the static x86_64 binary. For FreeHand, set FREEHAND_SRC to its checkout's src directory and
FREEHAND_UV to a static Linux `uv`. Harbor and FreeHand must have the versions of the manifest.

A run stays within --max-total: it starts only as many tasks at a time as could all reach
--max-cost, and then continues with what is left. Both harnesses stop after the call that reaches
the limit of a task, so a run can end slightly above it. A trial without a known cost counts with
its full limit.

`report` shows the cost that each harness logged, and the normalized cost: the logged tokens at the
rates of bench/prices.json, the same for every harness. FreeHand's cost limit uses these rates too, so
it runs only with a model that has a price there.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import shlex
import subprocess
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
MANIFEST = json.loads((REPO / "bench/manifest.json").read_text(encoding="utf-8"))
KEYS = {"anthropic": "ANTHROPIC_API_KEY", "openai": "OPENAI_API_KEY"}
BASES = {"anthropic": "https://api.anthropic.com", "openai": "https://api.openai.com/v1"}
PROVIDERS = {"anthropic": "anthropic", "openai": "openai-responses"}
PRICES = json.loads((REPO / "bench/prices.json").read_text(encoding="utf-8"))["models"]


def need(name: str) -> str:
    value = os.environ.get(name)
    if not value:
        sys.exit(f"dev_slice: set {name}")
    return value


def output(*cmd: str) -> str:
    try:
        return subprocess.run(cmd, capture_output=True, text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError) as e:
        sys.exit(f"dev_slice: {shlex.join(cmd)} failed: {e}")


def check_versions(agent: str) -> None:
    """Stops unless the installed versions are those of the manifest."""
    found = output("harbor", "--version").split()[-1:]
    if found != [MANIFEST["harbor"]]:
        sys.exit(f"dev_slice: needs harbor {MANIFEST['harbor']}, found {' '.join(found) or 'none'}")
    if agent == "freehand":
        src, want = need("FREEHAND_SRC"), MANIFEST["freehand"]["commit"]
        commit = output("git", "-C", src, "rev-parse", "HEAD")
        if commit != want:
            sys.exit(f"dev_slice: needs FreeHand at {want}, FREEHAND_SRC is at {commit}")
        if output("git", "-C", src, "status", "--porcelain", "--", "."):
            sys.exit("dev_slice: FREEHAND_SRC has local changes")


def command(args: argparse.Namespace, dataset: str, tasks: list[str], jobs: Path, name: str) -> list[str]:
    vendor = args.model.split("/", 1)[0]
    cmd = ["harbor", "run", "-d", dataset, "-m", args.model, "-n", str(args.concurrent), "-o", str(jobs),
           "--job-name", name, "--max-retries", "0", "-y", "--ak", f"reasoning_effort={args.effort}",
           "--ak", f"max_cost_usd={args.max_cost}"]
    for task in tasks:
        cmd += ["-i", task]
    if args.agent == "barehand":
        return cmd + ["-a", "barehand_agent:BarehandAgent", "--ak", "mode=parity",
                      "--ak", f"binary={need('BAREHAND_MUSL_BIN')}"]
    need("FREEHAND_UV")
    # Its limit must use the rates of the report, not its own table, which can be wrong or lack the model.
    # It takes one rate for cache writes: the 5m one, since the manifest's version never asks for the 1h cache.
    rate = PRICES[args.model]
    price = {"input": rate["input"], "cached_input": rate["cached_input"],
             "cache_write": rate["cache_write_5m"], "output": rate["output"]}
    price = {kind: usd / 1e6 for kind, usd in price.items()}
    return cmd + ["--ak", f"pricing_per_token={json.dumps(price)}",
                  "-a", "freehand_agent:FreehandAgent", "--ak", f"provider={PROVIDERS[vendor]}",
                  "--ak", f"api_base={BASES[vendor]}", "--ak", f"api_key_env={KEYS[vendor]}"]


def run(args: argparse.Namespace) -> int:
    vendor = args.model.split("/", 1)[0]
    if vendor not in KEYS:
        sys.exit("dev_slice: --model must start with anthropic/ or openai/")
    if args.agent == "freehand" and args.model not in PRICES:
        sys.exit(f"dev_slice: no price for {args.model} in bench/prices.json, which FreeHand's cost limit needs")
    if args.action == "smoke":
        dataset, task = MANIFEST["smoke_task"].split("/")
        jobs = {next(d for d in MANIFEST["datasets"] if d.startswith(dataset)): [task]}
    else:
        jobs = MANIFEST["datasets"]
    env = dict(os.environ)
    path = [str(REPO / "contrib/harbor")]
    if args.agent == "freehand":
        path.append(need("FREEHAND_SRC"))
    env["PYTHONPATH"] = os.pathsep.join(path)
    # The images are x86_64 only, and Docker on an ARM host does not look for them by itself.
    env.setdefault("DOCKER_DEFAULT_PLATFORM", "linux/amd64")
    if args.spend:
        need(KEYS[vendor])  # both adapters read it from this environment
        check_versions(args.agent)
    folder = Path(args.jobs) / f"{args.action}-{args.agent}-{args.model.split('/')[-1]}-{int(time.time())}"
    status, spent, batch = 0, 0.0, 0
    for dataset, tasks in jobs.items():
        while tasks:
            fits = math.floor((args.max_total - spent) / args.max_cost + 1e-9)
            if fits < 1:
                print(f"dev_slice: stopped at ${spent:.2f}, another task could exceed ${args.max_total:g}. "
                      f"Not run: {', '.join(tasks)}", file=sys.stderr)
                status = 1
                break
            now, tasks = tasks[:fits], tasks[fits:]
            batch += 1
            name = f"{batch}-{dataset.split('@')[0]}"
            cmd = command(args, dataset, now, folder, name)
            print(shlex.join(cmd), flush=True)
            if args.spend:
                code = subprocess.run(cmd, env=env, check=False).returncode
                rows = trials(folder / name)
                # A trial that left no result may have spent money too.
                costs = [r["cost"] for r in rows.values()] + [None] * (len(now) - len(rows))
                spent += sum(args.max_cost if c is None else c for c in costs)
                print(f"dev_slice: about ${spent:.2f} of ${args.max_total:g} spent", flush=True)
                if code:
                    print(f"dev_slice: harbor exited with {code}, stopping", file=sys.stderr)
                    return code
    if args.spend:
        print(f"\nResults: {folder}")
    else:
        print(f"\nNothing was run. Add --spend to make these paid model calls, for at most ${args.max_total:g}. "
              "With a batch size that depends on the earlier costs, the later commands can differ.")
    return status


# What FreeHand says about a failed call that cannot be billed: an HTTP error, or no connection. Its
# Anthropic provider words the latter in its own way, with the cause at the end.
FREE = (r"HTTP [45]\d\d|the connection was refused|the service's address could not be found|nothing is listening at|"
        r"the connection failed \(ConnectionError: Anthropic API connection failed: .*(?:Connection refused|"
        r"Name or service not known|Name does not resolve|Temporary failure in name resolution|"
        r"No address associated with hostname)")
# The lines of its log about any other call without usage: a crash, a call sent again, or the last try.
FREEHAND_LOST_CALL = re.compile(rf"^\S+ (?:crash:|model call failed (?:\(|after retrying for \S+: )(?!{FREE}))",
                                re.MULTILINE)
# An error at the end is not always in the log, but the summary names it before the first colon.
FREEHAND_FREE_ERROR = re.compile(r"[^:]*\bHTTP [45]\d\d\b|the model returned no assistant text")


def freehand_incomplete(meta: dict, trial: Path) -> str:
    """Why FreeHand's counts may lack a call, which it does not save with them, or ""."""
    if meta.get("status") == "running":
        return "incomplete usage: FreeHand was stopped"
    try:
        log, journal = ((trial / "agent/harness/log" / name).read_text(encoding="utf-8", errors="replace")
                        for name in ("harness.log", "journal.jsonl"))
    except FileNotFoundError:
        return "FreeHand's log is missing, so lost calls cannot be ruled out"
    if FREEHAND_LOST_CALL.search(log) or (
            meta.get("status") == "error" and not FREEHAND_FREE_ERROR.match(meta.get("finish_summary") or "")):
        return "incomplete usage: FreeHand lost a call"
    for line in journal.splitlines():
        if '"cache_keepalive"' in line:
            event = json.loads(line)
            # Without an HTTP status, the request may have been answered and billed.
            if event["kind"] == "cache_keepalive" and not event["ok"] and (event.get("status") or 0) < 400:
                return "incomplete usage: FreeHand lost a cache refresh"
    return ""


def normalized(model: str | None, usage: dict, trial: Path) -> tuple[float | None, str]:
    """The cost of a trial at the rates of bench/prices.json, or None and why it has no price."""
    rate, meta = PRICES.get(model), usage.get("metadata") or {}
    if rate is None:
        return None, f"no price for model {model}"
    total, cached, out = (usage.get(f"n_{kind}_tokens") for kind in ("input", "cache", "output"))
    if not total or cached is None or out is None:
        return None, "no usage"
    if meta.get("usage_complete") is False or meta.get("usage_pending"):
        return None, "incomplete usage"
    if meta.get("harness") == "freehand" and (why := freehand_incomplete(meta, trial)):
        return None, why
    written = meta.get("cache_write_tokens")
    if meta.get("harness") == "freehand" and meta.get("version") == MANIFEST["freehand"]["version"]:
        # It saves only the sum, but this version never asks for the 1h cache.
        write_5m, write_1h = written, 0
    else:
        write_5m, write_1h = meta.get("cache_write_5m_tokens"), meta.get("cache_write_1h_tokens")
    if None in (written, write_5m, write_1h) or write_5m + write_1h != written:
        return None, "no split of the cache writes into 5m and 1h"
    # In both harnesses the input count includes the tokens read from and written to the cache.
    plain = total - cached - written
    if plain < 0:
        return None, "more cached and written tokens than input"
    return (plain * rate["input"] + cached * rate["cached_input"] + write_5m * rate["cache_write_5m"]
            + write_1h * rate["cache_write_1h"] + out * rate["output"]) / 1e6, ""


def trials(folder: Path) -> dict[str, dict]:
    """The trials of a run, or of one of its jobs."""
    found = {}
    for path in sorted([*folder.glob("*/result.json"), *folder.glob("*/*/result.json")]):
        r = json.loads(path.read_text(encoding="utf-8"))
        if "task_name" not in r:
            continue  # the summary of a whole job
        usage = r.get("agent_result") or {}
        rewards = (r.get("verifier_result") or {}).get("rewards") or {}
        status = (usage.get("metadata") or {}).get("status")
        exception = (r.get("exception_info") or {}).get("exception_type")
        model = ((r.get("config") or {}).get("agent") or {}).get("model_name")
        price, unpriced = normalized(model, usage, path.parent)
        found[r["task_name"].split("/")[-1]] = {
            "harness": (usage.get("metadata") or {}).get("harness"), "model": model,
            "normalized": price, "unpriced": unpriced,
            "reward": rewards.get("reward"), "exception": exception,
            # FreeHand's adapter ignores the exit code, which is an error for these two. barehand's
            # raises an exception instead.
            "error": bool(exception) or status in ("error", "stopped_usage_limit"),
            "in": usage.get("n_input_tokens"), "cached": usage.get("n_cache_tokens"),
            "out": usage.get("n_output_tokens"), "cost": usage.get("cost_usd"), "status": status}
    return found


def without_result(folder: Path) -> int:
    """How many trials Harbor planned that left no result."""
    planned = 0
    for path in [folder / "result.json", *folder.glob("*/result.json")]:
        if path.is_file():
            planned += json.loads(path.read_text(encoding="utf-8")).get("n_total_trials") or 0
    return max(planned - len(trials(folder)), 0)


def cell(r: dict | None) -> str:
    if r is None:
        return "not run"
    reward = "no reward" if r["reward"] is None else f"{r['reward']:g}"
    return f"{reward} ({', '.join(filter(None, [r['status'], r['exception']])) or 'no status'})"


def costs(rows: dict[str, dict], key: str) -> str:
    """The total and the cost per solved task, both over the trials whose cost is known."""
    known = [r for r in rows.values() if r[key] is not None]
    if not known:
        return "unknown"
    total, solved = sum(r[key] for r in known), sum(r["reward"] == 1 for r in known)
    each = f"${total / solved:.3f} per solved task" if solved else "no solved task"
    partial = f" (only the {len(known)} of {len(rows)} trials with a known cost)" if len(known) < len(rows) else ""
    return f"${total:.3f}, {each}{partial}"


def report(args: argparse.Namespace) -> int:
    # By the path as given: two folders can have the same name.
    jobs = {job: trials(Path(job)) for job in args.jobs}
    for name, rows in jobs.items():
        missing = without_result(Path(name))
        if not rows and not missing:
            sys.exit(f"dev_slice: no trials in {name}")
        def total(key: str, rows: dict = rows) -> float:
            return sum(r[key] or 0 for r in rows.values())
        print(f"{name}\n  passed {sum(r['reward'] == 1 for r in rows.values())}/{len(rows)}, "
              f"errors {sum(r['error'] for r in rows.values())}, "
              f"cached {total('cached') / max(total('in'), 1):.0%} of {total('in'):,} input tokens, "
              f"{total('out'):,} output tokens")
        print(f"  logged cost: {costs(rows, 'cost')}\n  normalized cost: {costs(rows, 'normalized')}")
        if missing:
            print(f"  not in any cost: {missing} trials that left no result")
        for task, r in rows.items():
            if r["unpriced"]:
                print(f"  not priced: {task} ({r['unpriced']})")
    tasks = sorted(set().union(*jobs.values()))
    if len(jobs) > 1:
        # Totals over different tasks cannot be compared.
        both = [t for t in tasks if all(t in rows and rows[t]["normalized"] is not None for rows in jobs.values())]
        print(f"\nNormalized cost of the {len(both)} of {len(tasks)} tasks that are priced in every run:")
        for name, rows in jobs.items():
            print(f"  {name}: {costs({t: rows[t] for t in both}, 'normalized')}")
        if len(both) < len(tasks):
            print(f"  left out: {', '.join(t for t in tasks if t not in both)}")
    for model in sorted({r["model"] for rows in jobs.values() for r in rows.values() if r["model"] in PRICES}):
        rate = PRICES[model]
        print(f"\nRates of {model}: {rate['source']}, {rate['date']}")
        if "long_context_above" in rate:
            print(f"  Its higher rates for prompts over {rate['long_context_above']:,} tokens are left out.")
    if any(r["harness"] == "freehand" and str(r["model"]).startswith("anthropic/") and r["normalized"] is not None
           for rows in jobs.values() for r in rows.values()):
        print("\nFreeHand refreshes the prompt cache during long commands. It does not record a refresh that is still "
              "running\nwhen the command ends, so its cost can lack a few cache reads.")
    print("\ntask | " + " | ".join(jobs))
    for task in tasks:
        print(f"{task} | " + " | ".join(cell(rows.get(task)) for rows in jobs.values()))
    return 0


def usd(text: str) -> float:
    value = float(text)
    if not (math.isfinite(value) and value > 0):
        raise argparse.ArgumentTypeError("must be a positive amount")
    return value


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="action", required=True)
    for action in ("smoke", "run"):
        p = sub.add_parser(action)
        p.add_argument("--agent", choices=["barehand", "freehand"], default="barehand")
        p.add_argument("--model", required=True, help="vendor/model, the exact id")
        p.add_argument("--effort", default="high")
        p.add_argument("--max-cost", type=usd, default=3.0, help="USD limit of one task (default: 3)")
        p.add_argument("--max-total", type=usd, default=50.0, help="USD limit of the whole run (default: 50)")
        p.add_argument("--concurrent", type=int, default=3)
        p.add_argument("--jobs", default="bench/results", help="where Harbor writes (default: bench/results)")
        p.add_argument("--spend", action="store_true", help="make the paid model calls")
        p.set_defaults(func=run)
    p = sub.add_parser("report")
    p.add_argument("jobs", nargs="+", metavar="RUN_DIR")
    p.set_defaults(func=report)
    args = parser.parse_args()
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
