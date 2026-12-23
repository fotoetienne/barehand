#!/usr/bin/env python3
"""Tier 2 dev slice: barehand in parity mode and FreeHand on the tasks of bench/manifest.json.

    dev_slice.py smoke --model anthropic/claude-sonnet-5-5 --spend    # one task, barehand only
    dev_slice.py run --agent freehand --model openai/gpt-5.4 --spend  # the whole slice
    dev_slice.py report JOB_DIR JOB_DIR                               # paired results, free

`smoke` and `run` make paid model calls. Without --spend they print the command and stop. Needs
Docker, `harbor` on the PATH, and the provider's API key in the environment. BAREHAND_MUSL_BIN is
the static x86_64 binary. For FreeHand, set FREEHAND_SRC to its checkout's src directory and
FREEHAND_UV to a static Linux `uv`.
"""

from __future__ import annotations

import argparse
import json
import os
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
# USD per million tokens, the rates in src/config.rs, for models that FreeHand has no price for:
# without one its cost limit does nothing.
RATES = {"gpt-5.4": {"input": 2.5, "cached_input": 0.25, "cache_write": 2.5, "output": 15.0}}


def need(name: str) -> str:
    value = os.environ.get(name)
    if not value:
        sys.exit(f"dev_slice: set {name}")
    return value


def command(args: argparse.Namespace, dataset: str, tasks: list[str], name: str) -> list[str]:
    vendor = args.model.split("/", 1)[0]
    cmd = ["harbor", "run", "-d", dataset, "-m", args.model, "-n", str(args.concurrent), "-o", args.jobs,
           "--job-name", name, "--max-retries", "0", "-y", "--ak", f"reasoning_effort={args.effort}",
           "--ak", f"max_cost_usd={args.max_cost}"]
    for task in tasks:
        cmd += ["-i", task]
    if args.agent == "barehand":
        return cmd + ["-a", "barehand_agent:BarehandAgent", "--ak", "mode=parity",
                      "--ak", f"binary={need('BAREHAND_MUSL_BIN')}"]
    need("FREEHAND_UV")
    model = args.model.split("/", 1)[1]
    if model in RATES:
        price = {kind: usd / 1e6 for kind, usd in RATES[model].items()}
        cmd += ["--ak", f"pricing_per_token={json.dumps(price)}"]
    return cmd + ["-a", "freehand_agent:FreehandAgent", "--ak", f"provider={PROVIDERS[vendor]}",
                  "--ak", f"api_base={BASES[vendor]}", "--ak", f"api_key_env={KEYS[vendor]}"]


def run(args: argparse.Namespace) -> int:
    vendor = args.model.split("/", 1)[0]
    if vendor not in KEYS:
        sys.exit("dev_slice: --model must start with anthropic/ or openai/")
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
    status = 0
    for dataset, tasks in jobs.items():
        name = f"{args.action}-{args.agent}-{args.model.split('/')[-1]}-{dataset.split('@')[0]}-{int(time.time())}"
        cmd = command(args, dataset, tasks, name)
        print(shlex.join(cmd), flush=True)
        if args.spend:
            need(KEYS[vendor])  # both adapters read it from this environment
            status |= subprocess.run(cmd, env=env, check=False).returncode
    if not args.spend:
        print("\nNothing was run. Add --spend to make these paid model calls.")
    return status


def trials(job: Path) -> dict[str, dict]:
    found = {}
    for path in sorted(job.glob("*/result.json")):
        r = json.loads(path.read_text(encoding="utf-8"))
        usage = r.get("agent_result") or {}
        rewards = (r.get("verifier_result") or {}).get("rewards") or {}
        error = r.get("exception_info") or {}
        found[r["task_name"].split("/")[-1]] = {
            "reward": rewards.get("reward"), "error": error.get("exception_type"),
            "in": usage.get("n_input_tokens"), "cached": usage.get("n_cache_tokens"),
            "out": usage.get("n_output_tokens"), "cost": usage.get("cost_usd"),
            "status": (usage.get("metadata") or {}).get("status")}
    return found


def report(args: argparse.Namespace) -> int:
    jobs = {Path(j).name: trials(Path(j)) for j in args.jobs}
    for name, rows in jobs.items():
        def total(key: str, rows: dict = rows) -> float:
            return sum(r[key] or 0 for r in rows.values())
        unpriced = sum(r["cost"] is None for r in rows.values())
        print(f"{name}\n  passed {sum(r['reward'] == 1 for r in rows.values())}/{len(rows)}, "
              f"errors {sum(bool(r['error']) for r in rows.values())}, cost ${total('cost'):.2f} as logged"
              f"{f' ({unpriced} trials without a price)' if unpriced else ''}, "
              f"cached {total('cached') / max(total('in'), 1):.0%} of {total('in'):,} input tokens, "
              f"{total('out'):,} output tokens")
    print("\ntask | " + " | ".join(jobs))
    for task in sorted(set().union(*jobs.values())):
        cells = []
        for rows in jobs.values():
            r = rows.get(task)
            cells.append("not run" if r is None else r["error"] or f"{r['reward']} ({r['status']})")
        print(f"{task} | " + " | ".join(cells))
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="action", required=True)
    for action in ("smoke", "run"):
        p = sub.add_parser(action)
        p.add_argument("--agent", choices=["barehand", "freehand"], default="barehand")
        p.add_argument("--model", required=True, help="vendor/model, the exact id")
        p.add_argument("--effort", default="high")
        p.add_argument("--max-cost", default="3", help="USD limit of one task (default: 3)")
        p.add_argument("--concurrent", type=int, default=3)
        p.add_argument("--jobs", default="bench/results", help="where Harbor writes (default: bench/results)")
        p.add_argument("--spend", action="store_true", help="make the paid model calls")
        p.set_defaults(func=run)
    p = sub.add_parser("report")
    p.add_argument("jobs", nargs="+", metavar="JOB_DIR")
    p.set_defaults(func=report)
    args = parser.parse_args()
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
