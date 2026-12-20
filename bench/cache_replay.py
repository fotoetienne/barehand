#!/usr/bin/env python3
"""Tier 1 cache replay: drives `barehand` through five multi-turn stress traces on each provider
against a local mock server that scores prompt-cache hits (see harness.py for the rules).

Every trace holds `barehand` to the same standard: each request repeats the previous one
unchanged and adds to its end, and everything the previous request sent is read from cache. The
one exception is Anthropic's: the first image in a prompt invalidates the cached messages.

    bench/cache_replay.py [--bin PATH] [--provider P] [--trace NAME] [--jobs N] [--json] [--verbose]

Exits 1 when a check fails.
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import json
import shlex
import shutil
import sys
import tempfile
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

sys.dont_write_bytecode = True
import harness  # noqa: E402
from harness import MODELS, MockProvider, Reply, Request, Session, common_units, padded_task, png  # noqa: E402

TURNS = 40
STATUS_LINE = "[harness] turn "
FOLLOW_UP = "Follow-up {n}: also cover the empty case."
REWRITTEN = "rewrote transcript.json"


@dataclass
class Trace:
    name: str
    about: str
    drive: Callable[[Session], None]
    # Commands by 1-based turn. Other turns run one `echo`, and the last one ends the task.
    commands: dict[int, list[str]] = field(default_factory=dict)
    turns: int = TURNS
    # Turns that end a user turn with a text reply.
    replies: tuple[int, ...] = ()
    prepare: Callable[[Session], None] = lambda s: None
    check: Callable[[Session, list[Request]], list[str]] = lambda s, r: []

    def reply(self, n: int) -> Reply:
        turn = n + 1
        if turn >= self.turns or turn in self.replies:
            return Reply(text=f"Done with step {turn}.")
        commands = self.commands.get(turn, [f"echo step {turn}"])
        return Reply(commands=commands, interleaved=len(commands) > 1)


def check_prefix(requests: list[Request]) -> list[str]:
    """Violations of the shared standard: a changed prefix, or a miss the prefix does not explain."""
    problems = []
    # No `strict=`, which needs Python 3.10: macOS ships 3.9.
    for n, (prev, cur) in enumerate(zip(requests, requests[1:]), start=2):  # noqa: B905
        same = common_units(prev.units, cur.units)
        if same < len(prev.units):
            new = cur.units[same].text[:160] if same < len(cur.units) else "(missing)"
            problems.append(f"request {n} changed item {same} of {len(prev.units)}: "
                            f"{prev.units[same].text[:160]!r} became {new!r}")
        expected = prev.tokens
        if cur.provider == "anthropic" and bool(prev.images) != bool(cur.images):
            continue
        if cur.provider != "anthropic":
            expected = expected // harness.OPENAI_STEP * harness.OPENAI_STEP
        if cur.cached < expected:
            problems.append(f"request {n} read {cur.cached} tokens from cache, expected at least {expected}")
    return problems


# ----- the five traces -----


def drive_once(s: Session) -> None:
    s.run()


def drive_restart(s: Session) -> None:
    s.run("--max-turns", "15", expect=2)  # a bounded stop
    s.run("--max-turns", str(TURNS))


def drive_follow_ups(s: Session) -> None:
    # The first stop leaves the status line of a tool turn last, the later ones a reply.
    s.run("--max-turns", "5", expect=2)
    for n in range(1, 4):
        s.run("--max-turns", "100", "-p", FOLLOW_UP.format(n=n))


def check_follow_ups(s: Session, requests: list[Request]) -> list[str]:
    units = requests[-1].units
    problems = []
    after_status = 0
    for n in range(1, 4):
        at = [i for i, u in enumerate(units) if FOLLOW_UP.format(n=n) in u.text]
        if len(at) != 1:
            problems.append(f"follow-up {n} appears {len(at)} times in the last request")
        elif STATUS_LINE in units[at[0] - 1].text:
            after_status += 1
    if not after_status:
        problems.append("no follow-up came right after a harness status line")
    return problems


def prepare_screens(s: Session) -> None:
    for v in range(1, 5):
        (s.work / f"v{v}.png").write_bytes(png(v * 50))
    (s.work / "view.py").write_text(
        "import json, os\n"
        "p = os.environ['BAREHAND_SESSION'] + '/transcript.json'\n"
        "d = json.load(open(p))\n"
        "d['items'].append({'role': 'user', 'content': [{'type': 'image', 'path': 'screen.png'}]})\n"
        "json.dump(d, open(p, 'w'))\n")


def check_screens(s: Session, requests: list[Request]) -> list[str]:
    want = [hashlib.sha256(base64.b64encode((s.work / f"v{v}.png").read_bytes())).hexdigest() for v in (1, 3)]
    got = requests[-1].images
    if got == want:
        return []
    return [f"the last request holds images {[g[:8] for g in got]}, expected v1 and v3 {[w[:8] for w in want]}"]


def rewrite(filter_command: str) -> str:
    """A command that replaces transcript.json with the filter's output, which must differ."""
    return (f'cd "$BAREHAND_SESSION" && {filter_command} < transcript.json > t.tmp && '
            f'! cmp -s t.tmp transcript.json && mv t.tmp transcript.json && echo "{REWRITTEN}"')


def python_filter(dumps_args: str) -> str:
    code = f"import json,sys; print(json.dumps(json.load(sys.stdin), {dumps_args}))"
    return f"{shlex.quote(sys.executable)} -c {shlex.quote(code)}"


SORT_KEYS = "jq -S ." if shutil.which("jq") else python_filter("indent=2, sort_keys=True")


def check_rewrites(s: Session, requests: list[Request]) -> list[str]:
    done = sum(REWRITTEN in u.text and "exit" in u.text for u in requests[-1].units)
    problems = [] if done == 3 else [f"{done} of 3 rewrites of transcript.json took effect"]
    edits = s.meta()["transcript_edits"]
    if edits:
        problems.append(f"{edits} formatting-only rewrites were counted as edits")
    return problems


PYTHON = shlex.quote(sys.executable)
TRACES = [
    # Turn 12 makes 12 calls with text between them: more than Anthropic looks back from a breakpoint.
    Trace("append-only", "40 turns, no edits", drive_once,
          commands={12: [f"echo part {i}" for i in range(12)]}),
    Trace("restart", "new process after turn 15", drive_restart),
    Trace("follow-up", "user message right after a status line", drive_follow_ups,
          turns=20, replies=(10, 15), check=check_follow_ups),
    Trace("screenshot", "viewed screen.png is overwritten at turns 10, 15, and 20", drive_once,
          commands={5: [f"cp v1.png screen.png && {PYTHON} view.py"], 10: ["cp v2.png screen.png"],
                    15: [f"cp v3.png screen.png && {PYTHON} view.py"], 20: ["cp v4.png screen.png"]},
          prepare=prepare_screens, check=check_screens),
    Trace("reformat", "jq -S, pretty-print, and compact rewrites of transcript.json", drive_once,
          commands={10: [rewrite(SORT_KEYS)], 20: [rewrite(python_filter("indent=4"))],
                    30: [rewrite(python_filter("separators=(',', ':')"))]},
          check=check_rewrites),
]


def run_trace(binary: Path, trace: Trace, provider: str) -> dict[str, Any]:
    with tempfile.TemporaryDirectory(prefix="barehand-bench-") as tmp, MockProvider(trace.reply) as mock:
        # Resolved, because macOS puts temporary files behind a symlink.
        s = Session(binary, Path(tmp).resolve(), mock, provider, padded_task("Work through the steps."))
        trace.prepare(s)
        problems = []
        try:
            trace.drive(s)
            if len(mock.requests) != trace.turns:
                problems.append(f"{len(mock.requests)} requests were sent, expected {trace.turns}")
            problems += trace.check(s, mock.requests)
            scored = sum(r.cached for r in mock.requests)
            if s.meta()["cached_tokens"] != scored:
                problems.append(f"meta.json counts {s.meta()['cached_tokens']} cached tokens, the server {scored}")
        except (RuntimeError, OSError, ValueError, KeyError, IndexError) as e:
            problems.append(f"{type(e).__name__}: {e}")
        problems = mock.errors + check_prefix(mock.requests) + problems
        later = mock.requests[1:]
        total = sum(r.tokens for r in later)
        return {"trace": trace.name, "provider": provider, "requests": len(mock.requests),
                "input_tokens": total, "cached_tokens": sum(r.cached for r in later),
                "hit_ratio": round(sum(r.cached for r in later) / total, 4) if total else 0.0,
                "problems": problems}


def main() -> int:
    ap = argparse.ArgumentParser(description="Replay five cache stress traces against a scoring mock server.")
    ap.add_argument("--bin", help="barehand binary (default: $BAREHAND_BIN or target/release/barehand)")
    ap.add_argument("--provider", choices=list(MODELS), action="append", help="repeatable; default: all")
    ap.add_argument("--trace", choices=[t.name for t in TRACES], action="append", help="repeatable; default: all")
    ap.add_argument("--json", action="store_true", help="print results as JSON")
    ap.add_argument("--verbose", action="store_true", help="print every problem, not the first three")
    ap.add_argument("--jobs", type=int, default=5, help="runs at a time (default: 5)")
    args = ap.parse_args()
    binary = harness.find_binary(args.bin)
    jobs = [(t, p) for t in TRACES if not args.trace or t.name in args.trace for p in args.provider or MODELS]
    results = []
    if not args.json:
        print(f"{'trace':<13}{'provider':<18}{'requests':>8}{'hit ratio (turns 2+)':>22}  result")
    # The runs mostly wait for disk syncs, so they overlap well.
    with ThreadPoolExecutor(max_workers=args.jobs) as pool:
        for r in pool.map(lambda job: run_trace(binary, *job), jobs):
            results.append(r)
            if args.json:
                continue
            verdict = "FAIL" if r["problems"] else "ok"
            print(f"{r['trace']:<13}{r['provider']:<18}{r['requests']:>8}{r['hit_ratio']:>22.1%}  {verdict}",
                  flush=True)
            shown = r["problems"] if args.verbose else r["problems"][:3]
            for p in shown:
                print(f"    {p}")
            if len(shown) < len(r["problems"]):
                print(f"    ... {len(r['problems']) - len(shown)} more (--verbose)")
    if args.json:
        print(json.dumps(results, indent=1))
    return 1 if any(r["problems"] for r in results) else 0


if __name__ == "__main__":
    sys.exit(main())
