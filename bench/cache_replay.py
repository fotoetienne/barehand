#!/usr/bin/env python3
"""Tier 1: drive barehand through five multi-turn cache stress traces against a local
LCP-scoring mock server (Anthropic and OpenAI prefix rules).

Pass criterion per trace: every request after the first keeps the previous request as
a prefix (`preserved` >= 0.999), except the turns a trace intentionally appends to.
Providers barehand cannot run yet are reported as SKIP.

    python3 bench/cache_replay.py [--provider P ...] [--json out.json] [--self-test]
"""
from __future__ import annotations

import argparse
import json
import shutil
import struct
import sys
import zlib
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import find_binary, new_session, run_barehand, tmpdir  # noqa: E402
from mock_server import PROVIDERS, MockServer, Scorer  # noqa: E402

TURNS = 40
THRESHOLD = 0.999


def png(color: int) -> bytes:
    def chunk(t, d):
        c = struct.pack(">I", len(d)) + t + d
        return c + struct.pack(">I", zlib.crc32(t + d) & 0xFFFFFFFF)
    raw = b"".join(b"\x00" + bytes([color, 0, 255 - color]) * 8 for _ in range(8))
    return (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", 8, 8, 8, 2, 0, 0, 0))
            + chunk(b"IDAT", zlib.compress(raw)) + chunk(b"IEND", b""))


# Python helper dropped in the workdir; the scripted "model" calls it through bash.
EDIT_PY = r'''
import json, sys
p, op = sys.argv[1], sys.argv[2]
doc = json.load(open(p))
if op == "sort_keys":      # what `jq -S . transcript.json` does
    json.dump(doc, open(p, "w"), sort_keys=True, indent=2)
elif op == "pretty":       # formatting-only rewrite
    json.dump(doc, open(p, "w"), indent=4)
elif op == "followup":     # user message right after the harness status line
    doc["items"].append({"type": "message", "role": "user",
        "content": [{"type": "input_text", "text": "Actually, also add a test."}]})
    json.dump(doc, open(p, "w"), indent=1)
elif op == "image":
    doc["items"].append({"type": "message", "role": "user",
        "content": [{"type": "image", "path": "screen.png"}]})
    json.dump(doc, open(p, "w"), indent=1)
'''


def step(n: int) -> str:
    return f"seq {n * 100} {n * 100 + 150}"  # ~600 bytes of output so contexts pass 1024 tokens


class Trace:
    name = ""
    interactive_edit = ""  # which edit op, if any, the trace performs

    def commands(self, ctx: dict) -> dict[int, str]:
        """Turn number -> bash command overriding the default `seq` step."""
        return {}

    def runs(self) -> list[list[str]]:
        return [[]]  # extra CLI args per barehand invocation


class Append(Trace):
    name = "append-only-40"


class Resume(Trace):
    name = "restart-resume-after-15"

    def runs(self):
        return [["--max-turns", "15"], ["--max-turns", "100"]]


class FollowUp(Trace):
    name = "followup-after-status-line"

    def commands(self, ctx):
        return {20: f"python3 {ctx['edit']} {ctx['transcript']} followup"}


class ScreenPng(Trace):
    name = "screen-png-overwrite-10-20"

    def commands(self, ctx):
        w = ctx["work"]
        cmds = {10: f"python3 {ctx['edit']} {ctx['transcript']} image"}
        for n in range(11, 21):  # model re-renders screen.png between turns 10 and 20
            cmds[n] = f"cp {w}/shot{n}.png {w}/screen.png"
        return cmds


class Reorder(Trace):
    name = "jq-S-reorder-and-pretty-print"

    def commands(self, ctx):
        t, e = ctx["transcript"], ctx["edit"]
        return {10: f"python3 {e} {t} sort_keys", 20: f"python3 {e} {t} pretty",
                30: f"python3 {e} {t} sort_keys"}


TRACES = [Append(), Resume(), FollowUp(), ScreenPng(), Reorder()]


def run_trace(binary: Path, provider: str, trace: Trace) -> dict:
    with tmpdir() as td:
        tmp = Path(td)
        state = {}

        def script(n, _body):
            cmd = state["cmds"].get(n, step(n))
            return ("bash", cmd) if n <= TURNS else ("text", "done")

        with MockServer(provider, script) as srv:
            sess = new_session(tmp, provider, srv.api_base, "bench task")
            work = tmp / "work"
            (work / "edit.py").write_text(EDIT_PY)
            for n in range(11, 21):
                (work / f"shot{n}.png").write_bytes(png(n * 10))
            (work / "screen.png").write_bytes(png(0))
            ctx = {"work": work, "edit": work / "edit.py", "transcript": sess / "transcript.json"}
            state["cmds"] = trace.commands(ctx)
            codes, err = [], ""
            for args in trace.runs():
                r = run_barehand(binary, sess, tmp, *args)
                codes.append(r.returncode)
                err = r.stderr
                if r.returncode not in (0, 2):
                    break
            records = srv.scorer.records
    return {"exit_codes": codes, "stderr_tail": err[-400:], "records": records}


def verdict(res: dict, trace: Trace) -> tuple[bool, str]:
    recs = res["records"]
    if not recs:
        return False, "no requests reached the mock server: " + res["stderr_tail"].strip()
    if len(recs) < TURNS:
        return False, f"only {len(recs)} requests (expected >= {TURNS}), exit {res['exit_codes']}"
    broken = [r["turn"] for r in recs[1:] if r["preserved"] < THRESHOLD]
    # A tail append (follow-up, image part) may land one turn after its edit; the
    # previous request must still be intact, so no turn is exempt.
    if broken:
        return False, f"prefix broken at turns {broken}"
    return True, "prefix preserved on every turn"


def summarize(recs: list[dict]) -> dict:
    tail = recs[1:]
    tot = sum(r["input_tokens"] for r in tail) or 1
    return {"turns": len(recs),
            "hit_rate": round(sum(r["cached_tokens"] for r in tail) / tot, 4),
            "min_preserved": round(min((r["preserved"] for r in tail), default=1.0), 4)}


def self_test() -> int:
    """Check the scorer against hand-computed prefix cases for all three wire formats."""
    big = "x" * 8000
    cases = {
        "openai-responses": lambda inp: {"instructions": "s", "tools": [], "input": inp},
        "anthropic": lambda inp: {"system": "s", "tools": [], "messages": inp},
        "openai-chat": lambda inp: {"messages": inp},
    }
    ok = True
    for prov, mk in cases.items():
        msg = lambda t: {"role": "user", "content": [{"type": "text", "text": t}]}  # noqa: E731
        s = Scorer(prov)
        a = [msg(big)]
        r1 = s.score(mk(a))
        r2 = s.score(mk(a + [msg("more")]))        # append-only: fully preserved
        r3 = s.score(mk([msg(big.replace("x", "y", 1))] + [msg("more")]))  # edit at start
        good = (r1["cached_tokens"] == 0 and r2["preserved"] == 1.0 and r2["cached_tokens"] > 1500
                and r3["preserved"] < 0.1)
        print(f"self-test {prov}: {'ok' if good else 'FAIL'}")
        ok &= good
    return 0 if ok else 1


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--provider", action="append", choices=list(PROVIDERS))
    ap.add_argument("--json")
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--trace", action="append", help="run only traces whose name contains this")
    a = ap.parse_args()
    if a.self_test:
        return self_test()
    binary = find_binary()
    if not binary:
        print("SKIP: no barehand binary (cargo build --release, or set BAREHAND_BIN)")
        return 0
    if not shutil.which("python3"):
        print("SKIP: python3 missing")
        return 0
    out, failed = {}, False
    for prov in a.provider or list(PROVIDERS):
        for tr in TRACES:
            if a.trace and not any(t in tr.name for t in a.trace):
                continue
            res = run_trace(binary, prov, tr)
            if "not implemented yet" in res["stderr_tail"] and not res["records"]:
                print(f"SKIP  {prov:17} {tr.name}: provider not implemented in this build")
                out[f"{prov}/{tr.name}"] = {"status": "skip"}
                continue
            ok, why = verdict(res, tr)
            failed |= not ok
            summ = summarize(res["records"]) if res["records"] else {}
            print(f"{'PASS' if ok else 'FAIL'}  {prov:17} {tr.name}: {why} {summ}")
            out[f"{prov}/{tr.name}"] = {"status": "pass" if ok else "fail", "why": why, **summ}
    if a.json:
        Path(a.json).write_text(json.dumps(out, indent=2))
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
