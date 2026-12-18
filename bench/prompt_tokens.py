#!/usr/bin/env python3
"""Tier 1: fixed Turn-1 token overhead (system prompt + tool schema) of barehand.

Runs barehand once against the mock server for a fixed one-sentence task, captures the
exact first request, and tokenizes everything except the task message. Uses tiktoken
(o200k_base) when installed, otherwise a bytes/4 estimate (labelled in the output).
Other harnesses can be compared by passing a captured request body as NAME=FILE.json.

    python3 bench/prompt_tokens.py [--provider P] [--extra NAME=FILE.json] [--json out]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import find_binary, new_session, run_barehand, tmpdir  # noqa: E402
from mock_server import PROVIDERS, MockServer  # noqa: E402

TASK = "Create a file named hello.txt containing the word hello."


def tokenizer():
    try:
        import tiktoken
        enc = tiktoken.get_encoding("o200k_base")
        return "tiktoken/o200k_base", lambda s: len(enc.encode(s))
    except Exception:
        return "estimate/bytes-div-4", lambda s: -(-len(s.encode()) // 4)


def fixed_parts(provider: str, body: dict) -> dict[str, str]:
    """System prompt and tool schema text of a request, without the conversation."""
    dump = lambda v: json.dumps(v, separators=(",", ":"), ensure_ascii=False)  # noqa: E731
    system = body.get("instructions") or body.get("system") or ""
    if provider == "openai-chat" and not system:
        system = "".join(str(m.get("content")) for m in body.get("messages", [])
                         if m.get("role") in ("system", "developer"))
    if not isinstance(system, str):
        system = dump(system)
    return {"system": system, "tools": dump(body.get("tools", []))}


def capture(binary: Path, provider: str) -> dict | None:
    with tmpdir() as td, MockServer(provider, lambda n, b: ("text", "done")) as srv:
        tmp = Path(td)
        sess = new_session(tmp, provider, srv.api_base, TASK)
        r = run_barehand(binary, sess, tmp, timeout=60)
        if not srv.requests:
            print(f"SKIP  {provider}: {r.stderr.strip().splitlines()[-1:] or 'no request'}")
            return None
        return srv.requests[0]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--provider", action="append", choices=list(PROVIDERS))
    ap.add_argument("--extra", action="append", default=[], metavar="NAME=FILE.json")
    ap.add_argument("--json")
    a = ap.parse_args()
    label, count = tokenizer()
    out = {"tokenizer": label, "task": TASK, "harnesses": {}}
    binary = find_binary()
    if binary is None:
        print("SKIP: no barehand binary (cargo build --release, or set BAREHAND_BIN)")
    for prov in (a.provider or list(PROVIDERS)) if binary else []:
        body = capture(binary, prov)
        if body:
            parts = fixed_parts(prov, body)
            out["harnesses"][f"barehand/{prov}"] = {k: count(v) for k, v in parts.items()}
    for spec in a.extra:
        name, _, path = spec.partition("=")
        body = json.loads(Path(path).read_text())
        parts = fixed_parts("anthropic" if "system" in body else "openai-responses", body)
        out["harnesses"][name] = {k: count(v) for k, v in parts.items()}
    print(f"tokenizer: {label}")
    for name, c in out["harnesses"].items():
        c["total"] = sum(c.values())
        print(f"{name:28} system={c['system']:5} tools={c['tools']:5} total={c['total']:5}")
    if a.json:
        Path(a.json).write_text(json.dumps(out, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
