#!/usr/bin/env python3
"""Tier 1 prompt size: captures the first request `barehand` sends for a one-sentence task and
reports its fixed overhead (system prompt plus tool schema) in tokens.

    bench/prompt_tokens.py [--bin PATH] [--provider P] [--json] [--show]

Uses tiktoken's o200k_base encoding when it is available, and 4 characters per token otherwise.
Either way the numbers are approximate for Anthropic, which publishes no tokenizer. The request
is captured in container mode, with the temporary session path written as /barehand.
"""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
from collections.abc import Callable
from pathlib import Path
from typing import Any

sys.dont_write_bytecode = True
import harness  # noqa: E402
from harness import MODELS, MockProvider, Reply, Session  # noqa: E402

TASK = "Print the current date."
CONTAINER_ROOT = "/barehand"


def load_tokenizer() -> tuple[str, Callable[[str], int]]:
    try:
        import tiktoken
        encoding = tiktoken.get_encoding("o200k_base")  # downloaded on first use
    except Exception:  # noqa: BLE001 - not installed, or no network for the download
        return "estimate, 4 characters per token (install tiktoken for exact counts)", lambda t: (len(t) + 3) // 4
    return "tiktoken o200k_base", lambda t: len(encoding.encode(t, disallowed_special=()))


def capture(binary: Path, provider: str) -> dict[str, Any]:
    """The body of the first request, with temporary paths replaced."""
    with tempfile.TemporaryDirectory(prefix="barehand-bench-") as tmp, \
            MockProvider(lambda n: Reply(text="Done.")) as mock:
        session = Session(binary, Path(tmp).resolve(), mock, provider, TASK)
        session.run()
        text = json.dumps(mock.requests[0].body, ensure_ascii=False)
        return json.loads(text.replace(str(session.dir), CONTAINER_ROOT).replace(str(session.work), "/app"))


def split_request(provider: str, body: dict[str, Any]) -> tuple[str, str, str]:
    """System prompt, tool schema, and messages as text."""

    def compact(value: Any) -> str:
        return json.dumps(value, ensure_ascii=False, separators=(",", ":"))

    if provider == "openai-responses":
        return body["instructions"], compact(body["tools"]), compact(body["input"])
    if provider == "anthropic":
        return body["system"], compact(body["tools"]), compact(body["messages"])
    system, *rest = body["messages"]
    if system["role"] not in ("system", "developer"):
        raise RuntimeError(f"the first message has role {system['role']!r}, expected the system prompt")
    return system["content"], compact(body["tools"]), compact(rest)


def main() -> int:
    ap = argparse.ArgumentParser(description="Report the fixed token overhead of barehand's first request.")
    ap.add_argument("--bin", help="barehand binary (default: $BAREHAND_BIN or target/release/barehand)")
    ap.add_argument("--provider", choices=list(MODELS), action="append", help="repeatable; default: all")
    ap.add_argument("--json", action="store_true", help="print results as JSON")
    ap.add_argument("--show", action="store_true", help="also print the captured requests")
    args = ap.parse_args()
    binary = harness.find_binary(args.bin)
    tokenizer, count = load_tokenizer()
    results = []
    for provider in args.provider or MODELS:
        try:
            body = capture(binary, provider)
            system, tools, messages = (count(part) for part in split_request(provider, body))
        except (RuntimeError, KeyError, IndexError) as e:
            print(f"{provider}: {type(e).__name__}: {e}", file=sys.stderr)
            return 1
        results.append({"provider": provider, "system": system, "tools": tools, "fixed": system + tools,
                        "messages": messages})
        if args.show:
            print(json.dumps(body, ensure_ascii=False, indent=1), file=sys.stderr)
    if args.json:
        print(json.dumps({"task": TASK, "tokenizer": tokenizer, "results": results}, indent=1))
        return 0
    print(f"tokenizer: {tokenizer}")
    print(f"{'provider':<18}{'system':>8}{'tools':>8}{'fixed':>8}{'messages':>10}")
    for r in results:
        print(f"{r['provider']:<18}{r['system']:>8}{r['tools']:>8}{r['fixed']:>8}{r['messages']:>10}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
