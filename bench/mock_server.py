"""Scripted mock model server that scores prompt-cache prefix hits.

It speaks three wire formats (OpenAI Responses, Anthropic Messages, OpenAI Chat
Completions). Each request is flattened into a prefix string; the cached part is
the longest common prefix (LCP) with any earlier request, following each vendor's
documented rule. A scenario callback decides each reply: a bash call or final text.
"""
from __future__ import annotations

import json
import math
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Callable

CHARS_PER_TOKEN = 4  # no tokenizer dependency: tokens are estimated from bytes

PROVIDERS = {
    "openai-responses": "/v1/responses",
    "anthropic": "/v1/messages",
    "openai-chat": "/v1/chat/completions",
}


def canon(v) -> str:
    return json.dumps(v, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def prefix_units(provider: str, body: dict) -> list[str]:
    """Request parts in the order the vendor renders them into the cached prefix."""
    if provider == "openai-responses":
        head = [canon(body.get("tools", [])), canon(body.get("instructions", ""))]
        return head + [canon(i) for i in body.get("input", [])]
    if provider == "anthropic":
        head = [canon(body.get("tools", [])), canon(body.get("system", ""))]
        units = []
        for m in body.get("messages", []):
            c = m.get("content")
            blocks = c if isinstance(c, list) else [{"type": "text", "text": c}]
            units += [canon({"role": m["role"], "block": b}) for b in blocks]
        return head + units
    head = [canon(body.get("tools", []))]
    return head + [canon(m) for m in body.get("messages", [])]


def lcp_len(a: str, b: str) -> int:
    n = min(len(a), len(b))
    lo, hi = 0, n
    while lo < hi:  # binary search on equal slices; avoids a Python char loop
        mid = (lo + hi + 1) // 2
        if a[:mid] == b[:mid]:
            lo = mid
        else:
            hi = mid - 1
    return lo


def cached_tokens(provider: str, lcp_tokens: int) -> int:
    """Anthropic caches up to a breakpoint (modelled as the whole LCP, min 1024
    tokens); OpenAI caches in 128-token steps once the prefix reaches 1024."""
    if lcp_tokens < 1024:
        return 0
    if provider == "anthropic":
        return lcp_tokens
    return lcp_tokens // 128 * 128


class Scorer:
    def __init__(self, provider: str):
        self.provider = provider
        self.seen: list[str] = []
        self.records: list[dict] = []

    def score(self, body: dict) -> dict:
        units = prefix_units(self.provider, body)
        flat = "\x1f".join(units)
        best = max((lcp_len(flat, s) for s in self.seen), default=0)
        prev = self.seen[-1] if self.seen else ""
        lcp_prev = lcp_len(flat, prev) if prev else 0
        total = max(1, math.ceil(len(flat) / CHARS_PER_TOKEN))
        lcp_tok = best // CHARS_PER_TOKEN
        rec = {
            "turn": len(self.seen) + 1,
            "input_tokens": total,
            "lcp_tokens": lcp_tok,
            "cached_tokens": cached_tokens(self.provider, lcp_tok),
            # share of the previous request that survives as a prefix of this one
            "preserved": (lcp_prev / len(prev)) if prev else 1.0,
        }
        self.seen.append(flat)
        self.records.append(rec)
        return rec


# An action is ("bash", command) or ("text", reply).
Action = tuple[str, str]


class MockServer:
    def __init__(self, provider: str, script: Callable[[int, dict], Action], stream_ok=False):
        self.provider = provider
        self.script = script
        self.scorer = Scorer(provider)
        self.requests: list[dict] = []
        self.lock = threading.Lock()
        outer = self

        class H(BaseHTTPRequestHandler):
            def log_message(self, *a):
                pass

            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                if self.path.split("?")[0] != PROVIDERS[outer.provider]:
                    self.send_error(404)
                    return
                with outer.lock:
                    outer.requests.append(body)
                    rec = outer.scorer.score(body)
                    action = outer.script(rec["turn"], body)
                data = json.dumps(outer.reply(rec, action)).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

        self.httpd = ThreadingHTTPServer(("127.0.0.1", 0), H)
        self.httpd.daemon_threads = True
        self.thread = threading.Thread(target=self.httpd.serve_forever, daemon=True)

    @property
    def api_base(self) -> str:
        host, port = self.httpd.server_address
        return f"http://{host}:{port}" + ("/v1" if self.provider != "anthropic" else "")

    def __enter__(self):
        self.thread.start()
        return self

    def __exit__(self, *exc):
        self.httpd.shutdown()
        self.httpd.server_close()

    def reply(self, rec: dict, action: Action) -> dict:
        kind, arg = action
        n = rec["turn"]
        inp, cached, out = rec["input_tokens"], rec["cached_tokens"], 12
        call_id = f"call_{n}"
        args = json.dumps({"command": arg, "description": "bench step"})
        if self.provider == "openai-responses":
            if kind == "bash":
                item = {"type": "function_call", "id": f"fc_{n}", "call_id": call_id,
                        "name": "bash", "arguments": args, "status": "completed"}
            else:
                item = {"type": "message", "role": "assistant", "status": "completed",
                        "id": f"msg_{n}", "content": [{"type": "output_text", "text": arg}]}
            return {"id": f"resp_{n}", "object": "response", "status": "completed",
                    "model": "gpt-5.4", "output": [item],
                    "usage": {"input_tokens": inp, "output_tokens": out,
                              "input_tokens_details": {"cached_tokens": cached},
                              "output_tokens_details": {"reasoning_tokens": 0}}}
        if self.provider == "anthropic":
            block = ({"type": "tool_use", "id": call_id, "name": "bash",
                      "input": json.loads(args)} if kind == "bash"
                     else {"type": "text", "text": arg})
            return {"id": f"msg_{n}", "type": "message", "role": "assistant",
                    "model": "claude-sonnet-4-6", "content": [block],
                    "stop_reason": "tool_use" if kind == "bash" else "end_turn",
                    "usage": {"input_tokens": inp - cached, "output_tokens": out,
                              "cache_read_input_tokens": cached,
                              "cache_creation_input_tokens": 0}}
        msg = ({"role": "assistant", "content": None, "tool_calls": [
            {"id": call_id, "type": "function",
             "function": {"name": "bash", "arguments": args}}]}
            if kind == "bash" else {"role": "assistant", "content": arg})
        return {"id": f"chat_{n}", "object": "chat.completion", "model": "gpt-5.4",
                "choices": [{"index": 0, "message": msg,
                             "finish_reason": "tool_calls" if kind == "bash" else "stop"}],
                "usage": {"prompt_tokens": inp, "completion_tokens": out,
                          "total_tokens": inp + out,
                          "prompt_tokens_details": {"cached_tokens": cached}}}


def serve_forever_cli() -> None:
    """`python3 mock_server.py PROVIDER TURNS`: print the base URL, then serve until killed."""
    import sys
    import time
    provider, turns = sys.argv[1], int(sys.argv[2])

    def script(n, _body):
        return ("bash", f"echo turn {n}") if n <= turns else ("text", "done")

    with MockServer(provider, script) as srv:
        print(srv.api_base, flush=True)
        while True:
            time.sleep(3600)


if __name__ == "__main__":
    serve_forever_cli()
