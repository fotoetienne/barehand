"""Shared parts of the Tier 1 benchmarks: a scripted mock provider that scores prompt-cache hits
by longest common prefix, and a runner that drives a real `barehand` binary against it.

Standard library only. Token counts here are estimates (4 bytes per token, a flat rate per
image); they are only compared with each other, never with a provider's bill.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import signal
import statistics
import struct
import subprocess
import sys
import tempfile
import threading
import time
import zlib
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

REPO = Path(__file__).resolve().parents[1]

MODELS = {
    "openai-responses": "gpt-5.4",
    "anthropic": "claude-sonnet-4-6",
    "openai-chat": "gpt-5.4",
}
PATHS = {
    "/v1/responses": "openai-responses",
    "/v1/messages": "anthropic",
    "/v1/chat/completions": "openai-chat",
}

IMAGE_TOKENS = 1000
MIN_CACHE_TOKENS = 1024  # OpenAI's minimum, and Anthropic's for claude-sonnet-4-6
OPENAI_STEP = 128  # OpenAI caches in steps of 128 tokens
ANTHROPIC_LOOKBACK = 20  # positions checked per breakpoint, the breakpoint's own included
ANTHROPIC_RUNS = ("tool_use", "tool_result")  # consecutive blocks of these count as one position
ANTHROPIC_MAX_BREAKPOINTS = 4


# ----- request -> prefix units -----


@dataclass
class Unit:
    """One step of the prompt, in the order the provider renders it."""

    text: str
    tokens: int
    breakpoint: bool = False
    kind: str = ""  # an Anthropic block's `type`
    salt: str = ""  # changes the cache key without being prompt text


def _replace_images(value: Any, seen: list[str]) -> Any:
    """`value` with base64 image data replaced by its hash, so size does not count as tokens."""
    if isinstance(value, list):
        return [_replace_images(v, seen) for v in value]
    if not isinstance(value, dict):
        if isinstance(value, str) and value.startswith("data:image/"):
            seen.append(hashlib.sha256(value.split(",", 1)[-1].encode()).hexdigest())
            return f"<image {seen[-1]}>"
        return value
    if value.get("type") == "base64" and "data" in value:
        seen.append(hashlib.sha256(value["data"].encode()).hexdigest())
        return {**value, "data": f"<image {seen[-1]}>"}
    return {k: _replace_images(v, seen) for k, v in value.items()}


def make_unit(value: Any, images: list[str], *, label: str = "") -> Unit:
    """Serializes without sorting keys: a provider may see a reordered key as a new prompt."""
    marked = isinstance(value, dict) and "cache_control" in value
    if marked:
        value = {k: v for k, v in value.items() if k != "cache_control"}
    found: list[str] = []
    text = label + json.dumps(_replace_images(value, found), ensure_ascii=False, separators=(",", ":"))
    images.extend(found)
    return Unit(text, (len(text.encode()) + 3) // 4 + IMAGE_TOKENS * len(found), marked,
                str(value.get("type", "")) if isinstance(value, dict) else "")


def split_units(provider: str, body: dict[str, Any]) -> tuple[list[Unit], list[str]]:
    """The prompt as prefix units, and the hashes of its images in order."""
    images: list[str] = []
    units = [make_unit(t, images, label="tool:") for t in body.get("tools", [])]
    if provider == "openai-responses":
        units.append(make_unit(body.get("instructions", ""), images, label="system:"))
        units += [make_unit(item, images) for item in body["input"]]
    elif provider == "openai-chat":
        units += [make_unit(m, images) for m in body["messages"]]
    else:
        system = body.get("system", "")
        blocks = system if isinstance(system, list) else [system]
        units += [make_unit(b, images, label="system:") for b in blocks]
        # Changing these keeps the tools and system cached but not the messages.
        params = {k: body.get(k) for k in ("thinking", "output_config", "tool_choice")}
        settings = Unit("params:" + json.dumps(params, sort_keys=True), 0, kind="params")
        units.append(settings)
        for message in body["messages"]:
            content = message["content"]
            blocks = [{"type": "text", "text": content}] if isinstance(content, str) else content
            units += [make_unit(b, images, label=f"{message['role']}:") for b in blocks]
        # So does adding the first image, or removing the last one, anywhere in the prompt.
        settings.salt = "images" if images else ""
        if "cache_control" in body:
            # The automatic marker goes on the last block that may carry one.
            for unit in reversed(units):
                if unit.kind not in ("thinking", "redacted_thinking"):
                    unit.breakpoint = True
                    break
    return units, images


def common_units(a: list[Unit], b: list[Unit]) -> int:
    n = 0
    while n < min(len(a), len(b)) and a[n].text == b[n].text:
        n += 1
    return n


# ----- cache scoring -----


class OpenAICache:
    """Automatic prefix caching: the longest prefix shared with any earlier request under the
    same `prompt_cache_key`, from 1,024 tokens on, in steps of 128."""

    def __init__(self) -> None:
        self.seen: dict[Any, list[list[Unit]]] = {}

    def score(self, body: dict[str, Any], units: list[Unit]) -> tuple[int, int]:
        earlier = self.seen.setdefault((body.get("model"), body.get("prompt_cache_key")), [])
        best = max((self._shared_tokens(old, units) for old in earlier), default=0)
        earlier.append(units)
        cached = best // OPENAI_STEP * OPENAI_STEP
        return (cached if cached >= MIN_CACHE_TOKENS else 0), 0

    @staticmethod
    def _shared_tokens(a: list[Unit], b: list[Unit]) -> int:
        n = common_units(a, b)
        tokens = sum(u.tokens for u in b[:n])
        if n < min(len(a), len(b)):
            tokens += len(os.path.commonprefix([a[n].text, b[n].text]).encode()) // 4
        return tokens


class AnthropicCache:
    """Explicit breakpoints: each one writes the prefix that ends there, and reads the longest
    prefix an earlier request wrote at one of the 20 positions that end at the breakpoint."""

    def __init__(self) -> None:
        self.written: set[str] = set()

    def score(self, body: dict[str, Any], units: list[Unit]) -> tuple[int, int]:
        digest = hashlib.sha256(str(body.get("model")).encode())
        prefixes, totals, total = [], [], 0
        for unit in units:
            digest.update(f"{unit.text}\0{unit.salt}\0".encode())
            total += unit.tokens
            prefixes.append(digest.hexdigest())
            totals.append(total)
        marked = [i for i, u in enumerate(units) if u.breakpoint]
        if len(marked) > ANTHROPIC_MAX_BREAKPOINTS:
            raise ValueError(f"{len(marked)} cache breakpoints, at most {ANTHROPIC_MAX_BREAKPOINTS} allowed")
        cached = 0
        for at in marked:
            for i in self._lookback(units, at):
                if prefixes[i] in self.written:
                    cached = max(cached, totals[i])
                    break
        cacheable = [i for i in marked if totals[i] >= MIN_CACHE_TOKENS]
        self.written.update(prefixes[i] for i in cacheable)
        return cached, max(0, totals[cacheable[-1]] - cached) if cacheable else 0

    @staticmethod
    def _lookback(units: list[Unit], at: int) -> Iterator[int]:
        """The blocks checked for the breakpoint at `at`, nearest first."""
        positions, run = 0, None
        for i in range(at, -1, -1):
            kind = units[i].kind
            if kind == "params":
                continue  # part of the hash, but not a block
            if kind not in ANTHROPIC_RUNS or kind != run:
                positions += 1
            run = kind
            if positions > ANTHROPIC_LOOKBACK:
                return
            yield i


# ----- mock provider -----


@dataclass
class Request:
    provider: str
    body: dict[str, Any]
    units: list[Unit]
    images: list[str]
    cached: int
    written: int

    @property
    def tokens(self) -> int:
        return sum(u.tokens for u in self.units)


@dataclass
class Reply:
    """What the mock model answers: shell commands to run, or text that ends the turn."""

    commands: list[str] = field(default_factory=list)
    text: str = ""
    # Put a text block before every call (Anthropic only), so the calls are not one run.
    interleaved: bool = False
    # Calls of other tools than `bash`: the name and the arguments.
    tools: list[tuple[str, dict[str, Any]]] = field(default_factory=list)


def _usage(req: Request) -> dict[str, Any]:
    if req.provider == "anthropic":
        # One TTL for the whole request: the one of the automatic breakpoint, else the first found.
        ttl = ((req.body.get("cache_control") or {}).get("ttl") if "cache_control" in req.body
               else "1h" if '"ttl": "1h"' in json.dumps(req.body) else None) or "5m"
        return {
            "input_tokens": req.tokens - req.cached - req.written,
            "cache_read_input_tokens": req.cached,
            "cache_creation_input_tokens": req.written,
            "cache_creation": {f"ephemeral_{t}_input_tokens": req.written if t == ttl else 0 for t in ("5m", "1h")},
            "output_tokens": 20,
        }
    details = {"cached_tokens": req.cached}
    if req.provider == "openai-chat":
        return {"prompt_tokens": req.tokens, "prompt_tokens_details": details,
                "completion_tokens": 20, "total_tokens": req.tokens + 20}
    return {"input_tokens": req.tokens, "input_tokens_details": details,
            "output_tokens": 20, "total_tokens": req.tokens + 20}


def _sse(events: list[tuple[str | None, Any]]) -> bytes:
    out = []
    for name, data in events:
        head = f"event: {name}\n" if name else ""
        out.append(f"{head}data: {data if isinstance(data, str) else json.dumps(data)}\n\n")
    return "".join(out).encode()


def _anthropic_deltas(block: dict[str, Any]) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """A content block as the stream sends it: the empty block, then its deltas."""
    if block["type"] == "thinking":
        return {**block, "thinking": "", "signature": ""}, [
            {"type": "thinking_delta", "thinking": block["thinking"]},
            {"type": "signature_delta", "signature": block["signature"]}]
    if block["type"] == "text":
        return {**block, "text": ""}, [{"type": "text_delta", "text": block["text"]}]
    return {**block, "input": {}}, [{"type": "input_json_delta", "partial_json": json.dumps(block["input"])}]


def render_reply(req: Request, n: int, reply: Reply) -> tuple[str, bytes]:
    """Content type and body of the reply to request number `n`: that provider's event stream,
    or one JSON object when the request did not ask to stream."""
    calls = [(f"call_{n}_{i}", name, args) for i, (name, args) in
             enumerate([*(("bash", {"command": c}) for c in reply.commands), *reply.tools])]
    model, usage = req.body.get("model"), _usage(req)
    whole: dict[str, Any]
    if req.provider == "openai-responses":
        output: list[dict[str, Any]] = [{"id": f"rs_{n}", "type": "reasoning", "summary": [],
                                         "encrypted_content": f"opaque-{n}"}]
        if reply.text:
            output.append({"id": f"msg_{n}", "type": "message", "role": "assistant", "status": "completed",
                           "content": [{"type": "output_text", "text": reply.text, "annotations": []}]})
        output += [{"id": f"fc_{cid}", "type": "function_call", "status": "completed", "call_id": cid,
                    "name": name, "arguments": json.dumps(args)} for cid, name, args in calls]
        whole = {"id": f"resp_{n}", "object": "response", "status": "completed", "model": model,
                 "output": output, "usage": usage}
        events = [("response.completed", {"type": "response.completed", "response": whole})]
    elif req.provider == "openai-chat":
        message: dict[str, Any] = {"role": "assistant", "content": reply.text or None}
        if calls:
            message["tool_calls"] = [{"id": cid, "type": "function",
                                      "function": {"name": name, "arguments": json.dumps(args)}}
                                     for cid, name, args in calls]
        finish = "tool_calls" if calls else "stop"
        base = {"id": f"chatcmpl-{n}", "created": 0, "model": model}
        whole = {**base, "object": "chat.completion", "usage": usage,
                 "choices": [{"index": 0, "message": message, "finish_reason": finish}]}
        delta = dict(message)
        if calls:
            delta["tool_calls"] = [{"index": i, **call} for i, call in enumerate(message["tool_calls"])]
        base["object"] = "chat.completion.chunk"
        events = [
            (None, {**base, "choices": [{"index": 0, "delta": delta, "finish_reason": None}]}),
            (None, {**base, "choices": [{"index": 0, "delta": {}, "finish_reason": finish}]}),
            (None, {**base, "choices": [], "usage": usage}),
            (None, "[DONE]"),
        ]
    else:
        blocks: list[dict[str, Any]] = [{"type": "thinking", "thinking": f"step {n}", "signature": f"sig-{n}"}]
        if reply.text:
            blocks.append({"type": "text", "text": reply.text})
        for cid, name, args in calls:
            if reply.interleaved:
                blocks.append({"type": "text", "text": f"Next: {cid}."})
            blocks.append({"type": "tool_use", "id": cid, "name": name, "input": args})
        stop = {"stop_reason": "tool_use" if calls else "end_turn", "stop_sequence": None}
        whole = {"id": f"msg_{n}", "type": "message", "role": "assistant", "model": model, "content": blocks,
                 "usage": usage, **stop}
        events = [("message_start", {"type": "message_start",
                                     "message": {**whole, "content": [], "stop_reason": None}})]
        for i, block in enumerate(blocks):
            start, deltas = _anthropic_deltas(block)
            events.append(("content_block_start", {"type": "content_block_start", "index": i, "content_block": start}))
            events += [("content_block_delta", {"type": "content_block_delta", "index": i, "delta": d})
                       for d in deltas]
            events.append(("content_block_stop", {"type": "content_block_stop", "index": i}))
        events.append(("message_delta", {"type": "message_delta", "usage": {"output_tokens": 20}, "delta": stop}))
        events.append(("message_stop", {"type": "message_stop"}))
    if req.body.get("stream"):
        return "text/event-stream", _sse(events)
    return "application/json", json.dumps(whole).encode()


class MockProvider:
    """Serves all three APIs on a loopback port. `script(n)` is the reply to request `n`."""

    def __init__(self, script: Callable[[int], Reply]) -> None:
        self.requests: list[Request] = []
        self.errors: list[str] = []
        self._script = script
        self._caches = {"openai-responses": OpenAICache(), "openai-chat": OpenAICache(),
                        "anthropic": AnthropicCache()}
        self._lock = threading.Lock()
        mock = self

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self) -> None:
                raw = self.rfile.read(int(self.headers.get("content-length", 0)))
                try:
                    status, (kind, out) = 200, mock._answer(self.path, raw)
                except Exception as e:  # noqa: BLE001 - reported by the caller as a failed check
                    mock.errors.append(f"{self.path}: {type(e).__name__}: {e}")
                    # 400 is not retried, so the run ends at once.
                    status, kind = 400, "application/json"
                    out = json.dumps({"error": {"type": "invalid_request_error", "message": str(e)}}).encode()
                self.send_response(status)
                self.send_header("content-type", kind)
                self.send_header("content-length", str(len(out)))
                self.end_headers()
                self.wfile.write(out)

            def log_message(self, *args: Any) -> None:
                pass

        self._server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self._server.daemon_threads = True
        self.port = self._server.server_address[1]

    def _answer(self, path: str, raw: bytes) -> tuple[str, bytes]:
        provider, body = PATHS[path.split("?")[0]], json.loads(raw)
        with self._lock:
            units, images = split_units(provider, body)
            cached, written = self._caches[provider].score(body, units)
            req = Request(provider, body, units, images, cached, written)
            n = len(self.requests)
            self.requests.append(req)
            return render_reply(req, n, self._script(n))

    def api_base(self, provider: str) -> str:
        return f"http://127.0.0.1:{self.port}" + ("" if provider == "anthropic" else "/v1")

    def __enter__(self) -> MockProvider:
        threading.Thread(target=self._server.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True).start()
        return self

    def __exit__(self, *exc: Any) -> None:
        self._server.shutdown()
        self._server.server_close()


# ----- running barehand -----


def find_binary(explicit: str | None = None) -> Path:
    path = Path(explicit or os.environ.get("BAREHAND_BIN") or REPO / "target/release/barehand").resolve()
    if not os.access(path, os.X_OK):
        sys.exit(f"barehand binary not found: {path}\nrun `cargo build --release`, or set BAREHAND_BIN")
    return path


class Session:
    """A container-mode session directory with its own home, workdir, and a clean environment."""

    def __init__(self, binary: Path, root: Path, mock: MockProvider, provider: str, task: str) -> None:
        self.binary, self.root, self.mock = binary, root, mock
        self.dir, self.work = root / "session", root / "work"
        for d in (self.dir, self.work, root / "home"):
            d.mkdir(parents=True)
        config = {"provider": provider, "model": MODELS[provider], "api_base": mock.api_base(provider),
                  "workdir": str(self.work)}
        (self.dir / "config.json").write_text(json.dumps(config))
        (self.dir / "task.md").write_text(task)

    def command(self, *args: str) -> list[str]:
        return [str(self.binary), "--session", str(self.dir), *args]

    def start(self, command: list[str], **options: Any) -> subprocess.Popen[str]:
        # Nothing is inherited but PATH: no user config, credentials, proxies, or custom headers.
        env = {"PATH": os.environ["PATH"], "HOME": str(self.root / "home"), "USER": "bench",
               "BAREHAND_HOME": str(self.root / "home/.barehand"),
               "OPENAI_API_KEY": "bench", "ANTHROPIC_API_KEY": "bench"}
        return subprocess.Popen(command, cwd=self.work, env=env, stdin=subprocess.DEVNULL, text=True, **options)

    def run(self, *args: str, expect: int = 0) -> None:
        proc = self.start(self.command(*args), stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        try:
            out, err = proc.communicate(timeout=180)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.communicate()
            raise RuntimeError("barehand did not finish within 180 s") from None
        if proc.returncode != expect:
            raise RuntimeError(f"barehand exited {proc.returncode}, expected {expect}: "
                               f"{self.mock.errors} {err.strip()[-600:]} {out.strip()[-200:]}")

    def meta(self) -> dict[str, Any]:
        return json.loads((self.dir / ".state/meta.json").read_text())


def padded_task(task: str) -> str:
    """`task` with about 4,500 tokens of fixed context, above every cache minimum."""
    lines = [f"- Rule {i}: keep module {i} free of side effects and record why it changes." for i in range(250)]
    return f"{task}\n\nProject notes:\n" + "\n".join(lines)


def grayscale_png(rows: list[list[int]]) -> bytes:
    """A PNG of 8-bit gray pixels."""

    def chunk(kind: bytes, data: bytes) -> bytes:
        return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data))

    header = struct.pack(">IIBBBBB", len(rows[0]), len(rows), 8, 0, 0, 0, 0)
    data = zlib.compress(b"".join(b"\0" + bytes(row) for row in rows))
    return b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", header) + chunk(b"IDAT", data) + chunk(b"IEND", b"")


def png(shade: int) -> bytes:
    """A 16x16 grayscale PNG filled with `shade`."""
    return grayscale_png([[shade] * 16] * 16)


# ----- process measurements, used by overhead.sh -----


def time_command(command: list[str], runs: int) -> dict[str, float]:
    """Wall time of `command` in milliseconds, after one unmeasured run that warms the disk cache."""
    samples = []
    for _ in range(runs + 1):
        started = time.perf_counter()
        subprocess.run(command, check=True, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                       stderr=subprocess.DEVNULL, timeout=60)
        samples.append((time.perf_counter() - started) * 1000)
    samples = samples[1:]
    return {"median_ms": statistics.median(samples), "min_ms": min(samples), "max_ms": max(samples)}


def elapsed_ms(command: list[str]) -> tuple[float, str]:
    """Wall time of one run of `command`, and its output."""
    started = time.perf_counter()
    out = subprocess.run(command, check=True, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, text=True,
                         timeout=600).stdout
    return (time.perf_counter() - started) * 1000, out.strip()


def bootstrap(runtime: str, container: str, binary: str) -> str:
    """Times copying the binary into a running container and starting it there."""
    try:
        copied, _ = elapsed_ms([runtime, "cp", binary, f"{container}:/barehand"])
    except subprocess.SubprocessError:
        raise RuntimeError(f"cannot copy {binary} into the container") from None
    try:
        ran, version = elapsed_ms([runtime, "exec", container, "/barehand", "--version"])
    except subprocess.SubprocessError:
        raise RuntimeError(f"{binary} does not run in the container") from None
    return f"{copied + ran:.0f} ms (copy the binary and run {version})"


# Runs a command and writes its exit code and `ru_maxrss` to a file. On Linux a process starts
# with the peak of the one that spawned it, so this has to be a small interpreter of its own:
# spawned from the benchmark, a command could never measure less than the benchmark itself.
LAUNCHER = """
import os, sys
pid = os.posix_spawn(sys.argv[2], sys.argv[2:], os.environ)
_, status, usage = os.wait4(pid, 0)
with open(sys.argv[1], "w") as f:
    f.write(f"{os.waitstatus_to_exitcode(status)} {usage.ru_maxrss}")
"""


def launcher(report: Path) -> list[str]:
    """The prefix that makes a command (an absolute path and arguments) write `report` at its end."""
    return [sys.executable, "-I", "-S", "-c", LAUNCHER, str(report)]


def read_report(report: Path) -> tuple[int, float]:
    """Exit code and lifetime peak memory in MB. The peak is that of the largest process among
    the command and the children it waited for; `barehand` is larger than its shells."""
    code, peak = map(int, report.read_text().split())
    return code, peak / (1024 * 1024 if sys.platform == "darwin" else 1024)  # bytes on macOS, else KB


def measure_rss(binary: Path, provider: str, turns: int) -> dict[str, Any]:
    """Peak resident memory of `barehand` over a run of `turns` turns, from start to exit."""

    def script(n: int) -> Reply:
        return Reply(text="Done.") if n + 1 >= turns else Reply(commands=[f"echo step {n + 1}; seq 1 2000"])

    with tempfile.TemporaryDirectory(prefix="barehand-bench-") as tmp, MockProvider(script) as mock:
        session = Session(binary, Path(tmp).resolve(), mock, provider, padded_task("Work through the steps."))
        report = Path(tmp) / "report"
        # A group of its own, so a timeout ends the launcher and barehand together.
        proc = session.start(launcher(report) + session.command(), stdout=subprocess.DEVNULL,
                             stderr=subprocess.PIPE, start_new_session=True)
        try:
            _, err = proc.communicate(timeout=300)
        except subprocess.TimeoutExpired:
            os.killpg(proc.pid, signal.SIGKILL)
            proc.communicate()
            raise RuntimeError("barehand did not finish within 300 s") from None
        if proc.returncode != 0:
            raise RuntimeError(f"the launcher failed: {err[-600:]}")
        code, peak = read_report(report)
        if code != 0 or len(mock.requests) != turns:
            raise RuntimeError(f"run exited {code} after {len(mock.requests)} of {turns} requests: "
                               f"{mock.errors} {err[-600:]}")
    return {"provider": provider, "turns": turns, "peak_rss_mb": round(peak, 1)}


def main() -> int:
    ap = argparse.ArgumentParser(description="Measurements behind overhead.sh.")
    sub = ap.add_subparsers(dest="what", required=True)
    p = sub.add_parser("startup", help="median wall time of a command")
    p.add_argument("--runs", type=int, default=20)
    p.add_argument("command", nargs="+")
    p = sub.add_parser("elapsed", help="wall time of one run of a command")
    p.add_argument("command", nargs="+")
    p = sub.add_parser("bootstrap", help="time to copy barehand into a running container and start it")
    p.add_argument("runtime")
    p.add_argument("container")
    p.add_argument("binary")
    p = sub.add_parser("rss", help="peak memory during a mock-server run")
    p.add_argument("--bin")
    p.add_argument("--turns", type=int, default=50)
    p.add_argument("--provider", choices=list(MODELS), default="anthropic")
    args = ap.parse_args()
    if args.what == "bootstrap":
        try:
            print(bootstrap(args.runtime, args.container, args.binary))
        except (RuntimeError, OSError) as e:
            print(e)  # on stdout, for the caller to put in its table
            return 1
        return 0
    try:
        if args.what == "startup":
            r = time_command(args.command, args.runs)
            print(f"{r['median_ms']:.1f} ms (median of {args.runs}; {r['min_ms']:.1f} to {r['max_ms']:.1f})")
        elif args.what == "elapsed":
            print(f"{elapsed_ms(args.command)[0]:.0f} ms")
        else:
            r = measure_rss(find_binary(args.bin), args.provider, args.turns)
            print(f"{r['peak_rss_mb']} MB over {args.turns} turns ({args.provider})")
    except (RuntimeError, OSError, subprocess.SubprocessError) as e:
        print(f"{type(e).__name__}: {e}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
