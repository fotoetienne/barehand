#!/usr/bin/env python3
"""Tier 3: interactive sessions of barehand, FreeHand, Pi, and Claude Code, and what their prompt cache saves.

    interactive_eval.py run --model claude-sonnet-5-5                  # print the plan, free
    IS_SANDBOX=1 interactive_eval.py run --model claude-sonnet-5-5 --spend
    interactive_eval.py report RUN_DIR [RUN_DIR ...]                   # results of finished runs, free
    interactive_eval.py mock [--arm ARM] [--task TASK]                 # all steps against a mock model, free

Each session is one task of bench/interactive_tasks.py: three prompts to one agent in a real repository
with an AGENTS.md of about 4,000 tokens and two skills. The first prompt needs a look at a screenshot. There
is a pause of 6 minutes before the second prompt, and before the third the screenshot is replaced and the
agent is restarted with its session resumed. The gap-* arms pause for 70 minutes and restart before the
second prompt instead. An arm is a harness with its cache settings, see ARMS.

`run` makes paid model calls, and only with --spend. The agents run commands without asking, with your
permissions and network access: use a container or VM, and set IS_SANDBOX=1 to confirm that it is one. Needs
Python 3.10, git, ANTHROPIC_API_KEY, and the commands of the harnesses, each a command line in BAREHAND_BIN,
FREEHAND_BIN, PI_BIN, or CLAUDE_BIN, or on the PATH. Their versions must be those of bench/manifest.json.

Every agent talks to a proxy of its own on this machine. The proxy has the API key (the agents only get a
placeholder), counts the tokens that the API reports in the same way for every harness, and prices them with
bench/prices.json. It refuses further calls once a session has cost --max-cost, so a session can end slightly
above it, by the calls that were running. A session starts only if all running ones could reach --max-cost
without exceeding --max-total. Only Anthropic models are supported: Claude Code has no others, and
`cache_ttl` and the breakpoints exist only there.
"""

from __future__ import annotations

import argparse
import ast
import contextlib
import http.client
import json
import os
import queue
import re
import shlex
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time
import urllib.parse
import uuid
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

sys.dont_write_bytecode = True
import harness  # noqa: E402
from dev_slice import MANIFEST, PRICES, usd  # noqa: E402
from interactive_tasks import TASKS, Task  # noqa: E402

BENCH = Path(__file__).resolve().parent
API = "https://api.anthropic.com"
PAUSE_S, GAP_S = 6 * 60, 70 * 60
AGENTS_MD_BYTES = 16_000  # about 4,000 tokens
STOP = threading.Event()  # set when the run is interrupted
INTERRUPTED = "interrupted"  # the `error` of the sessions that this ends


@dataclass(frozen=True)
class Arm:
    agent: str
    ttl: str
    about: str
    rolling: bool = False  # the proxy replaces barehand's breakpoints by FreeHand's
    gap: str = ""  # what happens after a pause of 70 minutes: reopen, fresh, or savepoint


ARMS = {
    "barehand-5m": Arm("barehand", "5m", "barehand with cache_ttl 5m"),
    "barehand-1h": Arm("barehand", "1h", "barehand with cache_ttl 1h, its interactive default"),
    "barehand-5m-rolling": Arm("barehand", "5m", "barehand-5m with the cache breakpoints of FreeHand", rolling=True),
    "freehand": Arm("freehand", "5m", "FreeHand, which has no other TTL"),
    "pi-5m": Arm("pi", "5m", "Pi with its default cache retention"),
    "pi-1h": Arm("pi", "1h", "Pi with PI_CACHE_RETENTION=long"),
    "claude-5m": Arm("claude", "5m", "Claude Code with FORCE_PROMPT_CACHING_5M"),
    "claude-1h": Arm("claude", "1h", "Claude Code with ENABLE_PROMPT_CACHING_1H"),
    "gap-reopen": Arm("barehand", "1h", "70-minute pause, then the whole session is sent again", gap="reopen"),
    "gap-fresh": Arm("barehand", "1h", "70-minute pause, then a fresh session without a savepoint", gap="fresh"),
    "gap-savepoint": Arm("barehand", "1h", "70-minute pause, then a fresh session with an automatic savepoint",
                         gap="savepoint"),
}


def steps(arm: Arm) -> list[tuple[str, Any]]:
    """The script of a session: `prompt` n, `pause` seconds, `screen` n, and `restart`."""
    if arm.gap:
        return [("prompt", 0), ("pause", GAP_S), ("restart", None), ("prompt", 1), ("screen", 1), ("prompt", 2)]
    return [("prompt", 0), ("pause", PAUSE_S), ("prompt", 1), ("screen", 1), ("restart", None), ("prompt", 2)]


class AgentError(Exception):
    """The harness failed, as opposed to its model."""


# ----- the workspace: a real repository, AGENTS.md, two skills, and a screenshot -----

SKILLS = {
    "release-note": """---
name: release-note
description: The format of RELEASE_NOTES.txt. Use it whenever you are asked to write a release note.
---

# Release notes

Append exactly one line to `RELEASE_NOTES.txt` in the repository root. Create the file if it does not exist.
The line has three fields, separated by ` | `:

    <kind> | <name> | <summary>

- `<kind>` is `added`, `changed`, or `fixed`, in lower case.
- `<name>` is the bare name of the function or method, without module, class, or parentheses.
- `<summary>` is one sentence of at most 100 characters, without a period at the end.

One change gets one line, even if it took several steps.
""",
    "run-checks": """---
name: run-checks
description: How to try out code of this repository without installing it. Use it before you run anything.
---

# Trying out a change

The package is not installed. Put its folder on the import path and run a short script:

    PYTHONDONTWRITEBYTECODE=1 PYTHONPATH={source} python3 -c 'import ...'

Print what you compare, so that a wrong result shows its value. Do not install anything.
""",
}


def code_map(repo: Path) -> tuple[list[str], list[str]]:
    """One line for each class and function of the repository, and the whole docstrings of those that have a long one."""
    lines, details = [], []
    # The package first, then the rest, such as tests.
    paths = sorted(repo.rglob("*.py"), key=lambda p: ("test" in str(p.relative_to(repo)), p))
    for path in paths:
        try:
            tree = ast.parse(path.read_text(encoding="utf-8"))
        except (SyntaxError, UnicodeDecodeError):
            continue
        lines += ["", f"### {path.relative_to(repo).as_posix()}", ""]
        nodes = [(n, "") for n in tree.body]
        nodes += [(m, f"{n.name}.") for n in tree.body if isinstance(n, ast.ClassDef) for m in n.body]
        for node, owner in nodes:
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                args = "" if isinstance(node, ast.ClassDef) else f"({', '.join(a.arg for a in node.args.args)})"
                doc = (ast.get_docstring(node) or "").strip().split("\n")
                lines.append(f"- `{owner}{node.name}{args}`" + (f": {doc[0]}" if doc[0] else ""))
                if len(doc) > 1:
                    details += ["", f"### {owner}{node.name}", "", *doc]
    return lines, details


def agents_md(repo: Path) -> str:
    """The guide and the code map, then docstrings, the README, and tests, as much as fits in AGENTS_MD_BYTES."""
    lines, details = code_map(repo)
    readme, tests = ([line for path in sorted(repo.glob(pattern)) for line in
                      path.read_text(encoding="utf-8").splitlines()] for pattern in ("README*", "test*.py"))
    text = (BENCH / "interactive_guide.md").read_text(encoding="utf-8")
    size = len(text.encode())
    for line in ["## Code map", *lines, "", "## Details", *details, "", "## README", "", *readme, "", "## Examples from the tests", "",
                 *tests]:
        size += len(line.encode()) + 1
        if size > AGENTS_MD_BYTES:
            break
        text += line + "\n"
    return text


# Three dots wide and five high, one digit for each row.
DIGITS = {"0": "75557", "1": "26227", "2": "71747", "3": "71717", "4": "55711", "5": "74717", "6": "74757",
          "7": "71122", "8": "75757", "9": "75717"}


def screenshot(number: int, scale: int = 24) -> bytes:
    """A PNG that shows `number` in black on white."""
    text = str(number)
    rows = [[0] * (4 * len(text) + 1)]
    for y in range(5):
        rows.append([0])
        for digit in text:
            bits = int(DIGITS[digit][y])
            rows[-1] += [bits >> 2 & 1, bits >> 1 & 1, bits & 1, 0]
    rows.append(rows[0])
    return harness.grayscale_png([[0 if dot else 255 for dot in row for _ in range(scale)]
                                  for row in rows for _ in range(scale)])


def later_number(task: Task) -> int:
    """What the screenshot shows after it was replaced."""
    return task.number + 11


def fetch(task: Task, cache: Path) -> Path:
    """The repository of the task at its commit, downloaded once."""
    repo = cache / f"{task.name}-{task.commit[:12]}"
    if not repo.is_dir():
        cache.mkdir(parents=True, exist_ok=True)
        tmp = Path(tempfile.mkdtemp(prefix=f".{task.name}-", dir=cache))
        try:
            for cmd in (["init", "-q", "--template="], ["fetch", "-q", "--depth", "1", task.url, task.commit],
                        ["checkout", "-q", "FETCH_HEAD"]):
                subprocess.run(["git", "-C", str(tmp), *cmd], check=True, capture_output=True, text=True, timeout=300)
            tmp.rename(repo)
        except subprocess.SubprocessError as e:
            shutil.rmtree(tmp, ignore_errors=True)
            raise RuntimeError(f"cannot fetch {task.url}: {getattr(e, 'stderr', None) or e}") from None
    return repo


def fetch_all(args: argparse.Namespace) -> dict[str, Path]:
    with ThreadPoolExecutor(max_workers=4) as pool:
        return dict(zip((t.name for t in args.task),  # noqa: B905 - `strict` needs Python 3.10
                        pool.map(lambda t: fetch(t, Path(args.results) / "repos"), args.task)))


def prepare(task: Task, repo: Path, work: Path, agent: str) -> None:
    """A copy of the repository in which git does not see the files added here."""
    shutil.copytree(repo, work, symlinks=True)
    guide = agents_md(work)
    (work / "AGENTS.md").write_text(guide, encoding="utf-8")
    added = ["/AGENTS.md", "/screen.png", "/.agents/", "__pycache__/"]
    folder = ".agents/skills"
    if agent == "claude":  # it reads neither AGENTS.md nor .agents by itself
        (work / "CLAUDE.md").write_text("@AGENTS.md\n")
        folder = ".claude/skills"
        added += ["/CLAUDE.md", "/.claude/"]
    for name, text in SKILLS.items():
        path = work / folder / name / "SKILL.md"
        path.parent.mkdir(parents=True)
        path.write_text(text.replace("{source}", task.source), encoding="utf-8")
    (work / ".git/info").mkdir(exist_ok=True)
    with (work / ".git/info/exclude").open("a") as f:
        f.write("\n".join(["", *added, ""]))
    (work / "screen.png").write_bytes(screenshot(task.number))


CHECK_PRELUDE = """
import sys
sys.path.insert(0, sys.argv[1])
def raises(error, function, *args, **kwargs):
    try:
        function(*args, **kwargs)
    except error:
        return
    raise AssertionError(f"no {error.__name__} for {args} {kwargs}")
"""


def grade(task: Task, work: Path) -> str:
    """Why the result is wrong, or ""."""
    code = CHECK_PRELUDE + task.check.replace("NUMBER", str(task.number))
    try:
        r = subprocess.run([sys.executable, "-I", "-B", "-c", code, str(work / task.source)], capture_output=True,
                           text=True, timeout=120, cwd=work, env={"PATH": os.environ["PATH"]}, check=False)
    except subprocess.TimeoutExpired:
        return "the check did not end within 120 s"
    if r.returncode:
        return "check: " + r.stderr.strip()[-600:]
    notes = work / "RELEASE_NOTES.txt"
    lines = notes.read_text(encoding="utf-8", errors="replace").splitlines() if notes.is_file() else []
    if len(lines) != 1 or not re.fullmatch(rf"(added|changed|fixed) \| {task.function} \| .{{0,99}}[^.]", lines[0]):
        return f"release note: {lines}"
    return ""


# ----- the proxy: counts, prices, and limits the calls of one session -----


def blocks_of(body: dict[str, Any]) -> list[dict[str, Any]]:
    """Everything in a request that can have a cache breakpoint."""
    found = [*body.get("tools", [])]
    for content in [body.get("system"), *(m.get("content") for m in body.get("messages", []))]:
        for block in content if isinstance(content, list) else []:
            found.append(block)
            if isinstance(block.get("content"), list):
                found += block["content"]
    return [b for b in found if isinstance(b, dict)]


def roll_breakpoints(body: dict[str, Any], ends: list[int]) -> None:
    """Replaces the breakpoints by those of FreeHand 0.1.6 (`cache_points` in its runtime/providers.py): the
    automatic one, and one where each of the last three requests ended. `ends` has their message counts."""
    marker = body.get("cache_control") or {"type": "ephemeral"}
    for block in blocks_of(body):
        block.pop("cache_control", None)
    body["cache_control"] = marker
    messages = body["messages"]

    def cacheable(message: dict[str, Any]) -> bool:
        content = message["content"]
        return (message["role"] in ("user", "assistant") and isinstance(content, list) and bool(content)
                and content[-1].get("type") not in ("thinking", "redacted_thinking")
                and not (content[-1].get("type") == "text" and not content[-1].get("text")))

    points: set[int] = set()
    for end in ends:
        i = min(end - 1, len(messages) - 2)  # the last message has the automatic breakpoint
        while i >= 0 and not cacheable(messages[i]):
            i -= 1
        if i >= 0:
            points.add(i)
    for i in points:
        messages[i]["content"][-1]["cache_control"] = marker


def read_usage(raw: bytes) -> tuple[dict[str, Any], bool]:
    """The usage in an answer of the API, and whether the answer is whole."""
    if raw.lstrip()[:1] == b"{":
        try:
            message = json.loads(raw)
        except ValueError:
            return {}, False
        return message.get("usage") or {}, "usage" in message
    usage: dict[str, Any] = {}
    whole = False
    for line in raw.split(b"\n"):
        if not line.startswith(b"data:"):
            continue
        try:
            event = json.loads(line[5:])
        except ValueError:
            continue  # the last line of an answer that was cut off
        for part in (event.get("message") or {}, event):
            usage.update({k: v for k, v in (part.get("usage") or {}).items() if v is not None})
        whole = whole or event.get("type") == "message_stop"
    return usage, whole


def price(usage: dict[str, Any], rate: dict[str, Any], ttls: list[str]) -> float | None:
    """The cost of a call at the rates of bench/prices.json, or None if its usage is not complete. `ttls` are those
    the request asked for."""
    written = usage.get("cache_creation_input_tokens") or 0
    split = usage.get("cache_creation")
    if split is None:  # the API may leave it out; with one TTL in the request it is not needed
        split = {f"ephemeral_{ttls[0]}_input_tokens": written} if len(ttls) == 1 else {}
    write_5m, write_1h = (split.get(f"ephemeral_{ttl}_input_tokens") or 0 for ttl in ("5m", "1h"))
    if usage.get("input_tokens") is None or usage.get("output_tokens") is None or write_5m + write_1h != written:
        return None
    return (usage["input_tokens"] * rate["input"] + (usage.get("cache_read_input_tokens") or 0) * rate["cached_input"]
            + write_5m * rate["cache_write_5m"] + write_1h * rate["cache_write_1h"]
            + usage["output_tokens"] * rate["output"]) / 1e6


def most(raw: bytes, body: dict[str, Any], images: int, rate: dict[str, Any]) -> float:
    """What a call can cost at most. No token is shorter than a byte, but the size of an image says little about its
    tokens (under 5,000), and the API adds a few hundred for the use of tools."""
    tokens = len(raw) + 5000 * images + 1000
    return (tokens * max(rate["input"], rate["cache_write_1h"]) + (body.get("max_tokens") or 0) * rate["output"]) / 1e6


class Proxy:
    """Forwards the calls of one session to `upstream` with `key`. `calls` has a record of each one."""

    def __init__(self, upstream: str, key: str, model: str, limit: float, rolling: bool = False) -> None:
        self.calls: list[dict[str, Any]] = []
        self.step = ""  # what the session is doing now
        self.spent = 0.0  # with an upper bound for calls of unknown cost
        self.limited = False
        self._upstream, self._key, self._model = urllib.parse.urlsplit(upstream), key, model
        self._limit, self._rolling = limit, rolling
        self._ends: list[int] = []
        # The provider's cache belongs to the API key. Without a mark of its own, a session could read what
        # another one has written, and be kept warm by it during its pause.
        self._mark = f"\n[session {uuid.uuid4().hex[:8]}]"
        self._lock = threading.Lock()
        self._running: dict[int, tuple[dict[str, Any], float]] = {}  # calls with their upper bound
        self._closed = False
        proxy = self

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self) -> None:
                proxy._post(self)

            def log_message(self, *args: Any) -> None:
                pass

        self._server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self._server.daemon_threads = True
        self.url = f"http://127.0.0.1:{self._server.server_address[1]}"

    def __enter__(self) -> Proxy:
        threading.Thread(target=self._server.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True).start()
        return self

    def __exit__(self, *exc: Any) -> None:
        self._server.shutdown()
        self._server.server_close()

    def finish(self, patience: float = 60) -> None:
        """Waits for the calls that the agent left running, whose tokens are billed all the same. Those that take
        longer count as lost."""
        end = time.monotonic() + patience
        while self._running and time.monotonic() < end:
            time.sleep(0.05)
        with self._lock:
            self._closed = True
            for call, bound in self._running.values():
                self.spent += bound
                self.calls.append({**call, "status": 0, "error": "still running at the end of the session"})
            self._running.clear()

    def restarted(self) -> None:
        """FreeHand keeps the ends of its last requests in memory only."""
        self._ends = []

    def _refusal(self, path: str, body: Any) -> str:
        if path not in ("/v1/messages", "/v1/messages/count_tokens") or not isinstance(body, dict):
            return f"the benchmark does not forward {path}"
        if body.get("model") != self._model:
            return f"the benchmark allows only {self._model}, not {body.get('model')}"
        if self.spent >= self._limit:
            self.limited = True
            return f"the session has reached its cost limit of ${self._limit:g}"
        return ""

    def _post(self, client: BaseHTTPRequestHandler) -> None:
        raw = client.rfile.read(int(client.headers.get("content-length") or 0))
        path = client.path.split("?")[0]
        try:
            body = json.loads(raw)
        except ValueError:
            body = None
        call: dict[str, Any] = {"step": self.step, "ts": time.time(), "path": path}
        with self._lock:
            refusal = self._refusal(path, body)
        if refusal:
            # No harness retries a 400.
            self._answer(client, 400, {"type": "error", "error": {"type": "invalid_request_error", "message": refusal}})
            self._record({**call, "status": 400, "refused": refusal})
            return
        metered = path == "/v1/messages"
        if metered:
            if self._rolling:
                roll_breakpoints(body, self._ends)
            for tool in body.get("tools") or []:
                if "description" in tool:  # the first one is where the prompt starts
                    tool["description"] += self._mark
                    break
            raw = json.dumps(body, ensure_ascii=False).encode()
            found = blocks_of(body)
            markers = [b["cache_control"] for b in [body, *found] if b.get("cache_control")]
            call.update(tools=len(body.get("tools") or []), images=sum(b.get("type") == "image" for b in found),
                        ttl=sorted({m.get("ttl", "5m") for m in markers}), breakpoints=len(markers))
        rate = PRICES[f"anthropic/{self._model}"]
        bound = most(raw, body, call.get("images", 0), rate)  # in case its usage gets lost
        with self._lock:
            if self._closed:
                return
            if metered:
                self._running[id(call)] = (call, bound)
        try:
            status, out = self._forward(client, raw)
        except (OSError, http.client.HTTPException) as e:
            # Without a status the API may still have billed the call.
            self._answer(client, 502, {"type": "error", "error": {"type": "api_error", "message": str(e)}})
            status, out = 0, b""
            call["error"] = f"{type(e).__name__}: {e}"
        done = {**call, "status": status, "seconds": round(time.time() - call["ts"], 3)}
        cost: float | None = 0.0
        if status >= 400:
            done["error"] = out[:500].decode(errors="replace")
        elif metered:
            usage, whole = read_usage(out)
            cost = price(usage, rate, call["ttl"]) if whole else None
            if cost is None:
                # The start of an answer has the final number of input tokens.
                known = price({**usage, "output_tokens": body.get("max_tokens") or 0}, rate, call["ttl"])
                bound = bound if known is None else known
            done.update(usage=usage, cost=cost)
        with self._lock:
            if metered and self._running.pop(id(call), None) is None:
                return  # `finish` has counted it
            self.spent += bound if cost is None else cost
            if done.get("cost") is not None:
                self._ends = [*self._ends, len(body["messages"])][-3:]
            self.calls.append(done)

    def _record(self, call: dict[str, Any]) -> None:
        with self._lock:
            self.calls.append(call)

    @staticmethod
    def _answer(client: BaseHTTPRequestHandler, status: int, body: dict[str, Any]) -> None:
        raw = json.dumps(body).encode()
        with contextlib.suppress(OSError):
            client.send_response(status)
            client.send_header("content-type", "application/json")
            client.send_header("content-length", str(len(raw)))
            client.end_headers()
            client.wfile.write(raw)

    def _forward(self, client: BaseHTTPRequestHandler, raw: bytes) -> tuple[int, bytes]:
        """Passes the answer on while it arrives. Reads it to its end even if the client has gone, for its usage."""
        kind = http.client.HTTPSConnection if self._upstream.scheme == "https" else http.client.HTTPConnection
        connection = kind(self._upstream.netloc, timeout=600)
        own = {"host", "content-length", "connection", "accept-encoding", "transfer-encoding", "authorization",
               "x-api-key"}
        headers = {k: v for k, v in client.headers.items() if k.lower() not in own}
        try:
            connection.request("POST", client.path, raw, {**headers, "x-api-key": self._key})
            answer = connection.getresponse()
            gone = False
            try:
                client.send_response(answer.status)
                for name, value in answer.getheaders():
                    if name.lower() not in ("connection", "transfer-encoding", "content-length", "date", "server"):
                        client.send_header(name, value)
                client.end_headers()  # HTTP/1.0: the end of the connection is the end of the answer
            except OSError:
                gone = True
            out = b""
            while True:
                try:
                    part = answer.read1(65536)
                except (OSError, http.client.HTTPException):
                    break  # the usage read so far is not whole, which is noticed later
                if not part:
                    return answer.status, out
                out += part
                if not gone:
                    try:
                        client.wfile.write(part)
                        client.wfile.flush()
                    except OSError:
                        gone = True
            return answer.status, out
        finally:
            connection.close()


# ----- the harnesses, each as a process that stays open between prompts -----


def command_of(agent: str) -> list[str]:
    """The command of a harness, from its variable or the PATH."""
    given = os.environ.get(f"{agent.upper()}_BIN")
    if given:
        # The agents start in another folder. Links stay, since a virtual environment depends on them.
        return [os.path.abspath(word) if "/" in word and os.path.exists(word) else word for word in shlex.split(given)]
    built = harness.REPO / "target/release/barehand"
    return [str(built)] if agent == "barehand" and built.is_file() else [agent]


def version_of(agent: str) -> str:
    with tempfile.TemporaryDirectory() as home:
        env = {"PATH": os.environ["PATH"], "HOME": home}
        try:
            r = subprocess.run([*command_of(agent), "--version"], capture_output=True, text=True, timeout=120, env=env,
                               stdin=subprocess.DEVNULL, check=True)
        except (OSError, subprocess.SubprocessError) as e:
            raise RuntimeError(f"cannot run {agent}, set {agent.upper()}_BIN: {e}") from None
    return (r.stdout.strip() or r.stderr.strip()).splitlines()[-1]


class Agent:
    """A harness that reads and writes JSON lines. `start` begins the session, or resumes it later."""

    env: dict[str, str] = {}
    turn_end = ""  # the type of the message that ends a turn, unless it names its prompt

    def __init__(self, arm: Arm, root: Path, url: str, model: str, effort: str, timeout: float) -> None:
        self.arm, self.root, self.url, self.model, self.effort = arm, root, url, model, effort
        self.work, self.home, self.timeout = root / "work", root / "home", timeout
        self.session = ""
        self.proc: subprocess.Popen[str] | None = None
        self.pending = False  # a prompt was sent, and its turn has not ended
        self.extra_turns = 0  # turns that ended although no prompt was pending
        self.home.mkdir()
        self.configure()

    def configure(self) -> None:
        """Writes the user's settings."""

    def start(self, resume: bool) -> None:
        raise NotImplementedError

    def prompt(self, text: str) -> None:
        """Sends a prompt and returns at the end of the turn."""
        raise NotImplementedError

    def spawn(self, *args: str) -> None:
        # Nothing else is inherited, so no settings or credentials of the user play a role.
        env = {"PATH": os.environ["PATH"], "HOME": str(self.home), "USER": "bench", "LANG": "C.UTF-8", "TERM": "dumb",
               "IS_SANDBOX": "1", "PYTHONDONTWRITEBYTECODE": "1", "ANTHROPIC_API_KEY": "placeholder", **self.env}
        with (self.root / "stderr.log").open("a") as err:
            self.proc = subprocess.Popen([*command_of(self.arm.agent), *args], cwd=self.work, env=env, text=True,
                                         stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=err, encoding="utf-8",
                                         errors="replace", start_new_session=True)
        self.lines: queue.Queue[dict[str, Any] | None] = queue.Queue()
        self.reader = threading.Thread(target=self._read, args=(self.proc, self.lines), daemon=True)
        self.reader.start()

    def _read(self, proc: subprocess.Popen[str], lines: queue.Queue[dict[str, Any] | None]) -> None:
        assert proc.stdout
        with proc.stdout, (self.root / "stdout.log").open("a", encoding="utf-8") as log:
            for line in proc.stdout:
                log.write(line)
                with contextlib.suppress(ValueError):
                    message = json.loads(line)
                    if isinstance(message, dict):
                        lines.put(message)
        lines.put(None)

    def send(self, message: dict[str, Any] | str) -> None:
        assert self.proc and self.proc.stdin
        try:
            self.proc.stdin.write((message if isinstance(message, str) else json.dumps(message)) + "\n")
            self.proc.stdin.flush()
        except OSError as e:
            raise AgentError(f"{self.arm.agent} does not read its input: {e}") from None

    def ask(self, text: str) -> None:
        """Runs `prompt`, and notices if a turn that nobody asked for has ended before or ends later."""
        self.drain()
        self.pending = True
        self.prompt(text)  # after an error the turn may still end, which is no extra one
        self.pending = False

    def drain(self) -> None:
        """Drops what arrived since the last turn."""
        while True:
            try:
                message = self.lines.get_nowait()
            except queue.Empty:
                return
            if message is None:
                self.lines.put(None)  # `wait` reports the end of the process
                return
            if self.turn_end and message.get("type") == self.turn_end and not self.pending:
                self.extra_turns += 1

    def wait(self, matches: Callable[[dict[str, Any]], Any]) -> dict[str, Any]:
        """The next message that matches."""
        end = time.monotonic() + self.timeout
        while not STOP.is_set():
            if time.monotonic() > end:
                raise AgentError(f"timeout: no end of the turn after {self.timeout:g} s")
            try:
                message = self.lines.get(timeout=0.5)
            except queue.Empty:
                continue
            if message is None:
                assert self.proc
                raise AgentError(f"{self.arm.agent} ended by itself with exit code {self.proc.wait()}")
            if matches(message):
                return message
        raise AgentError(INTERRUPTED)

    def stop(self) -> None:
        """Ends the process as a user would, by closing its input, and then whatever it left running."""
        if not self.proc:
            return
        with contextlib.suppress(OSError):
            self.proc.stdin.close()  # type: ignore[union-attr]
        with contextlib.suppress(subprocess.TimeoutExpired):
            self.proc.wait(timeout=0 if STOP.is_set() else 60)
        with contextlib.suppress(OSError):
            os.killpg(self.proc.pid, signal.SIGKILL)
        self.proc.wait()
        self.proc = None
        self.reader.join(5)
        self.drain()


class Barehand(Agent):
    """`--rpc`, or the interactive mode on a pipe where an automatic savepoint is needed: only that one asks for
    it. The interactive mode has no messages to read, so the end of a turn comes from `meta.json`."""

    turn_end = "idle"
    piped = False
    lead: int | None = None  # `savepoint_lead`, for the mock

    def configure(self) -> None:
        self.env = {"BAREHAND_HOME": str(self.home / ".barehand")}
        (self.home / ".barehand").mkdir()
        self.save({"projects": {str(self.work): True}})

    def save(self, config: dict[str, Any]) -> None:
        (self.home / ".barehand/config.json").write_text(json.dumps(config))

    def start(self, resume: bool) -> None:
        if resume:
            # The size limit for a fresh session is left out of the comparison: these sessions are smaller.
            flag = {"": [], "reopen": ["--full"]}.get(self.arm.gap, ["--fresh"])
            self.piped = False
            self.spawn("--rpc", "--resume", self.session, *flag)
        else:
            args = ["--provider", "anthropic", "-m", self.model, "--effort", self.effort, "--api-base", self.url,
                    "--cache-ttl", self.arm.ttl]
            self.piped = self.arm.gap == "savepoint"
            if self.piped:
                lead = {} if self.lead is None else {"savepoint_lead": self.lead}
                self.save({"projects": {str(self.work): True}, "auto_savepoint": True, "resume_fresh_tokens": 1000,
                           "resume_fresh_tokens_with_savepoint": 1000, **lead})
                self.spawn(*args)
                return
            self.spawn("--rpc", *args)
        self.wait(lambda m: m.get("type") == "ready")
        if not resume:
            self.session = self.folder().name

    def folder(self) -> Path:
        """The first session. A fresh one that continues it comes later."""
        return min((self.home / ".barehand/sessions").iterdir())

    def journal(self, kind: str) -> list[dict[str, Any]]:
        try:
            text = (self.folder() / "log/journal.jsonl").read_text(encoding="utf-8")
        except (OSError, ValueError):  # not there yet
            return []
        # The last line may still be incomplete.
        events = [json.loads(line) for line in text.split("\n")[:-1] if line]
        return [e for e in events if e.get("kind") == kind]

    def prompt(self, text: str) -> None:
        if self.piped:  # for the first prompt only, so any final status is that of its turn
            self.send(text)
            end = time.monotonic() + self.timeout
            while (status := self.status()) in ("", "idle", "running"):
                if self.proc and self.proc.poll() is not None:
                    raise AgentError(f"barehand ended by itself with exit code {self.proc.returncode}")
                if STOP.wait(0.2):
                    raise AgentError(INTERRUPTED)
                if time.monotonic() > end:
                    raise AgentError(f"timeout: no end of the turn after {self.timeout:g} s")
            self.session = self.folder().name
            reason = "see stdout.log"
        else:
            self.send({"type": "submit", "text": text})
            m = self.wait(lambda m: m.get("type") == "idle" or (m.get("type") == "response" and not m.get("ok")))
            status, reason = m.get("status"), m.get("text") or m.get("error")
        if status != "replied":
            raise AgentError(f"barehand: {status}: {reason}")

    def status(self) -> str:
        """The status in `meta.json`, or "" if there is none yet."""
        try:
            return json.loads((self.folder() / ".state/meta.json").read_text(encoding="utf-8"))["status"]
        except (OSError, ValueError):
            return ""

    def savepoint(self) -> str:
        """What came of the automatic savepoint."""
        asked = [e.get("outcome") or "" for e in self.journal("savepoint_check") if e.get("ran")]
        return asked[-1] if asked else "none"


class Freehand(Agent):
    """`freehand acp`: JSON-RPC."""

    def configure(self) -> None:
        self.env = {"FREEHAND_HOME": str(self.home / ".freehand")}
        (self.home / ".freehand").mkdir(mode=0o700)
        (self.home / ".freehand/config.json").write_text(json.dumps({"projects": {str(self.work): "trusted"}}))
        self.id = 0

    def call(self, method: str, **params: Any) -> dict[str, Any]:
        self.id += 1
        self.send({"jsonrpc": "2.0", "id": self.id, "method": method, "params": params})
        answer = self.wait(lambda m: m.get("id") == self.id and "method" not in m)
        if "error" in answer:
            raise AgentError(f"freehand: {method}: {answer['error'].get('message')}")
        return answer["result"]

    def start(self, resume: bool) -> None:
        self.spawn("--provider", "anthropic", "--api-base", self.url, "--api-key-env", "ANTHROPIC_API_KEY",
                   "--model", self.model, "--effort", self.effort, "acp")
        self.call("initialize", protocolVersion=1, clientCapabilities={})
        if resume:
            self.call("session/load", sessionId=self.session, cwd=str(self.work), mcpServers=[])
        else:
            self.session = self.call("session/new", cwd=str(self.work), mcpServers=[])["sessionId"]

    def prompt(self, text: str) -> None:
        reason = self.call("session/prompt", sessionId=self.session, prompt=[{"type": "text", "text": text}])
        if reason.get("stopReason") != "end_turn":
            raise AgentError(f"freehand: {reason.get('stopReason')}")


class Pi(Agent):
    """`pi --mode rpc`."""

    turn_end = "agent_settled"

    def configure(self) -> None:
        self.session = str(uuid.uuid4())
        self.env = {"PI_OFFLINE": "1", "PI_TELEMETRY": "0", "PI_SKIP_VERSION_CHECK": "1",
                    "PI_CACHE_RETENTION": "long" if self.arm.ttl == "1h" else "short"}
        rate = PRICES[f"anthropic/{self.model}"]
        # Pi's own catalog may be older than the model. The fields are those it has for claude-sonnet-5.
        model = {"id": self.model, "reasoning": True, "input": ["text", "image"], "contextWindow": 1_000_000,
                 "maxTokens": 128_000, "compat": {"forceAdaptiveThinking": True, "supportsStrictTools": True},
                 "thinkingLevelMap": {"xhigh": "xhigh", "max": "max"}, "promptCache": {"short": 300, "long": 3600},
                 "cost": {"input": rate["input"], "output": rate["output"], "cacheRead": rate["cached_input"],
                          "cacheWrite": rate["cache_write_5m"]}}
        folder = self.home / ".pi/agent"
        folder.mkdir(parents=True)
        (folder / "models.json").write_text(json.dumps({"providers": {"anthropic": {
            "baseUrl": self.url, "api": "anthropic-messages", "models": [model]}}}))

    def start(self, resume: bool) -> None:
        self.spawn("--mode", "rpc", "--provider", "anthropic", "--model", self.model, "--thinking", self.effort,
                   "--approve", *(["--session", self.session] if resume else ["--session-id", self.session]))
        self.send({"id": "ready", "type": "get_state"})
        answer = self.wait(lambda m: m.get("id") == "ready")
        found = ((answer.get("data") or {}).get("model") or {}).get("id")
        if found != self.model:
            raise AgentError(f"pi: started with the model {found}")

    def prompt(self, text: str) -> None:
        self.send({"id": "prompt", "type": "prompt", "message": text})
        last: dict[str, Any] = {}

        def ended(m: dict[str, Any]) -> bool:
            if m.get("type") == "message_end" and m["message"].get("role") == "assistant":
                last.update(reason=m["message"].get("stopReason"), error=m["message"].get("errorMessage"))
            if m.get("type") == "response" and m.get("id") == "prompt" and not m.get("success"):
                last.update(reason="refused", error=m.get("error"))
                return True
            return m.get("type") == "agent_settled"

        self.wait(ended)
        if last.get("reason") != "stop":
            raise AgentError(f"pi: {last.get('reason')}: {last.get('error')}")


class Claude(Agent):
    """`claude -p` with streamed input, which goes on after a turn."""

    turn_end = "result"

    def configure(self) -> None:
        self.session = str(uuid.uuid4())
        self.env = {"ANTHROPIC_BASE_URL": self.url, "CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC": "1",
                    "DISABLE_AUTOUPDATER": "1", "DISABLE_TELEMETRY": "1",
                    # The end of a background command would start a turn that no prompt asked for.
                    "CLAUDE_CODE_DISABLE_BACKGROUND_TASKS": "1",
                    # Its helper calls would go to another model, and the comparison is about one.
                    "ANTHROPIC_DEFAULT_HAIKU_MODEL": self.model, "ANTHROPIC_SMALL_FAST_MODEL": self.model,
                    "ENABLE_PROMPT_CACHING_1H" if self.arm.ttl == "1h" else "FORCE_PROMPT_CACHING_5M": "1"}

    def start(self, resume: bool) -> None:
        # The web tools are billed apart from the tokens, and no other harness has them.
        self.spawn("-p", "--input-format", "stream-json", "--output-format", "stream-json", "--verbose", "--model",
                   self.model, "--effort", self.effort, "--dangerously-skip-permissions", "--strict-mcp-config",
                   "--disallowedTools", "WebSearch,WebFetch", "--resume" if resume else "--session-id", self.session)

    def prompt(self, text: str) -> None:
        self.send({"type": "user", "message": {"role": "user", "content": text}})
        result = self.wait(lambda m: m.get("type") == "result")
        if result.get("is_error") or result.get("subtype") != "success":
            raise AgentError(f"claude: {result.get('subtype')}: {result.get('result') or result.get('errors')}")


AGENTS: dict[str, type[Agent]] = {"barehand": Barehand, "freehand": Freehand, "pi": Pi, "claude": Claude}


# ----- a session -----


@dataclass
class Settings:
    model: str
    effort: str
    max_cost: float
    timeout: float
    upstream: str = API
    key: str = ""
    mock: MockModel | None = None  # leaves out the pauses


def play(arm: Arm, task: Task, agent: Agent, proxy: Proxy, mock: bool) -> dict[str, Any]:
    """Runs the script of a session. Returns what is only known here, with `error` if the harness failed."""
    found: dict[str, Any] = {"error": None}
    try:
        proxy.step = "prompt 1"
        agent.start(resume=False)
        for step, value in steps(arm):
            if step == "prompt":
                proxy.step = f"prompt {value + 1}"
                agent.ask(task.prompts[value])
                if proxy.limited:
                    raise AgentError("cost limit")
            elif step == "pause":
                proxy.step = "pause"
                if not mock:
                    STOP.wait(value)
                if isinstance(agent, Barehand) and agent.piped:
                    end = time.monotonic() + (60 if mock else 0)
                    while agent.savepoint() == "none" and time.monotonic() < end:
                        time.sleep(0.2)
                    found["savepoint"] = agent.savepoint()
            elif step == "screen":
                (agent.work / "screen.png").write_bytes(screenshot(later_number(task)))
            else:
                agent.stop()
                proxy.restarted()
                agent.start(resume=True)
            if STOP.is_set():
                raise AgentError(INTERRUPTED)
    except Exception as e:  # noqa: BLE001 - an answer that no driver expects is an error of the harness, too
        reason = str(e) if isinstance(e, AgentError) else f"{type(e).__name__}: {e}"
        found["error"] = "cost limit" if proxy.limited else INTERRUPTED if STOP.is_set() else reason
    finally:
        agent.stop()
        found["extra_turns"] = agent.extra_turns
    return found


def deviations_of(arm: Arm, calls: list[dict[str, Any]], found: dict[str, Any]) -> list[str]:
    """What makes a session differ from its script, although the harness reported no error. Its cost cannot be compared
    with that of other sessions."""
    main = [c for c in calls if c.get("tools") and c["status"] == 200]
    deviations = []
    if not any(c["images"] for c in main):
        deviations.append("no call had the screenshot")
    if wrong := sorted({ttl for c in main for ttl in c["ttl"]} - {arm.ttl}):
        deviations.append(f"asked for the {wrong[0]} cache instead of {arm.ttl}")
    # By prompt, because a setting can get lost at the restart. A single call may have a reason to go without.
    for step in sorted({c["step"] for c in main}):
        if not any(c["ttl"] for c in main if c["step"] == step):
            deviations.append(f"never asked for a cache in {step}")
    if extra := found.get("extra_turns"):
        deviations.append(f"{extra} turns ended without a prompt, so prompts and answers may not match")
    if arm.gap == "savepoint" and found.get("savepoint") != "written":
        deviations.append(f"automatic savepoint: {found.get('savepoint', 'none')}")
    return deviations


def problems_of(calls: list[dict[str, Any]]) -> list[str]:
    """What else is worth a look."""
    problems = sorted({c["refused"] for c in calls if "refused" in c})
    if failed := sum(c["status"] != 200 and "refused" not in c for c in calls):
        problems.append(f"{failed} calls failed at the API")
    return problems


def run_session(name: str, task: Task, repo: Path, folder: Path, settings: Settings) -> dict[str, Any]:
    """Runs one task with one arm, grades it, and writes `result.json` into `folder`."""
    arm = ARMS[name]
    folder.mkdir(parents=True)
    # Outside of any other repository, whose AGENTS.md or CLAUDE.md the agents would find.
    root = Path(tempfile.mkdtemp(prefix="interactive-")).resolve()
    started = time.time()
    try:
        prepare(task, repo, root / "work", arm.agent)
        with Proxy(settings.upstream, settings.key, settings.model, settings.max_cost, arm.rolling) as proxy:
            agent = AGENTS[arm.agent](arm, root, proxy.url, settings.model, settings.effort, settings.timeout)
            if settings.mock:
                settings.mock.work = agent.work
                if isinstance(agent, Barehand):
                    agent.lead = 2 * 3600  # longer than the cache lives: asks for the savepoint at once
            found = play(arm, task, agent, proxy, settings.mock is not None)
            proxy.finish(10 if STOP.is_set() else 60)
            calls = list(proxy.calls)
        try:
            wrong = grade(task, root / "work")
        except Exception as e:  # noqa: BLE001 - what the agent left can be anything, and the cost must be saved
            wrong = f"cannot check: {type(e).__name__}: {e}"
        result = {"arm": name, "task": task.name, "model": settings.model, "effort": settings.effort,
                  "passed": not wrong, "wrong": wrong, **found, "problems": problems_of(calls),
                  "deviations": deviations_of(arm, calls, found),
                  "started": started, "seconds": round(time.time() - started, 1), "charged": proxy.spent, "calls": calls}
        (folder / "result.json").write_text(json.dumps(result, indent=1))
        return result
    finally:
        # The transcripts and the repository, for a look at what went wrong.
        for part in root.iterdir():
            shutil.move(str(part), str(folder / part.name))
        root.rmdir()


# ----- run -----


def plan(args: argparse.Namespace) -> None:
    """Prints what a run would do."""
    described = {"prompt": lambda n: f"prompt {n + 1}", "pause": lambda s: f"pause of {s // 60} min",
                 "screen": lambda _: "new screen.png", "restart": lambda _: "restart and resume"}
    for name in args.arm:
        arm = ARMS[name]
        print(f"{name}: {arm.about}\n  {shlex.join(command_of(arm.agent))}: "
              + ", ".join(described[step](value) for step, value in steps(arm)))
    print("\nTasks:")
    for task in args.task:
        print(f"  {task.name}: {task.function} in {task.url} at {task.commit[:12]}")
    count = len(args.arm) * len(args.task)
    print(f"\n{count} sessions with {args.model} at effort {args.effort}, {args.concurrent} at a time, each for at most "
          f"${args.max_cost:g}, all together for at most ${args.max_total:g}")
    pauses = [sum(value for step, value in steps(ARMS[name]) if step == "pause") for name in args.arm]
    total = sum(pauses) * len(args.task)
    together = max(1, min(args.concurrent, int(args.max_total / args.max_cost + 1e-9)))
    print(f"The pauses alone take {total / 3600:.1f} h, so the run takes at least "
          f"{max(total / together, *pauses) / 3600:.1f} h with {together} sessions at a time")


def preflight(args: argparse.Namespace) -> dict[str, str]:
    """Stops if a paid run cannot work. Returns the versions of the harnesses."""
    if sys.version_info < (3, 10):
        sys.exit("interactive_eval: needs Python 3.10 or later")
    if not os.environ.get("ANTHROPIC_API_KEY"):
        sys.exit("interactive_eval: set ANTHROPIC_API_KEY")
    if os.environ.get("IS_SANDBOX") != "1":
        sys.exit("interactive_eval: the agents run commands without asking. Start this in a container or VM, and set "
                 "IS_SANDBOX=1 there")
    versions = {}
    for agent in sorted({ARMS[name].agent for name in args.arm}):
        try:
            versions[agent] = version_of(agent)
        except RuntimeError as e:
            sys.exit(f"interactive_eval: {e}")
        want = MANIFEST.get(agent, {}).get("version")
        if want and want not in versions[agent].split():
            sys.exit(f"interactive_eval: needs {agent} {want}, found {versions[agent]}")
    return versions


class Budget:
    """Lets a session start only if it and all running ones can reach their limit within the total."""

    def __init__(self, total: float, each: float) -> None:
        self.spent, self.running = 0.0, 0
        self._total, self._each = total, each
        self._changed = threading.Condition()

    def start(self) -> bool:
        with self._changed:
            while not STOP.is_set():
                if self.spent + (self.running + 1) * self._each <= self._total + 1e-9:
                    self.running += 1
                    return True
                if not self.running:
                    return False
                self._changed.wait(1)  # a running session may cost less than its limit
            return False

    def end(self, cost: float) -> None:
        with self._changed:
            self.running -= 1
            self.spent += cost
            self._changed.notify_all()


def run(args: argparse.Namespace) -> int:
    plan(args)
    if not args.spend:
        print("\nNothing was run. Add --spend to make these paid model calls.")
        return 0
    versions = preflight(args)
    settings = Settings(args.model, args.effort, args.max_cost, args.timeout, args.upstream,
                        os.environ["ANTHROPIC_API_KEY"])
    repos = fetch_all(args)
    folder = Path(args.results) / f"interactive-{args.model}-{int(time.time())}"
    folder.mkdir(parents=True)
    (folder / "run.json").write_text(json.dumps({
        "model": args.model, "effort": args.effort, "rates": PRICES[f"anthropic/{args.model}"],
        "max_cost": args.max_cost, "versions": versions,
        "arms": args.arm, "tasks": [t.name for t in args.task]}, indent=1))
    budget = Budget(args.max_total, args.max_cost)

    def session(job: tuple[Task, str]) -> bool:
        task, name = job
        if not budget.start():
            print(f"{name} {task.name}: not run", flush=True)
            return False
        cost = args.max_cost  # if the session leaves no result, it may have spent money too
        try:
            r = run_session(name, task, repos[task.name], folder / name / task.name, settings)
            cost = r["charged"]
            print(f"{name} {task.name}: {verdict(r)}, ${cost:.2f}", flush=True)
            return not r["error"]
        except Exception as e:  # noqa: BLE001 - one broken session must not end the others
            print(f"{name} {task.name}: {type(e).__name__}: {e}", file=sys.stderr, flush=True)
            return False
        finally:
            budget.end(cost)

    print(flush=True)
    # All arms of a task run close together, so that a slow hour of the API does not hit only one of them.
    jobs = [(task, name) for task in args.task for name in args.arm]
    with ThreadPoolExecutor(max_workers=args.concurrent) as pool:
        results = [pool.submit(session, job) for job in jobs]
        try:
            done = [r.result() for r in results]
        except KeyboardInterrupt:
            STOP.set()  # the sessions stop their agents and write what they have
            print("interactive_eval: stopping", file=sys.stderr)
            done = [r.result() for r in results]
    print(f"\nAbout ${budget.spent:.2f} of ${args.max_total:g} spent. Results: {folder}")
    return 0 if all(done) else 1


# ----- report -----


def verdict(r: dict[str, Any]) -> str:
    return ("passed" if r["passed"] else "failed") + (f" ({r['error']})" if r["error"] else "")


def metered(r: dict[str, Any], step: str = "") -> list[dict[str, Any]]:
    """The calls that were answered, and so billed."""
    return [c for c in r["calls"] if "usage" in c and c["step"].startswith(step)]


def cost_of(r: dict[str, Any]) -> float | None:
    """The cost of a session, or None if a call has no known cost."""
    known = [c.get("cost") for c in r["calls"] if "usage" in c or (c["status"] == 0 and c["path"] == "/v1/messages")]
    return None if None in known else sum(known)


def cached_share(calls: list[dict[str, Any]]) -> str:
    def total(*kinds: str) -> int:
        return sum(c["usage"].get(kind) or 0 for c in calls for kind in kinds)

    cached = total("cache_read_input_tokens")
    every = total("input_tokens", "cache_creation_input_tokens") + cached
    return f"{cached / every:.1%}" if every else "-"


def dollars(rows: list[dict[str, Any]]) -> tuple[str, str]:
    """The total cost and that per solved task, both over the sessions whose cost is known."""
    known = [(cost, r) for r in rows if (cost := cost_of(r)) is not None]
    if not known:
        return "unknown", "-"
    total, solved = sum(cost for cost, _ in known), sum(r["passed"] for _, r in known)
    partial = f" ({len(known)} of {len(rows)})" if len(known) < len(rows) else ""
    return f"${total:.3f}{partial}", f"${total / solved:.3f}" if solved else "-"


def table(rows: list[list[str]]) -> None:
    widths = [max(map(len, column)) for column in zip(*rows)]  # noqa: B905 - `strict` needs Python 3.10
    for row in rows:
        print("  ".join(cell.ljust(width) for cell, width in zip(row, widths)).rstrip())  # noqa: B905


def report(args: argparse.Namespace) -> int:
    results: dict[str, list[dict[str, Any]]] = {}
    missing, interrupted, seen, rates = [], [], set(), []
    for folder in map(Path, args.runs):
        try:
            planned = json.loads((folder / "run.json").read_text(encoding="utf-8"))
        except OSError:
            sys.exit(f"interactive_eval: {folder} is not the folder of a run")
        seen.add((planned["model"], planned["effort"]))
        if planned["rates"] not in rates:
            rates.append(planned["rates"])
        for name in planned["arms"]:
            rows = results.setdefault(name, [])
            for task in planned["tasks"]:
                try:
                    r = json.loads((folder / name / task / "result.json").read_text(encoding="utf-8"))
                except OSError:
                    missing.append(f"{name} {task}")
                    continue
                if r["error"] == INTERRUPTED:  # says when the run was stopped, not how good the arm is
                    interrupted.append(f"{name} {task}: interrupted, so it is in no number above. It cost "
                                       f"{dollars([r])[0]}")
                else:
                    rows.append(r)
    if len(seen) > 1:
        sys.exit("interactive_eval: these runs have different models or efforts, so they cannot be compared")
    if len(rates) > 1:
        sys.exit("interactive_eval: bench/prices.json changed between these runs, so their costs cannot be compared")
    (model, effort), = seen
    print(f"{model} at effort {effort}\n")
    rows = [["arm", "passed", "errors", "cached input", "after call 1", "cost", "per solved task"]]
    for name, sessions in results.items():
        calls = [metered(r) for r in sessions]
        total, each = dollars(sessions)
        rows.append([name, f"{sum(r['passed'] for r in sessions)}/{len(sessions)}",
                     str(sum(bool(r["error"]) for r in sessions)), cached_share([c for cs in calls for c in cs]),
                     cached_share([c for cs in calls for c in cs[1:]]), total, each])
    table(rows)
    print("\nCached input by prompt. Before prompt 2 there is the pause (gap-*: and a restart), before prompt 3 a new "
          "screenshot (others: and a restart).")
    table([["arm", "prompt 1", "prompt 2", "prompt 3"],
           *([name, *(cached_share([c for r in sessions for c in metered(r, f"prompt {n}")]) for n in (1, 2, 3))]
             for name, sessions in results.items())])

    tasks = list(dict.fromkeys(r["task"] for sessions in results.values() for r in sessions))
    if len(results) > 1:
        # Totals over different sessions cannot be compared, and one that broke off or left its script is cheap or
        # expensive for the wrong reason. A task run more than once counts with its mean.
        costs = {name: {t: [None if r["error"] or r["deviations"] else cost_of(r) for r in sessions
                            if r["task"] == t] for t in tasks}
                 for name, sessions in results.items()}
        both = [t for t in tasks if all(c[t] and None not in c[t] for c in costs.values())]
        print(f"\nCost of the {len(both)} of {len(tasks)} tasks with whole sessions as scripted and of known cost "
              "in every arm:")
        table([[f"  {name}", f"${sum(sum(c[t]) / len(c[t]) for t in both):.3f}"] for name, c in costs.items()])
        if len(both) < len(tasks):
            print(f"  left out: {', '.join(t for t in tasks if t not in both)}")
    print()
    table([["task", *results], *([t, *(", ".join("passed" if r["passed"] else "failed" for r in sessions
                                                if r["task"] == t) or "no result" for sessions in results.values())]
                                 for t in tasks)])
    notes = [f"{name} {r['task']}: {note}" for name, sessions in results.items() for r in sessions
             for note in [*([f"error: {r['error']}"] if r["error"] else []), *r["problems"],
                          *(f"not as scripted: {d}" for d in r["deviations"]),
                          *(["cost unknown: a call was lost"] if cost_of(r) is None else [])]]
    notes += [f"{m}: no result, so it is in no number above, although it may have cost something" for m in missing]
    notes += interrupted
    if notes:
        print("\nTo look at:\n  " + "\n  ".join(notes))
    rate = rates[0]  # those of the runs, whatever bench/prices.json has now
    print(f"\nEvery cost is that of the tokens the API reported, at the same rates: {rate['source']}, {rate['date']}")
    return 0


# ----- mock -----

VIEW = """python3 - <<'END'
import json, os
path = os.environ.get("BAREHAND_SESSION") or os.environ["FREEHAND_SESSION"]
path += "/transcript.json"
data = json.load(open(path))
items = data["items"] if isinstance(data, dict) else data
items.append({"role": "user", "content": [{"type": "image", "path": "screen.png"}]})
json.dump(data, open(path, "w"))
END"""


class MockModel:
    """Solves a task with its `solution`: looks at the screenshot, appends the code, and writes the note."""

    def __init__(self, task: Task, arm: Arm, solve: bool = True) -> None:
        self.task, self.arm, self.agent, self.solve = task, arm, arm.agent, solve
        self.server = harness.MockProvider(self.reply)
        self.turns = [0, 0, 0]  # answered calls of each prompt
        self.work = Path()  # set by `run_session`

    def shell(self, command: str) -> harness.Reply:
        return harness.Reply(tools=[("Bash" if self.agent == "claude" else "bash", {"command": command})])

    def reply(self, n: int) -> harness.Reply:
        body = self.server.requests[n].body
        text = json.dumps(body["messages"], ensure_ascii=False)
        if "reply with a savepoint" in json.dumps(body["messages"][-1]):
            return harness.Reply(text=f"<!-- savepoint -->\nGoal: {self.task.function}. Next: wait for the user.")
        asked = [n for n, prompt in enumerate(self.task.prompts) if json.dumps(prompt, ensure_ascii=False)[1:-1] in text]
        if not body.get("tools") or not asked:
            return harness.Reply(text="Nothing to do.")
        step = asked[-1]
        # A harness that lost the conversation could still pass, with the files of the earlier turns. After the restart
        # before prompt 2, a fresh session rightly starts with that prompt.
        first = 1 if self.arm.gap in ("fresh", "savepoint") and step else 0
        if lost := [n + 1 for n in range(first, step) if n not in asked]:
            self.server.errors.append(f"prompt {step + 1} came without prompt {lost[0]}")
        turn = self.turns[step]
        self.turns[step] += 1
        todo = [self.look()] if step == 0 else []
        if self.solve:
            todo.append(self.shell(self.write(step)))
        return todo[turn] if turn < len(todo) else harness.Reply(text=f"Done with prompt {step + 1}.")

    def look(self) -> harness.Reply:
        if self.agent in ("pi", "claude"):
            name, key = ("read", "path") if self.agent == "pi" else ("Read", "file_path")
            # The path in the prompt is relative, and Claude Code wants an absolute one.
            return harness.Reply(tools=[(name, {key: str(self.work / "screen.png")})])
        return self.shell(VIEW)

    def write(self, step: int) -> str:
        code = self.task.solution[step].replace("NUMBER", str(self.task.number))
        command = f"cat >> {self.task.module} <<'END'\n{code}END"
        if step == 2:
            command += f"\necho 'added | {self.task.function} | A new function' >> RELEASE_NOTES.txt"
        return command


def mock_session(name: str, task: Task, repo: Path, folder: Path, model: str, solve: bool = True,
                 max_cost: float = 3.0, timeout: float = 600) -> dict[str, Any]:
    """A whole session against a mock model, without the pauses."""
    mock = MockModel(task, ARMS[name], solve)
    with mock.server as server:
        r = run_session(name, task, repo, folder, Settings(model, "high", max_cost, timeout,
                                                           server.api_base("anthropic"), "mock", mock))
    r["problems"] += dict.fromkeys(server.errors)
    return r


def run_mock(args: argparse.Namespace) -> int:
    failed, repos = 0, fetch_all(args)
    with tempfile.TemporaryDirectory(prefix="interactive-mock-") as tmp:
        def session(job: tuple[Task, str]) -> tuple[str, dict[str, Any]]:
            task, name = job
            return f"{name} {task.name}", mock_session(name, task, repos[task.name],
                                                       Path(tmp) / name / task.name, args.model)

        with ThreadPoolExecutor(max_workers=args.concurrent) as pool:
            for label, r in pool.map(session, [(t, name) for t in args.task for name in args.arm]):
                bad = [*([r["error"]] if r["error"] else []), *([r["wrong"]] if r["wrong"] else []), *r["problems"],
                       *r["deviations"]]
                failed += bool(bad)
                print(f"{label}: {'; '.join(bad) or 'ok'}, {len(metered(r))} calls, "
                      f"{cached_share(metered(r))} cached", flush=True)
    return 1 if failed else 0


# ----- command line -----


def task_named(name: str) -> Task:
    for task in TASKS:
        if task.name == name:
            return task
    raise argparse.ArgumentTypeError(f"no task {name}, there are: {', '.join(t.name for t in TASKS)}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="action", required=True)
    models = [m.split("/", 1)[1] for m in PRICES if m.startswith("anthropic/")]
    for action in ("run", "mock"):
        p = sub.add_parser(action)
        p.add_argument("--arm", action="append", choices=list(ARMS), help="repeatable; default: all")
        p.add_argument("--task", action="append", type=task_named, help="repeatable; default: all")
        p.add_argument("--model", required=action == "run", default=models[0], choices=models,
                       help="a model with a price in bench/prices.json")
        p.add_argument("--concurrent", type=int, default=4, help="sessions at a time (default: 4)")
        p.add_argument("--results", default="bench/results", help="where the results go (default: bench/results)")
        p.set_defaults(func=run if action == "run" else run_mock)
        if action == "run":
            p.add_argument("--effort", default="high")
            p.add_argument("--max-cost", type=usd, default=3.0, help="USD limit of one session (default: 3)")
            p.add_argument("--max-total", type=usd, default=50.0, help="USD limit of the whole run (default: 50)")
            p.add_argument("--timeout", type=usd, default=1800, help="seconds for one prompt (default: 1800)")
            p.add_argument("--upstream", default=API, help=argparse.SUPPRESS)  # for the tests
            p.add_argument("--spend", action="store_true", help="make the paid model calls")
    p = sub.add_parser("report")
    p.add_argument("runs", nargs="+", metavar="RUN_DIR")
    p.set_defaults(func=report)
    args = parser.parse_args()
    if args.action != "report":
        args.arm = list(dict.fromkeys(args.arm or ARMS))
        args.task = list(dict.fromkeys(args.task or TASKS))
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
