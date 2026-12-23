#!/usr/bin/env python3
"""Tests for the interactive benchmark: python3 bench/test_interactive_eval.py

The model is a mock server on this machine, and the repository is made here, so nothing is spent and no
network is needed. FreeHand, Pi, and Claude Code are played by a stub that speaks their protocols. To check
the real ones and the real tasks, also without spending: `interactive_eval.py mock`.
"""

from __future__ import annotations

import base64
import contextlib
import hashlib
import http.client
import io
import json
import os
import re
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from concurrent.futures import ThreadPoolExecutor
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from unittest import mock

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
import harness  # noqa: E402
import interactive_eval as ie  # noqa: E402
from interactive_tasks import TASKS, Task  # noqa: E402

MODEL = "claude-sonnet-5-5"
RATE = ie.PRICES[f"anthropic/{MODEL}"]
BINARY = Path(os.environ.get("BAREHAND_BIN") or harness.REPO / "target/release/barehand").resolve()
needs_binary = unittest.skipUnless(os.access(BINARY, os.X_OK), "needs target/release/barehand")

# Plays `freehand acp`, `pi --mode rpc`, and `claude -p`. It keeps the conversation in $HOME, runs the shell
# calls of the mock model, and shows it an image for a call of the read tool.
STUB = r"""
import base64, json, os, subprocess, sys, urllib.request
args = sys.argv[1:]
kind = "freehand" if "acp" in args else "pi" if "rpc" in args else "claude"
state = os.path.join(os.environ["HOME"], "stub.json")
messages = json.load(open(state)) if os.path.exists(state) else []
def option(*names):
    return next(args[args.index(n) + 1] for n in names if n in args)
def out(**message):
    print(json.dumps(message), flush=True)
if kind == "pi":
    models = json.load(open(os.path.join(os.environ["HOME"], ".pi/agent/models.json")))
    url = models["providers"]["anthropic"]["baseUrl"]
    ttl = "1h" if os.environ["PI_CACHE_RETENTION"] == "long" else "5m"
elif kind == "claude":
    url, ttl = os.environ["ANTHROPIC_BASE_URL"], "1h" if "ENABLE_PROMPT_CACHING_1H" in os.environ else "5m"
    assert ("--resume" in args) == bool(messages), args
else:
    url, ttl = option("--api-base"), "5m"
def turn(text):
    if text == "crash":
        sys.exit(3)
    messages.append({"role": "user", "content": [{"type": "text", "text": text}]})
    while True:
        body = {"model": option("--model"), "max_tokens": 100, "messages": messages,
                "system": open("AGENTS.md").read(), "tools": [{"name": "bash"}],
                "cache_control": {"type": "ephemeral", "ttl": ttl}}
        request = urllib.request.Request(url + "/v1/messages", json.dumps(body).encode(),
                                         {"content-type": "application/json", "x-api-key": os.environ["ANTHROPIC_API_KEY"]})
        try:
            reply = json.load(urllib.request.urlopen(request))
        except urllib.error.HTTPError as e:
            return e.read().decode()
        messages.append({"role": "assistant", "content": reply["content"]})
        results = []
        for block in reply["content"]:
            if block["type"] != "tool_use":
                continue
            command = block["input"].get("command", "")
            if not command or "transcript.json" in command:
                data = base64.b64encode(open("screen.png", "rb").read()).decode()
                content = [{"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": data}}]
            else:
                content = subprocess.run(["sh", "-c", command], capture_output=True, text=True).stdout
            results.append({"type": "tool_result", "tool_use_id": block["id"], "content": content})
        json.dump(messages, open(state, "w"))
        if not results:
            return ""
        messages.append({"role": "user", "content": results})
for line in sys.stdin:
    m = json.loads(line)
    if kind == "freehand":
        assert "method" in m
        if m["method"] == "session/load":
            assert m["params"]["sessionId"] == "s1" and messages
        if m["method"] == "session/prompt":
            error = turn(m["params"]["prompt"][0]["text"])
            if error:
                out(jsonrpc="2.0", id=m["id"], error={"message": error})
                continue
        out(jsonrpc="2.0", id=m["id"], result={"sessionId": "s1", "stopReason": "end_turn"})
    elif kind == "pi" and m["type"] == "get_state":
        out(type="response", id=m["id"], success=True, data={"model": {"id": option("--model")}})
    elif kind == "pi":
        out(type="response", id=m["id"], success=True)
        error = turn(m["message"])
        out(type="message_end", message={"role": "assistant", "stopReason": "error" if error else "stop",
                                         "errorMessage": error})
        out(type="agent_settled")
    else:
        error = turn(m["message"]["content"])
        out(type="result", subtype="success", is_error=bool(error), result=error)
"""


class Case(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory(ignore_cleanup_errors=True) if sys.version_info >= (3, 10) else \
            tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.tmp = Path(tmp.name).resolve()

    @staticmethod
    def repository(origin: Path) -> Task:
        """A task in a new repository."""
        (origin / "demo").mkdir(parents=True)
        functions = [f'def helper_{i}(value):\n    """Returns value plus {i}, for the callers in module {i}."""\n'
                     f"    return value + {i}\n" for i in range(400)]
        (origin / "demo/__init__.py").write_text("\n\n".join(functions))
        git = ["git", "-C", str(origin), "-c", "user.name=t", "-c", "user.email=t@example.com"]
        for cmd in (["init", "-q", "--template="], ["add", "demo"], ["commit", "-q", "--no-gpg-sign", "-m", "demo"]):
            subprocess.run([*git, *cmd], check=True, capture_output=True)
        commit = subprocess.run([*git, "rev-parse", "HEAD"], check=True, capture_output=True, text=True).stdout.strip()
        return Task("demo", str(origin), commit, "demo/__init__.py", "scale",
                    7, ("Add scale(x), see screen.png.", "Let scale take an “offset”.", "Refuse a negative x."),
                    ("\n\ndef scale(x):\n    return x * NUMBER\n",
                     "\n\ndef scale(x, offset=0):\n    return x * NUMBER + offset\n",
                     "\n\ndef scale(x, offset=0):\n    if x < 0:\n        raise ValueError(x)\n"
                     "    return x * NUMBER + offset\n"),
                    "\nfrom demo import scale\nassert scale(2, 1) == 2 * NUMBER + 1\nraises(ValueError, scale, -1)\n")

    def main(self, *argv: str):
        out, err = io.StringIO(), io.StringIO()
        with mock.patch.object(sys, "argv", ["interactive_eval.py", *argv]), \
                contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            try:
                code = ie.main()
            except SystemExit as e:
                code = e.code
        return code, out.getvalue(), err.getvalue()


class SessionTest(Case):
    @classmethod
    def setUpClass(cls):
        shared = tempfile.TemporaryDirectory()
        cls.addClassCleanup(shared.cleanup)
        cls.task = cls.repository(Path(shared.name) / "origin")
        cls.repo = ie.fetch(cls.task, Path(shared.name) / "repos")

    def setUp(self):
        super().setUp()
        (self.tmp / "stub.py").write_text(STUB)
        stub = f"{sys.executable} {self.tmp / 'stub.py'}"
        patch = mock.patch.dict(os.environ, {"FREEHAND_BIN": stub, "PI_BIN": stub, "CLAUDE_BIN": stub,
                                             "BAREHAND_BIN": str(BINARY)})
        patch.start()
        self.addCleanup(patch.stop)

    def session(self, arm, **options):
        r = ie.mock_session(arm, self.task, self.repo, self.tmp / "out" / arm, MODEL, **options)
        self.assertEqual(json.loads((self.tmp / "out" / arm / "result.json").read_text())["arm"], arm)
        return r

    def sessions(self, *arms):
        """They mostly wait for their processes, so they overlap well."""
        with ThreadPoolExecutor(max_workers=3) as pool:
            return zip(arms, pool.map(self.session, arms))  # noqa: B905 - `strict` needs Python 3.10

    def assert_good(self, r):
        self.assertEqual((r["error"], r["wrong"], r["problems"], r["deviations"], r["passed"]),
                         (None, "", [], [], True))
        self.assertEqual({c["step"] for c in r["calls"]} - {"pause"}, {"prompt 1", "prompt 2", "prompt 3"})
        self.assertGreater(ie.cost_of(r), 0)

    def test_the_other_harnesses_go_through_every_step(self):
        for arm, r in self.sessions("freehand", "pi-5m", "pi-1h", "claude-5m", "claude-1h"):
            with self.subTest(arm):
                self.assert_good(r)
                self.assertEqual({ttl for c in r["calls"] for ttl in c["ttl"]}, {ie.ARMS[arm].ttl})

    @needs_binary
    def test_barehand_goes_through_every_step(self):
        for arm, r in self.sessions("barehand-5m", "barehand-1h", "barehand-5m-rolling"):
            with self.subTest(arm):
                self.assert_good(r)
                # Only the first image of a prompt makes its messages a new prefix, neither the pause, nor the
                # new screenshot, nor the restart.
                self.assertTrue(all(c["usage"]["cache_read_input_tokens"] for c in r["calls"][2:]), r["calls"])

    @needs_binary
    def test_the_agent_gets_the_guide_the_skills_and_the_first_screenshot(self):
        r = self.session("barehand-1h")
        self.assert_good(r)
        folder = self.tmp / "out/barehand-1h"
        transcript = next((folder / "home/.barehand/sessions").iterdir()) / "transcript.json"
        first = transcript.read_text()
        for text in ("Working in this repository", "helper_7", "release-note", "run-checks"):
            self.assertIn(text, first)
        self.assertEqual((folder / "work/screen.png").read_bytes(), ie.screenshot(ie.later_number(self.task)))
        status = subprocess.run(["git", "status", "--porcelain"], cwd=folder / "work", capture_output=True, text=True,
                                check=True).stdout.split()
        self.assertEqual(status, ["M", "demo/__init__.py", "??", "RELEASE_NOTES.txt"])

    @needs_binary
    def test_the_long_pause_is_followed_by_the_right_kind_of_session(self):
        expected = {"gap-reopen": (1, None), "gap-fresh": (2, None), "gap-savepoint": (2, "written")}
        for arm, r in self.sessions(*expected):
            sessions, savepoint = expected[arm]
            with self.subTest(arm):
                self.assert_good(r)
                self.assertEqual(r.get("savepoint"), savepoint)
                self.assertEqual("pause" in {c["step"] for c in r["calls"]}, savepoint is not None)
                folder = self.tmp / "out" / arm / "home/.barehand/sessions"
                self.assertEqual(len(list(folder.iterdir())), sessions)
                # Not by name: both sessions can be from the same second.
                prior = list(folder.glob("*/.state/prior_session.txt"))
                self.assertEqual(len(prior), sessions - 1)
                if prior:
                    self.assertEqual("<!-- savepoint -->" in prior[0].read_text(), savepoint is not None)

    def test_a_harness_that_forgets_the_conversation_is_noticed(self):
        start = ie.Pi.start

        def forgetful(agent, resume):
            if resume:
                (agent.home / "stub.json").unlink()
            start(agent, resume)

        with mock.patch.object(ie.Pi, "start", forgetful):
            r = self.session("pi-5m")
        self.assertTrue(r["passed"])  # thanks to the files of the earlier turns
        self.assertEqual(r["problems"], ["prompt 3 came without prompt 1"])

    def test_every_kind_of_release_note_is_accepted(self):
        work = self.tmp / "work"
        ie.prepare(self.task, self.repo, work, "barehand")
        with (work / self.task.module).open("a") as f:
            f.write(self.task.solution[2].replace("NUMBER", str(self.task.number)))
        for kind, good in (("added", True), ("changed", True), ("fixed", True), ("removed", False)):
            (work / "RELEASE_NOTES.txt").write_text(f"{kind} | scale | A function\n")
            self.assertEqual(ie.grade(self.task, work) == "", good, kind)

    def test_an_unsolved_task_fails_without_an_error(self):
        r = self.session("pi-5m", solve=False)
        self.assertEqual((r["passed"], r["error"]), (False, None))
        self.assertIn("scale", r["wrong"])

    def test_the_cost_limit_ends_the_session(self):
        r = self.session("claude-5m", max_cost=0.000001)
        self.assertEqual((r["passed"], r["error"]), (False, "cost limit"))
        self.assertEqual(len(ie.metered(r)), 1)
        self.assertIn("cost limit of", " ".join(r["problems"]))

    def test_a_crash_is_an_error_of_the_harness(self):
        self.task = Task(**{**self.task.__dict__, "prompts": ("crash", "b", "c")})
        for arm, r in self.sessions("freehand", "pi-5m", "claude-5m"):
            with self.subTest(arm):
                self.assertIn("ended by itself with exit code 3", r["error"])

    def test_a_paid_run_and_its_report(self):
        """All of `run`, with the mock as the API."""
        env = {"ANTHROPIC_API_KEY": "real-key", "IS_SANDBOX": "1"}
        model = ie.MockModel(self.task, ie.ARMS["pi-5m"])
        with mock.patch.dict(os.environ, env), mock.patch.object(ie, "TASKS", [self.task]), \
                mock.patch.object(ie, "PAUSE_S", 0.01), model.server as server, \
                mock.patch.object(ie, "version_of", return_value=ie.MANIFEST["pi"]["version"]):
            code, out, err = self.main("run", "--model", MODEL, "--arm", "pi-5m", "--spend", "--results",
                                       str(self.tmp / "results"), "--upstream", server.api_base("anthropic"))
        self.assertEqual((code, err), (0, ""), out)
        self.assertIn("pi-5m demo: passed, $0.0", out)
        folder = out.rsplit("Results: ", 1)[1].strip()
        for path in Path(folder).rglob("*"):
            if path.is_file():
                self.assertNotIn(b"real-key", path.read_bytes(), path)
        code, out, _ = self.main("report", folder)
        self.assertEqual(code, 0)
        self.assertRegex(out, r"pi-5m +1/1 +0 +\d+\.\d% +\d+\.\d% +\$0\.\d+ +\$0\.\d+")
        self.assertNotIn("To look at", out)


    def test_a_surprise_in_a_driver_or_the_check_keeps_the_result(self):
        with mock.patch.object(ie.Pi, "prompt", side_effect=KeyError("x")), \
                mock.patch.object(ie, "grade", side_effect=FileNotFoundError("gone")):
            r = self.session("pi-5m")
        self.assertEqual((r["passed"], r["error"], r["calls"]), (False, "KeyError: 'x'", []))
        self.assertIn("cannot check", r["wrong"])


class AgentTest(Case):
    def test_output_does_not_put_off_the_timeout(self):
        (self.tmp / "work").mkdir()
        chatty = f"{sys.executable} -u -c \"import time\nwhile True: print('{{}}'); time.sleep(0.05)\""
        with mock.patch.dict(os.environ, {"PI_BIN": chatty}):
            agent = ie.Pi(ie.ARMS["pi-5m"], self.tmp, "http://127.0.0.1:1", MODEL, "high", timeout=1)
            self.addCleanup(agent.stop)
            agent.spawn()
            with self.assertRaisesRegex(ie.AgentError, "timeout"):
                agent.wait(lambda m: False)
            with mock.patch.object(ie.STOP, "is_set", return_value=True):  # it would not end by itself
                agent.stop()


    def claude(self):
        agent = ie.Claude(ie.ARMS["claude-5m"], self.tmp, "http://127.0.0.1:1", MODEL, "high", timeout=5)
        agent.lines = ie.queue.Queue()
        return agent

    def test_a_turn_that_nobody_asked_for_does_not_end_the_next_prompt(self):
        agent = self.claude()
        old, new = ({"type": "result", "subtype": s} for s in ("error", "success"))
        agent.lines.put(old)
        with mock.patch.object(agent, "send", side_effect=lambda _: agent.lines.put(new)):
            agent.ask("prompt 2")  # the old one would raise an error
        self.assertEqual((agent.extra_turns, agent.lines.qsize()), (1, 0))
        self.assertIn("1 turns ended without a prompt", " ".join(
            ie.deviations_of(agent.arm, [], {"extra_turns": agent.extra_turns})))

    def test_an_extra_turn_that_ends_during_a_prompt_is_noticed_afterwards(self):
        agent = self.claude()
        result = {"type": "result", "subtype": "success"}
        with mock.patch.object(agent, "send", side_effect=lambda _: [agent.lines.put(result) for _ in range(2)]):
            agent.ask("prompt 2")
        agent.drain()  # as `stop` does
        self.assertEqual(agent.extra_turns, 1)

    def test_a_relative_command_works_from_another_folder(self):
        (self.tmp / "bin").mkdir()
        (self.tmp / "bin/tool").symlink_to(sys.executable)
        (self.tmp / "bin/cli.py").write_text("")
        before = os.getcwd()
        self.addCleanup(os.chdir, before)
        os.chdir(self.tmp)
        for given, want in (("bin/tool bin/cli.py --a/b", [str(self.tmp / "bin/tool"), str(self.tmp / "bin/cli.py"),
                                                          "--a/b"]), ("pi", ["pi"])):
            with mock.patch.dict(os.environ, {"PI_BIN": given}):
                self.assertEqual(ie.command_of("pi"), want)


class RunTest(Case):
    def test_without_spend_nothing_runs(self):
        with mock.patch.object(ie, "run_session") as session, mock.patch.object(ie, "fetch") as fetch:
            code, out, _ = self.main("run", "--model", MODEL)
        self.assertEqual((code, session.called, fetch.called), (0, False, False))
        self.assertIn("110 sessions", out)
        self.assertIn("The pauses alone take 43.0 h, so the run takes at least 10.8 h with 4 sessions at a time", out)
        self.assertIn("pause of 70 min, restart and resume, prompt 2", out)
        self.assertIn("Nothing was run", out)

    def test_a_paid_run_needs_a_key_a_sandbox_and_the_right_version(self):
        env = {"ANTHROPIC_API_KEY": "", "IS_SANDBOX": "", "PI_BIN": "echo 0.0.1"}
        args = ("run", "--model", MODEL, "--arm", "pi-5m", "--spend")
        with mock.patch.dict(os.environ, env), mock.patch.object(ie, "fetch", side_effect=AssertionError):
            self.assertIn("set ANTHROPIC_API_KEY", self.main(*args)[0])
            os.environ["ANTHROPIC_API_KEY"] = "k"
            self.assertIn("IS_SANDBOX=1", self.main(*args)[0])
            os.environ["IS_SANDBOX"] = "1"
            self.assertIn(f"needs pi {ie.MANIFEST['pi']['version']}, found 0.0.1", self.main(*args)[0])

    def test_sessions_that_could_exceed_the_total_do_not_start(self):
        started = []

        def session(name, task, repo, folder, settings):
            started.append(name)
            return {"passed": True, "error": None, "charged": 2.0}

        env = {"ANTHROPIC_API_KEY": "k", "IS_SANDBOX": "1"}
        with mock.patch.dict(os.environ, env), mock.patch.object(ie, "run_session", session), \
                mock.patch.object(ie, "fetch"), mock.patch.object(ie, "preflight", return_value={}):
            code, out, _ = self.main("run", "--model", MODEL, "--arm", "freehand", "--spend", "--max-cost", "3",
                                     "--max-total", "10", "--results", str(self.tmp))
        # After $8 another one could reach $11.
        self.assertEqual((code, len(started), out.count("not run")), (1, 4, 6))
        self.assertIn("About $8.00 of $10 spent", out)

    def test_a_session_that_broke_off_fails_the_run(self):
        env = {"ANTHROPIC_API_KEY": "k", "IS_SANDBOX": "1"}
        broken = {"passed": False, "error": "timeout", "charged": 1.0}
        with mock.patch.dict(os.environ, env), mock.patch.object(ie, "run_session", return_value=broken), \
                mock.patch.object(ie, "fetch"), mock.patch.object(ie, "preflight", return_value={}):
            code, _, _ = self.main("run", "--model", MODEL, "--arm", "freehand", "--task", "boltons", "--spend",
                                   "--results", str(self.tmp))
        self.assertEqual(code, 1)

    def test_running_sessions_count_with_their_limit(self):
        budget = ie.Budget(total=7, each=3)
        self.assertTrue(budget.start() and budget.start())
        third = []
        waiting = threading.Thread(target=lambda: third.append(budget.start()))
        waiting.start()
        time.sleep(0.1)
        self.assertEqual(third, [])
        budget.end(1)  # 1 spent, 3 for the other one: 3 more fit
        waiting.join(10)
        self.assertEqual(third, [True])


class Upstream:
    """An API that gives one prepared answer and keeps the requests."""

    def __init__(self, status, body, cut=False, delay=0.0):
        self.requests = requests = []

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self):
                requests.append((dict(self.headers.items()), self.rfile.read(int(self.headers["content-length"]))))
                self.send_response(status)
                self.send_header("content-length", str(len(body) + (100 if cut else 0)))
                self.end_headers()
                time.sleep(delay)
                with contextlib.suppress(OSError):
                    self.wfile.write(body)

            def log_message(self, *args):
                pass

        self.server = HTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self.server.server_address[1]}"

    def __enter__(self):
        threading.Thread(target=self.server.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True).start()
        return self

    def __exit__(self, *exc):
        self.server.shutdown()
        self.server.server_close()


USAGE = {"input_tokens": 1000, "cache_read_input_tokens": 2000, "cache_creation_input_tokens": 300,
         "cache_creation": {"ephemeral_5m_input_tokens": 100, "ephemeral_1h_input_tokens": 200}, "output_tokens": 50}
COST = (1000 * RATE["input"] + 2000 * RATE["cached_input"] + 100 * RATE["cache_write_5m"]
        + 200 * RATE["cache_write_1h"] + 50 * RATE["output"]) / 1e6


class ProxyTest(unittest.TestCase):
    def post(self, proxy, body, path="/v1/messages?beta=true"):
        connection = http.client.HTTPConnection(proxy.url.split("//")[1], timeout=30)
        connection.request("POST", path, json.dumps(body), {"x-api-key": "placeholder", "anthropic-beta": "b"})
        answer = connection.getresponse()
        with contextlib.suppress(http.client.IncompleteRead):
            return answer.status, answer.read()
        return answer.status, b""

    def send(self, upstream, *bodies, limit=1.0, **options):
        with upstream, ie.Proxy(upstream.url, "real-key", MODEL, limit, **options) as proxy:
            answers = [self.post(proxy, {"model": MODEL, "max_tokens": 10, "messages": [], **b}) for b in bodies]
            for _ in range(100):  # a call is recorded just after its answer has ended
                if len(proxy.calls) == len(bodies):
                    break
                time.sleep(0.05)
        return proxy, answers

    def test_the_key_is_only_added_here(self):
        upstream = Upstream(200, json.dumps({"usage": USAGE}).encode())
        proxy, answers = self.send(upstream, {})
        headers = {k.lower(): v for k, v in upstream.requests[0][0].items()}
        self.assertEqual((headers["x-api-key"], headers["anthropic-beta"]), ("real-key", "b"))
        self.assertEqual(answers[0][0], 200)
        self.assertAlmostEqual(proxy.calls[0]["cost"], COST)
        self.assertAlmostEqual(proxy.spent, COST)

    def test_streamed_usage_is_merged(self):
        start = {"type": "message_start", "message": {"usage": {**USAGE, "output_tokens": 1}}}
        events = [start, {"type": "message_delta", "usage": {"output_tokens": 50}}, {"type": "message_stop"}]
        body = b"".join(b"event: x\ndata: " + json.dumps(e).encode() + b"\n\n" for e in events)
        proxy, answers = self.send(Upstream(200, body), {"stream": True})
        self.assertEqual(answers[0][1], body)
        self.assertAlmostEqual(proxy.calls[0]["cost"], COST)
        # Without its end, the number of output tokens is not final.
        proxy, _ = self.send(Upstream(200, body[:body.index(b"event: x", 10)], cut=True), {"stream": True})
        self.assertIsNone(proxy.calls[0]["cost"])
        # At least the input it reported, and all the output it could still have had.
        self.assertAlmostEqual(proxy.spent, COST + (10 - 50) * RATE["output"] / 1e6)
        self.assertIsNone(ie.cost_of({"calls": proxy.calls}))

    def test_a_call_that_the_agent_left_running_still_counts(self):
        for patience, cost in ((30, COST), (0, None)):
            with self.subTest(patience=patience), \
                    Upstream(200, json.dumps({"usage": USAGE}).encode(), delay=1) as upstream, \
                    ie.Proxy(upstream.url, "k", MODEL, 1.0) as proxy:
                body = json.dumps({"model": MODEL, "max_tokens": 10, "messages": []})
                connection = http.client.HTTPConnection(proxy.url.split("//")[1], timeout=30)
                connection.request("POST", "/v1/messages", body)
                while not upstream.requests:
                    time.sleep(0.01)
                connection.close()
                proxy.finish(patience)
                self.assertEqual(len(proxy.calls), 1)
                got = ie.cost_of({"calls": proxy.calls})
                if cost is None:
                    self.assertIsNone(got)
                    self.assertGreater(proxy.spent, 0)
                    time.sleep(1.5)
                    self.assertEqual(len(proxy.calls), 1)  # its late end changes nothing
                else:
                    self.assertAlmostEqual(got, cost)
                    self.assertAlmostEqual(proxy.spent, cost)

    def test_the_bound_counts_every_byte_and_image(self):
        raw = b"x" * 3000
        want = (3000 + 2 * 5000) * RATE["cache_write_1h"] + 7 * RATE["output"]
        self.assertGreaterEqual(ie.most(raw, {"max_tokens": 7}, 2, RATE) * 1e6, want)

    def test_cache_writes_without_a_split_have_the_ttl_of_the_request(self):
        usage = {k: v for k, v in USAGE.items() if k != "cache_creation"}
        rest = COST - (100 * RATE["cache_write_5m"] + 200 * RATE["cache_write_1h"]) / 1e6
        for ttl in ("5m", "1h"):
            self.assertAlmostEqual(ie.price(usage, RATE, [ttl]), rest + 300 * RATE[f"cache_write_{ttl}"] / 1e6)
        for unclear in ([], ["1h", "5m"]):
            self.assertIsNone(ie.price(usage, RATE, unclear))

    def test_a_prompt_without_any_cache_marker_is_a_deviation(self):
        def call(step, *ttl):
            return {"step": step, "status": 200, "tools": 1, "images": 1, "ttl": list(ttl)}

        arm = ie.ARMS["pi-5m"]
        good = [call("prompt 1", "5m"), call("prompt 2"), call("prompt 2", "5m")]
        self.assertEqual(ie.deviations_of(arm, good, {}), [])
        self.assertEqual(ie.deviations_of(arm, [*good, call("prompt 3")], {}), ["never asked for a cache in prompt 3"])

    def test_each_session_has_a_prefix_of_its_own(self):
        seen = []
        for _ in range(2):
            upstream = Upstream(200, json.dumps({"usage": USAGE}).encode())
            self.send(upstream, *[{"tools": [{"name": "a", "description": "A"}, {"name": "b", "description": "B"}]}] * 2)
            sent = [json.loads(raw)["tools"] for _, raw in upstream.requests]
            self.assertEqual(sent[0], sent[1])
            self.assertEqual(sent[0][1]["description"], "B")
            seen.append(sent[0][0]["description"])
        self.assertRegex(seen[0], r"^A\n\[session \w+\]$")
        self.assertNotEqual(*seen)

    def test_a_lost_token_count_costs_nothing(self):
        self.assertEqual(ie.cost_of({"calls": [{"path": "/v1/messages/count_tokens", "status": 0}]}), 0)

    def test_a_rejected_call_is_free_and_noted(self):
        proxy, answers = self.send(Upstream(529, b'{"type":"error"}'), {"tools": [{"name": "bash"}]})
        self.assertEqual((answers[0][0], proxy.spent, proxy.calls[0]["status"]), (529, 0, 529))
        self.assertEqual(ie.cost_of({"calls": proxy.calls}), 0)
        self.assertIn("1 calls failed at the API", ie.problems_of(proxy.calls))

    def test_an_unreachable_api_leaves_the_cost_unknown(self):
        upstream = Upstream(200, b"")
        upstream.server.server_close()
        with ie.Proxy(upstream.url, "k", MODEL, 1.0) as proxy:
            status, _ = self.post(proxy, {"model": MODEL, "messages": [], "max_tokens": 10})
            for _ in range(100):
                if proxy.calls:
                    break
                time.sleep(0.05)
        self.assertEqual((status, proxy.calls[0]["status"]), (502, 0))
        self.assertIsNone(ie.cost_of({"calls": proxy.calls}))

    def test_calls_over_the_limit_or_to_another_model_do_not_leave(self):
        upstream = Upstream(200, json.dumps({"usage": USAGE}).encode())
        proxy, answers = self.send(upstream, {"model": "claude-other"}, {}, {}, limit=COST / 2)
        self.assertEqual([a[0] for a in answers], [400, 200, 400])
        self.assertEqual((len(upstream.requests), proxy.limited), (1, True))
        self.assertIn("cost limit", proxy.calls[2]["refused"])

    def test_rolling_breakpoints_are_those_of_freehand(self):
        def message(role, *blocks):
            return {"role": role, "content": [{"type": "text", "text": "t", **b} for b in blocks]}

        mark = {"cache_control": {"type": "ephemeral", "ttl": "5m"}}
        turns = [message("user", mark), message("assistant", {}), message("user", {}, mark),
                 message("assistant", {}, {"type": "thinking"}), message("user", mark)]
        upstream = Upstream(200, json.dumps({"usage": USAGE}).encode())
        self.send(upstream, *({"messages": turns[:n], "tools": [{"name": "bash", **mark}], **mark} for n in (1, 3, 5)),
                  rolling=True)
        sent = [json.loads(raw) for _, raw in upstream.requests]
        for body, want in zip(sent, ([], [0], [0, 2])):  # noqa: B905 - `strict` needs Python 3.10
            self.assertEqual([i for i, m in enumerate(body["messages"]) if "cache_control" in m["content"][-1]], want)
            self.assertEqual((body["cache_control"], "cache_control" in body["tools"][0]), (mark["cache_control"], False))
        # The end of a request can be a message without a place for one: then it is the one before.
        body = {"messages": turns[:5]}
        ie.roll_breakpoints(body, [4])
        self.assertEqual([i for i, m in enumerate(body["messages"]) if "cache_control" in m["content"][-1]], [2])


class ReportTest(Case):
    def write(self, run, arm, task, passed=True, error=None, cost: "float | None" = 0.5, cached=900, **extra):
        usage = {"input_tokens": 100, "cache_read_input_tokens": cached, "cache_creation_input_tokens": 0}
        calls = [{"step": f"prompt {n}", "status": 200, "usage": {**usage, "cache_read_input_tokens": 0} if n == 1 else
                  usage, "cost": cost if n == 1 else 0} for n in (1, 2, 3)]
        folder = self.tmp / run / arm / task
        folder.mkdir(parents=True)
        (folder / "result.json").write_text(json.dumps({"arm": arm, "task": task, "passed": passed, "error": error,
                                                        "problems": [], "deviations": [], "calls": calls,
                                                        **extra}))

    def plan(self, run, arms, tasks, model=MODEL, rates=RATE):
        (self.tmp / run).mkdir(exist_ok=True)
        (self.tmp / run / "run.json").write_text(json.dumps({"model": model, "effort": "high", "arms": arms, "rates": rates,
                                                             "tasks": tasks}))
        return str(self.tmp / run)

    def test_two_arms(self):
        for task in ("a", "b"):
            self.write("r", "barehand-1h", task)
        self.write("r", "freehand", "a", passed=False, error="timeout", cost=2)
        self.write("r", "freehand", "b", cost=None, problems=["1 calls failed at the API"])
        for arm in ("barehand-1h", "freehand"):
            self.write("r", arm, "d", cost=0.25)
        code, out, _ = self.main("report", self.plan("r", ["barehand-1h", "freehand"], ["a", "b", "c", "d"]))
        self.assertEqual(code, 0)
        # 1,800 of 2,100 tokens, and without the first call 1,800 of 2,000.
        self.assertRegex(out, r"barehand-1h +3/3 +0 +85\.7% +90\.0% +\$1\.250 +\$0\.417\n")
        self.assertRegex(out, r"freehand +2/3 +1 +85\.7% +90\.0% +\$2\.250 \(2 of 3\) +\$2\.250\n")
        self.assertRegex(out, r"barehand-1h +0\.0% +90\.0% +90\.0%")
        # One session of a broke off, and one of b has no known cost.
        self.assertRegex(out, r"1 of 3 tasks with whole sessions as scripted and of known cost in every arm:\n"
                              r"  barehand-1h +\$0\.250\n  freehand +\$0\.250\n  left out: a, b")
        self.assertRegex(out, r"\na +passed +failed\nb +passed +passed\n")
        for note in ("freehand a: error: timeout", "freehand b: 1 calls failed at the API",
                     "freehand b: cost unknown", "freehand c: no result", RATE["source"]):
            self.assertIn(note, out)

    def test_a_session_that_left_its_script_is_not_compared(self):
        for task in ("a", "b"):
            self.write("r", "gap-fresh", task)
            self.write("r", "gap-savepoint", task, deviations=["automatic savepoint: none"] if task == "a" else [])
        _, out, _ = self.main("report", self.plan("r", ["gap-fresh", "gap-savepoint"], ["a", "b"]))
        self.assertRegex(out, r"Cost of the 1 of 2 tasks .*\n  gap-fresh +\$0\.500\n  gap-savepoint +\$0\.500\n"
                              r"  left out: a\n")
        self.assertIn("gap-savepoint a: not as scripted: automatic savepoint: none", out)

    def test_runs_with_other_prices_are_not_compared(self):
        old = {**RATE, "output": 1, "source": "old list"}
        code, _, _ = self.main("report", self.plan("r", [], []), self.plan("s", [], [], rates=old))
        self.assertIn("prices.json changed", code)
        self.write("s", "freehand", "a")
        _, out, _ = self.main("report", self.plan("s", ["freehand"], ["a"], rates=old))
        self.assertIn("old list", out)

    def test_interrupted_sessions_are_not_failures(self):
        self.write("r", "freehand", "a")
        self.write("r", "freehand", "b", passed=False, error="interrupted", cost=0.25)
        _, out, _ = self.main("report", self.plan("r", ["freehand"], ["a", "b"]))
        self.assertRegex(out, r"freehand +1/1 +0 ")
        self.assertIn("freehand b: interrupted, so it is in no number above. It cost $0.250", out)

    def test_runs_of_different_models_are_not_compared(self):
        code, _, _ = self.main("report", self.plan("r", [], []), self.plan("s", [], [], model="other"))
        self.assertIn("cannot be compared", code)

    def test_repeats_are_added_up(self):
        for run in ("r", "s"):
            self.write(run, "freehand", "a", passed=run == "r")
            self.plan(run, ["freehand"], ["a"])
        _, out, _ = self.main("report", str(self.tmp / "r"), str(self.tmp / "s"))
        self.assertRegex(out, r"freehand +1/2 ")
        self.assertIn("passed, failed", out)


class TaskTest(unittest.TestCase):
    def test_the_tasks_are_complete(self):
        self.assertEqual((len(TASKS), len({t.name for t in TASKS}), len({t.url for t in TASKS})), (10, 10, 10))
        for t in TASKS:
            with self.subTest(t.name):
                self.assertRegex(t.commit, r"^[0-9a-f]{40}$")
                self.assertEqual((len(t.prompts), len(t.solution)), (3, 3))
                self.assertFalse([p for p in t.prompts if "\n" in p])  # a prompt is one line on a pipe
                self.assertIn("screen.png", t.prompts[0])
                self.assertNotIn(str(t.number), re.sub(r"\d(\.\d)+", "", t.prompts[0]))  # only the image tells it
                compile(ie.CHECK_PRELUDE + t.check.replace("NUMBER", "1"), t.name, "exec")

    def test_the_screenshot_shows_the_number(self):
        with mock.patch.object(harness, "grayscale_png", side_effect=lambda rows: rows):
            rows = ie.screenshot(17, scale=1)
        self.assertEqual(["".join("#" if not dot else "." for dot in row) for row in rows],
                         [".........", "..#..###.", ".##....#.", "..#....#.", "..#...#..", ".###..#..", "........."])
        hashes = {hashlib.sha256(base64.b64encode(ie.screenshot(n))).hexdigest() for t in TASKS
                  for n in (t.number, ie.later_number(t))}
        self.assertGreater(len(hashes), 10)


if __name__ == "__main__":
    unittest.main()
