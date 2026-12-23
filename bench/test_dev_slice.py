#!/usr/bin/env python3
"""Tests for the dev slice: python3 bench/test_dev_slice.py

A stand-in for `harbor` writes the results, so nothing is spent and Docker is not needed.
"""

from __future__ import annotations

import asyncio
import contextlib
import io
import json
import os
import subprocess
import sys
import tempfile
import types
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

sys.dont_write_bytecode = True
sys.path[:0] = [str(Path(__file__).resolve().parent), str(Path(__file__).resolve().parents[1] / "contrib/harbor")]
import dev_slice  # noqa: E402

HARBOR = f"""#!{sys.executable}
import json, os, sys
from pathlib import Path
if sys.argv[1:] == ["--version"]:
    print(os.environ["FAKE_VERSION"]); sys.exit()
args = sys.argv[2:]
job = Path(args[args.index("-o") + 1]) / args[args.index("--job-name") + 1]
tasks = [args[i + 1] for i, a in enumerate(args) if a == "-i"]
with open(os.environ["FAKE_LOG"], "a") as f:
    f.write(json.dumps(tasks) + "\\n")
job.mkdir(parents=True)
(job / "result.json").write_text(json.dumps({{"n_total_trials": len(tasks)}}))
cost = json.loads(os.environ["FAKE_COST"])
for task in tasks:
    if cost == "no result":
        continue
    (job / task).mkdir()
    (job / task / "result.json").write_text(json.dumps({{"task_name": task, "agent_result": {{"cost_usd": cost}}}}))
sys.exit(int(os.environ.get("FAKE_EXIT", 0)))
"""


def trial(folder: Path, task: str, reward, status, exception=None) -> None:
    path = folder / task / "result.json"
    path.parent.mkdir(parents=True)
    path.write_text(json.dumps({
        "task_name": f"set/{task}", "exception_info": exception and {"exception_type": exception},
        "agent_result": {"n_input_tokens": 10, "n_cache_tokens": 5, "n_output_tokens": 1, "cost_usd": 0.1,
                         "metadata": {"status": status}},
        "verifier_result": None if reward is None else {"rewards": {"reward": reward}}}))


class Case(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.tmp = Path(tmp.name)

    def main(self, *argv: str):
        out, err = io.StringIO(), io.StringIO()
        with mock.patch.object(sys, "argv", ["dev_slice.py", *argv]), \
                contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            try:
                code = dev_slice.main()
            except SystemExit as e:
                code = e.code
        return code, out.getvalue(), err.getvalue()


class RunTest(Case):
    def setUp(self):
        super().setUp()
        (self.tmp / "bin").mkdir()
        harbor = self.tmp / "bin/harbor"
        harbor.write_text(HARBOR)
        harbor.chmod(0o755)
        self.log = self.tmp / "log"
        patch = mock.patch.dict(os.environ, {
            "PATH": f"{self.tmp / 'bin'}:{os.environ['PATH']}", "OPENAI_API_KEY": "test", "BAREHAND_MUSL_BIN": "/b",
            "FREEHAND_UV": "/uv", "FAKE_VERSION": dev_slice.MANIFEST["harbor"], "FAKE_LOG": str(self.log),
            "FAKE_COST": "0.5"})
        patch.start()
        self.addCleanup(patch.stop)

    def run_slice(self, *extra: str):
        return self.main("run", "--model", "openai/gpt-5.4", "--jobs", str(self.tmp / "jobs"), *extra)

    def batches(self) -> list[int]:
        return [len(json.loads(line)) for line in self.log.read_text().splitlines()] if self.log.exists() else []

    def test_without_spend_nothing_runs(self):
        code, out, _ = self.run_slice()
        self.assertEqual((code, self.batches()), (0, []))
        self.assertIn("Nothing was run", out)

    def test_a_cheap_run_has_every_task_once(self):
        code, _, _ = self.run_slice("--spend")
        self.assertEqual((code, self.batches()), (0, [16, 10]))
        folder, = (self.tmp / "jobs").iterdir()
        self.assertEqual(len(dev_slice.trials(folder)), 26)

    def test_a_batch_could_never_exceed_the_total(self):
        # 16 tasks of $3 fit in $50. After $32, 6 more do; after $44, 2; after $48, none.
        with mock.patch.dict(os.environ, {"FAKE_COST": "2"}):
            code, _, err = self.run_slice("--spend")
        self.assertEqual((code, self.batches()), (1, [16, 6, 2]))
        self.assertIn("stopped at $48.00", err)
        self.assertIn("pydata__xarray-4356", err)

    def test_an_unknown_cost_counts_in_full(self):
        for cost in ("null", '"no result"'):
            self.log.unlink(missing_ok=True)
            with self.subTest(cost), mock.patch.dict(os.environ, {"FAKE_COST": cost}):
                code, _, err = self.run_slice("--spend", "--jobs", str(self.tmp / f"jobs-{len(cost)}"))
                self.assertEqual((code, self.batches()), (1, [16]))
                self.assertIn("stopped at $48.00", err)

    def test_a_failed_harbor_ends_the_run(self):
        with mock.patch.dict(os.environ, {"FAKE_EXIT": "3"}):
            code, _, _ = self.run_slice("--spend")
        self.assertEqual((code, self.batches()), (3, [16]))

    def test_another_harbor_version_is_refused(self):
        with mock.patch.dict(os.environ, {"FAKE_VERSION": "0.0.1"}):
            code, _, _ = self.run_slice("--spend")
        self.assertIn("needs harbor", code)
        self.assertEqual(self.batches(), [])

    def test_another_freehand_is_refused(self):
        def git(*args: str) -> str:
            return subprocess.run(["git", "-C", str(self.tmp / "fh"), "-c", "user.name=t", "-c", "user.email=t@t",
                                   "-c", "commit.gpgsign=false", *args],
                                  check=True, capture_output=True, text=True).stdout.strip()
        (self.tmp / "fh").mkdir()
        git("init", "-q")
        (self.tmp / "fh/a.py").write_text("1")
        git("add", "a.py")
        git("commit", "-q", "-m", "x")
        with mock.patch.dict(os.environ, {"FREEHAND_SRC": str(self.tmp / "fh")}):
            code, _, _ = self.run_slice("--spend", "--agent", "freehand")
            self.assertIn("needs FreeHand at", code)
            pinned = {**dev_slice.MANIFEST, "freehand": {"commit": git("rev-parse", "HEAD")}}
            with mock.patch.object(dev_slice, "MANIFEST", pinned):
                self.assertEqual(self.run_slice("--spend", "--agent", "freehand")[0], 0)
                (self.tmp / "fh/a.py").write_text("2")
                self.assertIn("local changes", self.run_slice("--spend", "--agent", "freehand")[0])


class ReportTest(Case):
    def test_an_error_status_is_an_error_and_a_late_pass_is_shown(self):
        trial(self.tmp / "run/1-set", "a", 0, "error")
        trial(self.tmp / "run/2-set", "b", 1, "running", "AgentTimeoutError")
        trial(self.tmp / "run/2-set", "c", None, None, "RuntimeError")
        trial(self.tmp / "run/2-set", "d", 0, "stopped_usage_limit")
        trial(self.tmp / "run/2-set", "e", 0, "stopped_max_cost")
        (self.tmp / "run/1-set/result.json").write_text('{"n_total_trials": 1}')
        _, out, _ = self.main("report", str(self.tmp / "run"))
        self.assertIn("passed 1/5, errors 4", out)
        self.assertIn("a | 0 (error)", out)
        self.assertIn("b | 1 (running, AgentTimeoutError)", out)
        self.assertIn("c | no reward (RuntimeError)", out)

    def test_folders_with_the_same_name_are_both_shown(self):
        trial(self.tmp / "x/job", "a", 1, "done")
        trial(self.tmp / "y/job", "b", 0, "done")
        _, out, _ = self.main("report", str(self.tmp / "x/job"), str(self.tmp / "y/job"))
        self.assertIn("a | 1 (done) | not run", out)
        self.assertIn("b | not run | 0 (done)", out)


class KeyTest(unittest.TestCase):
    """The key that FreeHand's process gets in the container."""

    def key(self, extra_env: dict, host: dict):
        seen = {}

        class Upstream:
            async def run(self, instruction, environment, context):
                await environment.exec("bash /freehand/src/run.sh", env={"FREEHAND_SESSION": "/freehand"})

        class Inner:
            async def exec(self, command, env=None):
                seen.update(env)

        harbor = types.ModuleType("freehand.integrations.harbor")
        harbor.FreehandAgent = Upstream
        capabilities = types.ModuleType("harbor.agents.capabilities")
        capabilities.AgentCapabilities = SimpleNamespace
        stubs = {"freehand": types.ModuleType("freehand"), "freehand.integrations": types.ModuleType("i"),
                 "freehand.integrations.harbor": harbor, "harbor": types.ModuleType("harbor"),
                 "harbor.agents": types.ModuleType("a"), "harbor.agents.capabilities": capabilities}
        stubs["freehand"].integrations = stubs["freehand.integrations"]
        stubs["freehand.integrations"].harbor = harbor
        with mock.patch.dict(sys.modules, stubs), mock.patch.dict(os.environ, host, clear=True):
            sys.modules.pop("freehand_agent", None)
            import freehand_agent
            agent = freehand_agent.FreehandAgent()
            agent.overrides, agent.extra_env = {"api_key_env": "K"}, extra_env
            agent._cwd, agent.root = "/w", "/freehand"
            asyncio.run(agent.run("task", Inner(), None))
        self.assertEqual(seen.pop("FREEHAND_SESSION"), "/freehand")
        return seen

    def test_the_key_comes_from_harbor_or_the_host(self):
        self.assertEqual(self.key({}, {"K": "host"}), {"K": "host"})
        self.assertEqual(self.key({"K": "ae", "B": "1"}, {"K": "host"}), {"K": "ae", "B": "1"})
        self.assertEqual(self.key({}, {}), {})


if __name__ == "__main__":
    unittest.main()
