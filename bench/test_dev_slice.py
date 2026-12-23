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


BAREHAND = {"harness": "barehand", "cache_write_tokens": 3, "cache_write_5m_tokens": 3, "cache_write_1h_tokens": 0}
FREEHAND = {"harness": "freehand", "version": dev_slice.MANIFEST["freehand"]["version"], "cache_write_tokens": 3}


def trial(folder: Path, task: str, reward, status, exception=None, model="anthropic/claude-sonnet-5-5", cost=0.1,
          meta=BAREHAND, **usage) -> None:
    path = folder / task / "result.json"
    path.parent.mkdir(parents=True)
    path.write_text(json.dumps({
        "task_name": f"set/{task}", "config": {"agent": {"model_name": model}},
        "exception_info": exception and {"exception_type": exception},
        "agent_result": {"n_input_tokens": 10, "n_cache_tokens": 5, "n_output_tokens": 1, "cost_usd": cost,
                         "metadata": {"status": status, **meta}, **usage},
        "verifier_result": None if reward is None else {"rewards": {"reward": reward}}}))
    if meta.get("harness") == "freehand":
        freehand_log(path.parent, "12:00:00 done\n")


def freehand_log(folder: Path, text: str, *events: dict) -> None:
    path = folder / "agent/harness/log/harness.log"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)
    (path.parent / "journal.jsonl").write_text("".join(json.dumps(e) + "\n" for e in events))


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

    def test_freehand_without_a_price_is_refused_before_anything_starts(self):
        with mock.patch.dict(os.environ, {"FREEHAND_SRC": str(self.tmp)}), \
                mock.patch.object(dev_slice, "check_versions"):
            for spend in ([], ["--spend"]):
                with self.subTest(spend):
                    code, out, _ = self.run_slice("--agent", "freehand", "--model", "openai/gpt-x", *spend)
                    self.assertIn("no price for openai/gpt-x", str(code))
                    self.assertEqual((out, self.batches()), ("", []))
            # barehand's limit does not depend on this table.
            self.assertEqual(self.run_slice("--model", "openai/gpt-x")[0], 0)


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


class NormalizedCostTest(Case):
    MILLIONS = {"n_input_tokens": 10_000_000, "n_cache_tokens": 5_000_000, "n_output_tokens": 1_000_000}

    def report(self, *runs: str) -> str:
        code, out, _ = self.main("report", *(str(self.tmp / run) for run in runs))
        self.assertEqual(code, 0)
        return out

    def price(self, meta: dict, model="anthropic/claude-sonnet-5-5", **usage):
        return dev_slice.normalized(model, {**self.MILLIONS, "metadata": meta, **usage}, self.tmp)

    def test_every_kind_of_token_is_charged_once(self):
        meta = {"harness": "barehand", "cache_write_tokens": 3_000_000, "cache_write_5m_tokens": 1_000_000,
                "cache_write_1h_tokens": 2_000_000}
        # 2M plain, 5M cached, 1M written for 5m, 2M written for 1h, 1M output.
        self.assertAlmostEqual(self.price(meta)[0], 2 * 2 + 5 * 0.1 + 1 * 2.5 + 2 * 4 + 1 * 10)
        self.assertAlmostEqual(self.price(meta, "openai/gpt-5.4")[0], 2 * 2.5 + 5 * 0.25 + 3 * 2.5 + 1 * 15)

    def test_the_same_tokens_cost_the_same_in_both_harnesses(self):
        writes = {"cache_write_tokens": 3_000_000}
        trial(self.tmp / "b", "a", 1, "done", cost=0.5, **self.MILLIONS,
              meta={**BAREHAND, **writes, "cache_write_5m_tokens": 3_000_000})
        trial(self.tmp / "f", "a", 1, "done", cost=0.7, **self.MILLIONS, meta={**FREEHAND, **writes})
        out = self.report("b", "f")
        self.assertIn("logged cost: $0.500, $0.500 per solved", out)
        self.assertIn("logged cost: $0.700, $0.700 per solved", out)
        self.assertEqual(out.count("normalized cost: $22.000, $22.000 per solved task\n"), 2)

    def test_a_freehand_trial_that_lost_a_call_is_not_priced(self):
        self.assertIn("log is missing", self.price(FREEHAND)[1])
        retry = "12:00:00 model call failed ({}); retrying in 1s (stream retry 1)\n"
        last = "12:00:00 model call failed after retrying for 0s: "
        wrapped = "the connection failed (ConnectionError: Anthropic API connection failed: Connection error. "
        for text, whole in (("12:00:00 done\n", True),
                            (retry.format("HTTP 529"), True),
                            (retry.format("the connection was refused (is the service running?)"), True),
                            (retry.format("the service's address could not be found (DNS)"), True),
                            (retry.format(wrapped + "([Errno 111] Connection refused))"), True),
                            (retry.format(wrapped + "([Errno -2] Name or service not known))"), True),
                            (retry.format(wrapped + "([Errno 104] Connection reset by peer))"), False),
                            (last + 'HTTP 529: {"type": "overloaded_error"}\n', True),
                            (last + 'HTTP 200: {"type": "overloaded_error"}\n', False),
                            (last + "the service did not answer in time\n", False),
                            (retry.format("the service did not answer in time"), False),
                            (retry.format("HTTP 529") + retry.format("the response could not be read"), False),
                            ("12:00:00 crash:\nTraceback\n", False)):
            with self.subTest(text):
                freehand_log(self.tmp, text)
                cost, why = self.price({**FREEHAND, "status": "done"})
                self.assertEqual(cost is not None, whole)
                self.assertEqual("lost a call" in why, not whole)

    def test_a_freehand_error_is_priced_only_if_its_cause_costs_nothing(self):
        freehand_log(self.tmp, "12:00:00 finished: error after 3 turns, $0.10\n")
        for summary, whole in (("api.anthropic.com answered HTTP 400: bad request", True),
                               ("api.openai.com is failing (HTTP 503), still after retrying for 9s: busy", True),
                               ("the model returned no assistant text or tool calls in 3 consecutive responses", True),
                               ("api.anthropic.com sent a reply that could not be read: HTTP 500", False),
                               ("No answer from api.anthropic.com: the service did not answer in time", False),
                               (None, False)):
            with self.subTest(summary):
                cost, why = self.price({**FREEHAND, "status": "error", "finish_summary": summary})
                self.assertEqual(cost is not None, whole)
                self.assertEqual("lost a call" in why, not whole)

    def test_a_failed_cache_refresh_is_a_lost_call(self):
        text = {"kind": "tool_call", "args": '"cache_keepalive"'}
        for event, whole in (({"ok": True, "hit": True}, True), ({"ok": False, "status": 529}, True),
                             ({"ok": False, "status": None}, False)):
            with self.subTest(event):
                freehand_log(self.tmp, "12:00:00 done\n", text, {"kind": "cache_keepalive", **event})
                cost, why = self.price(FREEHAND)
                self.assertEqual(cost is not None, whole)
                self.assertEqual("cache refresh" in why, not whole)

    def test_the_report_mentions_refreshes_that_freehand_does_not_record(self):
        trial(self.tmp / "b", "a", 1, "done")
        trial(self.tmp / "f", "a", 1, "done", meta=FREEHAND)
        trial(self.tmp / "o", "a", 1, "done", meta=FREEHAND, model="openai/gpt-5.4")
        self.assertIn("lack a few cache reads", self.report("f"))
        self.assertNotIn("cache reads", self.report("b", "o"))

    def test_trials_without_a_result_are_mentioned(self):
        trial(self.tmp / "b/1-set", "a", 1, "done")
        (self.tmp / "b/1-set/result.json").write_text('{"n_total_trials": 3}')
        self.assertIn("not in any cost: 2 trials", self.report("b"))
        self.assertIn("not in any cost: 2 trials", self.report("b/1-set"))
        self.assertIn("no trials in", self.main("report", str(self.tmp / "nothing"))[0])

    def test_a_run_whose_trials_all_left_no_result_has_an_unknown_cost(self):
        (self.tmp / "b/1-set").mkdir(parents=True)
        (self.tmp / "b/1-set/result.json").write_text('{"n_total_trials": 3}')
        trial(self.tmp / "f", "a", 1, "done", meta=FREEHAND)
        out = self.report("b", "f")
        self.assertIn("logged cost: unknown\n  normalized cost: unknown\n  not in any cost: 3 trials", out)
        self.assertIn("the 0 of 1 tasks", out)
        self.assertIn("a | not run | 1 (done)", out)

    def test_what_cannot_be_priced_says_why(self):
        freehand_log(self.tmp, "12:00:00 done\n")
        for reason, meta, usage in (
                ("no usage", BAREHAND, {"n_input_tokens": None}),
                ("no usage", FREEHAND, {"n_input_tokens": 0, "n_cache_tokens": 0, "n_output_tokens": 0}),
                ("no usage", BAREHAND, {"n_output_tokens": None}),
                ("incomplete", {**BAREHAND, "usage_complete": False}, {}),
                ("incomplete", {**BAREHAND, "usage_pending": True}, {}),
                ("incomplete", {**FREEHAND, "status": "running"}, {}),
                ("no split", {"harness": "barehand", "cache_write_tokens": 3}, {}),
                ("no split", {**BAREHAND, "cache_write_tokens": 4}, {}),
                ("no split", {**FREEHAND, "version": "9"}, {}),
                ("no split", {"harness": "freehand", "version": FREEHAND["version"]}, {}),
                ("no split", {}, {}),
                ("more cached", BAREHAND, {"n_cache_tokens": 10_000_000}),
                ("no price for model x/y", BAREHAND, {"model": "x/y"}),
                ("no price for model None", BAREHAND, {"model": None})):
            with self.subTest(reason, meta=meta, usage=usage):
                cost, why = self.price(meta, **usage)
                self.assertIsNone(cost)
                self.assertIn(reason, why)
        # A finished call before the cut is whole in barehand, which marks one that is not.
        self.assertIsNotNone(self.price({**BAREHAND, "status": "running"})[0])

    def test_a_trial_without_a_price_is_left_out_of_the_comparison(self):
        trial(self.tmp / "b", "a", 1, "done", **self.MILLIONS)
        trial(self.tmp / "b", "c", 1, "done", **self.MILLIONS)
        trial(self.tmp / "f", "a", 0, "done", meta=FREEHAND, **self.MILLIONS)
        trial(self.tmp / "f", "c", 1, "done", meta={**FREEHAND, "version": "9"}, **self.MILLIONS)
        trial(self.tmp / "f", "d", 1, "done", meta=FREEHAND, **self.MILLIONS)
        out = self.report("b", "f")
        self.assertIn("not priced: c (no split", out)
        self.assertIn("normalized cost: $41.000, $41.000 per solved task (only the 2 of 3 trials", out)
        self.assertIn("the 1 of 3 tasks that are priced in every run", out)
        self.assertIn(f"{self.tmp / 'b'}: $20.500, $20.500 per solved task\n", out)
        self.assertIn(f"{self.tmp / 'f'}: $20.500, no solved task\n", out)
        self.assertIn("left out: c, d", out)

    def test_a_run_without_any_price_has_no_cost(self):
        trial(self.tmp / "b", "a", 1, "done", model="x/y", cost=None)
        out = self.report("b")
        self.assertIn("logged cost: unknown\n  normalized cost: unknown\n", out)
        self.assertNotIn("$", out)

    def test_the_report_names_the_source_and_the_missing_tier(self):
        trial(self.tmp / "b", "a", 1, "done", model="openai/gpt-5.4")
        self.assertIn("over 272,000 tokens are left out", self.report("b"))
        for rate in dev_slice.PRICES.values():
            self.assertTrue(rate["source"].startswith("https://") and rate["date"])

    def test_the_limit_of_freehand_uses_the_rates_of_the_report(self):
        args = SimpleNamespace(agent="freehand", effort="high", max_cost=3, concurrent=1)
        want = {"anthropic/claude-sonnet-5-5": {"input": 2, "cached_input": 0.1, "cache_write": 2.5, "output": 10},
                "openai/gpt-5.4": {"input": 2.5, "cached_input": 0.25, "cache_write": 2.5, "output": 15}}
        # On purpose: a model added to bench/prices.json needs its rates here too, written out by hand.
        self.assertEqual(set(want), set(dev_slice.PRICES))
        with mock.patch.dict(os.environ, {"FREEHAND_UV": "/uv"}):
            for args.model, rates in want.items():
                with self.subTest(args.model):
                    cmd = dev_slice.command(args, "d", [], self.tmp, "n")
                    price, = [a for a in cmd if a.startswith("pricing_per_token=")]
                    self.assertEqual(cmd[cmd.index(price) - 1], "--ak")
                    given = json.loads(price.split("=", 1)[1])
                    self.assertEqual(set(given), set(rates))
                    for kind, usd in rates.items():
                        self.assertAlmostEqual(given[kind] * 1e6, usd)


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
