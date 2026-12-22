#!/usr/bin/env python3
"""Tests for the Harbor adapter: python3 contrib/harbor/test_barehand_agent.py

Harbor itself is not needed: its three classes are replaced by small stand-ins, and the
"container" is this machine's `sh` with paths under / moved into a temporary directory. The
tests marked as needing a binary are skipped until `cargo build --release` has run.
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import shutil
import subprocess
import sys
import tempfile
import types
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parents[1] / "bench")]


class StubBaseAgent:
    def __init__(self, logs_dir, model_name=None, logger=None, mcp_servers=None, skills_dir=None, *,
                 extra_env=None, **kwargs):
        self.logs_dir, self.model_name = logs_dir, model_name
        self.logger = logger or logging.getLogger("test")
        self.extra_env = dict(extra_env or {})
        self.unclaimed = kwargs


for name, attrs in {
    "harbor": {}, "harbor.agents": {}, "harbor.environments": {}, "harbor.models": {}, "harbor.models.agent": {},
    "harbor.agents.base": {"BaseAgent": StubBaseAgent},
    "harbor.agents.capabilities": {"AgentCapabilities": SimpleNamespace},
    "harbor.environments.base": {"BaseEnvironment": object},
    "harbor.models.agent.context": {"AgentContext": SimpleNamespace},
}.items():
    module = types.ModuleType(name)
    vars(module).update(attrs)
    sys.modules[name] = module

import barehand_agent as ba  # noqa: E402
import harness  # noqa: E402

BINARY = Path(os.environ.get("BAREHAND_BIN") or harness.REPO / "target/release/barehand").resolve()
needs_binary = unittest.skipUnless(os.access(BINARY, os.X_OK), "needs target/release/barehand")
SECRET = "sk-test-do-not-write"


class LocalEnvironment:
    """Runs commands with the local `sh`, as a user whose home is `tmp/home`."""

    def __init__(self, tmp: Path):
        self.home, self.work = tmp / "home", tmp / "work"
        self.home.mkdir()
        self.work.mkdir()
        self.calls: list[tuple[str, dict]] = []

    async def exec(self, command, cwd=None, env=None, timeout_sec=None, user=None):
        self.calls.append((command, env or {}))
        base = {"PATH": os.environ["PATH"], "HOME": str(self.home), "USER": "bench"}
        r = await asyncio.to_thread(subprocess.run, ["sh", "-c", command], cwd=cwd or self.work,
                                    env={**base, **(env or {})}, capture_output=True, text=True)
        return SimpleNamespace(stdout=r.stdout, stderr=r.stderr, return_code=r.returncode)

    async def upload_file(self, source, target):
        shutil.copy2(source, target)

    async def download_file(self, source, target):
        shutil.copy2(source, target)


class ConfigTest(unittest.TestCase):
    POLICY = {"ignore_default_excludes": True,
              "exclude": ["ANTHROPIC_API_KEY", "ANTHROPIC_CUSTOM_HEADERS", "OPENAI_API_KEY"]}

    def test_a_custom_key_variable_is_kept_from_the_shell(self):
        config = ba.build_config("openai/gpt-5.4", "default", {"api_key_env": "GATEWAY_KEY"})
        self.assertIn("GATEWAY_KEY", config["shell_environment_policy"]["exclude"])

    def test_parity_mode_matches_freehand(self):
        config = ba.build_config("openai/gpt-5.4", "parity", {})
        self.assertEqual(config, {"stream": False, "prompt_cache_key": False, "prompt_cache_hint": False,
                                  "cache_ttl": "5m", "model": "gpt-5.4", "provider": "openai-responses",
                                  "shell_environment_policy": self.POLICY})

    def test_default_mode(self):
        config = ba.build_config("anthropic/claude-sonnet-4-6", "default", {})
        self.assertEqual(config, {"stream": True, "prompt_cache_key": True, "prompt_cache_hint": False,
                                  "cache_ttl": "1h", "model": "claude-sonnet-4-6", "provider": "anthropic",
                                  "shell_environment_policy": self.POLICY})

    def test_overrides_win_and_the_model_keeps_inner_slashes(self):
        config = ba.build_config("openrouter/z-ai/glm", "parity", {"provider": "openai-chat", "stream": True})
        self.assertEqual((config["model"], config["provider"], config["stream"]), ("z-ai/glm", "openai-chat", True))

    def test_unknown_mode_and_provider_are_errors(self):
        with self.assertRaisesRegex(ValueError, "unknown mode"):
            ba.build_config("openai/gpt-5.4", "fast", {})
        with self.assertRaisesRegex(ValueError, "cannot tell the provider"):
            ba.build_config("mystery/model", "default", {})

    def test_agent_splits_config_keys_from_harbor_kwargs(self):
        with self.assertLogs("test", "WARNING") as logs:
            agent = ba.BarehandAgent(Path("/x"), "openai/gpt-5.4", mode="parity", max_turns=7, harbor_thing=1,
                                     skills_dir="/skills")
        self.assertEqual([r.getMessage() for r in logs.records],
                         ["barehand: ignoring unknown agent kwarg harbor_thing"])
        self.assertEqual(agent.config["max_turns"], 7)
        self.assertEqual(agent.unclaimed, {"harbor_thing": 1})


class MetaTest(unittest.TestCase):
    META = {"input_tokens": 900, "cached_tokens": 600, "output_tokens": 50, "cost_usd": 0.25, "cost_known": True,
            "turn": 4}

    def test_tokens_and_cost(self):
        ctx = SimpleNamespace()
        ba.apply_meta(ctx, self.META, mode="parity")
        self.assertEqual((ctx.n_input_tokens, ctx.n_cache_tokens, ctx.n_output_tokens, ctx.cost_usd),
                         (900, 600, 50, 0.25))
        self.assertEqual((ctx.metadata["turn"], ctx.metadata["mode"]), (4, "parity"))

    def test_a_partial_cost_is_not_reported(self):
        for partial in ({"cost_known": False}, {"usage_complete": False}, {"usage_pending": True}):
            with self.subTest(partial):
                ctx = SimpleNamespace()
                ba.apply_meta(ctx, {**self.META, "usage_complete": True, "usage_pending": False, **partial})
                self.assertIsNone(ctx.cost_usd)
                self.assertIsNone(ctx.metadata["cost_usd"])
                self.assertEqual(ctx.n_input_tokens, 900)


class ContainerTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.tmp = Path(tmp.name).resolve()
        self.env = LocalEnvironment(self.tmp)
        self.logs = self.tmp / "logs"
        # Never probe this machine's real /barehand or /tmp.
        (self.tmp / "file").write_text("")
        self.blocked = f"{self.tmp}/file/barehand"
        patch = mock.patch.object(ba, "ROOT_CANDIDATES", (self.blocked, "$HOME/.barehand/session"))
        patch.start()
        self.addCleanup(patch.stop)
        environ = mock.patch.dict(os.environ)
        environ.start()
        self.addCleanup(environ.stop)
        for key in set(ba.KEY_ENVS.values()):
            os.environ.pop(key, None)

    def agent(self, model="anthropic/claude-sonnet-4-6", **kwargs):
        kwargs.setdefault("binary", str(BINARY))
        kwargs.setdefault("extra_env", {"ANTHROPIC_API_KEY": SECRET, "OPENAI_API_KEY": SECRET})
        return ba.BarehandAgent(self.logs, model, **kwargs)

    def fake_binary(self, body="echo barehand 9.9.9"):
        path = self.tmp / "fake-barehand"
        path.write_text(f"#!/bin/sh\n{body}\n")
        return str(path)

    def test_setup_takes_the_first_writable_root(self):
        agent = self.agent(binary=self.fake_binary())
        asyncio.run(agent.setup(self.env))
        self.assertEqual(agent.root, str(self.env.home / ".barehand/session"))
        self.assertEqual(agent.version(), "9.9.9")
        preferred = self.agent(binary=self.fake_binary("echo notice; echo 'barehand 9.9.9 (d68f734 2026-12-20)'"),
                               session_root=str(self.tmp / "own"))
        asyncio.run(preferred.setup(self.env))
        self.assertEqual(preferred.version(), "9.9.9 (d68f734 2026-12-20)")
        self.assertEqual(preferred.root, str(self.tmp / "own"))

    def test_setup_fails_without_a_writable_root(self):
        with mock.patch.object(ba, "ROOT_CANDIDATES", (self.blocked,)):
            agent = self.agent(binary=self.fake_binary())
        with self.assertRaisesRegex(RuntimeError, "writable directory"):
            asyncio.run(agent.setup(self.env))

    def test_a_missing_key_fails_before_the_run(self):
        agent = self.agent(binary=self.fake_binary(), extra_env={})
        with self.assertRaisesRegex(RuntimeError, "ANTHROPIC_API_KEY is not set"):
            agent._env()
        os.environ["ANTHROPIC_API_KEY"] = SECRET
        self.assertEqual(agent._env(), {"ANTHROPIC_API_KEY": SECRET})

    def test_exit_codes(self):
        for code, fails in ((0, False), (2, False), (1, True)):
            binary = self.fake_binary(f'[ "$1" = --version ] && echo barehand 1 && exit; echo boom; exit {code}')
            agent = self.agent(binary=binary)
            asyncio.run(agent.setup(self.env))
            with self.subTest(code=code), self.assertLogs("test", "WARNING"):  # nothing to collect
                if fails:
                    with self.assertRaisesRegex(RuntimeError, "exited 1: boom"):
                        asyncio.run(agent.run("x", self.env, SimpleNamespace()))
                else:
                    asyncio.run(agent.run("x", self.env, SimpleNamespace()))

    def test_a_run_without_records_does_not_keep_the_last_ones(self):
        record = (f"mkdir -p \"$2/.state\" \"$2/log\" && "
                  f"echo '{json.dumps(MetaTest.META)}' > \"$2/.state/meta.json\" && "
                  'touch "$2/log/result.md" "$2/log/journal.jsonl" "$2/transcript.json"')
        agent = self.agent(binary=self.fake_binary(
            '[ "$1" = --version ] && echo barehand 1 && exit; '
            f'[ -e "$HOME/ran" ] && exit 0; touch "$HOME/ran"; {record}'))
        asyncio.run(agent.setup(self.env))
        saved = [self.logs / "barehand" / name for name in ba.ARTIFACTS]
        ctx = SimpleNamespace()  # the same one for both runs
        asyncio.run(agent.run("x", self.env, ctx))
        self.assertTrue(all(p.is_file() for p in saved))
        self.assertEqual((ctx.n_input_tokens, ctx.metadata["turn"]), (900, 4))
        with self.assertLogs("test", "WARNING"):
            asyncio.run(agent.run("y", self.env, ctx))
        self.assertFalse([p for p in saved if p.exists()])
        self.assertEqual((ctx.n_input_tokens, ctx.n_cache_tokens, ctx.n_output_tokens, ctx.cost_usd), (None,) * 4)
        self.assertEqual(ctx.metadata, {"cost_usd": None, "usage_complete": False})

    def test_a_failed_final_read_drops_the_polled_cost(self):
        # Usage is readable while the run lasts, and gone at its end.
        meta = json.dumps({**MetaTest.META, "usage_complete": True, "usage_pending": False})
        agent = self.agent(binary=self.fake_binary(
            '[ "$1" = --version ] && echo barehand 1 && exit; mkdir -p "$2/.state"; '
            f"echo '{meta}' > \"$2/.state/meta.json\"; while [ ! -e polled ]; do sleep 0.05; done; "
            'rm "$2/.state/meta.json"'))
        ctx, seen = SimpleNamespace(), []
        refresh = agent._refresh

        async def noting_refresh(*args):
            await refresh(*args)
            seen.append(ctx.cost_usd)
            (self.env.work / "polled").touch()

        agent._refresh = noting_refresh
        asyncio.run(agent.setup(self.env))
        with mock.patch.object(ba, "POLL_S", 0.05), self.assertLogs("test", "WARNING"):
            asyncio.run(agent.run("x", self.env, ctx))
        self.assertEqual(seen[0], 0.25)
        self.assertIsNone(ctx.cost_usd)
        self.assertEqual((ctx.metadata["cost_usd"], ctx.metadata["usage_complete"]), (None, False))
        self.assertEqual(ctx.n_input_tokens, 900)

    def test_a_run_moves_when_its_directory_is_not_writable(self):
        agent = self.agent(binary=self.fake_binary())
        asyncio.run(agent.setup(self.env))
        agent.root = self.blocked  # as another user would find it
        with self.assertLogs("test", "WARNING"):
            asyncio.run(agent.run("x", self.env, SimpleNamespace()))
        self.assertEqual(agent.root, str(self.env.home / ".barehand/session"))

    def test_a_run_cancelled_before_its_launch_spares_the_last_steps_pid(self):
        agent = self.agent(binary=self.fake_binary())
        asyncio.run(agent.setup(self.env))
        bystander = subprocess.Popen(["sleep", "60"])  # has the previous step's pid by now
        self.addCleanup(bystander.wait)
        self.addCleanup(bystander.kill)
        (Path(agent.root) / "pid").write_text(str(bystander.pid))
        execute = self.env.exec

        async def cancelled_at_launch(command, **kwargs):
            if "--session" in command:
                raise asyncio.CancelledError
            return await execute(command, **kwargs)

        self.env.exec = cancelled_at_launch
        with self.assertLogs("test", "WARNING"), self.assertRaises(asyncio.CancelledError):
            asyncio.run(agent.run("x", self.env, SimpleNamespace()))
        self.assertIsNone(bystander.poll())

    @needs_binary
    def test_a_timeout_stops_the_run_and_keeps_its_usage(self):
        def script(n):
            return harness.Reply(commands=["echo one" if n == 0 else "touch started; sleep 60"])

        async def trial(agent, ctx):
            await agent.setup(self.env)
            run = asyncio.create_task(agent.run("x", self.env, ctx))
            while not (self.env.work / "started").exists():
                self.assertFalse(run.done())
                await asyncio.sleep(0.05)
            run.cancel()
            with self.assertRaises(asyncio.CancelledError):
                await run

        with harness.MockProvider(script) as server:
            agent, ctx = self.agent(api_base=server.api_base("anthropic")), SimpleNamespace()
            asyncio.run(asyncio.wait_for(trial(agent, ctx), 60))
        pid = int((Path(agent.root) / "pid").read_text())
        with self.assertRaises(ProcessLookupError):
            os.kill(pid, 0)
        self.assertEqual(ctx.metadata["status"], "interrupted")
        self.assertEqual(ctx.n_input_tokens, sum(r.tokens for r in server.requests))

    @needs_binary
    def test_full_run_in_both_modes(self):
        def script(n):
            return harness.Reply(text="All done.") if n % 2 else harness.Reply(commands=["pwd; env"])

        # The mock answers a request with `stream: false` in plain JSON, so parity covers that parser.
        for mode, provider in (("default", "anthropic"), ("default", "openai-responses"), ("parity", "anthropic"),
                               ("parity", "openai-responses"), ("parity", "openai-chat")):
            with self.subTest(mode=mode, provider=provider), harness.MockProvider(script) as server:
                agent = self.agent(f"x/{harness.MODELS[provider]}", mode=mode, provider=provider,
                                   api_base=server.api_base(provider))
                asyncio.run(agent.setup(self.env))
                for step in (1, 2):  # the second run in the same container starts over
                    ctx = SimpleNamespace()
                    asyncio.run(agent.run(f"Do step {step}.", self.env, ctx))
                    self.assertEqual(len(server.requests), 2 * step)
                    first, last = server.requests[-2:]
                    self.assertIn(f"Do step {step}.", json.dumps(first.body))
                    self.assertNotIn(f"Do step {3 - step}.", json.dumps(last.body))
                    self.assertIn(str(self.env.work), json.dumps(last.body))
                    self.assertEqual(first.body["stream"], mode == "default")
                    self.assertEqual("prompt_cache_key" in first.body,
                                     mode == "default" and provider == "openai-responses")
                    schema = first.body["tools"][0]
                    schema = schema.get("function", schema)  # Chat Completions nests it
                    schema = schema.get("parameters") or schema["input_schema"]
                    self.assertNotIn("description", schema["properties"])
                    self.assertEqual(ctx.n_input_tokens, first.tokens + last.tokens)
                    self.assertGreater(ctx.cost_usd, 0)
                    out = self.logs / "barehand"
                    self.assertEqual([a for a in ba.ARTIFACTS if not (out / a).is_file()], [])
                    self.assertIn("All done.", (out / "log/result.md").read_text())
                for path in [*Path(agent.root).rglob("*"), *self.logs.rglob("*")]:
                    if path.is_file():
                        self.assertFalse(SECRET.encode() in path.read_bytes(), f"the key is in {path}")
                self.assertFalse([c for c, _ in self.env.calls if SECRET in c])
                self.assertEqual({k for _, e in self.env.calls for k in e}, {"ANTHROPIC_API_KEY", "OPENAI_API_KEY"})

    @needs_binary
    def test_prompt_matches_the_binary(self):
        template = (harness.REPO / "src/prompt.md").read_text()
        for provider in harness.MODELS:
            for hint in (False, True):
                with self.subTest(provider=provider, hint=hint), \
                        harness.MockProvider(lambda n: harness.Reply(text="Done.")) as server, \
                        tempfile.TemporaryDirectory() as tmp:
                    s = harness.Session(BINARY, Path(tmp).resolve(), server, provider, "Hi.")
                    config = {**json.loads((s.dir / "config.json").read_text()), "prompt_cache_hint": hint}
                    (s.dir / "config.json").write_text(json.dumps(config))
                    s.run()
                    self.assertEqual(ba.render_prompt(template, config, str(s.dir)), (s.dir / "prompt.md").read_text())

    @needs_binary
    def test_config_keys_exist_in_the_binary(self):
        with harness.MockProvider(lambda n: harness.Reply(text="Done.")) as server:
            env = {"PATH": os.environ["PATH"], "HOME": str(self.env.home), "ANTHROPIC_API_KEY": "x",
                   "BAREHAND_HOME": str(self.tmp / "bh")}
            subprocess.run([str(BINARY), "-p", "Hi.", "--provider", "anthropic", "--api-base",
                            server.api_base("anthropic")], env=env, cwd=self.env.work, check=True, capture_output=True)
        saved = json.loads(next((self.tmp / "bh/sessions").glob("*/config.json")).read_text())
        self.assertEqual(ba.CONFIG_KEYS - saved.keys(), set())


if __name__ == "__main__":
    unittest.main()
