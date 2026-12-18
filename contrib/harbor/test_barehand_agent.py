"""Unit tests for the Harbor adapter; run with `python3 -m unittest discover contrib/harbor`."""
import asyncio
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parent))
import barehand_agent as ba  # noqa: E402


class FakeEnv:
    def __init__(self, root_dir: Path, arch="aarch64", writable=()):
        self.fs = root_dir
        self.arch, self.writable, self.calls = arch, writable, []

    async def exec(self, command, env=None, timeout_sec=None, **_):
        self.calls.append((command, env))
        if command == "uname -m":
            return SimpleNamespace(return_code=0, stdout=self.arch + "\n", stderr="")
        if command == ba.root_probe_script():
            return SimpleNamespace(return_code=0, stdout=str(self.fs / "barehand") + "\n", stderr="")
        return SimpleNamespace(return_code=0, stdout="done", stderr="")

    async def upload_file(self, source_path, target_path):
        Path(target_path).parent.mkdir(parents=True, exist_ok=True)
        Path(target_path).write_bytes(Path(source_path).read_bytes())

    async def download_file(self, source_path, target_path):
        Path(target_path).write_bytes(Path(source_path).read_bytes())


class Tests(unittest.TestCase):
    def test_config_parity_vs_default(self):
        p = ba.render_config(True, "anthropic", "claude-sonnet-4-6")
        self.assertEqual((p["stream"], p["prompt_cache_key"], p["prompt_cache_hint"]),
                         (False, False, False))
        self.assertNotIn("cache_ttl", p)
        d = ba.render_config(False, "anthropic", "claude-sonnet-4-6")
        self.assertEqual((d["stream"], d["prompt_cache_key"], d["cache_ttl"]), (True, True, "1h"))
        self.assertNotIn("cache_ttl", ba.render_config(False, "openai-responses", None))

    def test_arch(self):
        self.assertEqual(ba.pick_arch("arm64\n"), "aarch64")
        self.assertEqual(ba.pick_arch("x86_64"), "x86_64")
        with self.assertRaises(RuntimeError):
            ba.pick_arch("riscv64")

    def test_root_selection_picks_first_writable(self):
        with tempfile.TemporaryDirectory() as td:
            td = Path(td)
            script = ba.root_probe_script().replace('"/barehand"', f'"{td}/ro/x"') \
                .replace('"$HOME/.barehand/session"', f'"{td}/home/session"')
            Path(td, "ro").mkdir()
            Path(td, "ro").chmod(0o500)
            try:
                out = subprocess.run(["sh", "-c", script], capture_output=True, text=True)
            finally:
                Path(td, "ro").chmod(0o700)
            self.assertEqual(out.stdout.strip(), f"{td}/home/session")  # 1st skipped (read-only)
            self.assertTrue(Path(td, "home/session").is_dir())

    def test_extract_context(self):
        meta = {"input_tokens": 1000, "cached_tokens": 600, "output_tokens": 40,
                "cost_usd": 0.0123, "cost_known": True, "status": "done", "turn": 3}
        c = ba.extract_context(meta)
        self.assertEqual((c["n_input_tokens"], c["n_cache_tokens"], c["n_output_tokens"]),
                         (1000, 600, 40))
        self.assertAlmostEqual(c["cost_usd"], 0.0123)
        self.assertEqual(c["metadata"]["status"], "done")
        self.assertIsNone(ba.extract_context({**meta, "cost_known": False})["cost_usd"])

    def test_run_end_to_end(self):
        with tempfile.TemporaryDirectory() as td:
            td = Path(td)
            binary = td / "bin-aarch64"
            binary.write_bytes(b"\x7fELF")
            sess = td / "barehand"
            (sess / ".state").mkdir(parents=True)
            (sess / "log").mkdir()
            (sess / ".state/meta.json").write_text(json.dumps(
                {"input_tokens": 50, "cached_tokens": 10, "output_tokens": 5,
                 "cost_usd": 0.5, "cost_known": True, "status": "done"}))
            (sess / "log/result.md").write_text("ok")
            (sess / "transcript.json").write_text("{}")  # journal.jsonl missing: tolerated
            logs = td / "logs"
            logs.mkdir()
            agent = ba.BarehandAgent(logs, "anthropic/claude-sonnet-4-6", parity=True,
                                     binary_path=str(td / "bin-{arch}"))
            ctx = ba.AgentContext()
            env = FakeEnv(td)
            asyncio.run(agent.run("fix the bug", env, ctx))
            self.assertEqual((sess / "task.md").read_text(), "fix the bug")
            cfg = json.loads((sess / "config.json").read_text())
            self.assertEqual((cfg["model"], cfg["provider"], cfg["stream"]),
                             ("claude-sonnet-4-6", "anthropic", False))
            self.assertTrue((sess / "barehand").exists())
            self.assertIn("--session", env.calls[-1][0])
            self.assertEqual(ctx.n_input_tokens, 50)
            self.assertEqual(ctx.cost_usd, 0.5)
            self.assertTrue((logs / "log/result.md").exists())
            self.assertFalse((logs / "log/journal.jsonl").exists())


if __name__ == "__main__":
    unittest.main()
