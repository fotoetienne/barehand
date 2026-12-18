"""Shared helpers: locate the barehand binary and run it against a mock server."""
from __future__ import annotations

import json
import os
import subprocess
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
# Wire-format names (mock_server) to barehand's `provider` config values.
PROVIDER_CFG = {"openai-responses": "openai-responses", "anthropic": "anthropic",
                "openai-chat": "openai-chat"}


def find_binary() -> Path | None:
    env = os.environ.get("BAREHAND_BIN")
    cands = [Path(env)] if env else []
    cands += [ROOT / "target" / "release" / "barehand", ROOT / "target" / "debug" / "barehand"]
    return next((c for c in cands if c.is_file() and os.access(c, os.X_OK)), None)


def new_session(tmp: Path, provider: str, api_base: str, task: str, **cfg) -> Path:
    """Create a container-mode session dir (task.md + config.json) and its workdir."""
    sess = tmp / "session"
    work = tmp / "work"
    sess.mkdir()
    work.mkdir()
    (sess / "task.md").write_text(task)
    config = {"provider": PROVIDER_CFG[provider], "api_base": api_base, "stream": False,
              "workdir": str(work), "model": "bench-model"}
    config.update(cfg)
    (sess / "config.json").write_text(json.dumps(config))
    return sess


def run_barehand(binary: Path, sess: Path, tmp: Path, *args: str, timeout=600):
    env = dict(os.environ, BAREHAND_HOME=str(tmp / "home"), OPENAI_API_KEY="bench",
               ANTHROPIC_API_KEY="bench")
    return subprocess.run([str(binary), "--session", str(sess), *args], env=env,
                          capture_output=True, text=True, timeout=timeout)


def tmpdir() -> tempfile.TemporaryDirectory:
    return tempfile.TemporaryDirectory(prefix="barehand-bench-")
