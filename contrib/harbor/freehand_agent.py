"""FreeHand's own Harbor adapter, with what a fair run on Harbor 0.31 needs.

    PYTHONPATH=contrib/harbor:<FreeHand>/src harbor run ... -a freehand_agent:FreehandAgent

The harness and its settings are FreeHand's. Only the setup differs:

- Harbor is told that the adapter accepts a reasoning effort. Otherwise it refuses the run.
- FreeHand runs on a Python of its own, outside the task's environment. Its Anthropic provider
  needs the `anthropic` package, which task images do not have.
- The API key is read from the host's environment.
- It works in the image's own WORKDIR, as barehand does, instead of always in /app.
"""

from __future__ import annotations

import os
import shlex
from pathlib import Path
from typing import Any

import freehand.integrations.harbor as upstream
from harbor.agents.capabilities import AgentCapabilities

PYTHON_VERSION = "3.12"
ANTHROPIC = "anthropic>=1.13,<2"  # the range in FreeHand's pyproject.toml
PY_HOME = "/tmp/.freehand-py"


class _Environment:
    """The task's environment, except that run.sh starts agent.py with FreeHand's own Python."""

    def __init__(self, inner: Any, root: str, env: dict[str, str]) -> None:
        self._inner, self._root, self._env = inner, root, env

    def __getattr__(self, name: str) -> Any:
        return getattr(self._inner, name)

    async def exec(self, command: str, *args: Any, **kwargs: Any) -> Any:
        if command == f"bash {self._root}/src/run.sh":
            command = "sh -c " + shlex.quote(
                f"mkdir -p log .state; exec {PY_HOME}/venv/bin/python src/agent.py 2>> log/stderr.log")
            kwargs["env"] = {**self._env, **(kwargs.get("env") or {})}
        return await self._inner.exec(command, *args, **kwargs)


class FreehandAgent(upstream.FreehandAgent):
    capabilities = AgentCapabilities(reasoning_effort=True)

    async def setup(self, environment: Any) -> None:
        uv = Path(os.environ.get("FREEHAND_UV", ""))
        if not uv.is_file():
            raise RuntimeError("freehand: set FREEHAND_UV to a static Linux `uv` binary for the container")
        user = await environment.exec("id -un 2>/dev/null || id -u")
        self._user = (user.stdout or "").strip() or "an unknown user"
        cwd = await environment.exec("pwd")
        self._cwd = (cwd.stdout or "").strip().splitlines()[-1]
        self.overrides.setdefault("workdir", self._cwd)
        await self._pick_root(environment)
        await environment.upload_file(uv, "/tmp/.freehand-uv")
        script = (f"export UV_NO_CACHE=1 UV_PYTHON_INSTALL_DIR={PY_HOME}/python; mkdir -p {PY_HOME} && "
                  f"cp /tmp/.freehand-uv {PY_HOME}/uv && chmod 755 {PY_HOME}/uv && "
                  f"{PY_HOME}/uv venv -q --managed-python --python {PYTHON_VERSION} {PY_HOME}/venv && "
                  f"{PY_HOME}/uv pip install -q --python {PY_HOME}/venv/bin/python {shlex.quote(ANTHROPIC)}")
        r = await environment.exec(f"sh -c {shlex.quote(script)}")
        if r.return_code != 0:
            raise RuntimeError(f"freehand: installing its Python failed: {((r.stdout or '') + (r.stderr or ''))[-800:]}")

    async def run(self, instruction: str, environment: Any, context: Any) -> None:
        # Trials of one job share this module, but the note is read before the first await that
        # could let another trial in.
        upstream.ENV_NOTE = "<environment>\ncwd: %s (the task's container; you are {user})\n</environment>\n\n" % self._cwd
        # As in the barehand adapter: `--ae` values, and the key from the host's environment if it
        # is not one of them. The host's is better, since Harbor saves `--ae` values.
        name = str(self.overrides.get("api_key_env", "OPENAI_API_KEY"))
        key = self.extra_env.get(name) or os.environ.get(name)
        env = {**self.extra_env, **({name: key} if key else {})}
        await super().run(instruction, _Environment(environment, self.root, env), context)
