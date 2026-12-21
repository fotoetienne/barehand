"""Harbor adapter: runs the static `barehand` binary inside the task container.

    PYTHONPATH=contrib/harbor harbor run -p tasks/<task> -a barehand_agent:BarehandAgent \
        -m anthropic/claude-sonnet-4-6 --ak mode=parity --ak reasoning_effort=high

Build the binary for the container's architecture first:

    cargo zigbuild --release --locked --target x86_64-unknown-linux-musl

Agent kwargs (`--ak key=value`): `mode` (`default` or `parity`), `binary` (a path, instead of
target/<arch>-unknown-linux-musl/release/barehand), `session_root`, and any key in CONFIG_KEYS.
The API key is read from the agent's `--ae` variables or the host environment, under
`api_key_env` or the provider's usual name, and reaches the container as an environment
variable only. It is kept out of the environment of the model's shell commands, whose output is
saved in the transcript.
"""

from __future__ import annotations

import asyncio
import inspect
import json
import os
import shlex
import shutil
import tempfile
import time
from pathlib import Path
from typing import Any

from harbor.agents.base import BaseAgent
from harbor.agents.capabilities import AgentCapabilities
from harbor.environments.base import BaseEnvironment
from harbor.models.agent.context import AgentContext

REPO = Path(__file__).resolve().parents[2]
ROOT_CANDIDATES = ("/barehand", "$HOME/.barehand/session", "/tmp/.barehand/session", "/var/tmp/.barehand/session")
ARTIFACTS = (".state/meta.json", "log/result.md", "log/journal.jsonl", "transcript.json")
TARGETS = {"x86_64": "x86_64", "amd64": "x86_64", "aarch64": "aarch64", "arm64": "aarch64"}
POLL_S = 60
STOP_GRACE_S = 10
HEADERS_ENV = "ANTHROPIC_CUSTOM_HEADERS"

# Both modes leave out `bash.description`, which barehand offers in interactive sessions only.
MODES: dict[str, dict[str, Any]] = {
    "default": {"stream": True, "prompt_cache_key": True, "prompt_cache_hint": False, "cache_ttl": "1h"},
    # The settings of FreeHand's own Harbor adapter.
    "parity": {"stream": False, "prompt_cache_key": False, "prompt_cache_hint": False, "cache_ttl": "5m"},
}
# Session settings a run may override. `extra_headers` is left out because its values may be
# credentials: pass ANTHROPIC_CUSTOM_HEADERS with `--ae` instead.
CONFIG_KEYS = frozenset(
    "provider model api_base api_key_env auth stream prompt_cache_key cache_ttl cache_stride min_cache_tokens "
    "prompt_cache_retention prompt_cache_hint reasoning_effort reasoning_summary keep_reasoning_items send_reasoning "
    "parallel_tool_calls max_output_tokens service_tier workdir bash_timeout_s tool_output_max_chars image_max_bytes "
    "status_line max_turns max_cost_usd context_window pricing_per_token shell_environment_policy "
    "request_max_retries stream_max_retries unbounded_connection_retries retry_budget_s stream_idle_timeout_ms "
    "request_extra".split())
PROVIDERS = {"anthropic": "anthropic", "openai": "openai-responses"}
KEY_ENVS = {"anthropic": "ANTHROPIC_API_KEY", "openai-responses": "OPENAI_API_KEY", "openai-chat": "OPENAI_API_KEY"}

# Same text as `image_part_hint` and PROMPT_CACHE_HINT_TEMPLATE in src/config.rs.
NATIVE_IMAGE = {"anthropic": "image blocks", "openai-responses": "input_image parts", "openai-chat": "image_url parts"}
IMAGE_PART = ('{{"role": "user", "content": [{{"type": "image", "path": "<file>"}}]}} (or as a content part of a user '
              "message; relative paths resolve against workdir; native {} are also accepted)")
CACHE_HINT = ("\nPrompt caching matches from the start of {transcript_path}: unchanged prefixes stay cached, while "
              "edits invalidate caching for everything after the earliest changed item.\n")


def key_env(config: dict[str, Any]) -> str:
    return config.get("api_key_env") or KEY_ENVS[config["provider"]]


def build_config(model_name: str | None, mode: str, overrides: dict[str, Any]) -> dict[str, Any]:
    """The session `config.json`: the mode's settings, the Harbor model, then the overrides."""
    if mode not in MODES:
        raise ValueError(f"unknown mode {mode!r}, expected one of {sorted(MODES)}")
    config = dict(MODES[mode])
    if model_name:
        vendor, slash, model = model_name.partition("/")
        config["model"] = model if slash else model_name
        if vendor in PROVIDERS:
            config["provider"] = PROVIDERS[vendor]
    config.update(overrides)
    if config.get("provider") not in KEY_ENVS:
        raise ValueError(f"cannot tell the provider of model {model_name!r}: pass --ak provider=<{'|'.join(KEY_ENVS)}>")
    # By name only: the default patterns would also drop variables that the task itself sets.
    secrets = sorted({key_env(config), *KEY_ENVS.values(), HEADERS_ENV})
    config.setdefault("shell_environment_policy", {"ignore_default_excludes": True, "exclude": secrets})
    return config


def render_prompt(template: str, config: dict[str, Any], root: str) -> str:
    """`prompt.md` as the binary renders it for a headless session in `root`."""
    if config.get("prompt_cache_hint"):
        template = template.rstrip("\n") + "\n" + CACHE_HINT
    return template.replace("{image_part}", IMAGE_PART.format(NATIVE_IMAGE[config["provider"]])).replace(
        "{transcript_path}", f"{root}/transcript.json")


def apply_meta(context: AgentContext, meta: dict[str, Any], **extra: Any) -> None:
    """Fills Harbor's token and cost fields from `.state/meta.json`."""
    context.n_input_tokens = int(meta.get("input_tokens") or 0)
    context.n_cache_tokens = int(meta.get("cached_tokens") or 0)
    context.n_output_tokens = int(meta.get("output_tokens") or 0)
    # With an unpriced or unfinished call the running total is only a partial sum (the rule of
    # `UsageTotals` in src/events.rs).
    whole = meta.get("cost_known", True) and meta.get("usage_complete", True) and not meta.get("usage_pending")
    context.cost_usd = meta.get("cost_usd") if whole else None
    context.metadata = {"harness": "barehand", **meta, "cost_usd": context.cost_usd, **extra}


class BarehandAgent(BaseAgent):
    # Without this Harbor refuses `--ak reasoning_effort=...` before the trial starts.
    capabilities = AgentCapabilities(reasoning_effort=True)

    def __init__(self, logs_dir: Path, model_name: str | None = None, *args: Any, mode: str = "default",
                 binary: str | None = None, session_root: str | None = None, **kwargs: Any) -> None:
        overrides = {k: kwargs.pop(k) for k in list(kwargs) if k in CONFIG_KEYS}
        super().__init__(logs_dir, model_name, *args, **kwargs)
        # Harbor drops these silently, and a typo would benchmark the wrong configuration.
        for unknown in kwargs.keys() - inspect.signature(BaseAgent.__init__).parameters.keys():
            self.logger.warning("barehand: ignoring unknown agent kwarg %s", unknown)
        self.mode, self.binary = mode, binary
        self.config = build_config(model_name, mode, overrides)
        self.candidates = ((session_root,) if session_root else ()) + ROOT_CANDIDATES
        self.root = ""
        self._version: str | None = None

    @staticmethod
    def name() -> str:
        return "barehand"

    def version(self) -> str | None:
        return self._version

    async def _sh(self, environment: BaseEnvironment, script: str, what: str) -> str:
        r = await environment.exec(f"sh -c {shlex.quote(script)}")
        if r.return_code != 0:
            raise RuntimeError(f"barehand: {what} failed (exit {r.return_code}): "
                               f"{((r.stdout or '') + (r.stderr or ''))[-800:]}")
        return (r.stdout or "").strip()

    async def setup(self, environment: BaseEnvironment) -> None:
        # The agent user is whatever the image declares, and may not be able to write to /. Some
        # images mount /tmp without permission to execute, so the probe runs a file too.
        probe = "; ".join(f'r="{c}"; mkdir -p "$r/.stage" 2>/dev/null && touch "$r/.stage/w" 2>/dev/null && '
                          'printf "#!/bin/sh\n" > "$r/.w" && chmod 755 "$r/.w" && "$r/.w" 2>/dev/null && '
                          'rm -f "$r/.w" && echo "$r" && exit 0' for c in self.candidates)
        found = await self._sh(environment, f"{probe}; exit 1", f"finding a writable directory in {self.candidates}")
        self.root = found.splitlines()[-1]
        arch = await self._sh(environment, "uname -m", "uname")
        if arch not in TARGETS and not self.binary:
            raise RuntimeError(f"barehand: no prebuilt binary for architecture {arch!r}")
        binary = Path(self.binary or REPO / f"target/{TARGETS.get(arch)}-unknown-linux-musl/release/barehand")
        if not binary.is_file():
            raise RuntimeError(f"barehand: {binary} not found, build it with cargo zigbuild or pass --ak binary=<path>")
        # Uploads may arrive owned by root, so the agent user copies them out of the staging directory.
        with tempfile.TemporaryDirectory() as tmp:
            await self._upload(environment, Path(shutil.copyfile(binary, Path(tmp) / "barehand")), 0o755)
        out = await self._sh(environment, f"cd {shlex.quote(self.root)} && cp -f .stage/barehand barehand && "
                             "chmod 755 barehand && ./barehand --version", "installing the binary")
        # The last line, in case the environment printed something first. It has the commit, if the
        # binary names one.
        self._version = out.splitlines()[-1].removeprefix("barehand ")

    async def _upload(self, environment: BaseEnvironment, path: Path, mode: int) -> None:
        path.chmod(mode)  # `docker cp` keeps the host's mode, which may shut out the agent user
        await environment.upload_file(path, f"{self.root}/.stage/{path.name}")

    def _env(self) -> dict[str, str]:
        env = dict(self.extra_env)
        key = key_env(self.config)
        if key not in env and os.environ.get(key):
            env[key] = os.environ[key]
        if key not in env and self.config.get("auth", "api_key") == "api_key":
            raise RuntimeError(f"barehand: {key} is not set")
        return env

    async def run(self, instruction: str, environment: BaseEnvironment, context: AgentContext) -> None:
        # Usage and records of an earlier step must not pass for this one's if reading them fails.
        context.n_input_tokens = context.n_cache_tokens = context.n_output_tokens = None
        context.cost_usd = context.metadata = None
        saved = Path(self.logs_dir) / "barehand"
        for name in ARTIFACTS:
            (saved / name).unlink(missing_ok=True)
        env = self._env()
        # A later step of a trial may run as another user, who needs a directory of their own.
        if (await environment.exec(f"cd {shlex.quote(self.root)} && test -w . && test -w .stage")).return_code != 0:
            await self.setup(environment)
        prompt = render_prompt((REPO / "src/prompt.md").read_text(encoding="utf-8"), self.config, self.root)
        files = {"config.json": json.dumps(self.config, indent=1) + "\n", "prompt.md": prompt, "task.md": instruction}
        with tempfile.TemporaryDirectory() as tmp:
            for name, text in files.items():
                path = Path(tmp) / name
                path.write_text(text, encoding="utf-8")
                await self._upload(environment, path, 0o644)
        # A later step of the same trial starts a new session instead of resuming the last one.
        await self._sh(environment, f"cd {shlex.quote(self.root)} && rm -rf .state log transcript.json pid && "
                       + " && ".join(f"cp -f .stage/{name} {name}" for name in files), "installing the session files")
        started = time.time()
        poller = asyncio.create_task(self._poll(environment, context, started))
        root = shlex.quote(self.root)
        try:
            # No cwd: the agent works in the image's own WORKDIR.
            launch = f"echo $$ > {root}/pid; exec {root}/barehand --session {root}"
            result = await environment.exec(f"sh -c {shlex.quote(launch)}", env=env)
        except BaseException:
            # A timeout cancels the call above but leaves the process running in the container.
            await self._stop(environment)
            raise
        finally:
            poller.cancel()
            await asyncio.gather(poller, return_exceptions=True)
            await self._collect(environment, context, started)
        # 2 is a bounded stop (turns, cost, context, refusal), which the verifier still grades.
        if result.return_code not in (0, 2):
            raise RuntimeError(f"barehand exited {result.return_code}: "
                               f"{((result.stdout or '') + (result.stderr or ''))[-800:]}")

    async def _stop(self, environment: BaseEnvironment) -> None:
        """Ends a run that is still going: SIGTERM lets it save its state, then SIGKILL."""
        script = (f"p=$(cat {shlex.quote(self.root)}/pid) && kill -TERM $p 2>/dev/null || exit 0; "
                  f"i=0; while [ $i -lt {STOP_GRACE_S} ] && kill -0 $p 2>/dev/null; do sleep 1; i=$((i+1)); done; "
                  "kill -KILL $p 2>/dev/null; exit 0")
        try:
            await self._sh(environment, script, "stopping the run")
        except Exception:
            self.logger.warning("barehand: cannot stop the run", exc_info=True)

    async def _poll(self, environment: BaseEnvironment, context: AgentContext, started: float) -> None:
        """Keeps the context current, in case Harbor stops the run at its timeout."""
        while True:
            await asyncio.sleep(POLL_S)
            try:
                await self._refresh(environment, context, started)
            except Exception:  # the next poll or the final refresh will do
                self.logger.debug("barehand: cannot read meta.json", exc_info=True)

    async def _refresh(self, environment: BaseEnvironment, context: AgentContext, started: float) -> None:
        raw = await self._sh(environment, f"cat {shlex.quote(self.root)}/.state/meta.json", "reading meta.json")
        apply_meta(context, json.loads(raw), mode=self.mode, run_elapsed_s=round(time.time() - started, 1))

    async def _collect(self, environment: BaseEnvironment, context: AgentContext, started: float) -> None:
        """Saves the session's records. A missing one must not hide how the run itself ended."""
        try:
            await self._refresh(environment, context, started)
        except Exception:
            self.logger.warning("barehand: no final usage for this run", exc_info=True)
            # What the last poll read stays as a lower bound, but its cost is not the total.
            context.cost_usd = None
            context.metadata = {**(getattr(context, "metadata", None) or {}), "cost_usd": None, "usage_complete": False}
        for name in ARTIFACTS:
            target = Path(self.logs_dir) / "barehand" / name
            target.parent.mkdir(parents=True, exist_ok=True)
            try:
                await environment.download_file(f"{self.root}/{name}", target)
            except Exception:
                self.logger.warning("barehand: cannot download %s", name, exc_info=True)
