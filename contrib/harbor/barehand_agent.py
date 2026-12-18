"""Harbor adapter for barehand (Tier 2 benchmarks, docs/benchmark-plan.md).

Uploads the static musl `barehand` binary plus prompt.md, config.json and task.md into
the first writable session root, runs `barehand --session <root>`, and copies the
session artifacts back into Harbor's trial directory. No Python or CA-bundle bootstrap
runs in the task container. API keys travel only as container environment variables.

    harbor run --agent-import-path contrib.harbor.barehand_agent:BarehandAgent \
        --agent-kwarg binary_path=/path/to/barehand-x86_64-musl --agent-kwarg parity=true
"""
from __future__ import annotations

import json
import os
import shlex
from pathlib import Path

try:  # Harbor is only present on the benchmark host.
    from harbor.agents.base import BaseAgent
    from harbor.environments.base import BaseEnvironment
    from harbor.models.agent.context import AgentContext
except ImportError:  # keeps the module importable for unit tests and lint
    class BaseAgent:  # type: ignore[no-redef]
        def __init__(self, logs_dir: Path, model_name: str | None = None, **kwargs):
            self.logs_dir = Path(logs_dir)
            self.model_name = model_name

    BaseEnvironment = object  # type: ignore[assignment,misc]

    class AgentContext:  # type: ignore[no-redef]
        n_input_tokens = n_cache_tokens = n_output_tokens = None
        cost_usd = None
        metadata = None

# Candidates for the session root, first writable one wins.
ROOT_CANDIDATES = ("/barehand", "$HOME/.barehand/session", "/tmp/.barehand/session",
                   "/var/tmp/.barehand/session")
ARCHES = {"x86_64": "x86_64", "amd64": "x86_64", "aarch64": "aarch64", "arm64": "aarch64"}
ARTIFACTS = (".state/meta.json", "log/result.md", "log/journal.jsonl", "transcript.json")
KEY_VARS = ("OPENAI_API_KEY", "ANTHROPIC_API_KEY")
FORWARD_VARS = KEY_VARS + ("OPENAI_BASE_URL", "ANTHROPIC_BASE_URL")


def render_config(parity: bool, provider: str, model: str | None, effort: str = "high",
                  extra: dict | None = None) -> dict:
    """Session config.json. Parity mode copies FreeHand's Harbor settings; the bash
    `description` field is already omitted in headless (container) sessions."""
    cfg: dict = {"provider": provider, "reasoning_effort": effort}
    if model:
        cfg["model"] = model
    if parity:
        cfg.update(stream=False, prompt_cache_key=False, prompt_cache_hint=False)
    else:
        cfg.update(stream=True, prompt_cache_key=True, prompt_cache_hint=False)
        if provider == "anthropic":
            cfg["cache_ttl"] = "1h"
    cfg.update(extra or {})
    return cfg


def root_probe_script() -> str:
    """Shell that prints the first candidate directory it can create and write to."""
    tries = " ".join(f'"{c}"' for c in ROOT_CANDIDATES)
    return (f'for d in {tries}; do mkdir -p "$d" 2>/dev/null && [ -w "$d" ] && '
            f'touch "$d/.w" 2>/dev/null && rm -f "$d/.w" && {{ echo "$d"; exit 0; }}; done; exit 1')


def pick_arch(uname_m: str) -> str:
    try:
        return ARCHES[uname_m.strip().lower()]
    except KeyError:
        raise RuntimeError(f"unsupported container architecture: {uname_m.strip()!r}") from None


def extract_context(meta: dict) -> dict:
    """Map `.state/meta.json` onto AgentContext fields. barehand's `input_tokens`
    counts the whole prompt, so the cached part is a subset of it."""
    cached = int(meta.get("cached_tokens", 0))
    return {
        "n_input_tokens": int(meta.get("input_tokens", 0)),
        "n_cache_tokens": cached,
        "n_output_tokens": int(meta.get("output_tokens", 0)),
        "cost_usd": float(meta["cost_usd"]) if meta.get("cost_known", True) else None,
        "metadata": {k: meta.get(k) for k in (
            "status", "turn", "model_calls", "tool_calls", "bash_calls", "elapsed_s",
            "cache_write_tokens", "cache_write_5m_tokens", "cache_write_1h_tokens",
            "reasoning_tokens", "crashes", "transcript_edits", "version")},
    }


class BarehandAgent(BaseAgent):
    def __init__(self, logs_dir: Path, model_name: str | None = None, *,
                 binary_path: str | None = None, prompt_path: str | None = None,
                 parity: bool | str = False, provider: str | None = None,
                 effort: str = "high", config: dict | str | None = None,
                 timeout_sec: int | None = None, **kwargs):
        super().__init__(logs_dir=logs_dir, model_name=model_name, **kwargs)
        self.binary_path = binary_path or os.environ.get("BAREHAND_BINARY_PATH")
        self.prompt_path = prompt_path
        self.parity = str(parity).lower() in ("1", "true", "yes")
        self.effort = effort
        self.timeout_sec = timeout_sec
        self.extra = json.loads(config) if isinstance(config, str) else config
        name = model_name or ""
        self.model = name.split("/", 1)[-1] if name else None  # harbor: provider/model
        self.provider = provider or (
            "anthropic" if "claude" in name else "openai-responses")
        self.root: str | None = None

    @staticmethod
    def name() -> str:
        return "barehand"

    def version(self) -> str | None:
        return None

    async def setup(self, environment: BaseEnvironment) -> None:
        pass  # the static binary needs no install step

    async def _sh(self, environment, cmd: str, **kw):
        return await environment.exec(command=cmd, **kw)

    async def _write(self, environment, local: Path, remote: str) -> None:
        await environment.upload_file(source_path=local, target_path=remote)

    async def run(self, instruction: str, environment: BaseEnvironment,
                  context: AgentContext) -> None:
        if not self.binary_path:
            raise RuntimeError("set binary_path (or BAREHAND_BINARY_PATH) to the musl binary")
        arch = pick_arch((await self._sh(environment, "uname -m")).stdout)
        binary = Path(self.binary_path.replace("{arch}", arch))
        probe = await self._sh(environment, root_probe_script())
        if probe.return_code != 0 or not probe.stdout.strip():
            raise RuntimeError("no writable barehand session root in the container")
        root = self.root = probe.stdout.strip()

        staging = self.logs_dir / "barehand-upload"
        staging.mkdir(parents=True, exist_ok=True)
        (staging / "task.md").write_text(instruction)
        cfg = render_config(self.parity, self.provider, self.model, self.effort, self.extra)
        (staging / "config.json").write_text(json.dumps(cfg, indent=2))
        prompt = Path(self.prompt_path) if self.prompt_path else None
        for local, rel in ((binary, "barehand"), (staging / "task.md", "task.md"),
                           (staging / "config.json", "config.json"),
                           *(((prompt, "prompt.md"),) if prompt else ())):
            await self._write(environment, local, f"{root}/{rel}")
        await self._sh(environment, f'chmod +x "{root}/barehand"')

        env = {k: os.environ[k] for k in FORWARD_VARS if os.environ.get(k)}
        run = f"{shlex.quote(root + '/barehand')} --session {shlex.quote(root)}"
        res = await self._sh(environment, run, env=env, timeout_sec=self.timeout_sec)
        (self.logs_dir / "barehand-stdout.txt").write_text(res.stdout or "")
        (self.logs_dir / "barehand-stderr.txt").write_text(res.stderr or "")

        for rel in ARTIFACTS:
            dest = self.logs_dir / rel
            dest.parent.mkdir(parents=True, exist_ok=True)
            try:
                await environment.download_file(source_path=f"{root}/{rel}", target_path=dest)
            except Exception:  # a crashed run may lack some files; keep what exists
                continue
        self.populate_context_post_run(context)

    def populate_context_post_run(self, context: AgentContext) -> None:
        meta_path = self.logs_dir / ".state" / "meta.json"
        if not meta_path.exists():
            return
        for k, v in extract_context(json.loads(meta_path.read_text())).items():
            setattr(context, k, v)
