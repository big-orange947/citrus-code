"""Best-effort local diagnostics attached to the originating write result."""
from __future__ import annotations

import asyncio
from collections import Counter
from collections.abc import Callable
from contextvars import ContextVar
from dataclasses import dataclass, field
from hashlib import sha256
import json
from pathlib import Path
from typing import Optional

from ..agent.hooks import AgentHooks
from ..agent.tool_runner import ToolRunner
from ..agent.types import ToolExecutionResult
from ..ai.types import TextContent, ToolCall
from .tools.lsp import LANGUAGES, MAX_FILE, LspTool

# Guard the extra delay between receiving a write and starting its worker.
baseline_versions: ContextVar[dict[Path, Optional[bytes]]] = ContextVar("baseline_versions", default={})
MAX_FILES = 5
MAX_REPORT = 8
PHASE_SECONDS = 6.0


@dataclass
class Baseline:
    versions: dict[Path, Optional[bytes]] = field(default_factory=dict)
    prior: dict[Path, Counter] = field(default_factory=dict)
    skipped: int = 0


def _snapshot(path: Path) -> Optional[bytes]:
    if not path.exists():
        return None
    if not path.is_file() or path.stat().st_size > MAX_FILE:
        raise ValueError("unsupported diagnostic target")
    return sha256(path.read_bytes()).digest()


def _key(item: dict) -> tuple[str, str, str]:
    return item["severity"], item.get("code", ""), item["message"]


class _SnapshotTool:
    """Run a full local query through the same hooks without exposing a model argument."""

    def __init__(self, lsp: LspTool):
        self.lsp = lsp
        self.name = lsp.name
        self.description = lsp.description
        self.get_definition = lsp.get_definition

    async def execute(self, tool_call_id, arguments) -> ToolExecutionResult:
        return await self.lsp.execute(tool_call_id, arguments, full_diagnostics=True)


class AutoDiagnostics:
    def __init__(self, lsp: LspTool, hooks: Callable[[], Optional[AgentHooks]]):
        self.lsp = lsp
        self.runner = ToolRunner([_SnapshotTool(lsp)])
        self.hooks = hooks

    async def _query(self, path: Path, call_id: str, deadline: float) -> list[dict]:
        timeout = deadline - asyncio.get_running_loop().time()
        if timeout <= 0:
            raise asyncio.TimeoutError
        relative = path.relative_to(self.lsp.root).as_posix()
        call = ToolCall(id=call_id, name="lsp", arguments={"action": "diagnostics", "path": relative})
        result = await asyncio.wait_for(self.runner.execute(call, hooks=self.hooks()), timeout)
        if result.message.is_error:
            raise ValueError("diagnostics unavailable")
        data = json.loads(result.message.content[0].text)
        if data["total"] != len(data["diagnostics"]) or data["path"] != relative:
            raise ValueError("incomplete diagnostic snapshot")
        return [d for d in data["diagnostics"] if d["severity"] in ("error", "warning")]

    async def before(self, paths: list[Path], call_id: str) -> Baseline:
        state = Baseline()
        deadline = asyncio.get_running_loop().time() + PHASE_SECONDS
        # Take every snapshot before the first server request. Changes to a later
        # file during the first query must invalidate the entire batch.
        for path in paths:
            if not path.is_relative_to(self.lsp.root) or LANGUAGES.get(path.suffix.lower()) not in self.lsp.commands:
                continue
            try:
                if len(state.versions) >= MAX_FILES:
                    state.skipped += 1
                    continue
                state.versions[path] = await asyncio.to_thread(_snapshot, path)
            except (OSError, ValueError):
                state.skipped += 1
        for index, (path, version) in enumerate(state.versions.items()):
            try:
                items = [] if version is None else await self._query(path, f"{call_id}-pre-{index}", deadline)
                state.prior[path] = Counter(_key(item) for item in items)
            except Exception:
                # Missing, blocked, truncated and timed-out baselines are never treated as clean.
                state.skipped += 1
        return state

    async def after(self, state: Baseline, result: ToolExecutionResult, call_id: str) -> None:
        deadline = asyncio.get_running_loop().time() + PHASE_SECONDS
        errors, warnings = [], []
        count = 0
        for index, (path, prior) in enumerate(state.prior.items()):
            try:
                items = await self._query(path, f"{call_id}-post-{index}", deadline)
                for item in items:
                    key = _key(item)
                    if prior[key]:
                        prior[key] -= 1
                        continue
                    count += 1
                    rows = errors if item["severity"] == "error" else warnings
                    if len(rows) < MAX_REPORT:
                        rows.append(f"{path.relative_to(self.lsp.root).as_posix()}:{item['line']}:{item['column']} "
                                    f"{item['severity']} {item.get('code', '')} {' '.join(item['message'].split())[:200]}")
            except Exception:
                state.skipped += 1
        if not count and not state.skipped:
            return
        lines = []
        if count:
            lines.append(f"LSP 新增 {count} 条诊断")
            lines.extend((errors + warnings)[:MAX_REPORT])
            if count > MAX_REPORT:
                lines.append("其余诊断请用 lsp 按文件查询。")
        if state.skipped:
            lines.append(f"LSP 有 {state.skipped} 个文件未完成诊断对比，请按需查询。")
        result.content.append(TextContent(text="\n".join(lines)))
        result.details["diagnostics"] = {"added": count, "skipped": state.skipped}
