"""Local file ownership for one parent and its shared-workspace children."""
import asyncio
import os
import stat
import tempfile
from collections.abc import Iterator
from contextlib import ExitStack, asynccontextmanager, contextmanager, nullcontext
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path, PureWindowsPath
from threading import RLock, local
from typing import Optional

from pydantic import JsonValue

from ..agent.types import AgentTool, ToolExecutionResult
from ..ai.types import ToolDefinition
from .diagnostics import AutoDiagnostics, baseline_versions
from .session.checkpoints import FileEffect, save_checkpoint, write_checkpoint
from .session.rewind import RewindStore
from .tools import LocalFileOperations, LocalSearchOperations, LocalShellOperations, ToolOperations, create_tools
from .tools.apply_patch import ApplyPatchTool, PatchArguments
from .tools.paths import resolve_to_cwd
from .tools.powershell import PowerShellTool
from .tools.powershell_runtime import PowerShellRuntime


@dataclass(frozen=True)
class Scope:
    path: Path
    recursive: bool

    def covers(self, target: Path) -> bool:
        return self.path in target.parents if self.recursive else self.path == target


def _check_target(root: Path, target: Path) -> None:
    if not target.is_relative_to(root) or target == root:
        raise PermissionError("写入目标必须在项目目录内")
    parts = target.relative_to(root).parts
    for part in parts:
        if (part.casefold() in {".git", ".citrus-code"} or part.endswith((" ", "."))
                or ":" in part or (os.path.isreserved(part) if hasattr(os.path, "isreserved")
                                    else PureWindowsPath(part).is_reserved())):
            raise PermissionError(f"禁止写入保留路径 {target}")
    if target.resolve() != target:
        raise PermissionError("写入路径经过符号链接或目录联接")
    if target.exists() and target.stat().st_nlink > 1 and not target.is_dir():
        raise PermissionError("不能通过硬链接修改文件")


class SharedWorkspace:
    def __init__(self, root: Path, names: list[str], *, isolated: bool = False,
                 powershell: Optional[PowerShellRuntime] = None) -> None:
        self.powershell = powershell
        self.root = root.resolve()
        self.isolated = isolated
        self.names = tuple(names)
        self.can_write = {"write", "edit"}.issubset(names)
        self.can_run = bool({"bash", "powershell"}.intersection(names))
        self._lock = RLock()
        self._leases: dict[int, tuple[Scope, ...]] = {}
        self._commands = 0
        self._changed: set[Path] = set()
        self.rewind: Optional[RewindStore] = None
        self._parent_versions: dict[Path, bytes] = {}
        self.idle = asyncio.Event()
        self.idle.set()

    def _scope(self, value: str) -> Scope:
        value = value.replace("\\", "/")
        recursive = value.endswith("/**")
        raw = value[:-3] if recursive else value
        if (not raw or PureWindowsPath(raw).anchor or raw.startswith(("~", "@"))
                or any(part in ("", ".", "..") for part in raw.split("/"))
                or any(ch in raw for ch in "*?[]:\0")):
            raise ValueError("write_paths 仅允许项目相对文件路径或目录/**")
        target = self.root / raw
        _check_target(self.root, target)
        if target.exists() and (target.is_dir() != recursive or not (target.is_dir() or target.is_file())):
            raise ValueError("目录需要以 /** 结尾，文件需指定完整文件名")
        return Scope(target, recursive)

    def validate_paths(self, paths: tuple[str, ...]) -> tuple[Scope, ...]:
        if paths and not self.can_write:
            raise PermissionError("当前会话未开放写入")
        return tuple(self._scope(p) for p in paths)

    def mark_changed(self, paths: tuple[str, ...]) -> None:
        with self._lock:
            self._changed.update(self.root / path for path in paths)

    def invalidate_restored(self, paths: list[Path]) -> None:
        with self._lock:
            for path in paths:
                self._parent_versions.pop(path, None)
                if path.exists():
                    self._changed.add(path)
                else:
                    self._changed.discard(path)

    def record_changes(self, expected: dict[Path, Optional[str]]):
        return self.rewind.track(expected) if self.rewind else nullcontext()

    @asynccontextmanager
    async def command_slot(self):
        while True:
            await self.idle.wait()
            with self._lock:
                if not self._leases:
                    self._commands += 1
                    break
        try:
            yield
        finally:
            with self._lock:
                self._commands -= 1

    def claim(self, number: int, paths: tuple[str, ...]) -> None:
        scopes = self.validate_paths(paths)
        with self._lock:
            if self._commands:
                raise PermissionError("共享目录中有命令正在运行，请等待命令结束或改用独立工作树")
            for owner, assigned in self._leases.items():
                for scope in scopes:
                    if any(scope.path == other.path or scope.path in other.path.parents
                           or other.path in scope.path.parents for other in assigned):
                        raise PermissionError(f"写入范围冲突，任务 #{owner} 已占用 {scope.path}")
            self._leases[number] = scopes
            self.idle.clear()

    def release(self, number: int) -> None:
        with self._lock:
            self._leases.pop(number, None)
            if not self._leases:
                self.idle.set()

    def check(self, owner: Optional[int], target: Path) -> None:
        if owner is not None:
            _check_target(self.root, target)
        with self._lock:
            if owner is not None and not any(s.covers(target) for s in self._leases.get(owner, ())):
                raise PermissionError(f"超出分配的 write_paths 范围：{target}")
            if owner is None:
                for number, scopes in self._leases.items():
                    if any(s.covers(target) or s.path == target or target in s.path.parents
                           or s.path in target.parents for s in scopes):
                        raise PermissionError(f"任务 #{number} 正在处理此文件，请等待完成后重新读取")
                if target in self._changed:
                    raise RuntimeError("子任务已修改此文件，请先重新 read 再写入")

    def tools(self, owner: Optional[int] = None, changed: Optional[list[str]] = None,
              *, include_patch: bool = False) -> list[AgentTool]:
        files = WorkspaceFiles(self, owner, changed)
        # A grep context snippet is not an explicit read of the file.
        search = LocalSearchOperations(WorkspaceFiles(self, owner, None)) if self.isolated else LocalSearchOperations()
        ops = ToolOperations(files, LocalShellOperations(), search)
        names = self.names if owner is None else ("read", "grep", "ls", "find", "write", "edit")
        tools = create_tools(self.root, names, operations=ops)
        if self.powershell is not None:
            for tool in tools:
                if isinstance(tool, PowerShellTool):
                    tool.configure(self.powershell)
        if include_patch and self.can_write and owner is None and changed is None and not self.isolated:
            tools.append(ApplyPatchTool(files))
        return [ProtectedTool(t, self) if t.name in ("write", "edit", "apply_patch", "bash", "powershell")
                else t for t in tools]


class WorkspaceFiles(LocalFileOperations):
    def __init__(self, workspace: SharedWorkspace, owner: Optional[int], changed: Optional[list[str]]) -> None:
        self.workspace = workspace
        self.owner = owner
        self.changed = changed
        self.versions: dict[Path, bytes] = workspace._parent_versions if owner is None and changed is None else {}
        self._local = local()

    def resolve_path(self, value: str, cwd: Path) -> str:
        path = super().resolve_path(value, cwd)
        if self.workspace.isolated and not Path(path).is_relative_to(self.workspace.root):
            raise PermissionError("隔离任务只能访问当前工作树内的路径")
        return path

    def read_bytes(self, path: str) -> bytes:
        target = Path(path)
        if getattr(self._local, "mutating", False):
            # edit reads internally. Never use that read to refresh its baseline.
            return super().read_bytes(path)
        with super().mutation(path):
            data = super().read_bytes(path)
            self.versions[target] = sha256(data).digest()
            if self.owner is None:
                with self.workspace._lock:
                    self.workspace._changed.discard(target)
            return data

    def _verify(self, target: Path) -> None:
        self.workspace.check(self.owner, target)
        baseline = baseline_versions.get()
        if target in baseline:
            current = sha256(target.read_bytes()).digest() if target.is_file() else None
            if current != baseline[target]:
                raise RuntimeError("文件在诊断期间发生变化，请重新 read")
        expected = self.versions.get(target)
        if target.exists():
            if self.owner is not None and not target.is_file():
                raise PermissionError("只能修改普通文件")
            if self.owner is not None and expected is None:
                raise RuntimeError("修改已有文件前请先用 read 读取")
            if expected is None or sha256(target.read_bytes()).digest() == expected:
                return
        elif expected is None:
            return
        raise RuntimeError("文件自读取后已发生变化，拒绝覆盖，请重新 read")

    @contextmanager
    def patch_mutation(self, targets: list[Path]) -> Iterator[None]:
        # Same lock order as read_bytes. Never wait on a path while holding the lease lock.
        with ExitStack() as stack:
            for target in sorted(targets):
                stack.enter_context(super().mutation(str(target)))
            with self.workspace._lock:
                for target in targets:
                    _check_target(self.workspace.root, target)
                    self._verify(target)
                yield

    @contextmanager
    def mutation(self, path: str) -> Iterator[None]:
        with super().mutation(path):
            self._verify(Path(path))
            self._local.mutating = True
            try:
                yield
            finally:
                self._local.mutating = False

    def write_bytes(self, path: str, content: bytes) -> None:
        target = Path(path)
        self._verify(target)
        checkpoint = write_checkpoint.get()
        if checkpoint is not None and target.is_relative_to(self.workspace.root):
            effect = FileEffect(
                path=target.relative_to(self.workspace.root).as_posix(),
                before=sha256(target.read_bytes()).hexdigest() if target.is_file() else None,
                expected=sha256(content).hexdigest(),
            )
            save_checkpoint(checkpoint, effect)
            self._verify(target)
        digest = sha256(content).digest()
        with self.workspace._lock, self.workspace.record_changes({target: digest.hex()}):
            self._verify(target)
            if self.owner is None:
                super().write_bytes(path, content)
            elif target not in self.versions:
                with target.open("xb") as output:
                    output.write(content)
            else:
                output = tempfile.NamedTemporaryFile(dir=target.parent, delete=False)
                temp = Path(output.name)
                try:
                    with output:
                        output.write(content)
                    temp.chmod(stat.S_IMODE(target.stat().st_mode))
                    self._verify(target)
                    os.replace(temp, target)
                finally:
                    temp.unlink(missing_ok=True)
        if self.owner is not None:
            with self.workspace._lock:
                self.workspace._changed.add(target)
        if self.changed is not None and target.is_relative_to(self.workspace.root):
            relative = target.relative_to(self.workspace.root).as_posix()
            if relative not in self.changed:
                self.changed.append(relative)
        self.versions[target] = digest


class ProtectedTool:
    """Keep opaque parent commands out of a child's write window."""

    def __init__(self, tool: AgentTool, workspace: SharedWorkspace) -> None:
        self.tool = tool
        self.workspace = workspace
        self.name = tool.name
        self.description = tool.description
        self.checkpoint: Optional[Path] = None
        self.diagnostics: Optional[AutoDiagnostics] = None

    def get_definition(self) -> ToolDefinition:
        return self.tool.get_definition()

    def _diagnostic_targets(self, arguments: dict[str, JsonValue]) -> list[Path]:
        if isinstance(self.tool, ApplyPatchTool):
            paths = self.tool.targets(PatchArguments.model_validate(arguments))
        else:
            raw = arguments.get("path")
            paths = [resolve_to_cwd(raw, self.workspace.root)] if isinstance(raw, str) else []
        for path in paths:
            self.workspace.check(None, path)
        return paths

    async def execute(self, tool_call_id: str, arguments: dict[str, JsonValue]) -> ToolExecutionResult:
        if self.name not in ("edit", "write", "apply_patch"):
            # An executor can still be running when the parent submits a new
            # scoped child. Guard both acquisition orders, including cancellation.
            async with self.workspace.command_slot():
                return await self.tool.execute(tool_call_id, arguments)
        # to_thread cannot be cancelled once started. Retain the lease until its
        # worker exits, including when the parent or a single child is stopped.
        checkpoint = self.checkpoint
        self.checkpoint = None
        diagnostics = self.diagnostics
        baseline = None
        if diagnostics:
            paths = await asyncio.to_thread(self._diagnostic_targets, arguments)
            baseline = await diagnostics.before(paths, tool_call_id)
        token = write_checkpoint.set(checkpoint)
        versions = baseline_versions.set(baseline.versions if baseline else {})
        try:
            operation = asyncio.create_task(self.tool.execute(tool_call_id, arguments))
        finally:
            baseline_versions.reset(versions)
            write_checkpoint.reset(token)
        try:
            result = await asyncio.shield(operation)
        except asyncio.CancelledError:
            await asyncio.gather(operation, return_exceptions=True)
            raise
        if diagnostics and baseline and not result.is_error:
            await diagnostics.after(baseline, result, tool_call_id)
        return result
