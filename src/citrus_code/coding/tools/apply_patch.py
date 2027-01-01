"""Validated multi-file edits for the parent workspace."""
from __future__ import annotations

import asyncio
from contextlib import ExitStack, suppress
from dataclasses import dataclass
from hashlib import sha256
import os
from pathlib import Path
import stat
import tempfile
from typing import TYPE_CHECKING, Optional, Union

from pydantic import BaseModel, ConfigDict, Field, JsonValue

from ...agent.types import ToolExecutionResult
from ...ai.types import TextContent, ToolDefinition
from ..session.checkpoints import FileEffect, PatchEffect, save_checkpoint, write_checkpoint
from .edit import EditArguments
from .edit_text import apply_text_edits, line_changes, normalize_to_lf
from .write import WriteArguments

if TYPE_CHECKING:
    from ..workspace import WorkspaceFiles


class PatchArguments(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, hide_input_in_errors=True)
    changes: list[Union[EditArguments, WriteArguments]] = Field(
        min_length=1, max_length=20,
        description="Unique files inside the project, relative or absolute. edits for existing files, content for new files only.",
    )

    def relative_paths(self, root: Path) -> tuple[str, ...]:
        """Use the same project-relative names for preflight and crash recovery."""
        paths = []
        for change in self.changes:
            raw = change.path.replace("\\", "/")
            path = Path(raw)
            # Keep links visible to the workspace checks. Resolving here could
            # silently redirect an edit to a link's destination.
            if path.is_absolute():
                if not path.is_relative_to(root):
                    raise ValueError(f"apply_patch 只允许修改当前项目 {root} 内的文件：{change.path}")
                path = path.relative_to(root)
            if path.anchor or not path.parts or ".." in path.parts or raw.endswith(("/", "/.")):
                raise ValueError(f"apply_patch 需要项目内的文件路径，不允许目录或上级路径：{change.path}")
            paths.append(path.as_posix())
        return tuple(paths)


@dataclass
class Change:
    target: Path
    before: Optional[bytes]
    after: bytes
    mode: Optional[int]

    def stage(self, data: bytes, stack: ExitStack) -> Path:
        output = tempfile.NamedTemporaryFile(dir=self.target.parent, delete=False)
        temp = Path(output.name)
        stack.callback(temp.unlink, missing_ok=True)
        with output:
            output.write(data)
            output.flush()
            os.fsync(output.fileno())
        if self.mode is not None:
            temp.chmod(self.mode)
        return temp


def _prepare(target: Path, change: Union[EditArguments, WriteArguments]) -> Change:
    if isinstance(change, WriteArguments):
        if target.exists():
            raise FileExistsError(f"{change.path} 已存在，请使用 edits")
        return Change(target, None, change.content.encode("utf-8"), None)
    if not target.is_file() or target.stat().st_size > 4 * 1024 * 1024:
        raise ValueError(f"{change.path} 必须是已有的、不超过 4 MiB 的文本文件")
    raw = target.read_bytes()
    if b"\0" in raw:
        raise ValueError(f"{change.path} 包含二进制数据")
    text = raw.decode("utf-8")
    bom = "\ufeff" if text.startswith("\ufeff") else ""
    original = normalize_to_lf(text[len(bom):])
    for edit in change.edits:
        if normalize_to_lf(edit.old_text) not in original:
            raise ValueError(f"{change.path} 找不到完全匹配的 oldText，请重新读取")
    updated = apply_text_edits(original, change.edits, change.path)
    if text.partition("\n")[0].endswith("\r"):
        updated = updated.replace("\n", "\r\n")
    return Change(target, raw, (bom + updated).encode("utf-8"), stat.S_IMODE(target.stat().st_mode))


class ApplyPatchTool:
    name = "apply_patch"
    description = (
        "Apply a multi-file patch. Preflight every change before writing. Prefer project-relative paths. "
        "Absolute paths inside the project are accepted. Include each file once. "
        "For existing UTF-8 files use edits with exact unique oldText and newText. "
        "For new files use content. No deletion, rename or overwrite via content."
    )

    def __init__(self, files: WorkspaceFiles):
        self.files = files

    def get_definition(self) -> ToolDefinition:
        return ToolDefinition(name=self.name, description=self.description,
                              parameters=PatchArguments.model_json_schema(by_alias=True))

    async def execute(self, tool_call_id: str, arguments: dict[str, JsonValue]) -> ToolExecutionResult:
        args = PatchArguments.model_validate(arguments)
        return await asyncio.to_thread(self._apply, args)

    def targets(self, args: PatchArguments) -> list[Path]:
        workspace = self.files.workspace
        paths = args.relative_paths(workspace.root)
        try:
            scopes = workspace.validate_paths(paths)
        except ValueError as exc:
            raise ValueError("apply_patch 需要项目内的文件路径，不支持目录或通配符。") from exc
        targets = [s.path for s in scopes]
        if (any(s.recursive for s in scopes) or len(set(targets)) != len(targets)
                or any(parent in targets for path in targets for parent in path.parents)):
            raise ValueError("补丁需要互不重复的文件路径，不能包含目录或父子路径")
        return targets

    def _apply(self, args: PatchArguments) -> ToolExecutionResult:
        workspace = self.files.workspace
        targets = self.targets(args)
        with self.files.patch_mutation(targets):
            changes = [_prepare(path, item) for path, item in zip(targets, args.changes)]
            effects = [FileEffect(
                path=c.target.relative_to(workspace.root).as_posix(),
                before=sha256(c.before).hexdigest() if c.before is not None else None,
                expected=sha256(c.after).hexdigest(),
            ) for c in changes]
            checkpoint = write_checkpoint.get()
            if checkpoint is not None:
                save_checkpoint(checkpoint, PatchEffect(files=effects))
            with workspace.record_changes({t: effect.expected for t, effect in zip(targets, effects)}):
                self._commit(changes, effects)
            for target, effect in zip(targets, effects):
                self.files.versions[target] = bytes.fromhex(effect.expected)
        paths = [effect.path for effect in effects]
        stats = {path: line_changes(change.before or b"", change.after)
                 for path, change in zip(paths, changes)}
        return ToolExecutionResult(content=[TextContent(text=f"已应用补丁，共 {len(paths)} 个文件：" + ", ".join(paths))],
                                   details={"paths": paths, "line_changes": stats})

    def _commit(self, changes: list[Change], effects: list[FileEffect]) -> None:
        root = self.files.workspace.root
        created: list[Path] = []
        committed: list[Change] = []
        try:
            with ExitStack() as stack:
                staged = []
                for change in changes:
                    for parent in reversed(change.target.parents):
                        if parent != root and parent.is_relative_to(root) and not parent.exists():
                            parent.mkdir()
                            created.append(parent)
                    staged.append(change.stage(change.after, stack))
                for change, temp, effect in zip(changes, staged, effects):
                    if effect.inspect(root)[1] != "before":
                        raise RuntimeError(f"{effect.path} 在补丁准备期间发生变化，请重新读取")
                    if change.before is None:
                        # Publish exclusively. Never replace a concurrently created file.
                        os.link(temp, change.target)
                        committed.append(change)
                        temp.unlink()
                    else:
                        os.replace(temp, change.target)
                        committed.append(change)
        except Exception as exc:
            unresolved = []
            for change in reversed(committed):
                try:
                    path = change.target
                    if path.resolve() != path or path.read_bytes() != change.after:
                        raise RuntimeError("文件被其他进程修改")
                    if change.before is None:
                        path.unlink()
                    else:
                        with ExitStack() as stack:
                            os.replace(change.stage(change.before, stack), path)
                except (OSError, RuntimeError):
                    unresolved.append(str(change.target))
            for folder in reversed(created):
                with suppress(OSError):
                    folder.rmdir()
            if unresolved:
                raise RuntimeError("补丁失败，以下文件未能回滚，请核实：" + ", ".join(unresolved)) from exc
            raise
