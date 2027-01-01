"""Task checkpoints for writes observed in the parent working directory."""
from __future__ import annotations

import os
import stat
import tempfile
from collections.abc import Callable, Iterator
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
from threading import RLock
from typing import Annotated, Optional

from pydantic import BaseModel, ConfigDict, Field

from ...ai.types import NotificationMessage
from ..tools.mutation import file_mutation
from .checkpoints import save_checkpoint
from .manager import SessionManager
from .types import SessionMessageEntry


Digest = Annotated[str, Field(pattern="^[0-9a-f]{64}$")]
REWIND_PREFIX = "rewind-files/"


class Revision(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    original: Optional[Digest]
    mode: int = Field(ge=0, le=0o777)
    expected: Optional[Digest]
    conflict: bool = False


class Manifest(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    session: str
    start: str
    anchor: str
    files: dict[str, Revision] = Field(default_factory=dict)
    excluded: bool = False


@dataclass
class Target:
    path: Path
    revision: Revision
    status: str


@dataclass
class Plan:
    task: SessionMessageEntry
    targets: list[Target]
    excluded: bool


def _digest(path: Path) -> Optional[str]:
    return sha256(path.read_bytes()).hexdigest() if path.exists() else None


def _notice(entry: SessionMessageEntry) -> bool:
    return isinstance(entry.message, NotificationMessage) and entry.message.source_id.startswith(REWIND_PREFIX)


def _install(path: Path, data: bytes, mode: int, expected: Optional[str]) -> None:
    stream = tempfile.NamedTemporaryFile(dir=path.parent, delete=False)
    tmp = Path(stream.name)
    try:
        with stream:
            stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())
        tmp.chmod(mode)
        if path.resolve() != path or _digest(path) != expected:
            raise ValueError(f"回退期间文件发生变化：{path}")
        if expected is None:
            os.link(tmp, path)
        else:
            os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


class RewindStore:
    def __init__(self, manager: SessionManager, root: Path, check_path: Callable[[Path, Path], None]):
        assert manager.file_path is not None
        self.manager = manager
        self.root = root
        self.session = manager.header.id
        self.directory = manager.file_path.with_suffix(".rewind")
        self.check_path = check_path
        self.lock = RLock()
        self.active: Optional[str] = None
        self.select_branch()

    def _path(self, name: str) -> Path:
        path = self.directory / name
        if path.resolve() != path or (path.exists() and not path.is_file()):
            raise ValueError("检查点路径异常，拒绝访问")
        return path

    def _manifest(self, start: str) -> Path:
        return self._path(sha256(start.encode()).hexdigest() + ".json")

    def _load(self, start: str) -> Manifest:
        path = self._manifest(start)
        if not path.is_file():
            raise ValueError("该范围缺少文件检查点，只能回退对话。")
        record = Manifest.model_validate_json(path.read_bytes())
        if record.session != self.session or record.start != start:
            raise ValueError("检查点与当前会话不匹配")
        return record

    def begin(self, start: str) -> None:
        with self.lock:
            save_checkpoint(self._manifest(start), Manifest(session=self.session, start=start, anchor=start))
            self.active = start

    def select_branch(self) -> None:
        # /continue reuses the task's first snapshot, including after a restart.
        with self.lock:
            self.active = None
            for entry in reversed(self.manager.get_branch()):
                if isinstance(entry, SessionMessageEntry) and (entry.task_start or _notice(entry)):
                    if self._manifest(entry.id).is_file():
                        self.active = entry.id
                    break

    def _check(self, path: Path) -> None:
        self.check_path(self.root, path)
        if (path == self.manager.file_path or path.is_relative_to(self.directory)
                or (path.exists() and not path.is_file())):
            raise ValueError(f"不能回退该路径：{path}")

    def _backup(self, path: Path) -> Optional[str]:
        if not path.exists():
            return None
        data = path.read_bytes()
        key = sha256(data).hexdigest()
        dest = self._path(key + ".blob")
        if not dest.exists():
            _install(dest, data, 0o600, None)
        elif _digest(dest) != key:
            raise ValueError("原文件快照损坏，已阻止写入")
        return key

    @contextmanager
    def track(self, updates: dict[Path, Optional[str]]) -> Iterator[None]:
        """Publish the original bytes before the write. Unknown Git output is sealed on success."""
        with self.lock:
            start = self.active
            if start is None:
                yield
                return
            record = self._load(start)
            previous = record.model_copy(deep=True)
            tracked = {}
            for path, expected in updates.items():
                try:
                    self._check(path)
                except (ValueError, PermissionError):
                    record.excluded = True
                    continue
                name = path.relative_to(self.root).as_posix()
                item = record.files.get(name)
                if item is None:
                    original = self._backup(path)
                    item = Revision(original=original, expected=expected,
                                    mode=path.stat().st_mode & 0o777 if original else 0)
                    record.files[name] = item
                    current = original
                else:
                    current = _digest(path)
                    if current != item.expected or item.expected is None:
                        item.conflict = True
                    item.expected = expected
                tracked[path] = (name, current)
            record.anchor = self.manager.leaf_id or start
            save_checkpoint(self._manifest(start), record)
            try:
                for path, (_, before) in tracked.items():
                    if _digest(path) != before:
                        raise ValueError(f"备份期间文件发生变化：{path}")
                yield
            except BaseException:
                # A rejected edit or a fully rolled-back batch has no file effect.
                if all(_digest(p) == before for p, (_, before) in tracked.items()):
                    save_checkpoint(self._manifest(start), previous)
                raise
            if any(value is None for value in updates.values()):
                for path, (name, _) in tracked.items():
                    record.files[name].expected = _digest(path)
                save_checkpoint(self._manifest(start), record)

    def tasks(self) -> list[SessionMessageEntry]:
        return [e for e in reversed(self.manager.get_branch()) if isinstance(e, SessionMessageEntry) and e.task_start]

    def plan(self, task: SessionMessageEntry) -> Plan:
        branch = self.manager.get_branch()
        ids = {e.id for e in branch}
        if task.id not in ids:
            raise ValueError("任务不在当前分支")
        # File-only rewinds close the reverted segments. Subsequent edits start
        # a fresh segment even if the user continues the interrupted task.
        segments: list[tuple[int, str]] = []
        positions = {}
        index = -1
        for entry in branch:
            if not isinstance(entry, SessionMessageEntry):
                continue
            if entry.task_start:
                index += 1
                positions[entry.id] = index
                segments.append((index, entry.id))
            elif _notice(entry):
                target = entry.message.source_id[len(REWIND_PREFIX):]
                if target not in positions:
                    raise ValueError("文件回退记录与当前分支不匹配")
                segments = [(i, key) for i, key in segments if i < positions[target]]
                segments.append((index, entry.id))
        merged: dict[Path, Revision] = {}
        excluded = False
        for number, start in segments:
            if number < positions[task.id]:
                continue
            record = self._load(start)
            if record.anchor not in ids:
                raise ValueError("检查点包含当前分支以外的修改，请先核对会话分支")
            excluded |= record.excluded
            for name, rev in record.files.items():
                path = self.root / name
                if Path(name).anchor or ".." in Path(name).parts or not name:
                    raise ValueError("检查点包含无效路径")
                self._check(path)
                if path in merged:
                    prior = merged[path]
                    prior.conflict |= rev.conflict or prior.expected != rev.original
                    prior.expected = rev.expected
                else:
                    merged[path] = rev
        targets = []
        for path, rev in merged.items():
            current = _digest(path)
            if current == rev.original:
                continue
            if rev.conflict or rev.expected is None or current != rev.expected:
                status = "冲突"
            elif rev.original is None:
                status = "删除新增"
            else:
                status = "还原"
            targets.append(Target(path, rev, status))
        return Plan(task, targets, excluded)

    def restore(self, plan: Plan, commit: Callable[[], None]) -> None:
        """Validate the entire range, then restore files and publish the session cursor."""
        if any(t.status == "冲突" for t in plan.targets):
            raise ValueError("文件存在冲突，未回退。请用 /rewind 查看并核对修改。")
        with ExitStack() as stack:
            for path in sorted(t.path for t in plan.targets):
                stack.enter_context(file_mutation(path))
            for item in plan.targets:
                self._check(item.path)
                if _digest(item.path) != item.revision.expected:
                    raise ValueError(f"文件已变化，未回退：{item.path}")
                original = item.revision.original
                if original and _digest(self._path(original + ".blob")) != original:
                    raise ValueError(f"快照损坏或缺失，未回退：{item.path}")
            applied: list[tuple[Target, bytes, int]] = []
            try:
                for item in plan.targets:
                    path, rev = item.path, item.revision
                    self._check(path)
                    backup = path.read_bytes()
                    mode = stat.S_IMODE(path.stat().st_mode)
                    if sha256(backup).hexdigest() != rev.expected:
                        raise ValueError(f"回退期间文件发生变化：{path}")
                    if rev.original:
                        data = self._path(rev.original + ".blob").read_bytes()
                        if sha256(data).hexdigest() != rev.original:
                            raise ValueError("快照校验失败")
                        _install(path, data, rev.mode, rev.expected)
                    else:
                        path.unlink()
                    applied.append((item, backup, mode))
                commit()
            except BaseException as exc:
                failed = []
                for item, data, mode in reversed(applied):
                    try:
                        self._check(item.path)
                        _install(item.path, data, mode, item.revision.original)
                    except (OSError, ValueError, RuntimeError):
                        failed.append(str(item.path))
                if failed:
                    raise ValueError("回退未完成，请手动核实：" + ", ".join(failed)) from exc
                raise
