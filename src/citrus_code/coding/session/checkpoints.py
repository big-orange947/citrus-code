"""Local crash evidence. Publish complete JSON files only, never store file bodies."""
from __future__ import annotations

import os
import tempfile
from contextvars import ContextVar
from hashlib import sha256
from pathlib import Path
from typing import Literal, Optional

from pydantic import BaseModel, ConfigDict, Field

from .types import RuntimeEntry


def save_checkpoint(path: Path, value: BaseModel) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    stream = tempfile.NamedTemporaryFile(dir=path.parent, delete=False)
    temp = Path(stream.name)
    try:
        with stream:
            stream.write(value.model_dump_json().encode("utf-8"))
            stream.flush()
            os.fsync(stream.fileno())
        temp.replace(path)
    finally:
        temp.unlink(missing_ok=True)


class ChildRun(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    source_id: str
    number: int = Field(gt=0)
    status: Literal["running", "cancelled", "failed", "completed", "interrupted"] = "running"
    session_id: Optional[str] = None
    directory: Optional[str] = None
    base: Optional[str] = None
    resumes: int = Field(default=0, ge=0)
    shells: list[Literal["bash", "powershell"]] = Field(default_factory=list)

    def save(self, path: Path) -> None:
        save_checkpoint(path.with_suffix(".run.json"), self)

    @classmethod
    def load(cls, path: Path) -> Optional[ChildRun]:
        state = path.with_suffix(".run.json")
        if not state.exists():
            return None
        run = cls.model_validate_json(state.read_bytes())
        if run.source_id != path.stem:
            raise ValueError("子任务记录与派发来源不匹配")
        return run


# The tool's asyncio task passes this binding to its own to_thread worker.
write_checkpoint: ContextVar[Optional[Path]] = ContextVar("write_checkpoint", default=None)


def evidence_path(session: Path, intent_id: str) -> Path:
    key = sha256(intent_id.encode()).hexdigest()
    return session.with_suffix(".effects") / (key + ".json")


class FileEffect(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    path: str
    before: Optional[str] = Field(pattern="^[0-9a-f]{64}$")
    expected: str = Field(pattern="^[0-9a-f]{64}$")

    @classmethod
    def load(cls, session: Path, entry: RuntimeEntry) -> Optional[FileEffect]:
        path = evidence_path(session, entry.id)
        if not path.is_file():
            return None
        return cls.model_validate_json(path.read_bytes())

    def inspect(self, root: Path) -> tuple[str, Literal["expected", "before", "changed"]]:
        target = root / self.path
        if (not self.path or Path(self.path).anchor or ".." in Path(self.path).parts
                or not target.is_relative_to(root) or target.resolve() != target
                or target == root or (target.exists() and not target.is_file())):
            raise ValueError("文件目标已变化，请人工核实")
        current = sha256(target.read_bytes()).hexdigest() if target.exists() else None
        if current == self.expected:
            return f"{self.path} 当前内容与预期写入结果一致，无需重复写入。", "expected"
        if current == self.before:
            return f"{self.path} 仍为写入前状态，请重新读取并判断是否需要修改。", "before"
        return f"{self.path} 与原内容和预期结果均不一致，可能存在其他修改，请重新读取，禁止直接覆盖。", "changed"


class PatchEffect(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    files: list[FileEffect] = Field(min_length=1, max_length=20)
