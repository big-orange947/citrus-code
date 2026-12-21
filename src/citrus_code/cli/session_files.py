"""CLI session discovery, launch settings, and an OS-held writer lock."""
from typing import Optional

import os
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from ..ai.types import TextContent
from ..coding.session import SessionConflictError, SessionManager

if os.name == "nt":
    import msvcrt
else:
    import fcntl


ShellName = Literal["bash", "powershell"]


class LaunchSettings(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    version: Literal[1] = 1
    shell: ShellName
    tools: list[str] = Field(min_length=1)


def settings_path(session_path: Path) -> Path:
    return session_path.with_suffix(".settings.json")


def load_settings(session_path: Path) -> Optional[LaunchSettings]:
    path = settings_path(session_path)
    if not path.exists():
        return None
    return LaunchSettings.model_validate_json(path.read_bytes())


def save_settings(session_path: Path, settings: LaunchSettings) -> None:
    with settings_path(session_path).open("x", encoding="utf-8", newline="\n") as file:
        file.write(settings.model_dump_json(indent=2) + "\n")


def session_paths(directory: Path) -> list[Path]:
    if not directory.exists():
        return []
    return sorted(directory.glob("*.jsonl"), key=lambda p: p.stat().st_mtime_ns, reverse=True)


@dataclass(frozen=True)
class SessionOverview:
    path: Path
    messages: tuple[str, ...]
    task_status: Optional[str]
    error: Optional[str] = None
    title: str = ""


def recent_sessions(directory: Path, *, exclude: Optional[Path] = None,
                    limit: int = 8) -> list[SessionOverview]:
    """Read recent session summaries without taking ownership or changing them."""
    result: list[SessionOverview] = []
    for path in session_paths(directory):
        if exclude is not None and path.resolve() == exclude.resolve():
            continue
        try:
            manager = SessionManager.load(path)
            messages = []
            title = ""
            for message in manager.build_context().messages:
                if message.role not in ("user", "assistant"):
                    continue
                content = message.content
                text = content if isinstance(content, str) else " ".join(
                    part.text for part in content if isinstance(part, TextContent)
                )
                text = " ".join(text.split())[:100]
                if text:
                    if message.role == "user":
                        title = text
                    messages.append(("你：" if message.role == "user" else "Citrus：") + text)
            task = manager.current_task()
            if not messages and task is None:
                continue
            result.append(SessionOverview(path, tuple(messages[-6:]), task[1] if task else None, title=title))
        except (OSError, ValueError, SessionConflictError) as exc:
            result.append(SessionOverview(path, (), None, type(exc).__name__))
        if len(result) >= limit:
            break
    return result


@contextmanager
def session_lease(path: Path) -> Iterator[None]:
    """The persistent lock file is reused; the OS releases locks on process exit."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.with_suffix(".jsonl.lock").open("a+b") as file:
        try:
            if os.fstat(file.fileno()).st_size == 0:
                file.write(b"\0")
                file.flush()
            file.seek(0)
            if os.name == "nt":
                msvcrt.locking(file.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                fcntl.flock(file.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            raise RuntimeError(
                f"无法取得会话写入锁，文件可能已由另一个 CLI 使用：{path}"
            ) from exc
        try:
            yield
        finally:
            file.seek(0)
            if os.name == "nt":
                msvcrt.locking(file.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                fcntl.flock(file.fileno(), fcntl.LOCK_UN)
