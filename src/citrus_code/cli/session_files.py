"""CLI session discovery, launch settings, and an OS-held writer lock."""
from typing import Optional

from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from ..ai.types import TextContent, UserMessage
from ..coding.session import ModelChangeEntry, SessionConflictError, SessionManager
from ..coding.session.manager import CONTINUABLE_TASK_STATES
from ..coding.session.lease import session_lease as session_lease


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

    @property
    def can_continue(self) -> bool:
        # A still-running record is reconciled only after obtaining the writer lock.
        return self.task_status == "running" or self.task_status in CONTINUABLE_TASK_STATES


def recent_sessions(directory: Path, *, exclude: Optional[Path] = None,
                    limit: int = 8) -> list[SessionOverview]:
    return scan_sessions(directory, exclude=exclude, limit=limit)[0]


def scan_sessions(directory: Path, *, cwd: Optional[Path] = None, exclude: Optional[Path] = None,
                  limit: int = 8) -> tuple[list[SessionOverview], Optional[tuple[str, str]]]:
    """Read summaries and the last model for this workspace in one pass."""
    result: list[SessionOverview] = []
    last_model = None
    for path in session_paths(directory):
        if exclude is not None and path.resolve() == exclude.resolve():
            continue
        try:
            manager = SessionManager.load(path)
            messages = []
            title = ""
            context = manager.build_context()
            for message in context.messages:
                if message.role not in ("user", "assistant"):
                    continue
                content = message.display_text if isinstance(message, UserMessage) else message.content
                text = content if isinstance(content, str) else " ".join(
                    part.text for part in content if isinstance(part, TextContent)
                )
                text = " ".join(text.split())[:100]
                if text:
                    if message.role == "user":
                        title = text
                    messages.append(("你：" if message.role == "user" else "Citrus：") + text)
            task = manager.current_task()
            if (last_model is None and cwd is not None and context.provider and context.provider != "fake"
                    and context.model_id and Path(manager.header.cwd).resolve() == cwd):
                # An empty launch records a default too. Only an explicit switch
                # should count when the user leaves without sending a message.
                if messages or task or any(isinstance(entry, ModelChangeEntry) and entry.parent_id is not None
                                            for entry in manager.get_branch()):
                    last_model = (context.provider, context.model_id)
            if not messages and task is None:
                continue
            result.append(SessionOverview(path, tuple(messages[-6:]), task[1] if task else None, title=title))
        except (OSError, ValueError, SessionConflictError) as exc:
            result.append(SessionOverview(path, (), None, type(exc).__name__))
        if len(result) >= limit:
            break
    return result, last_model
