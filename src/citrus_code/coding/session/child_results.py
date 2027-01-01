"""Map a committed parent call to its child session and completed answer."""
from hashlib import sha256
from pathlib import Path
from typing import Optional

from pydantic import BaseModel, ConfigDict, Field

from ...ai.types import AssistantMessage, SystemMessage, TextContent, ToolCall
from ..subagent_manager import MAX_SUBAGENTS
from .manager import SessionManager
from .types import SessionMessageEntry
from .checkpoints import ChildRun

GENERAL_PROMPT = "You are a shared-workspace implementation agent for Citrus Code."
EXECUTOR_PROMPT = "You are a command execution agent for Citrus Code."
ISOLATED_PROMPT = "You are an isolated Git worktree implementation agent for Citrus Code."


class ExploreArguments(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, str_strip_whitespace=True)
    task: str = Field(min_length=1, max_length=4000, description="A self-contained investigation and expected result.")


class ExploreBatchArguments(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, str_strip_whitespace=True)
    tasks: list[ExploreArguments] = Field(min_length=2, max_length=MAX_SUBAGENTS, description="Independent investigations, at most five.")


def child_session_path(parent: SessionManager, call_id: str, index: Optional[int] = None) -> Path:
    if parent.file_path is None:
        raise ValueError("Subagents require a saved parent session")
    for entry in reversed(parent.get_branch()):
        if isinstance(entry, SessionMessageEntry) and isinstance(entry.message, AssistantMessage):
            if any(isinstance(block, ToolCall) and block.id == call_id for block in entry.message.content):
                return child_path_for_entry(parent, entry.id, call_id, index)
    raise ValueError("The parent tool call has not been committed")


def child_path_for_entry(parent: SessionManager, entry_id: str, call_id: str,
                         index: Optional[int] = None) -> Path:
    path = parent.file_path
    if path is None:
        raise ValueError("Subagents require a saved parent session")
    parent_key = sha256(parent.header.id.encode("utf-8")).hexdigest()[:24]
    call_key = sha256((entry_id + "\0" + call_id).encode("utf-8")).hexdigest()
    suffix = f"-{index}" if index is not None else ""
    return path.parent / "subagents" / parent_key / (call_key + suffix + ".jsonl")


def completed_child_result(parent: SessionManager, call_id: str, index: Optional[int] = None,
                           *, exact_path: Optional[Path] = None) -> Optional[str]:
    """Return a committed child answer, never resume or execute the child."""
    path = exact_path or child_session_path(parent, call_id, index)
    if not path.is_file():
        return None
    run = ChildRun.load(path)
    if run and run.status in ("failed", "cancelled", "interrupted"):
        return None
    child = SessionManager.load(path)
    if run and run.session_id != child.header.id:
        return None
    task = child.current_task()
    if task is None or task[1] != "stop":
        return None
    messages = child.build_context().messages
    prompts = [m.content for m in messages if isinstance(m, SystemMessage) and isinstance(m.content, str)]
    isolated = any(p.startswith(ISOLATED_PROMPT) for p in prompts)
    general = isolated or any(p.startswith((GENERAL_PROMPT, EXECUTOR_PROMPT)) for p in prompts)
    for message in reversed(messages):
        if isinstance(message, AssistantMessage) and message.stop_reason == "stop":
            text = "\n".join(block.text for block in message.content if isinstance(block, TextContent)).strip()
            if text:
                note = ""
                if isolated:
                    patch = path.with_suffix(".patch")
                    if not patch.is_file():
                        return None
                    note = "隔离任务，未自动应用。" + (f"补丁：{patch}" if patch.stat().st_size else "无文件差异")
                return format_child_result(text, path, general=general, note=note)
            return None
    return None


def format_child_result(text: str, path: Path, *, general: bool = False, note: str = "") -> str:
    limit = 12000
    visible = text[:limit]
    if len(text) > limit:
        visible += "\n[Result truncated; the full child session is saved locally.]"
    if note:
        visible += "\n" + note
    label = "Implementation result" if general else "Read-only investigation result"
    return f"{label}:\n{visible}\n\nChild session: {path}"


def split_child_result(text: str) -> tuple[str, Optional[str]]:
    prefix = next((p for p in ("Read-only investigation result:\n", "Implementation result:\n")
                   if text.startswith(p)), None)
    if prefix is None:
        return text, None
    result, marker, path = text[len(prefix):].rpartition("\n\nChild session: ")
    return (result, path) if marker and path else (text, None)
