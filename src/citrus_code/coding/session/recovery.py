"""Repair missing results at a valid session tail without executing tools."""

import json
import time
from collections.abc import Callable
from pathlib import Path
from typing import Optional

from ...ai.types import AssistantMessage, NotificationMessage, TextContent, ToolCall, ToolResultMessage
from ..history import get_pending_tool_calls
from .manager import SessionManager
from .storage import SessionConflictError
from .checkpoints import ChildRun, evidence_path
from .shell_effect import ShellJournal, shell_task_id
from ..worker import Worker
from .tool_recovery import inspect_call
from .child_results import child_path_for_entry, completed_child_result
from ..subagent_manager import child_notification
from .types import RuntimeEntry, SessionMessageEntry


def recover_pending_tools(manager: SessionManager) -> int:
    """Call before starting an Agent, with exclusive session ownership."""
    pending = get_pending_tool_calls(manager.build_context().messages)
    if not pending:
        return 0
    # Only the most recent assistant message can have unpaired calls. Earlier
    # messages may reuse the same provider call IDs on this branch.
    intents = {}
    for entry in reversed(manager.get_branch()):
        if isinstance(entry, SessionMessageEntry) and isinstance(entry.message, AssistantMessage):
            break
        if isinstance(entry, RuntimeEntry) and entry.kind == "tool_intent":
            intents.setdefault(entry.call_id, entry)
    for call in pending:
        recovered = inspect_call(manager, call, intents.get(call.id))
        manager.append_message(ToolResultMessage(
            tool_call_id=call.id,
            tool_name=call.name,
            content=[TextContent(text=recovered.text)],
            is_error=recovered.is_error,
            timestamp=int(time.time() * 1000),
        ))
    return len(pending)


def pending_children(manager: SessionManager, *,
                     reserve: Optional[Callable[[int], None]] = None) -> dict[str, tuple[int, ToolCall, Path]]:
    """Match receipts to their exact parent entry, even if a later turn reused a call ID."""
    missing: dict[str, tuple[int, ToolCall, Path]] = {}
    calls: dict[str, tuple[ToolCall, Path]] = {}
    if manager.file_path is None:
        return missing
    for entry in manager.get_branch():
        if not isinstance(entry, SessionMessageEntry):
            continue
        if entry.task_start:
            missing.clear()
            calls.clear()
        message = entry.message
        if isinstance(message, AssistantMessage):
            for call in message.content:
                if isinstance(call, ToolCall) and call.name == "agent":
                    calls[call.id] = (call, child_path_for_entry(manager, entry.id, call.id))
        elif isinstance(message, NotificationMessage):
            missing.pop(message.source_id, None)
        elif (isinstance(message, ToolResultMessage) and message.tool_name == "agent"
              and not message.is_error and message.content and isinstance(message.content[0], TextContent)):
            pair = calls.pop(message.tool_call_id, None)
            if not pair:
                continue
            call, path = pair
            try:
                receipt = json.loads(message.content[0].text)
            except ValueError:
                continue
            if (isinstance(receipt, dict) and receipt.get("status") == "running"
                    and receipt.get("source_id") == path.stem and type(receipt.get("agent_id")) is int):
                if reserve:
                    reserve(receipt["agent_id"])
                missing[path.stem] = (receipt["agent_id"], call, path)
    return missing


def pending_shells(manager: SessionManager) -> dict[str, tuple[ToolCall, RuntimeEntry]]:
    """An accepted launch still needs an outcome until a control or notification reports it."""
    missing: dict[str, tuple[ToolCall, RuntimeEntry]] = {}
    if manager.file_path is None:
        return missing
    calls: dict[str, ToolCall] = {}
    intents: dict[str, RuntimeEntry] = {}
    for entry in manager.get_branch():
        if isinstance(entry, RuntimeEntry) and entry.kind == "tool_intent" and entry.call_id:
            intents[entry.call_id] = entry
        if not isinstance(entry, SessionMessageEntry):
            continue
        if entry.task_start:
            missing.clear()
        message = entry.message
        if isinstance(message, AssistantMessage):
            calls = {b.id: b for b in message.content if isinstance(b, ToolCall)
                     and b.name in ("bash", "powershell")}
            intents.clear()
        elif isinstance(message, NotificationMessage):
            missing.pop(message.source_id, None)
        elif isinstance(message, ToolResultMessage) and message.tool_name in ("bash", "powershell"):
            call = calls.pop(message.tool_call_id, None)
            intent = intents.pop(message.tool_call_id, None)
            if (not call or call.name != message.tool_name or not intent
                    or not message.content or not isinstance(message.content[0], TextContent)):
                continue
            try:
                data = json.loads(message.content[0].text)
            except ValueError:
                continue
            if not isinstance(data, dict) or data.get("tool") != call.name:
                continue
            source = data.get("task_id")
            if not isinstance(source, str):
                continue
            if (call.arguments.get("background") is True and not message.is_error
                    and data.get("status") == "running"
                    and source == shell_task_id(evidence_path(manager.file_path, intent.id).stem)):
                missing[source] = (call, intent)
            elif (call.arguments.get("action") in ("status", "wait", "cancel")
                  and call.arguments.get("task_id") == source and source in missing
                  and missing[source][0].name == call.name
                  and data.get("status") in ("completed", "failed", "cancelled", "timed_out", "expired", "unknown")):
                del missing[source]
    return missing


def recover_interrupted_task(manager: SessionManager) -> bool:
    """Repair delivery, leaving active children dormant until explicit continuation."""
    task = manager.current_task()
    if manager.header.version < 2 or task is None or task[1] != "running":
        return False
    for source_id, (call, intent) in pending_shells(manager).items():
        if manager.file_path and Worker.find(ShellJournal(manager.file_path, intent.id), call.name):
            # Only /continue takes ownership. A worker may finish while the CLI is closed.
            continue
        outcome = inspect_call(manager, call, intent)
        manager.append_message(NotificationMessage(
            source_id=source_id, timestamp=int(time.time() * 1000),
            content=f"[后台命令恢复 · {call.name} · {source_id}]\n{outcome.text}",
        ))
    for source_id, (number, call, path) in pending_children(manager).items():
        result = None
        status = "interrupted"
        try:
            run = ChildRun.load(path)
            result = completed_child_result(manager, call.id, exact_path=path)
            if result:
                status = "completed"
            elif run and run.number == number:
                if run.status == "running":
                    continue
                status = run.status if run.status != "completed" else "interrupted"
        except (OSError, ValueError, SessionConflictError):
            pass
        manager.append_message(child_notification(
            source_id, number, status,
            result or "中断前未确认完成，文件可能已修改。请先检查磁盘和已有记录，未自动重新派发。",
        ))
    manager.append_runtime("task_end", reason="interrupted")
    return True
