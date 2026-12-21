"""Repair missing results at a valid session tail without executing tools."""

import json
import time

from ...ai.types import NotificationMessage, TextContent, ToolResultMessage
from ..history import get_pending_tool_calls
from .manager import SessionManager
from .storage import SessionConflictError
from ..subagent import (
    DelegateTool, ExploreBatchArguments, ExploreBatchTool, ExploreTool,
    child_session_path, completed_child_result, split_child_result,
)
from ..subagent_manager import child_notification
from .types import SessionMessageEntry


def recover_pending_tools(manager: SessionManager) -> int:
    """Call before starting an Agent, with exclusive session ownership."""
    pending = get_pending_tool_calls(manager.build_context().messages)
    for call in pending:
        not_started = manager.header.version >= 2 and not manager.has_tool_intent(call.id)
        recovered = None
        recovered_is_error = False
        if call.name in (DelegateTool.name, ExploreTool.name) and not not_started:
            try:
                recovered = completed_child_result(manager, call.id)
            except (OSError, ValueError, SessionConflictError):
                # An unreadable or incomplete child is not proof of completion.
                pass
        elif call.name == ExploreBatchTool.name and not not_started:
            try:
                batch = ExploreBatchArguments.model_validate(call.arguments)
                lines = []
                statuses = []
                for index, item in enumerate(batch.tasks, 1):
                    try:
                        result = completed_child_result(manager, call.id, index)
                    except (OSError, ValueError, SessionConflictError):
                        result = None
                    if result is None:
                        recovered_is_error = True
                        statuses.append(f"{index} 未完成")
                        lines.append(f"### 子智能体 {index}：{item.task}\n状态：未知或未完成，请检查子会话；没有自动重试。")
                    else:
                        statuses.append(f"{index} 完成")
                        summary, _ = split_child_result(result)
                        lines.append(f"### 子智能体 {index}：{item.task}\n状态：完成\n{summary}")
                recovered = "子任务状态：" + " · ".join(statuses) + "\n\n" + "\n\n".join(lines)
            except ValueError:
                pass
        manager.append_message(
            ToolResultMessage(
                tool_call_id=call.id,
                tool_name=call.name,
                content=[
                    TextContent(
                        text=(recovered if recovered is not None else ("The session was interrupted before this tool was started. "
                              "The tool was not executed. Decide whether it is still needed."
                              if not_started else (
                            "The session was interrupted before a result was recorded "
                            "for this tool call. Its execution status is unknown: it "
                            "may not have started, may have partially run, or may have "
                            "completed. Inspect the actual state before deciding "
                            "whether to retry."
                        )))
                    )
                ],
                is_error=recovered is None or recovered_is_error,
                timestamp=int(time.time() * 1000),
            )
        )
    return len(pending)


def recover_interrupted_task(manager: SessionManager) -> bool:
    """Record an interrupted task once, with exclusive session ownership."""
    task = manager.current_task()
    if manager.header.version < 2 or task is None or task[1] != "running":
        return False
    # A background start receipt already satisfies its tool call. Recover the
    # separate notification only after ordinary tool pairs have been repaired.
    missing: dict[str, tuple[int, str]] = {}
    for entry in manager.get_branch():
        if not isinstance(entry, SessionMessageEntry):
            continue
        if entry.task_start:
            missing.clear()
        message = entry.message
        if isinstance(message, NotificationMessage):
            missing.pop(message.source_id, None)
        elif (isinstance(message, ToolResultMessage) and message.tool_name == DelegateTool.name
              and not message.is_error and message.content and isinstance(message.content[0], TextContent)):
            try:
                receipt = json.loads(message.content[0].text)
            except ValueError:
                continue
            if (isinstance(receipt, dict) and receipt.get("status") == "running"
                    and isinstance(receipt.get("source_id"), str) and isinstance(receipt.get("agent_id"), int)):
                missing[receipt["source_id"]] = (receipt["agent_id"], message.tool_call_id)
    for source_id, (number, call_id) in missing.items():
        result = None
        try:
            if child_session_path(manager, call_id).stem == source_id:
                result = completed_child_result(manager, call_id)
        except (OSError, ValueError, SessionConflictError):
            pass
        manager.append_message(child_notification(
            source_id, number, "completed" if result else "interrupted",
            result or "中断前未确认完成，文件可能已修改。请先检查磁盘和已有记录，未自动重新派发。",
        ))
    manager.append_runtime("task_end", reason="interrupted")
    return True
