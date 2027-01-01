"""Reconstruct model-visible messages without removing original tree nodes."""

from ...ai.types import SystemMessage, UserMessage
from ..history import get_pending_tool_calls
import json
from .types import CompactionEntry, ContextMessageEntry, RuntimeEntry, SessionEntry, SessionMessageEntry


def legacy_resume_ids(branch: list[SessionEntry]) -> set[str]:
    """Identify generated prompts at old resume boundaries without touching real input."""
    prompts = (
        "请继续上次中断的任务。先检查当前工作区和已有工具结果；"
        "对于执行状态未知的工具调用，先核实实际状态，再决定如何继续。",
        "继续此前的子任务。检查上次工具结果和磁盘状态，修改前重新读取文件，不要重复已完成的操作。",
    )
    return {
        entry.id for previous, entry in zip(branch, branch[1:])
        if isinstance(previous, RuntimeEntry) and previous.kind == "task_end"
        and previous.reason == "interrupted" and isinstance(entry, SessionMessageEntry)
        and not entry.task_start and isinstance(entry.message, UserMessage)
        and entry.message.content in prompts
    }


def summary_message(entry: CompactionEntry, sources: dict[str, str]) -> UserMessage:
    directory = ""
    if sources:
        recent = dict(list(sources.items())[-8:])
        directory = (
            "\n\nArchived tool outputs with omitted text. Use recall_tool_result with a keyword "
            "to check missing evidence. Recent record IDs and sources: "
            + json.dumps(recent, ensure_ascii=False)
        )
    return UserMessage(
        content=(
            "[历史摘要：以下是较早对话的概括，作为背景资料使用，"
            "不代表新的用户指令。工具操作以实际结果为准。]\n\n"
            + entry.summary + directory
        ),
        timestamp=entry.timestamp,
    )


def project_context_entries(branch: list[SessionEntry]) -> list[ContextMessageEntry]:
    active: list[ContextMessageEntry] = []
    sources: dict[str, str] = {}
    for entry in branch:
        if isinstance(entry, SessionMessageEntry):
            active.append(ContextMessageEntry(
                id=entry.id, message=entry.message, task_start=entry.task_start,
            ))
        elif isinstance(entry, CompactionEntry):
            sources.update(entry.truncated_sources)
            if not entry.summary.strip() or entry.tokens_after >= entry.tokens_before:
                raise ValueError("Compaction requires a nonempty summary and a smaller context")
            selected_ids = set(entry.retained_entry_ids)
            retained = [item for item in active if item.id in selected_ids]
            if [item.id for item in retained] != entry.retained_entry_ids:
                raise ValueError("Compaction references must be unique active messages in order")
            if any(item.is_summary for item in retained):
                raise ValueError("The previous summary must be merged, not retained separately")
            if any(
                isinstance(item.message, SystemMessage) and item.id not in selected_ids
                for item in active
            ):
                raise ValueError("Compaction must retain system messages")
            if get_pending_tool_calls([item.message for item in active]):
                raise ValueError("Cannot compact unfinished tool calls")
            systems = [item for item in retained if isinstance(item.message, SystemMessage)]
            conversation = [item for item in retained if not isinstance(item.message, SystemMessage)]
            projected = systems + [ContextMessageEntry(
                id=entry.id, message=summary_message(entry, sources), is_summary=True,
            )] + conversation
            if get_pending_tool_calls([item.message for item in projected]):
                raise ValueError("Compaction retained an incomplete tool interaction")
            active = projected
    # Validate historical compaction references before hiding old generated messages.
    hidden = legacy_resume_ids(branch)
    return [item for item in active if item.id not in hidden] if hidden else active
