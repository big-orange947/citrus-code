"""Coding policy for automatic compaction and its pending durable checkpoint."""
import time
from collections.abc import Callable
from contextlib import suppress
from typing import Optional
from uuid import uuid4

from ...agent.cancellation import AbortSignal
from ...agent.context import PreparedContext
from ...agent.events import ContextCompactedEvent
from ...ai.provider import Provider
from ...ai.types import (
    AssistantMessage, ModelContext, ModelOptions, ModelSpec, SystemMessage,
    ToolCall, ToolResultMessage, UserMessage,
)
from ..ask_user import AskUserTool
from ..history import get_pending_tool_calls
from ..progress import parse_progress
from ..session import CompactionEntry, ContextMessageEntry, SessionManager
from ..session.projection import project_context_entries
from .summarize import RecoverableSummaryError, SummaryProgress, generate_summary, truncated_tool_result
from .tokens import (
    COMPACTION_THRESHOLD, KEEP_RECENT_ROUNDS, KEEP_RECENT_TOKENS,
    estimate_message, estimate_request, replace_system_messages,
)


class CompactionController:
    def __init__(self, provider: Provider, model: ModelSpec, manager: SessionManager,
                 options: Optional[ModelOptions] = None) -> None:
        self._provider = provider
        self._model = model
        self._manager = manager
        self._threshold = int(model.context_window * 0.6) if model.context_window is not None else COMPACTION_THRESHOLD
        self._recent_budget = min(KEEP_RECENT_TOKENS, max(1, self._threshold // 6))
        self._pending: Optional[CompactionEntry] = None
        self.last_estimate: Optional[int] = None
        self.on_progress: Optional[Callable[[SummaryProgress], None]] = None
        self._checkpoint = manager.file_path.with_suffix(".compaction.json") if manager.file_path else None
        window = model.context_window or 1_000_000
        output = (options.max_output_tokens if options else None) or model.max_output_tokens
        # Keep the full requested output allowance and a margin for estimation error.
        self._safe_limit = int(window * 0.95) - (output or int(window * 0.4))
        self._retry_at = 0
        self._skip_remaining = 0

    async def prepare(self, context: ModelContext, signal: AbortSignal) -> Optional[PreparedContext]:
        self._pending = None
        branch = self._manager.get_branch()
        entries = project_context_entries(branch)
        ordinary = [item.message for item in entries if not isinstance(item.message, SystemMessage)]
        request_ordinary = [m for m in context.messages if not isinstance(m, SystemMessage)]
        # Custom hooks may change system instructions and tools, but compaction must
        # not silently persist arbitrary rewrites of conversation messages.
        if ordinary != request_ordinary:
            raise ValueError("Automatic compaction requires hooks to preserve conversation messages")
        latest = next(
            (entry for entry in reversed(branch) if isinstance(entry, CompactionEntry)), None,
        )
        tokens_before = self._estimate(context, entries, latest)
        self.last_estimate = tokens_before
        if tokens_before < self._threshold:
            self._skip_remaining = 0
            return None
        if get_pending_tool_calls(ordinary):
            raise ValueError("Compaction requires all tool results to be present")
        if self._skip_remaining and tokens_before < min(self._retry_at, self._safe_limit):
            self._skip_remaining -= 1
            return None
        self._skip_remaining = 0

        retained_ids = select_retained_entries(entries, recent_budget=self._recent_budget)
        retained_set = set(retained_ids)
        removed = [item.message for item in entries if item.id not in retained_set]
        if not any(
            item.id not in retained_set and not item.is_summary
            and not isinstance(item.message, SystemMessage)
            for item in entries
        ):
            raise RuntimeError("Context exceeds 60%, but no older complete interaction can be compacted")

        retained_messages = [item.message for item in entries if item.id in retained_set]
        if estimate_request(replace_system_messages(retained_messages, context)) >= self._threshold:
            raise RuntimeError(
                "Current task requirements and recent interactions alone exceed 60% of the context; "
                "reduce the task input or oversized tool results"
            )

        parent_id = self._manager.leaf_id
        try:
            summary = await generate_summary(self._provider, self._model, removed, signal,
                                             checkpoint=self._checkpoint, progress=self.on_progress)
        except RecoverableSummaryError as exc:
            signal.raise_if_aborted()
            if self._manager.leaf_id != parent_id:
                raise RuntimeError("Session changed during summary generation") from exc
            if tokens_before >= self._safe_limit:
                raise RuntimeError(f"{exc}，剩余窗口不足以安全发送原上下文。已保留原会话。") from exc
            self._retry_at = tokens_before + max(1, self._threshold // 12)
            self._skip_remaining = 8
            if self.on_progress:
                self.on_progress(SummaryProgress(0, 0, deferred=str(exc)))
            return None
        signal.raise_if_aborted()
        if self._manager.leaf_id != parent_id:
            raise RuntimeError("Session changed during summary generation")
        entry = CompactionEntry(
            id=uuid4().hex, parent_id=parent_id, timestamp=int(time.time() * 1000),
            summary=summary, retained_entry_ids=retained_ids,
            truncated_sources=collect_sources(entries, retained_set),
            tokens_before=tokens_before, tokens_after=0,
        )
        projected = project_context_entries(branch + [entry])
        messages = [item.message for item in projected]
        request = replace_system_messages(messages, context)
        tokens_after = estimate_request(request)
        if tokens_after >= min(tokens_before, self._threshold):
            self._discard_checkpoint()
            raise RuntimeError("Summary did not reduce context below the compaction threshold")
        entry.tokens_after = tokens_after
        self._pending = entry
        # A draft may exist, but only the event commits the conversation change.
        # CodingSession commits only when it receives ContextCompactedEvent.
        return PreparedContext(messages, request, tokens_before, tokens_after)

    def commit(self, event: ContextCompactedEvent) -> str:
        entry = self._pending
        if entry is None:
            raise RuntimeError("No prepared compaction checkpoint")
        projected = project_context_entries(self._manager.get_branch() + [entry])
        if event.messages != [item.message for item in projected]:
            raise RuntimeError("Compaction event does not match its checkpoint")
        result = self._manager.append_compaction(entry)
        self._discard_checkpoint()
        self._pending = None
        self.last_estimate = event.tokens_after
        return result

    def _discard_checkpoint(self) -> None:
        if self._checkpoint is not None:
            with suppress(OSError):
                self._checkpoint.unlink(missing_ok=True)

    def _estimate(
        self, context: ModelContext, entries: list[ContextMessageEntry],
        latest: Optional[CompactionEntry],
    ) -> int:
        stale_ids = set(latest.retained_entry_ids) if latest is not None else set()
        for index in range(len(entries) - 1, -1, -1):
            item = entries[index]
            message = item.message
            if not isinstance(message, AssistantMessage) or item.id in stale_ids:
                continue
            if (
                message.provider != self._model.provider or message.model != self._model.id
                or message.stop_reason in ("error", "aborted", "pending") or message.usage is None
            ):
                continue
            usage = message.usage
            baseline = max(usage.total_tokens, usage.input_tokens + usage.output_tokens)
            if baseline <= 0:
                continue
            trailing = sum(estimate_message(item.message) for item in entries[index + 1:])
            stored_system = sum(
                estimate_message(item.message) for item in entries if isinstance(item.message, SystemMessage)
            )
            current_system = sum(
                estimate_message(m) for m in context.messages if isinstance(m, SystemMessage)
            )
            # Usage already includes the tools and prompt. Allow for a larger
            # startup prompt after resume; never sum usage from multiple calls.
            return baseline + trailing + max(0, current_system - stored_system)
        return estimate_request(context)


def collect_sources(entries: list[ContextMessageEntry], retained: set[str]) -> dict[str, str]:
    paths = {}
    sources = {}
    for entry in entries:
        if entry.id in retained:
            continue
        message = entry.message
        if isinstance(message, AssistantMessage):
            for block in message.content:
                if isinstance(block, ToolCall):
                    paths[block.id] = block.arguments.get("path")
        elif isinstance(message, ToolResultMessage) and truncated_tool_result(message):
            path = paths.get(message.tool_call_id)
            label = f"{message.tool_name} {path}" if isinstance(path, str) else message.tool_name
            sources[entry.id] = label[:180]
    return sources


def select_retained_entries(entries: list[ContextMessageEntry], *, recent_budget: int = KEEP_RECENT_TOKENS) -> list[str]:
    """Keep a recent suffix of whole model rounds and pin current task users."""
    assistant_indices = [
        index for index, item in enumerate(entries) if isinstance(item.message, AssistantMessage)
    ]
    start = len(entries)
    recent_tokens = 0
    for index in reversed(assistant_indices[-KEEP_RECENT_ROUNDS:]):
        end = index + 1
        while end < len(entries) and isinstance(entries[end].message, ToolResultMessage):
            end += 1
        size = sum(estimate_message(item.message) for item in entries[index:end])
        if start != len(entries) and recent_tokens + size > recent_budget:
            break
        start = index
        recent_tokens += size

    task_start = next(
        (index for index in range(len(entries) - 1, -1, -1) if entries[index].task_start),
        None,
    )
    if task_start is None:
        # Old files did not record task boundaries; the latest real user is the fallback.
        task_start = next((
            index for index in range(len(entries) - 1, -1, -1)
            if isinstance(entries[index].message, UserMessage) and not entries[index].is_summary
        ), len(entries))
    pinned_indices: set[int] = set()
    found_progress = False
    for index in range(len(entries) - 1, task_start - 1, -1):
        message = entries[index].message
        if not isinstance(message, ToolResultMessage):
            continue
        # A user's answers are task requirements even though the API carries
        # them in a tool result. Keep each complete exchange and the latest plan.
        if message.tool_name != AskUserTool.name or message.is_error:
            if found_progress or parse_progress(message) is None:
                continue
            found_progress = True
        assistant_index = index - 1
        while assistant_index >= task_start and isinstance(entries[assistant_index].message, ToolResultMessage):
            assistant_index -= 1
        if assistant_index >= task_start and isinstance(entries[assistant_index].message, AssistantMessage):
            end = assistant_index + 1
            while end < len(entries) and isinstance(entries[end].message, ToolResultMessage):
                end += 1
            pinned_indices.update(range(assistant_index, end))
    return [
        item.id for index, item in enumerate(entries)
        if not item.is_summary and (
            isinstance(item.message, SystemMessage) or index >= start
            or index in pinned_indices
            or (index >= task_start and isinstance(item.message, UserMessage))
        )
    ]
