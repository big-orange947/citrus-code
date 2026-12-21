"""Rich transcript rendering; the terminal owns interactive cursor movement."""
from typing import Optional

import asyncio
import json
import time
from collections.abc import Awaitable, Callable
from io import StringIO
from pathlib import Path

from rich.console import Console as RichConsole, ConsoleDimensions, Group
from rich.live import Live
from rich.markdown import Markdown
from rich.padding import Padding
from rich.panel import Panel
from rich.syntax import Syntax
from rich.table import Table
from rich.text import Text
from prompt_toolkit.formatted_text import FormattedText

from ..agent.events import (
    AgentEndEvent, AgentEvent, AssistantMessageCommittedEvent, BackgroundWaitEvent,
    ContextCompactedEvent, MessageAcceptedEvent, ModelEvent,
    ToolExecutionEndEvent, ToolExecutionStartEvent, TurnStartEvent,
)
from ..ai.events import DoneEvent, ErrorEvent, RetryEvent, StartEvent, ReasoningDeltaEvent, TextDeltaEvent, TextStartEvent, ToolCallStartEvent
from ..ai.types import AssistantMessage, Message, ModelSpec, NotificationMessage, TextContent, ToolCall, ToolResultMessage, UserMessage
from ..coding.coding_session import CodingSession
from ..coding.agent_control import AgentControlTool
from ..coding.progress import ProgressTool, ProgressUpdate, parse_progress
from ..coding.subagent import DelegateTool, ExploreBatchTool, ExploreTool, child_session_path, split_child_result
from ..coding.subagent_manager import ChildTask
from ..coding.session import CompactionEntry, SessionConflictError, SessionManager, SessionMessageEntry
from ..coding.session.types import RuntimeEntry
from .theme import BORDER, RICH_THEME, clean_text, format_context_window
from .welcome import build_welcome
from .citrus import FRUITS, MARKER, child_fragments, child_line


def message_text(message: Message) -> str:
    if isinstance(message.content, str):
        return clean_text(message.content)
    return clean_text("\n".join(block.text for block in message.content if isinstance(block, TextContent)))


def markdown(text: str) -> Markdown:
    return Markdown(clean_text(text), code_theme="monokai", hyperlinks=False)


class TranscriptRichConsole(RichConsole):
    width_provider: Optional[Callable[[], int]] = None

    @property
    def size(self) -> ConsoleDimensions:
        size = super().size
        if self.width_provider is not None:
            return ConsoleDimensions(max(1, self.width_provider()), size.height)
        return size


class Console:
    def __init__(self, verbose: bool = False, *, max_output_tokens: Optional[int] = None) -> None:
        self.verbose = verbose
        self.max_output_tokens = max_output_tokens
        self.rich = TranscriptRichConsole(theme=RICH_THEME, markup=False, highlight=False, emoji=False)
        self.model_name = ""
        self.model_display_name = ""
        self.provider_name = ""
        self.context_window = 1_000_000
        self.supports_images = False
        self.phase = "就绪"
        self._response = ""
        self._thinking = ""
        self._preview_listener: Optional[Callable[[], None]] = None
        self._output_flush: Optional[Callable[[], Awaitable[None]]] = None
        self._child_flushes: list[asyncio.Future[None]] = []
        self._live: Optional[Live] = None
        self._started = 0.0
        self._busy = False
        self._tool_started: dict[str, float] = {}
        self._input_tokens = 0
        self._output_tokens = 0
        self._last_cache_hit_rate: Optional[float] = None
        self._welcome_context: Optional[tuple[Path, str, bool]] = None
        self._welcome_visible = False
        self._welcome_hint = ""
        self._progress: Optional[ProgressUpdate] = None
        self._subagent_calls: set[str] = set()
        self._subagents: dict[str, tuple[int, float]] = {}
        self._subagent_counter = 0
        self._workers: dict[int, ChildTask] = {}

    @property
    def progress(self) -> Optional[ProgressUpdate]:
        return self._progress

    def set_progress(self, progress: Optional[ProgressUpdate]) -> None:
        self._progress = progress
        self._refresh()

    @property
    def response(self) -> str:
        return self._response

    @property
    def thinking(self) -> str:
        return self._thinking

    @property
    def cache_hit_rate(self) -> Optional[float]:
        return self._last_cache_hit_rate

    def set_model(self, model: ModelSpec, max_output_tokens: Optional[int]) -> None:
        self.model_name = model.id
        self.model_display_name = model.name or model.id
        self._last_cache_hit_rate = None
        self.provider_name = model.provider
        self.context_window = model.context_window or 1_000_000
        self.supports_images = model.supports_images
        self.max_output_tokens = max_output_tokens
        self._refresh()

    @property
    def is_busy(self) -> bool:
        return self._busy

    @property
    def shows_welcome(self) -> bool:
        return self._welcome_visible

    def dismiss_welcome(self) -> None:
        self._welcome_visible = False
        self._refresh()

    def welcome_ansi(self, width: int, *, compact: bool = False) -> str:
        if self._welcome_context is None:
            return ""
        cwd, model_id, resumed = self._welcome_context
        buffer = StringIO()
        renderer = RichConsole(
            file=buffer, width=width, force_terminal=True, legacy_windows=False,
            color_system="truecolor", theme=RICH_THEME, markup=False,
            highlight=False, emoji=False,
        )
        if compact:
            renderer.print(Text(
                f"Citrus Code · {clean_text(model_id)} · {format_context_window(self.context_window)}",
                style="accent", no_wrap=True, overflow="ellipsis",
            ))
            if self._welcome_hint:
                renderer.print(Text(self._welcome_hint, style="accent", no_wrap=True, overflow="ellipsis"))
        else:
            renderer.print(build_welcome(cwd, model_id, resumed=resumed, width=width, context_window=self.context_window,
                                         resume_hint=self._welcome_hint))
        return buffer.getvalue().rstrip("\n")

    @property
    def activity(self) -> str:
        if not self._busy:
            return self.phase
        elapsed = max(0.0, time.monotonic() - self._started)
        frame = ("|", "/", "-", "\\")[int(elapsed / 0.12) % 4]
        return f"{frame} {self.phase} · {elapsed:.1f}s"

    @property
    def subagent_status(self) -> str:
        return "".join(text for _, text in self.subagent_fragments())

    def subagent_fragments(self) -> FormattedText:
        now = time.monotonic()
        parts = FormattedText()
        for number, started in tuple(self._subagents.values()):
            parts.append(("class:status", ("\n" if parts else "") + f"  子智能体 {number} · 运行中 · {now - started:.1f}s"))
        for record in tuple(self._workers.values()):
            parts.append(("", "\n  " if parts else "  "))
            parts.extend(child_fragments(record, now=now))
        return parts

    def child_changed(self, record: ChildTask) -> None:
        if record.status == "running":
            self._workers[record.number] = record
        else:
            self._workers.pop(record.number, None)
            self.rich.print(Padding(child_line(record), (0, 1)))
            # The parent may be awaiting a slow stream or other children.
            if self._output_flush is not None:
                self._child_flushes.append(asyncio.ensure_future(self._output_flush()))
        self._refresh()

    def child_details(self, record: ChildTask) -> None:
        mode = "开发" if record.kind == "general" else "调研"
        if record.worktree:
            mode = "隔离开发"
        lines = [record.description, mode + (" · 后台" if record.background else " · 前台")]
        phases = {"starting": "启动中", "requesting": "请求模型", "thinking": "思考中",
                  "generating": "生成中", "retrying": "等待重试", "preparing_tool": "准备调用工具",
                  "tool_execution": "执行工具", "finishing": "收尾中", "cancelling": "取消中"}
        if record.status == "running":
            lines.append("当前阶段  " + phases.get(record.phase, record.phase) + "  " + "、".join(record.active_tools.values()))
        lines.append(f"模型轮次  {record.turns}  ·  工具调用  {record.tool_calls}")
        if record.sent:
            label = "排队中" if record.accepts_messages else "未送达"
            lines.append(f"补充消息  已送达 {record.delivered}/{record.sent}  ·  {label} {record.sent - record.delivered}")
        if record.progress:
            steps = record.progress.steps
            current = next((s.description for s in steps if s.status == "in_progress"), "")
            lines.append(f"任务进度  {sum(s.status == 'completed' for s in steps)}/{len(steps)}  {current}")
            lines.extend(f"受阻步骤  {s.description}" for s in steps if s.status == "blocked")
        if record.worktree and record.worktree.base:
            lines.append(f"Git 基线  {record.worktree.base[:12]}")
            if record.worktree.digest:
                lines.append(f"查看补丁  /agents diff {record.number}")
                if record.worktree.applied:
                    lines.append("已应用到主目录")
                elif record.status == "completed":
                    lines.append(f"应用补丁  /agents apply {record.number}")
        if record.write_paths:
            lines.append("负责范围  " + "、".join(record.write_paths))
        if record.changed_files:
            lines.append(("隔离文件  " if record.worktree else "已写入  ") + "、".join(record.changed_files))
        if record.usage is not None:
            usage = record.usage
            lines.append(f"已报告用量 {usage.total_tokens:,} tokens  ·  输入 {usage.input_tokens:,} / 输出 {usage.output_tokens:,}")
        if record.tools:
            lines.extend(["最近工具调用", *record.tools])
        if record.result:
            lines.append(split_child_result(record.result)[0])
        elif record.accepts_messages:
            lines.append(f"/agents send {record.number} 消息  补充要求    /agents cancel {record.number}  取消")
        lines.append(f"子会话  {record.path}")
        body = Group(FRUITS[record.slot].portrait(), Text(clean_text("\n".join(lines))))
        self.rich.print(Panel(body, title=child_line(record),
                              title_align="left", border_style=BORDER))

    def child_diff(self, data: bytes, path: Path) -> None:
        limit = 50 * 1024
        text = clean_text(data[:limit].decode("utf-8", errors="replace"))
        self.rich.print(Syntax(text, "diff", theme="monokai", word_wrap=True, background_color="default"))
        if len(data) > limit:
            self.note(f"仅预览前 50 KiB，完整补丁保存在 {path}")

    def end_turn(self) -> None:
        self._busy = False
        self._thinking = ""
        self._subagent_calls.clear()
        self._subagents.clear()
        self._workers.clear()
        self.phase = "就绪"
        self._refresh()

    def set_preview_listener(self, listener: Optional[Callable[[], None]]) -> None:
        self._preview_listener = listener

    def set_output_flush(self, callback: Optional[Callable[[], Awaitable[None]]]) -> None:
        self._output_flush = callback

    async def flush_output(self) -> None:
        if self._child_flushes:
            pending, self._child_flushes = self._child_flushes, []
            await asyncio.gather(*pending)
        if self._output_flush is not None:
            await self._output_flush()

    def _live_content(self) -> Group:
        activity = Text("  " + self.activity, style="accent")
        if self._workers:
            now = time.monotonic()
            children = Text("\n").join([child_line(r, now=now) for r in tuple(self._workers.values())])
        else:
            children = Text(self.subagent_status, style="muted")
        if children.plain:
            return Group(markdown(self._response), activity, children) if self._response else Group(activity, children)
        if self._response:
            return Group(Text("Citrus Code", style="accent"), markdown(self._response), activity)
        return Group(activity)

    def _refresh(self) -> None:
        if self._preview_listener is not None:
            self._preview_listener()
        elif (self._busy or self._response) and self.rich.is_terminal and not self.rich.is_dumb_terminal:
            if self._live is None:
                self._live = Live(
                    get_renderable=self._live_content,
                    console=self.rich, transient=True, refresh_per_second=8,
                    redirect_stdout=False, redirect_stderr=False,
                )
                self._live.start(refresh=True)
        elif self._live is not None:
            self._live.stop()
            self._live = None

    def finish_response(self, text: Optional[str] = None) -> None:
        content = self._response if text is None else text
        self._response = ""
        if self._live is not None:
            self._live.stop()
            self._live = None
        if content.strip():
            self.rich.print(Padding(Group(
                Text("Citrus Code", style="accent"), markdown(content),
            ), (1, 1, 0, 1)))
        self._refresh()

    def preview_ansi(self, width: int) -> str:
        """Format a frame only; no cursor control or direct terminal output."""
        buffer = StringIO()
        renderer = RichConsole(
            file=buffer, width=max(10, width), force_terminal=True,
            color_system="truecolor", theme=RICH_THEME, markup=False,
            highlight=False, emoji=False,
        )
        if self._thinking:
            renderer.print(Text(clean_text(self._thinking), style="muted"))
        else:
            renderer.print(markdown(self._response))
        return buffer.getvalue()

    def welcome(
        self, cwd: Path, model: ModelSpec, *, fake: bool, resumed: bool, interactive: bool,
        resume_hint: str = "",
    ) -> None:
        self._welcome_hint = resume_hint
        self.model_name = model.id
        self.model_display_name = model.name or model.id
        self.supports_images = model.supports_images
        self.provider_name = model.provider
        self.context_window = model.context_window or 1_000_000
        if interactive:
            # The prompt owns this panel so resize can repaint it, rather than
            # leaving a permanently printed border for the terminal to reflow.
            self._welcome_context = (cwd, model.id, resumed)
            self._welcome_visible = True
        else:
            self.rich.print(Text.assemble(
                ("Citrus Code", "accent"), f"  {model.id} · {format_context_window(self.context_window)}  ", (str(cwd), "muted"),
            ))
        if fake:
            self.note("[离线模式] 只输出预设文字，不执行编程任务。")

    def begin_turn(self, text: str) -> None:
        self.dismiss_welcome()
        self.finish_response()
        self._started = time.monotonic()
        self._busy = True
        self._input_tokens = self._output_tokens = 0
        self._subagent_counter = 0
        self.phase = "思考中"
        self.rich.print(Panel(
            Text(clean_text(text)), title=Text("你", style="info"),
            title_align="left", border_style=BORDER, padding=(0, 1),
        ))
        self._refresh()

    def note(self, text: str) -> None:
        style = "error" if any(word in text for word in ("失败", "错误")) else "muted"
        self.rich.print(Padding(Text(clean_text(text), style=style), (0, 1)))

    def event(self, event: AgentEvent) -> None:
        if isinstance(event, TurnStartEvent):
            self.phase = "思考中"
        elif isinstance(event, ModelEvent):
            model_event = event.event
            if isinstance(model_event, StartEvent):
                self.phase = "生成中"
                self._response = ""
                self._thinking = ""
            elif isinstance(model_event, ReasoningDeltaEvent):
                self.phase = "思考中"
                self._thinking = (self._thinking + clean_text(model_event.delta))[-8000:]
            elif isinstance(model_event, TextStartEvent):
                self._thinking = ""
                self.phase = "生成中"
                if self._response:
                    self._response += "\n\n"
            elif isinstance(model_event, TextDeltaEvent):
                self._response += clean_text(model_event.delta)
            elif isinstance(model_event, ToolCallStartEvent):
                self._thinking = ""
                self.phase = "准备工具调用"
            elif isinstance(model_event, RetryEvent):
                # The failed attempt is never committed. Discard its preview
                # instead of printing text that will be regenerated.
                self._response = ""
                self._thinking = ""
                self.phase = f"等待重试 {model_event.attempt}/{model_event.max_retries}"
                self.rich.print(Text(
                    f"  模型请求暂时失败，{model_event.delay_seconds:g}s 后自动重试 "
                    f"({model_event.attempt}/{model_event.max_retries})",
                    style="accent",
                ))
            elif isinstance(model_event, DoneEvent):
                self._thinking = ""
                self.finish_response("" if event.provisional else message_text(model_event.message))
            elif isinstance(model_event, ErrorEvent):
                self._thinking = ""
                self.finish_response(message_text(model_event.error) or self._response)
        elif isinstance(event, AssistantMessageCommittedEvent):
            usage = event.message.usage
            self._last_cache_hit_rate = None
            if usage is not None:
                self._input_tokens += usage.input_tokens
                self._output_tokens += usage.output_tokens
                if usage.input_tokens > 0 and usage.cache_read_tokens is not None and usage.cache_read_tokens <= usage.input_tokens:
                    self._last_cache_hit_rate = usage.cache_read_tokens / usage.input_tokens
        elif isinstance(event, BackgroundWaitEvent):
            self.phase = "等待伙伴汇总"
        elif isinstance(event, MessageAcceptedEvent) and event.source == "background":
            if self.verbose:
                self.note(message_text(event.message))
        elif isinstance(event, MessageAcceptedEvent):
            label = "引导消息已接纳" if event.source == "steering" else "后续任务已接纳"
            self.rich.print(Panel(Text(message_text(event.message)), title=label, border_style="info"))
        elif isinstance(event, ToolExecutionStartEvent):
            self.phase = "子智能体调查" if event.call.name in (ExploreTool.name, ExploreBatchTool.name) else f"执行 {event.call.name}"
            if event.call.name == AgentControlTool.name:
                self.phase = self._call_summary(event.call)
            if event.call.name in (ExploreTool.name, ExploreBatchTool.name):
                self._subagent_calls.add(event.call.id)
            self._tool_started[event.call.id] = time.monotonic()
            if event.call.name not in (ProgressTool.name, DelegateTool.name, AgentControlTool.name, ExploreTool.name, ExploreBatchTool.name):
                name = "子智能体" if event.call.name in (ExploreTool.name, ExploreBatchTool.name) else event.call.name
                line = Text(f"  {name}  ", style="info")
                line.append(self._call_summary(event.call), style="muted")
                self.rich.print(line)
        elif isinstance(event, ToolExecutionEndEvent):
            if event.call.name in (ExploreTool.name, ExploreBatchTool.name):
                self._subagent_calls.discard(event.call.id)
                for child_id in list(self._subagents):
                    if child_id == event.call.id or child_id.startswith(event.call.id + "::"):
                        self._finish_subagent(child_id, event.result.message.is_error)
            progress = parse_progress(event.result.message)
            if progress is not None:
                self._tool_started.pop(event.call.id, None)
                self.set_progress(progress)
                self.show_progress(progress)
            else:
                self._tool_result(event)
            self.phase = "子智能体运行中" if self._subagent_calls else "思考中"
        elif isinstance(event, ContextCompactedEvent):
            self.note(f"上下文已压缩  {event.tokens_before:,} → {event.tokens_after:,} tokens；继续当前任务。")
        elif isinstance(event, AgentEndEvent):
            self.end_turn()
            self.finish_response()
            elapsed = time.monotonic() - self._started if self._started else 0
            label = {"stop": "完成", "aborted": "已取消", "length": "回复被截断",
                     "max_turns": "达到轮数上限", "error": "运行错误"}[event.reason]
            style = "success" if event.reason == "stop" else ("accent" if event.reason == "length" else "error")
            line = Text(f"  {label} · {elapsed:.1f}s", style=style)
            if self._input_tokens or self._output_tokens:
                line.append(f" · 输入 {self._input_tokens:,} / 输出 {self._output_tokens:,} tokens", style="muted")
            self.rich.print(line)
            self.rich.print()
            if event.error_message:
                self.note(event.error_message)
            elif event.reason == "error":
                self.note("运行失败，但未收到具体错误详情。请检查模型连接；已经完成的工具结果仍保留在会话中。")
            elif event.reason == "length":
                self.note("模型达到本次生成长度限制。可提高 --max-output-tokens，或将较大文件分批写入。")
            self.phase = "就绪"
        self._refresh()

    def _call_summary(self, call: ToolCall) -> str:
        if call.name == AgentControlTool.name:
            action = str(call.arguments.get("action"))
            label = {"list": "查看子任务列表", "status": "查看子任务", "send": "补充要求",
                     "cancel": "取消子任务", "wait": "等待子任务"}.get(action, "管理子任务")
            ids = call.arguments.get("agent_ids") if action == "wait" else [call.arguments.get("agent_id")]
            if isinstance(ids, list):
                label += "".join(f" #{n:02d}" for n in ids[:5] if isinstance(n, int))
            return label
        if call.name == DelegateTool.name:
            return clean_text(" ".join(str(call.arguments.get("description") or call.arguments.get("prompt", "")).split())[:80])
        if call.name == ExploreBatchTool.name and isinstance(call.arguments.get("tasks"), list):
            return f"{len(call.arguments['tasks'])} 项并行调查"
        parts: list[str] = []
        for key in ("path", "command", "pattern", "task"):
            value = call.arguments.get(key)
            if isinstance(value, str) and value:
                parts.append(value)
        return " ".join(clean_text(" · ".join(parts)).split())[:160]

    def _child_tool_line(self, call: ToolCall, failed: bool, child_index: Optional[str] = None) -> None:
        if call.name == ProgressTool.name:
            return
        label = {"read": "读取", "grep": "搜索", "find": "查找", "ls": "列目录"}.get(call.name, call.name)
        line = Text("  └─ ", style="muted")
        if child_index is not None:
            line.append(f"{child_index} ", style="muted")
        line.append("× " if failed else "✓ ", style="error" if failed else "success")
        line.append(label, style="info")
        summary = self._call_summary(call)
        if summary:
            line.append("  " + summary, style="muted")
        self.rich.print(line)

    def _finish_subagent(self, child_id: str, failed: bool) -> None:
        child = self._subagents.pop(child_id, None)
        if child is not None:
            number, started = child
            label = "未完成" if failed else "完成"
            self.rich.print(Text(f"  子智能体 {number} · {label} · {time.monotonic() - started:.1f}s",
                                 style="error" if failed else "muted"))

    async def subagent_event(self, parent_call_id: str, event: AgentEvent) -> None:
        """Show one live timer per child without printing its internal tools."""
        if not any(parent_call_id == call_id or parent_call_id.startswith(call_id + "::")
                   for call_id in self._subagent_calls):
            return
        if isinstance(event, TurnStartEvent) and parent_call_id not in self._subagents:
            self._subagent_counter += 1
            self._subagents[parent_call_id] = (self._subagent_counter, time.monotonic())
        elif isinstance(event, AgentEndEvent):
            self._finish_subagent(parent_call_id, event.reason != "stop")
        self.phase = "子智能体运行中"
        self._refresh()
        if isinstance(event, AgentEndEvent):
            await self.flush_output()

    def _subagent_result(self, message: ToolResultMessage, elapsed: Optional[float] = None) -> bool:
        if message.tool_name in (DelegateTool.name, AgentControlTool.name):
            if message.is_error:
                return False
            if self.verbose:
                self.note(message_text(message))
            return True
        if message.tool_name not in (ExploreTool.name, ExploreBatchTool.name):
            return False
        if message.is_error and (message.tool_name != ExploreBatchTool.name or not message_text(message).startswith("子任务状态：")):
            return False
        if not self.verbose:
            return True
        summary, path = split_child_result(message_text(message)) if message.tool_name == ExploreTool.name else (message_text(message), None)
        if message.tool_name == ExploreTool.name and path is None:
            return False
        if not self.verbose:
            lines = summary.splitlines()
            preview = "\n".join(lines[:12])
            if len(lines) > 12 or len(preview) > 2400:
                summary = preview[:2400] + "\n\n… 结果展示已折叠；完整结果保存在会话中。"
        body = Group(markdown(summary), Text(f"子会话：{path}", style="muted")) if self.verbose and path else markdown(summary)
        title = ("子智能体 · 部分未完成" if message.is_error else "子智能体 · 完成") + (f" · {elapsed:.1f}s" if elapsed is not None else "")
        self.rich.print(Padding(Panel(body, title=title, title_align="left", border_style="error" if message.is_error else BORDER, padding=(0, 1)), (0, 1)))
        return True

    def _restore_child_activity(self, session: CodingSession, call_id: str, index: Optional[int] = None) -> None:
        try:
            path = child_session_path(session.session_manager, call_id, index)
            if not path.is_file():
                return
            child = SessionManager.load(path)
        except (OSError, ValueError, SessionConflictError):
            return
        calls: dict[str, ToolCall] = {}
        for entry in child.get_branch():
            if not isinstance(entry, SessionMessageEntry):
                continue
            if isinstance(entry.message, AssistantMessage):
                calls.update({block.id: block for block in entry.message.content if isinstance(block, ToolCall)})
            elif isinstance(entry.message, ToolResultMessage):
                call = calls.pop(entry.message.tool_call_id, None)
                if call is not None:
                    self._child_tool_line(call, entry.message.is_error, str(index) if index is not None else None)

    def _tool_result(self, event: ToolExecutionEndEvent) -> None:
        call, message = event.call, event.result.message
        started = self._tool_started.pop(call.id, time.monotonic())
        elapsed = time.monotonic() - started
        if call.name == AgentControlTool.name and not message.is_error:
            self.note(self._call_summary(call) + f"  ·  {elapsed:.1f}s")
        if self._subagent_result(message, elapsed):
            return
        text = message_text(message)
        if not self.verbose and not message.is_error:
            lines = text.splitlines()
            preview = "\n".join(lines[:8])
            omitted = len(lines) > 8 or len(preview) > 1800
            text = preview[:1800]
            if omitted:
                text += "\n… 输出展示已折叠；使用 --verbose 启动可查看完整返回。"
        language = "text"
        if call.name == "edit":
            language = "diff"
        elif call.name == "read":
            path = call.arguments.get("path")
            if isinstance(path, str):
                language = {".py": "python", ".ts": "typescript", ".js": "javascript",
                            ".json": "json", ".toml": "toml", ".yaml": "yaml",
                            ".yml": "yaml", ".md": "markdown", ".java": "java"}.get(Path(path).suffix, "text")
        body = Syntax(text or "(无文字输出)", language, theme="monokai", word_wrap=True, background_color="default")
        status = "失败" if message.is_error else "完成"
        name = "子智能体" if call.name in (ExploreTool.name, ExploreBatchTool.name) else call.name
        self.rich.print(Padding(Panel(
            body, title=Text(f"{name} · {status} · {elapsed:.1f}s"),
            title_align="left", border_style="error" if message.is_error else BORDER,
            padding=(0, 1),
        ), (0, 1)))
        for block in message.content:
            if not isinstance(block, TextContent):
                self.note(f"图片附件  {block.mime_type}")

    def status(self, session: CodingSession) -> None:
        manager = session.session_manager
        estimate = session.compaction.last_estimate if session.compaction is not None else None
        table = Table.grid(padding=(0, 2))
        for label, value in (
            ("状态", self.phase), ("供应商", self.provider_name), ("模型", self.model_name),
            ("模型输入", "文字、图片" if self.supports_images else "文字"),
            ("单次输出上限", f"{self.max_output_tokens:,} tokens" if self.max_output_tokens is not None else "由调用方配置"),
            ("轮次", str(session.agent.state.turn)),
            ("排队消息", "有" if session.has_queued_messages() else "无"),
            ("上下文", f"约 {estimate:,} / {self.context_window:,} tokens（上次检查）" if estimate is not None else f"{self.context_window:,} tokens"),
            ("当前节点", manager.leaf_id or "无"), ("会话文件", str(manager.file_path)),
        ):
            table.add_row(Text(label, style="muted"), Text(clean_text(value)))
        self.rich.print(Panel(table, title="会话状态", border_style=BORDER, title_align="left"))
        progress = manager.current_progress()
        if progress is not None:
            self.show_progress(progress)

    def show_progress(self, progress: ProgressUpdate) -> None:
        symbols = {"pending": ("·", "muted"), "in_progress": ("›", "accent"),
                   "completed": ("✓", "success"), "blocked": ("!", "error")}
        lines = Text()
        for index, step in enumerate(progress.steps):
            if index:
                lines.append("\n")
            symbol, style = symbols[step.status]
            lines.append(f"{symbol} ", style=style)
            lines.append(clean_text(step.description))
        self.rich.print(Padding(Panel(lines, title="任务进度", title_align="left",
                                      border_style=BORDER, padding=(0, 1)), (0, 1)))

    def history(self, session: CodingSession, limit: Optional[int] = None) -> None:
        messages = [m for m in session.agent.state.messages if m.role in ("user", "assistant")]
        if limit is not None:
            messages = messages[-limit:]
        for message in messages:
            text = message_text(message)
            if not text:
                continue
            if message.role == "assistant":
                self.rich.print(Padding(Group(Text("Citrus Code", style="accent"), markdown(text[:6000])), (1, 1)))
            else:
                self.rich.print(Panel(Text(text[:6000]), title="你 / 历史背景", border_style=BORDER, title_align="left"))
            if len(text) > 6000:
                self.note("此消息展示已截断，完整内容保存在会话中。")

    def restore_last_turn(self, session: CodingSession) -> None:
        """Redraw persisted messages and tool results without replaying tools."""
        entries = session.session_manager.get_branch()
        starts = [index for index, entry in enumerate(entries)
                  if isinstance(entry, SessionMessageEntry) and entry.task_start]
        if not starts:
            starts = [index for index, entry in enumerate(entries)
                      if isinstance(entry, SessionMessageEntry) and isinstance(entry.message, UserMessage)]
        if not starts:
            return
        delegated: dict[str, ToolCall] = {}
        for entry in entries[starts[-1]:]:
            if not isinstance(entry, SessionMessageEntry):
                continue
            message = entry.message
            if isinstance(message, NotificationMessage):
                if self.verbose:
                    self.note(message_text(message))
            elif isinstance(message, UserMessage):
                self.rich.print(Panel(Text(message_text(message)), title="你", title_align="left",
                                      border_style=BORDER, padding=(0, 1)))
            elif isinstance(message, AssistantMessage):
                text = message_text(message)
                if text.strip():
                    self.rich.print(Padding(Group(Text("Citrus Code", style="accent"), markdown(text)), (1, 1, 0, 1)))
                for block in message.content:
                    if isinstance(block, ToolCall) and block.name != ProgressTool.name:
                        if block.name == DelegateTool.name:
                            delegated[block.id] = block
                            if self.verbose:
                                self._restore_child_activity(session, block.id)
                            continue
                        if block.name == AgentControlTool.name:
                            self.note(self._call_summary(block))
                            continue
                        name = "子智能体" if block.name in (ExploreTool.name, ExploreBatchTool.name) else block.name
                        line = Text(f"  {name}  ", style="info")
                        line.append(self._call_summary(block), style="muted")
                        self.rich.print(line)
                        if self.verbose and block.name == ExploreTool.name:
                            self._restore_child_activity(session, block.id)
                        elif self.verbose and block.name == ExploreBatchTool.name and isinstance(block.arguments.get("tasks"), list):
                            for index in range(1, min(len(block.arguments["tasks"]), 5) + 1):
                                self._restore_child_activity(session, block.id, index)
            elif isinstance(message, ToolResultMessage):
                if parse_progress(message) is not None:
                    continue
                call = delegated.pop(message.tool_call_id, None)
                if call is not None:
                    line = Text("柑橘伙伴", style="info")
                    try:
                        data = json.loads(message_text(message))
                    except ValueError:
                        data = None
                    if isinstance(data, dict):
                        slot, number = data.get("slot"), data.get("agent_id")
                        if isinstance(slot, int) and 0 <= slot < len(FRUITS) and isinstance(number, int):
                            line = Text(FRUITS[slot].badge(number), style=MARKER)
                    line.append("  " + self._call_summary(call), style="muted")
                    self.rich.print(Padding(line, (0, 1)))
                if self._subagent_result(message):
                    continue
                text = message_text(message)
                if not self.verbose and not message.is_error:
                    lines = text.splitlines()
                    preview = "\n".join(lines[:8])
                    text = preview[:1800]
                    if len(lines) > 8 or len(preview) > 1800:
                        text += "\n… 输出展示已折叠。"
                name = "子智能体" if message.tool_name in (ExploreTool.name, ExploreBatchTool.name) else message.tool_name
                self.rich.print(Padding(Panel(
                    Text(text or "(无文字输出)"), title=f"{name} · {'错误' if message.is_error else '完成'}",
                    title_align="left", border_style="error" if message.is_error else BORDER, padding=(0, 1),
                ), (0, 1)))
        progress = session.session_manager.current_progress()
        if progress is not None:
            self.show_progress(progress)

    def tree(self, session: CodingSession) -> None:
        manager = session.session_manager
        table = Table(box=None, padding=(0, 1), expand=True)
        for column in ("", "节点", "父节点", "内容"):
            table.add_column(column, style="muted" if column == "父节点" else "")
        for entry in manager.get_entries():
            marker = ">" if entry.id == manager.leaf_id else ""
            parent = entry.parent_id[:12] if entry.parent_id else "root"
            if isinstance(entry, SessionMessageEntry):
                label = f"{entry.message.role}: {' '.join(message_text(entry.message).split())[:90]}"
            elif isinstance(entry, CompactionEntry):
                label = f"压缩: {entry.tokens_before:,} → {entry.tokens_after:,} tokens"
            elif isinstance(entry, RuntimeEntry):
                label = f"运行记录: {entry.kind} {entry.call_id or entry.reason or ''}"
            else:
                label = f"模型: {entry.provider}/{entry.model_id}"
            table.add_row(marker, entry.id[:12], parent, Text(label))
        self.rich.print(Panel(table, title="会话分支", border_style=BORDER, title_align="left"))
