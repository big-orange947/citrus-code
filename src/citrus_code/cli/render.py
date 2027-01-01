"""Rich transcript rendering; the terminal owns interactive cursor movement."""
from typing import Literal, Optional

import asyncio
import json
import math
import time
from collections.abc import Awaitable, Callable
from io import StringIO
from pathlib import Path

from rich import box
from rich.console import Console as RichConsole, ConsoleDimensions, Group, RenderableType
from rich.live import Live
from rich.markdown import CodeBlock, Heading, Markdown, TableElement
from rich.padding import Padding
from rich.panel import Panel
from rich.rule import Rule
from rich.segment import Segment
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
from ..coding.ask_user import AskUserTool
from ..coding.compaction.summarize import SummaryProgress
from ..coding.background_shell import wait_seconds
from ..coding.agent_control import AgentControlTool
from ..coding.progress import ProgressTool, ProgressUpdate, parse_progress
from ..coding.subagent import DelegateTool, ExploreBatchTool, ExploreTool, child_session_path, split_child_result
from ..coding.subagent_manager import ChildTask
from ..coding.session import CompactionEntry, SessionConflictError, SessionManager, SessionMessageEntry
from ..coding.session.types import RuntimeEntry
from ..coding.session.projection import legacy_resume_ids
from .theme import BORDER, RICH_THEME, clean_text, format_context_window
from .output import TerminalOutput
from .questions import QuestionPanel
from .tool_view import LineChanges, ToolEntry, change_label, shell_status, tool_line
from .welcome import build_welcome
from .citrus import FRUITS, MARKER, child_fragments, child_line


def message_text(message: Message) -> str:
    if isinstance(message, UserMessage):
        return clean_text(message.display_text)
    if isinstance(message.content, str):
        return clean_text(message.content)
    return clean_text("\n".join(block.text for block in message.content if isinstance(block, TextContent)))


class TranscriptHeading(Heading):
    def __rich_console__(self, console, options):
        yield self.text


class TranscriptCode(CodeBlock):
    def __rich_console__(self, console, options):
        yield Syntax(str(self.text).rstrip(), self.lexer_name, theme=self.theme,
                     background_color="default", word_wrap=True, padding=(0, 2))


class TranscriptTable(TableElement):
    def __rich_console__(self, console, options):
        if not self.header or not self.header.row:
            return
        headings = [cell.content for cell in self.header.row.cells]
        rows = self.body.rows if self.body else []
        if options.max_width < 12 * len(headings) + 1:
            # Preserve the header for each value when columns would be unreadable.
            for index, row in enumerate(rows):
                if index:
                    yield Text("─" * options.max_width, style="border")
                for heading, cell in zip(headings, row.cells):
                    yield Text.assemble((heading.plain + "  ", "info"), cell.content)
            if not rows:
                yield Text("  ").join(headings)
            return
        table = Table(box=box.SQUARE, show_lines=True, border_style="#737986",
                      header_style="bold", padding=(0, 1))
        for heading in headings:
            table.add_column(heading, min_width=min(8, max(4, heading.cell_len)), overflow="fold")
        for row in rows:
            table.add_row(*(cell.content for cell in row.cells))
        yield table


class TranscriptMarkdown(Markdown):
    elements = {**Markdown.elements, "heading_open": TranscriptHeading,
                "fence": TranscriptCode, "code_block": TranscriptCode, "table_open": TranscriptTable}


def markdown(text: str) -> Markdown:
    return TranscriptMarkdown(clean_text(text), code_theme="monokai", hyperlinks=False)


class TranscriptMessage:
    """Align wrapped text and Markdown under the first line of the message."""

    def __init__(self, text: str, kind: Literal["user", "work", "answer"]) -> None:
        self.kind = kind
        self.body = Text(clean_text(text), style="request") if kind == "user" else markdown(text)

    def __rich_console__(self, console, options):
        user = self.kind == "user"
        marker = {"user": " 你 › ", "work": "   ◆  ", "answer": "    "}[self.kind]
        style = console.get_style({"user": "request", "work": "work", "answer": "default"}[self.kind])
        indent = 4 if self.kind == "answer" else 6
        inner = options.update(width=max(1, options.max_width - indent))
        yield Segment.line()
        if self.kind == "answer":
            yield Rule(style="border")
            yield Segment.line()
        lines = console.render_lines(self.body, inner, pad=user, style=style)
        if not user:
            while lines and not any(segment.text.strip() for segment in lines[0]):
                lines.pop(0)
        for index, line in enumerate(lines):
            label = "request.label" if user else "work.title"
            yield Segment(marker if not index else " " * indent, console.get_style(label))
            yield from line
            yield Segment.line()
        if user:
            yield Segment.line()


class TranscriptRichConsole(RichConsole):
    width_provider: Optional[Callable[[], int]] = None

    def render(self, renderable, options=None):
        segments = super().render(renderable, options)
        encoding = self.file.encoding
        if not encoding or encoding.lower() in ("utf-8", "utf8") or self.file.isatty():
            yield from segments
            return
        # Redirected Windows streams may use a code page without UI symbols.
        substitutions = str.maketrans({"›": ">", "✓": "+", "●": "*"})
        for segment in segments:
            text = segment.text.translate(substitutions).encode(encoding, errors="replace").decode(encoding)
            yield Segment(text, segment.style, segment.control)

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
        self.window_source = "配置"
        self.supports_images = False
        self.phase = "就绪"
        self._response = ""
        self._thinking = ""
        self._preview_listener: Optional[Callable[[], None]] = None
        self._output_flush: Optional[Callable[[], Awaitable[None]]] = None
        self._child_flushes: list[asyncio.Future[None]] = []
        self._live: Optional[Live] = None
        self._started = 0.0
        self._section_started = 0.0
        self._thinking_since: Optional[float] = None
        self._section_thinking: Optional[float] = None
        self._task_thinking: Optional[float] = None
        self._busy = False
        self._running_tools: dict[str, float] = {}
        self._shell_wait: Optional[float] = None
        self._retry_until: Optional[float] = None
        self._compacting_since: Optional[float] = None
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
        self.questions = QuestionPanel()

    def _print(self, item: RenderableType) -> None:
        output = self.rich.file
        if isinstance(output, TerminalOutput) and output.managed_screen:
            work = isinstance(item, TranscriptMessage) and item.kind == "work" and not self.verbose
            if isinstance(item, TranscriptMessage) and not work:
                output.finish_work()
            output.add_block(item, work=work, thinking=self._section_thinking if self._busy else None)
        else:
            self.rich.print(item)

    def _stop_thinking(self) -> None:
        if self._thinking_since is None:
            return
        elapsed = max(0.0, time.monotonic() - self._thinking_since)
        self._section_thinking = (self._section_thinking or 0.0) + elapsed
        self._task_thinking = (self._task_thinking or 0.0) + elapsed
        self._thinking_since = None

    def _finish_work(self) -> None:
        self._stop_thinking()
        output = self.rich.file
        if isinstance(output, TerminalOutput) and output.managed_screen:
            elapsed = time.monotonic() - self._section_started if self._busy else None
            output.finish_work(elapsed, self._section_thinking)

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
        self.window_source = model.window_source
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
            file=buffer, width=width, height=25, force_terminal=True, legacy_windows=False,
            color_system="truecolor", theme=RICH_THEME, markup=False,
            highlight=False, emoji=False,
        )
        if compact:
            renderer.print(Text(
                f"Citrus Code · {clean_text(model_id)} · {format_context_window(self.context_window)}",
                style="accent", no_wrap=True, overflow="ellipsis",
            ))
            if self._welcome_hint:
                hint = "/continue  继续任务" if width < 42 else self._welcome_hint
                renderer.print(Text(hint, style="accent", no_wrap=True, overflow="ellipsis"))
        else:
            renderer.print(build_welcome(cwd, resumed=resumed, width=width, resume_hint=self._welcome_hint))
        return buffer.getvalue().rstrip("\n")

    @property
    def activity(self) -> str:
        if not self._busy:
            return self.phase
        now = time.monotonic()
        elapsed = max(0.0, now - self._started)
        frame = ("·", "∙", "●", "∙")[int(elapsed / 0.24) % 4]
        duration = f"{elapsed:.0f}s" if elapsed < 60 else f"{int(elapsed // 60)}m {int(elapsed % 60):02d}s"
        if self.questions.active:
            return f"{frame}  {self.questions.title}"
        if self._compacting_since is not None:
            return f"{frame}  {self.phase}  ·  {now - self._compacting_since:.1f}s"
        if self._retry_until is not None:
            remaining = math.ceil(self._retry_until - now)
            state = f"{remaining}s 后重试" if remaining > 0 else "正在连接"
            return f"{frame}  {self.phase}  ·  {state}"
        if self._thinking_since is not None:
            return f"{frame}  思考中  {now - self._thinking_since:.1f}s   ·   已用 {duration}"
        if self.phase == "等待后台命令" and self._shell_wait is not None and self._running_tools:
            started = next(reversed(self._running_tools.values()))
            return f"{frame}  等待后台命令  {now - started:.0f}s / {self._shell_wait:g}s   ·   已用 {duration}"
        return f"{frame}  {self.phase}  {duration}"

    def compaction_progress(self, status: SummaryProgress) -> None:
        if status.deferred:
            self._compacting_since = None
            self.phase = "生成中"
            self.note(f"{status.deferred}，暂用原上下文继续，稍后重试压缩。")
        else:
            if self._compacting_since is None:
                self._compacting_since = time.monotonic()
            detail = "拆分重试" if status.split else "正在压缩上下文"
            self.phase = f"{detail}  第 {status.completed + 1}/{status.total} 批"
        self._refresh()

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
            self._print(Padding(child_line(record), (0, 1)))
            # The parent may be awaiting a slow stream or other children.
            if self._output_flush is not None:
                self._child_flushes.append(asyncio.ensure_future(self._output_flush()))
        self._refresh()

    def child_diff(self, data: bytes, path: Path) -> None:
        limit = 50 * 1024
        text = clean_text(data[:limit].decode("utf-8", errors="replace"))
        self._print(Syntax(text, "diff", theme="monokai", word_wrap=True, background_color="default"))
        if len(data) > limit:
            self.note(f"仅预览前 50 KiB，完整补丁保存在 {path}")

    def end_turn(self) -> None:
        self._finish_work()
        self._busy = False
        self._running_tools.clear()
        self._shell_wait = None
        self._retry_until = None
        self._compacting_since = None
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
        activity = Text("  " + self.activity, style="accent", no_wrap=True, overflow="ellipsis")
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

    def finish_response(self, text: Optional[str] = None, *, final: bool = False) -> None:
        content = self._response if text is None else text
        self._response = ""
        if self._live is not None:
            self._live.stop()
            self._live = None
        if content.strip():
            self._print(TranscriptMessage(content, "answer" if final else "work"))
        self._refresh()

    def preview_ansi(self, width: int) -> str:
        """Format a frame only; no cursor control or direct terminal output."""
        buffer = StringIO()
        renderer = RichConsole(
            file=buffer, width=max(10, width), height=25, force_terminal=True, legacy_windows=False,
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
        self.window_source = model.window_source
        if interactive:
            # The prompt owns this panel so resize can repaint it, rather than
            # leaving a permanently printed border for the terminal to reflow.
            self._welcome_context = (cwd, model.id, resumed)
            self._welcome_visible = True
        else:
            self._print(Text.assemble(
                ("Citrus Code", "accent"), f"  {model.id} · {format_context_window(self.context_window)}  ", (str(cwd), "muted"),
            ))
        if fake:
            self.note("[离线模式] 只输出预设文字，不执行编程任务。")

    def begin_turn(self, text: Optional[str]) -> None:
        self.dismiss_welcome()
        self.finish_response()
        self._started = time.monotonic()
        self._section_started = self._started
        self._thinking_since = self._section_thinking = self._task_thinking = None
        self._busy = True
        self._input_tokens = self._output_tokens = 0
        self._subagent_counter = 0
        self.phase = "思考中"
        if text is not None:
            self._print(TranscriptMessage(text, "user"))
        self._refresh()

    def note(self, text: str) -> None:
        style = "error" if any(word in text for word in ("失败", "错误")) else "muted"
        self._print(Padding(Text(clean_text(text), style=style), (0, 1)))

    def event(self, event: AgentEvent) -> None:
        if isinstance(event, TurnStartEvent):
            self.phase = "思考中"
        elif isinstance(event, ModelEvent):
            model_event = event.event
            # StartEvent precedes the HTTP request. Wait for response data or a terminal event.
            if self._retry_until is not None and not isinstance(model_event, (StartEvent, RetryEvent)):
                self._retry_until = None
                self.phase = "生成中"
            if not isinstance(model_event, ReasoningDeltaEvent):
                self._stop_thinking()
            if isinstance(model_event, StartEvent):
                if self._retry_until is None:
                    self.phase = "生成中"
                self._response = ""
                self._thinking = ""
            elif isinstance(model_event, ReasoningDeltaEvent):
                if self._thinking_since is None and model_event.delta:
                    self._thinking_since = time.monotonic()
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
                self.phase = f"网络重试 {model_event.attempt}/{model_event.max_retries}"
                self._retry_until = time.monotonic() + model_event.delay_seconds
            elif isinstance(model_event, DoneEvent):
                self._thinking = ""
                # A model stop can still be followed by queued input. Keep it
                # visible in the preview until the runtime confirms completion.
                self._response = "" if event.provisional else message_text(model_event.message)
                if model_event.reason != "stop" or event.provisional:
                    self.finish_response()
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
            self.phase = "等待后台任务"
        elif isinstance(event, MessageAcceptedEvent) and event.source == "background":
            self._background_notice(event.message)
        elif isinstance(event, MessageAcceptedEvent):
            if event.source == "follow_up":
                self._finish_work()
                self.finish_response(final=True)
            else:
                self.finish_response()
                self._finish_work()
            self._section_started = time.monotonic()
            self._section_thinking = None
            self._print(TranscriptMessage(message_text(event.message), "user"))
        elif isinstance(event, ToolExecutionStartEvent):
            if event.call.name == AskUserTool.name:
                self.phase = "等待回答"
            elif event.call.name in (ExploreTool.name, ExploreBatchTool.name):
                self.phase = "子智能体调查"
                self._subagent_calls.add(event.call.id)
            elif event.call.name in ("bash", "powershell") and event.call.arguments.get("action") == "wait":
                self.phase = "等待后台命令"
                self._shell_wait = wait_seconds(event.call.arguments.get("timeout"))
            else:
                self.phase = "工具调用中"
            started = time.monotonic()
            self._running_tools[event.call.id] = started
            if event.call.name not in (
                ProgressTool.name, DelegateTool.name, AgentControlTool.name, ExploreTool.name, ExploreBatchTool.name,
                AskUserTool.name,
            ):
                output = self.rich.file
                if self.verbose:
                    self._print(Text.assemble((f"  {event.call.name}  ", "info"), (self._call_summary(event.call), "muted")))
                elif isinstance(output, TerminalOutput) and output.managed_screen:
                    call = event.call
                    command = call.arguments.get("command", "") if call.name in ("powershell", "bash") else ""
                    entry = ToolEntry(self._tool_label(call), self._call_summary(call), "", False, 0.0,
                                      command=clean_text(str(command)))
                    output.update_tool(call.id, entry, started=started, thinking=self._section_thinking)
        elif isinstance(event, ToolExecutionEndEvent):
            if event.call.name in (ExploreTool.name, ExploreBatchTool.name):
                self._subagent_calls.discard(event.call.id)
                for child_id in list(self._subagents):
                    if child_id == event.call.id or child_id.startswith(event.call.id + "::"):
                        self._finish_subagent(child_id, event.result.message.is_error)
            progress = parse_progress(event.result.message)
            if progress is not None:
                self._running_tools.pop(event.call.id, None)
                self.set_progress(progress)
                if self.verbose or self._preview_listener is None:
                    self.show_progress(progress)
            else:
                self._tool_result(event)
            if self._subagent_calls:
                self.phase = "子智能体运行中"
            else:
                self.phase = "工具调用中" if self._running_tools else "思考中"
        elif isinstance(event, ContextCompactedEvent):
            timing = ""
            if self._compacting_since is not None:
                timing = f"  ·  {time.monotonic() - self._compacting_since:.1f}s"
            self._compacting_since = None
            self.phase = "生成中"
            self.note(f"上下文已压缩  {event.tokens_before:,} → {event.tokens_after:,} tokens{timing}")
        elif isinstance(event, AgentEndEvent):
            if event.reason != "stop":
                self.finish_response()
            self.end_turn()
            if event.reason == "stop":
                self.finish_response(final=True)
            elapsed = time.monotonic() - self._started if self._started else 0
            label = {"stop": "完成", "aborted": "已取消", "length": "回复被截断",
                     "max_turns": "达到轮数上限", "error": "运行错误"}[event.reason]
            style = "success" if event.reason == "stop" else ("accent" if event.reason == "length" else "error")
            line = Text(f"    {label}", style=style)
            line.append(f"  总计 {elapsed:.1f}s", style="muted")
            if self._task_thinking is not None:
                line.append(f"  ·  思考 {self._task_thinking:.1f}s", style="work.time")
            if self._input_tokens or self._output_tokens:
                line.append(f" · 输入 {self._input_tokens:,} / 输出 {self._output_tokens:,} tokens", style="muted")
            self._print(line)
            if event.error_message:
                self.note(event.error_message)
            elif event.reason == "error":
                self.note("运行失败，但未收到具体错误详情。请检查模型连接；已经完成的工具结果仍保留在会话中。")
            elif event.reason == "length":
                self.note("已达到单次输出限制。可用 /status 查看本地上限，或将较大文件分批写入。")
            self.phase = "就绪"
        self._refresh()

    def _background_notice(self, message: Message) -> None:
        if isinstance(message, NotificationMessage) and message.source_id.startswith(("shell_", "progress-shell_")):
            status = shell_status(message.content.partition("\n")[2])
            if not self.verbose and status:
                self._print(status)
                return
            self.note(message_text(message))
        elif self.verbose:
            self.note(message_text(message))

    def _call_summary(self, call: ToolCall) -> str:
        if call.name in ("lsp", "apply_patch") or (
                call.name == "tool_call" and isinstance(call.arguments.get("arguments"), dict)):
            name = call.arguments.get("name") if call.name == "tool_call" else call.name
            args = call.arguments["arguments"] if call.name == "tool_call" else call.arguments
            if name == "apply_patch" and isinstance(args.get("changes"), list):
                changes = args["changes"]
                paths = [str(item.get("path", "")) for item in changes[:3] if isinstance(item, dict)]
                return clean_text(f"补丁  {len(changes)} 个文件  " + ", ".join(paths))[:100]
            if name == "lsp":
                action = str(args.get("action", ""))
                label = {"definition": "查定义", "references": "找引用", "hover": "查看类型",
                         "diagnostics": "代码诊断"}.get(action, "LSP")
                position = f":{args['line']}" if isinstance(args.get("line"), int) else ""
                return clean_text(f"{label}  {args.get('path', '')}{position}")[:100]
            if name == "web_search":
                return "联网搜索  " + " ".join(clean_text(str(args.get("query", ""))).split())[:90]
            if name == "web_fetch":
                url = str(args.get("url", "")).split("?")[0].split("#")[0]
                return "读取网页  " + clean_text(url.rsplit("@", 1)[-1])[:90]
        if call.name in ("tool_search", "tool_call"):
            value = call.arguments.get("query" if call.name == "tool_search" else "name", "")
            return " ".join(clean_text(str(value)).split())[:100]
        if call.name in ("bash", "powershell"):
            action = str(call.arguments.get("action", "run"))
            if action != "run":
                task = str(call.arguments.get("task_id", ""))
                if not self.verbose and task.startswith("shell_"):
                    task = "#" + task[6:14]
                return " ".join(clean_text(f"{action} {task}").split())
            purpose = call.arguments.get("description")
            if not self.verbose and isinstance(purpose, str) and purpose.strip():
                return " ".join(clean_text(purpose).split())[:100]
            if self.verbose:
                return clean_text(str(call.arguments.get("command", "")))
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
                if key == "path" and not self.verbose and self._welcome_context:
                    path = Path(value)
                    root = self._welcome_context[0]
                    if path.is_absolute() and path.is_relative_to(root):
                        value = path.relative_to(root).as_posix()
                parts.append(value)
        summary = " ".join(clean_text(" · ".join(parts)).split())
        if call.name in ("bash", "powershell") and len(summary) > 72:
            return summary[:43] + " … " + summary[-26:]
        return summary

    def _child_tool_line(self, call: ToolCall, failed: bool, child_index: Optional[str] = None) -> None:
        if call.name == ProgressTool.name:
            return
        label = {"read": "读取", "grep": "搜索", "find": "查找", "ls": "列目录"}.get(call.name, call.name)
        line = Text("  └─ ", style="muted")
        if child_index is not None:
            line.append(f"{child_index} ", style="muted")
        line.append("× " if failed else "● ", style="error" if failed else "success")
        line.append(label, style="info")
        summary = self._call_summary(call)
        if summary:
            line.append("  " + summary, style="muted")
        self._print(line)

    def _finish_subagent(self, child_id: str, failed: bool) -> None:
        child = self._subagents.pop(child_id, None)
        if child is not None:
            number, started = child
            label = "未完成" if failed else "完成"
            self._print(Text(f"  子智能体 {number} · {label} · {time.monotonic() - started:.1f}s",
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
        self._print(Padding(Panel(body, title=title, title_align="left", border_style="error" if message.is_error else BORDER, padding=(0, 1)), (0, 1)))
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

    @staticmethod
    def _tool_label(call: ToolCall) -> str:
        name = call.arguments.get("name") if call.name == "tool_call" else call.name
        return " ".join(clean_text(name).split()) if isinstance(name, str) and name.strip() else call.name

    def _tool_result(self, event: ToolExecutionEndEvent) -> None:
        call, message = event.call, event.result.message
        active = self._running_tools.pop(call.id, None)
        elapsed = time.monotonic() - active if active is not None else 0.0
        if call.name == AgentControlTool.name and not message.is_error:
            self.note(self._call_summary(call) + f"  ·  {elapsed:.1f}s")
        if self._subagent_result(message, elapsed):
            return
        stats = event.result.details.get("line_changes")
        changes: LineChanges = ()
        if not message.is_error and call.name in ("edit", "write", "apply_patch") and isinstance(stats, dict):
            changes = tuple((" ".join(clean_text(path).split()), counts["added"], counts["removed"])
                            for path, counts in stats.items())
        self._display_result(call, message, elapsed, changes)

    def _display_result(self, call: ToolCall, message: ToolResultMessage, elapsed: Optional[float] = None,
                        changes: LineChanges = ()) -> None:
        text = message_text(message)
        if call.name == AskUserTool.name and not message.is_error:
            try:
                responses = json.loads(text)["responses"]
            except (ValueError, KeyError, TypeError):
                responses = None
            # A hook or a compacted history can replace the original JSON.
            if isinstance(responses, list) and responses and all(
                isinstance(item, dict) and isinstance(item.get("question"), str)
                and (item.get("status") == "timed_out" or
                     (item.get("status") == "answered" and isinstance(item.get("answer"), str)))
                for item in responses
            ):
                for item in responses:
                    self._print(Text.assemble(("  ?  ", "work.title"), clean_text(item["question"])))
                    if item["status"] == "timed_out":
                        self._print(Text("     未回答，交由 Agent 判断", style="muted"))
                    else:
                        self._print(Text.assemble(("  你 › ", "request.label"), clean_text(item["answer"])))
                return
        if not self.verbose:
            summary = self._call_summary(call)
            if changes and call.name == "apply_patch":
                summary = f"{len(changes)} 个文件  " + ", ".join(item[0] for item in changes[:3])
            row = None
            if call.name in ("bash", "powershell") and (call.arguments.get("background") or call.arguments.get("task_id")):
                row = shell_status(text, summary if call.arguments.get("background") else "")
                if row and message.is_error:
                    data = json.loads(text)
                    text = clean_text(str(data.get("error") or data.get("output_tail") or ""))
            output = self.rich.file
            foldable = isinstance(output, TerminalOutput) and output.managed_screen
            if foldable:
                command = call.arguments.get("command", "") if call.name in ("powershell", "bash") else ""
                entry = ToolEntry(self._tool_label(call), summary, text, message.is_error, elapsed,
                                  clean_text(str(command)), changes, status=row)
                output.update_tool(call.id, entry, thinking=self._section_thinking if self._busy else None)
            else:
                self._print(row or tool_line(call.name, summary, text, message.is_error, elapsed,
                                             self.rich.width, changes))
            if (not message.is_error and len(message.content) > 1
                    and isinstance(message.content[-1], TextContent)
                    and message.content[-1].text.startswith("LSP ")):
                self.note(message.content[-1].text.splitlines()[0])
            if message.is_error and not foldable:
                lines = [line.strip() for line in text.splitlines() if line.strip()]
                if len(lines) > 4:
                    lines = [lines[0], "…", *lines[-3:]]
                for index, detail in enumerate(lines):
                    prefix = "     └ " if not index else "       "
                    self._print(Text(prefix + detail, style="error" if not index else "muted",
                                     no_wrap=True, overflow="ellipsis"))
        else:
            self._result_panel(call, message, text, elapsed, changes)
        for block in message.content:
            if not isinstance(block, TextContent):
                self.note(f"图片附件  {block.mime_type}")

    def _result_panel(self, call: ToolCall, message: ToolResultMessage, text: str,
                      elapsed: Optional[float], changes: LineChanges) -> None:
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
        timing = f" · {elapsed:.1f}s" if elapsed is not None else ""
        title = Text(f"{name} · {status}{timing}")
        if changes:
            title.append_text(change_label(sum(c[1] for c in changes), sum(c[2] for c in changes)))
        self._print(Padding(Panel(
            body, title=title,
            title_align="left", border_style="error" if message.is_error else BORDER,
            padding=(0, 1),
        ), (0, 1)))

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
            ("上下文", f"{estimate:,} / {self.context_window:,} tokens（上次检查）" if estimate is not None else f"-- / {self.context_window:,} tokens"),
            ("窗口来源", self.window_source),
            ("当前节点", manager.leaf_id or "无"), ("会话文件", str(manager.file_path)),
        ):
            table.add_row(Text(label, style="muted"), Text(clean_text(value)))
        workspace = session.subagents.workspace
        if workspace is not None and workspace.powershell is not None:
            runtime = workspace.powershell
            table.add_row(Text("PowerShell", style="muted"), Text(f"{runtime.version}  {runtime.path}"))
        self._print(Panel(table, title="会话状态", border_style=BORDER, title_align="left"))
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
        self._print(Padding(Panel(lines, title="任务进度", title_align="left",
                                      border_style=BORDER, padding=(0, 1)), (0, 1)))

    def history(self, session: CodingSession, limit: Optional[int] = None) -> None:
        messages = [m for m in session.agent.state.messages if m.role in ("user", "assistant")]
        if limit is not None:
            messages = messages[-limit:]
        for message in messages:
            text = message_text(message)
            if not text:
                continue
            if isinstance(message, AssistantMessage):
                self._print(TranscriptMessage(text[:6000], "answer" if message.stop_reason == "stop" else "work"))
            else:
                self._print(TranscriptMessage(text[:6000], "user"))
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
        calls: dict[str, ToolCall] = {}
        task_entries = entries[starts[-1]:]
        hidden = legacy_resume_ids(task_entries)
        task = session.session_manager.current_task()
        final_entry = None
        if task is not None and task[1] == "stop":
            final_entry = next((e for e in reversed(task_entries) if isinstance(e, SessionMessageEntry)), None)
        for entry in task_entries:
            if not isinstance(entry, SessionMessageEntry) or entry.id in hidden:
                continue
            message = entry.message
            if isinstance(message, NotificationMessage):
                self._background_notice(message)
            elif isinstance(message, UserMessage):
                self._print(TranscriptMessage(message_text(message), "user"))
            elif isinstance(message, AssistantMessage):
                text = message_text(message)
                if text.strip():
                    self._print(TranscriptMessage(text, "answer" if entry is final_entry else "work"))
                for block in message.content:
                    if isinstance(block, ToolCall) and block.name != ProgressTool.name:
                        calls[block.id] = block
                        if block.name == DelegateTool.name:
                            if self.verbose:
                                self._restore_child_activity(session, block.id)
                            continue
                        if block.name == AgentControlTool.name:
                            self.note(self._call_summary(block))
                            continue
                        if not self.verbose:
                            continue
                        name = "子智能体" if block.name in (ExploreTool.name, ExploreBatchTool.name) else block.name
                        line = Text(f"  {name}  ", style="info")
                        line.append(self._call_summary(block), style="muted")
                        self._print(line)
                        if self.verbose and block.name == ExploreTool.name:
                            self._restore_child_activity(session, block.id)
                        elif self.verbose and block.name == ExploreBatchTool.name and isinstance(block.arguments.get("tasks"), list):
                            for index in range(1, min(len(block.arguments["tasks"]), 5) + 1):
                                self._restore_child_activity(session, block.id, index)
            elif isinstance(message, ToolResultMessage):
                if parse_progress(message) is not None:
                    continue
                call = calls.pop(message.tool_call_id, None)
                if call is None:
                    call = ToolCall(id=message.tool_call_id, name=message.tool_name, arguments={})
                if call.name == DelegateTool.name:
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
                    self._print(Padding(line, (0, 1)))
                if self._subagent_result(message):
                    continue
                self._display_result(call, message)
        self._finish_work()
        progress = session.session_manager.current_progress()
        if progress is not None and (self.verbose or self._preview_listener is None):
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
        self._print(Panel(table, title="会话分支", border_style=BORDER, title_align="left"))
