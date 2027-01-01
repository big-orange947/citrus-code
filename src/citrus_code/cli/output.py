"""Flush Rich transcript output while the prompt renderer is suspended."""

import asyncio
import time
from bisect import bisect_right
from dataclasses import dataclass, field
from io import StringIO
from typing import Optional, TextIO, Union

from prompt_toolkit import PromptSession
from prompt_toolkit.application import run_in_terminal
from prompt_toolkit.data_structures import Point
from prompt_toolkit.formatted_text import ANSI, to_formatted_text
from prompt_toolkit.formatted_text.utils import split_lines
from rich.console import Console, RenderableType
from rich.padding import Padding

from .theme import RICH_THEME
from .tool_view import GROUP_LABELS, INLINE_TOOL_LIMIT, ToolEntry, ToolGroup, WorkSection


@dataclass
class _Block:
    content: Union[RenderableType, ToolEntry, ToolGroup, WorkSection]
    parent: Optional[WorkSection] = None
    group: Optional[ToolGroup] = None
    width: int = 0
    text: str = ""
    lines: list = field(default_factory=list)

    @property
    def visible(self) -> bool:
        if self.parent is not None and not self.parent.expanded:
            return False
        if isinstance(self.content, ToolGroup):
            return self.content.grouped
        if isinstance(self.content, ToolEntry) and self.content.running:
            return True
        return self.group is None or not self.group.grouped or self.group.expanded

    def render(self, renderer: Console) -> None:
        if self.width == renderer.width:
            return
        if isinstance(self.content, str):
            self.text = self.content
        else:
            with renderer.capture() as capture:
                indent = 2 if self.group is not None and self.group.grouped else 0
                if isinstance(self.content, ToolEntry) and self.content.expanded:
                    renderer.print(Padding(self.content, (0, 0, 0, indent), style="tool.detail"))
                elif indent:
                    renderer.print(Padding.indent(self.content, indent))
                else:
                    renderer.print(self.content)
            self.text = capture.get()
        self.lines = list(split_lines(to_formatted_text(ANSI(self.text))))
        self.width = renderer.width


class TerminalOutput(StringIO):
    def __init__(self, original: TextIO, prompt: PromptSession[str], *, managed_screen: bool = False) -> None:
        super().__init__()
        self.original = original
        self.prompt = prompt
        self._drain_lock = asyncio.Lock()
        self.managed_screen = managed_screen
        self._blocks: list[_Block] = []
        self._active: dict[str, tuple[int, int, float]] = {}
        self._section: Optional[int] = None
        self._latest_section: Optional[int] = None
        self._pending_collapsed = False
        self._rendered: list[str] = []
        self._starts: list[int] = []
        self._width = 0
        self._dirty: Optional[int] = None
        self.expanded = False
        self.has_tools = False
        self._transcript_lines = [[]]
        self._line_count = 0
        self._scroll_line = None
        self._pinned_group: Optional[int] = None

    def transcript(self) -> ANSI:
        return ANSI("".join(self._rendered))

    def transcript_lines(self, width: Optional[int] = None):
        if width and width != self._width:
            self._width = width
            self._dirty = 0
        if self._active:
            now = time.monotonic()
            for index, _, started in self._active.values():
                block = self._blocks[index]
                entry = block.content
                elapsed = round(max(0, now - started), 1)
                if block.visible and isinstance(entry, ToolEntry) and entry.elapsed != elapsed:
                    entry.elapsed = elapsed
                    self._invalidate(index)
        self._render()
        return self._transcript_lines

    def _invalidate(self, index: int) -> None:
        self._blocks[index].width = 0
        self._dirty = min(index, self._dirty) if self._dirty is not None else index

    def _append(self, block: _Block) -> None:
        self._blocks.append(block)
        self._invalidate(len(self._blocks) - 1)

    def finish_work(self, elapsed: Optional[float] = None, thinking: Optional[float] = None) -> None:
        self._pending_collapsed = False
        for call_id, (index, _, started) in list(self._active.items()):
            entry = self._blocks[index].content
            assert isinstance(entry, ToolEntry)
            entry.running = False
            entry.failed = True
            entry.elapsed = time.monotonic() - started
            entry.output = "调用中断，未收到结果。"
            self.update_tool(call_id, entry)
        if self._section is None:
            return
        section = self._blocks[self._section].content
        if isinstance(section, WorkSection):
            section.elapsed = elapsed
            if thinking is not None:
                section.thinking = thinking
            self._invalidate(self._section)
        self._section = None

    def update_tool(self, call_id: str, entry: ToolEntry, *, started: Optional[float] = None,
                    thinking: Optional[float] = None) -> None:
        """Reserve a row at start and replace it in place, even for out-of-order completions."""
        if started is not None:
            entry.running = True
            self.add_block(entry, thinking=thinking)
            index = len(self._blocks) - 1
            group = self._blocks[index].group
            assert group is not None
            self._active[call_id] = (index, index - group.size, started)
            return
        active = self._active.pop(call_id, None)
        if active is None:
            self.add_block(entry, thinking=thinking)
            return
        index, heading, _ = active
        block = self._blocks[index]
        assert isinstance(block.content, ToolEntry)
        entry.expanded = block.content.expanded
        block.content = entry
        if entry.failed:
            assert block.group and block.parent and self._section is not None
            block.group.failures += 1
            block.parent.failures += 1
            self._invalidate(heading)
            self._invalidate(self._section)
        self._invalidate(index)

    def add_block(self, block: Union[RenderableType, ToolEntry], *, work: bool = False,
                  thinking: Optional[float] = None) -> None:
        if self.tell():
            self._append(_Block(self._take_text()))
        if not work and not isinstance(block, ToolEntry):
            self._append(_Block(block))
            return
        if self._section is None:
            self._section = len(self._blocks)
            self._latest_section = self._section
            self._append(_Block(WorkSection(expanded=not self._pending_collapsed)))
        section = self._blocks[self._section].content
        assert isinstance(section, WorkSection)
        if thinking is not None:
            section.thinking = thinking
        group = None
        if isinstance(block, ToolEntry):
            self.has_tools = True
            block.expanded = self.expanded
            group = self._blocks[-1].group
            if group is None:
                # Reserve a hidden heading so the fifth call never shifts existing block indices.
                group = ToolGroup(expanded=self.expanded)
                self._append(_Block(group, section))
            if group.size == INLINE_TOOL_LIMIT:
                # Keep any detail the user is already reading open when the group appears.
                for previous in self._blocks[-INLINE_TOOL_LIMIT:]:
                    previous.width = 0
                    if isinstance(previous.content, ToolEntry) and previous.content.expanded:
                        group.expanded = True
            label = GROUP_LABELS.get(block.name, block.name)
            group.counts[label] += 1
            group.failures += int(block.failed)
            group.size += 1
            self._invalidate(len(self._blocks) - group.size)
            section.counts[label] += 1
            section.failures += int(block.failed)
        else:
            section.steps += 1
        self._invalidate(self._section)
        self._append(_Block(block, section, group))

    @property
    def latest_work(self) -> Optional[WorkSection]:
        if self._latest_section is not None:
            section = self._blocks[self._latest_section].content
            if isinstance(section, WorkSection):
                return section
        return None

    def toggle_latest_work(self, *, active: bool = False) -> None:
        if active and self._section is None:
            self._pending_collapsed = not self._pending_collapsed
            self.prompt.app.invalidate()
            return
        self._render()
        if self._latest_section is not None:
            self.toggle_at(self._starts[self._latest_section], self.prompt.app.output.get_size().rows)

    def toggle_tools(self) -> None:
        if self._pinned_group is not None:
            self._scroll_line = self._pinned_group = None
        self.expanded = not self.expanded
        for index, block in enumerate(self._blocks):
            if isinstance(block.content, (ToolEntry, ToolGroup)):
                block.content.expanded = self.expanded
                self._invalidate(index)
            elif isinstance(block.content, WorkSection) and self.expanded:
                block.content.expanded = True
                self._invalidate(index)
        self._render()
        self.prompt.app.invalidate()

    def toggle_at(self, line: int, height: Optional[int] = None) -> bool:
        index = bisect_right(self._starts, line) - 1
        if index < 0 or line >= self._line_count:
            return False
        block = self._blocks[index]
        if not block.visible:
            return False
        item = block.content
        if not isinstance(item, (WorkSection, ToolGroup, ToolEntry)):
            return False
        if self._starts[index] != line and not (isinstance(item, ToolEntry) and item.expanded):
            return False
        item.expanded = not item.expanded
        self._invalidate(index)
        self._render()
        if item.expanded and (self._scroll_line is None or self._pinned_group is not None):
            if height and self._line_count >= height:
                self._pinned_group = index
                self._scroll_line = min(line + min(4, height // 2), self._line_count)
        elif self._pinned_group is not None and (
            self._pinned_group == index or not self._blocks[self._pinned_group].visible
        ):
            self._scroll_line = self._pinned_group = None
        self.prompt.app.invalidate()
        return True

    @property
    def scrolled(self) -> bool:
        return self._scroll_line is not None

    @property
    def work_collapsed(self) -> bool:
        if self._section is None:
            return self._pending_collapsed
        return self.latest_work is not None and not self.latest_work.expanded

    def _render(self) -> None:
        """Reuse formatted lines for unchanged blocks when a section opens or grows."""
        first = self._dirty
        if first is None:
            return
        anchor = None
        if self._scroll_line is not None and self._starts:
            index = max(0, bisect_right(self._starts, self._scroll_line) - 1)
            anchor = index, self._scroll_line - self._starts[index]
        if first < len(self._starts):
            del self._transcript_lines[self._starts[first]:]
            self._transcript_lines.append([])
            del self._starts[first:]
            del self._rendered[first:]
        renderer = Console(file=StringIO(), width=self._width or 80, height=25, force_terminal=True,
                           legacy_windows=False, color_system="truecolor", theme=RICH_THEME,
                           markup=False, highlight=False, emoji=False)
        for block in self._blocks[first:]:
            self._starts.append(len(self._transcript_lines) - 1)
            if not block.visible:
                self._rendered.append("")
                continue
            block.render(renderer)
            self._rendered.append(block.text)
            self._transcript_lines[-1].extend(block.lines[0])
            self._transcript_lines.extend(block.lines[1:-1])
            if len(block.lines) > 1:
                self._transcript_lines.append(block.lines[-1].copy())
        self._line_count = len(self._transcript_lines) - 1
        if anchor is not None:
            index, offset = anchor
            end = self._starts[index + 1] if index + 1 < len(self._starts) else self._line_count
            self._scroll_line = min(self._starts[index] + offset, max(0, end - 1))
        self._dirty = None

    def transcript_cursor(self) -> Point:
        end = self._line_count
        return Point(x=0, y=end if self._scroll_line is None else min(self._scroll_line, end))

    def scroll(self, lines: int) -> None:
        self._pinned_group = None
        end = self._line_count
        current = end if self._scroll_line is None else self._scroll_line
        target = max(0, min(end, current + lines))
        self._scroll_line = None if target == end else target
        self.prompt.app.invalidate()

    def restore_transcript(self) -> None:
        if self.managed_screen and self._blocks:
            self._render()
            self.original.write("".join(self._rendered))
            self.original.flush()

    @property
    def encoding(self) -> str:
        return self.original.encoding or "utf-8"

    def isatty(self) -> bool:
        return self.original.isatty()

    def _take_text(self) -> str:
        text = self.getvalue()
        self.seek(0)
        self.truncate(0)
        return text

    # Keep StringIO.fileno unsupported: Rich must not bypass the buffer via
    # the Windows console handle while prompt_toolkit is drawing the input.
    async def drain(self) -> None:
        async with self._drain_lock:
            if self.managed_screen:
                if self.tell():
                    self._append(_Block(self._take_text()))
                    self._scroll_line = None
                if self._dirty is not None:
                    self._render()
                    self.prompt.app.invalidate()
                return

            if not self.tell():
                return
            text = self._take_text()

            def write() -> None:
                output = self.prompt.app.output
                output.enable_autowrap()
                output.write_raw(text)
                output.flush()

            await run_in_terminal(write)
