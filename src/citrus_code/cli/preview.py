"""A bounded Markdown preview rendered by the existing prompt application."""
from typing import Optional

from prompt_toolkit import PromptSession
from prompt_toolkit.data_structures import Point
from prompt_toolkit.filters import Condition, has_focus, to_filter
from prompt_toolkit.formatted_text import ANSI, FormattedText
from prompt_toolkit.layout import ConditionalContainer, FloatContainer, HSplit, Layout, VSplit, Window
from prompt_toolkit.layout.controls import FormattedTextControl, UIContent, UIControl
from prompt_toolkit.layout.dimension import Dimension
from prompt_toolkit.layout.menus import CompletionsMenu, MultiColumnCompletionsMenu
from prompt_toolkit.mouse_events import MouseButton, MouseEvent, MouseEventType

from .commands import is_command_input
from .render import Console
from .output import TerminalOutput


class TranscriptControl(UIControl):
    def __init__(self, output: TerminalOutput) -> None:
        self.output = output
        self._pressed = None
        self._height = None

    def mouse_handler(self, mouse_event: MouseEvent):
        # Window translates screen coordinates to logical lines, including
        # wrapping and scroll offsets. Windows reports NONE on button release.
        if mouse_event.event_type == MouseEventType.MOUSE_DOWN:
            self._pressed = mouse_event.position if mouse_event.button == MouseButton.LEFT else None
        elif mouse_event.event_type == MouseEventType.MOUSE_UP:
            pressed, self._pressed = self._pressed, None
            if (pressed == mouse_event.position and not mouse_event.modifiers
                    and mouse_event.button in (MouseButton.LEFT, MouseButton.NONE, MouseButton.UNKNOWN)
                    and self.output.toggle_at(pressed.y, self._height)):
                return None
        elif mouse_event.position != self._pressed:
            self._pressed = None
        return NotImplemented

    def create_content(self, width: int, height: Optional[int]) -> UIContent:
        self._height = height
        lines = self.output.transcript_lines(max(1, width - 1))
        return UIContent(
            get_line=lines.__getitem__, line_count=len(lines),
            cursor_position=self.output.transcript_cursor(), show_cursor=False,
        )

    def preferred_height(self, width, max_available_height, wrap_lines, get_line_prefix):
        content = self.create_content(width, max_available_height)
        if not wrap_lines:
            return min(content.line_count, max_available_height)
        height = 0
        for line in range(content.line_count):
            height += content.get_height_for_line(line, width, get_line_prefix)
            if height >= max_available_height:
                return max_available_height
        return height


class TranscriptWindow(Window):
    def __init__(self, output: TerminalOutput) -> None:
        super().__init__(
            TranscriptControl(output),
            dont_extend_height=True, wrap_lines=True, always_hide_cursor=True,
        )
        self.output = output

    def _mouse_handler(self, mouse_event: MouseEvent):
        if mouse_event.event_type in (MouseEventType.SCROLL_UP, MouseEventType.SCROLL_DOWN):
            amount = -3 if mouse_event.event_type == MouseEventType.SCROLL_UP else 3
            self.vertical_scroll = max(0, self.vertical_scroll + amount)
            self.output.scroll(amount)
            return None
        return super()._mouse_handler(mouse_event)


class MarkdownPreview:
    def __init__(self, console: Console, prompt: PromptSession[str], output: Optional[TerminalOutput] = None) -> None:
        self.console = console
        self.prompt = prompt
        console.questions.prompt = prompt
        self._cache_key: Optional[tuple[str, bool, int, int]] = None
        self._cache = ANSI("")
        self._welcome_key: Optional[tuple[int, bool]] = None
        self._welcome_cache = ANSI("")
        original = prompt.layout
        self._input_window = original.current_window
        # Measure actual input rows, including wrapping, instead of consuming
        # all remaining terminal height between the two separators.
        original.current_window.height = Dimension(min=1)
        original.current_window.dont_extend_height = to_filter(True)
        preview = ConditionalContainer(
            HSplit([
                ConditionalContainer(
                    Window(
                        FormattedTextControl(self._text), dont_extend_height=True,
                        wrap_lines=False, always_hide_cursor=True,
                    ),
                    filter=Condition(lambda: bool(console.response or console.thinking)
                                     and not (output and output.work_collapsed)),
                ),
                ConditionalContainer(
                    Window(FormattedTextControl(console.subagent_fragments),
                           dont_extend_height=True, always_hide_cursor=True),
                    filter=Condition(lambda: bool(console.subagent_status)),
                ),
            ]),
            filter=Condition(lambda: (
                (console.is_busy or bool(console.response)) and not prompt.app.is_done and not console.questions.active
                and prompt.app.output.get_size().rows >= 12 + self._menu_height()
            )),
        )
        root = original.container
        if not isinstance(root, HSplit):
            raise TypeError("Expected PromptSession to provide a vertical input layout")
        # Place completion rows below the lower separator. Keep the original
        # input, search, validation and history controls, but remove floating menus.
        for container in list(original.walk()):
            if isinstance(container, FloatContainer):
                container.floats = [
                    floating for floating in container.floats
                    if not isinstance(floating.content, (CompletionsMenu, MultiColumnCompletionsMenu))
                ]
        content = HSplit([
            ConditionalContainer(
                HSplit([
                    Window(
                        FormattedTextControl(self._welcome), dont_extend_height=True,
                        wrap_lines=False, always_hide_cursor=True,
                    ),
                    Window(height=1),
                ]),
                filter=Condition(lambda: console.shows_welcome and not prompt.app.is_done),
            ),
            *([ConditionalContainer(
                TranscriptWindow(output),
                filter=Condition(lambda: output.managed_screen and not console.shows_welcome),
            )] if output else []),
            preview,
            ConditionalContainer(
                Window(FormattedTextControl(self._header), height=1),
                filter=Condition(lambda: console.is_busy and not prompt.app.is_done),
            ),
            ConditionalContainer(
                Window(FormattedTextControl(
                    console.questions.fragments,
                    get_cursor_position=lambda: Point(0, console.questions.selected + 1)
                    if console.questions.current and console.questions.current.options else Point(0, 0),
                ), height=Dimension(weight=8), dont_extend_height=True, wrap_lines=True, always_hide_cursor=True),
                filter=Condition(lambda: console.questions.active and not prompt.app.is_done),
            ),
            Window(height=1, char="─", style="class:input.separator"),
            *root.children[:-1],
            Window(height=1, char="─", style="class:input.separator"),
            CompletionsMenu(
                max_height=6, scroll_offset=1,
                extra_filter=has_focus(prompt.default_buffer),
            ),
            root.children[-1],
        ])
        # The final column is a gutter, avoiding terminal autowrap at the edge.
        prompt.layout = Layout(VSplit([content, Window(width=1)]), original.current_window)
        prompt.app.layout = prompt.layout
        console.set_preview_listener(prompt.app.invalidate)

    def _welcome(self) -> ANSI:
        size = self.prompt.app.output.get_size()
        width = max(1, size.columns - 1)
        minimum_rows = 12
        input_rows = self._input_window.preferred_height(width, size.rows).preferred
        compact = (
            size.rows < minimum_rows + self._menu_height() + max(0, input_rows - 1)
            or width < 38
        )
        key = (width, compact)
        if key != self._welcome_key:
            self._welcome_cache = ANSI(self.console.welcome_ansi(width, compact=compact))
            self._welcome_key = key
        return self._welcome_cache

    def _header(self) -> FormattedText:
        return FormattedText([("class:status.busy", " " + self.console.activity)])

    def _menu_height(self) -> int:
        buffer = self.prompt.default_buffer
        return 6 if buffer.complete_state is not None or is_command_input(buffer.document) else 0

    def _text(self) -> ANSI:
        size = self.prompt.app.output.get_size()
        width = max(10, size.columns - 6)
        height = max(2, min(18, size.rows - 11 - self._menu_height() - len(self.console.subagent_status.splitlines())))
        if self.console.thinking:
            height = min(height, 5)
        key = (self.console.thinking or self.console.response, bool(self.console.thinking), width, height)
        if key != self._cache_key:
            lines = self.console.preview_ansi(width).splitlines()
            if len(lines) > height:
                if self.console.thinking:
                    lines = lines[-height:]
                else:
                    lines = ["… 较早内容将在生成完成后显示"] + lines[-(height - 1):]
            self._cache = ANSI("\n".join("    " + line for line in lines))
            self._cache_key = key
        return self._cache

    def close(self) -> None:
        self.console.questions.prompt = None
        self.console.set_preview_listener(None)
