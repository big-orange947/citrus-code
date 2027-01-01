"""Interactive questions share the prompt renderer and never read stdin directly."""
import asyncio
import math
from typing import Optional

from prompt_toolkit import PromptSession
from prompt_toolkit.formatted_text import FormattedText
from prompt_toolkit.mouse_events import MouseButton, MouseEvent, MouseEventType

from ..coding.ask_user import Question


class QuestionPanel:
    def __init__(self) -> None:
        self.prompt: Optional[PromptSession[str]] = None
        self.current: Optional[Question] = None
        self._reply: Optional[asyncio.Future[str]] = None
        self._deadline = 0.0
        self._number = 0
        self._total = 0
        self.selected = 0
        self._pressed: Optional[int] = None

    @property
    def active(self) -> bool:
        return self.current is not None

    @property
    def title(self) -> str:
        seconds = max(0, math.ceil(self._deadline - asyncio.get_running_loop().time()))
        return f"等待回答  {self._number}/{self._total}  ·  {seconds}s 后由 Agent 决定"

    async def ask(self, question: Question, number: int, total: int, deadline: float) -> str:
        if self.prompt is None or self.active:
            raise RuntimeError("当前终端无法接收问题")
        prompt = self.prompt
        buffer = prompt.default_buffer
        draft = buffer.document
        placeholder, suggestions = prompt.placeholder, prompt.auto_suggest
        self.current = question
        self._number, self._total, self._deadline = number, total, deadline
        self.selected = (question.recommended or 1) - 1
        self._pressed = None
        self._reply = asyncio.get_running_loop().create_future()
        try:
            buffer.reset()
            prompt.auto_suggest = None
            hint = "↑↓ 选择后按 Enter，或直接输入回答" if question.options else "输入回答后按 Enter"
            prompt.placeholder = FormattedText([("class:placeholder", hint)])
            prompt.app.invalidate()
            return await self._reply
        finally:
            self.current = self._reply = None
            prompt.placeholder, prompt.auto_suggest = placeholder, suggestions
            buffer.reset(document=draft)
            prompt.app.invalidate()

    def move(self, step: int) -> None:
        if self.current and self.current.options:
            self.selected = (self.selected + step) % len(self.current.options)

    def submit(self, text: str) -> bool:
        question, reply = self.current, self._reply
        if not question or not reply or reply.done() or asyncio.get_running_loop().time() >= self._deadline:
            return False
        value = text.strip()
        if question.options:
            if not value:
                value = question.options[self.selected]
            elif value in ("1", "2", "3", "4", "5") and int(value) <= len(question.options):
                value = question.options[int(value) - 1]
        if not value:
            return False
        reply.set_result(value)
        return True

    def fragments(self) -> FormattedText:
        question, reply = self.current, self._reply
        if question is None:
            return FormattedText()

        def on_click(index: int):
            def click(event: MouseEvent):
                if event.event_type == MouseEventType.MOUSE_DOWN and event.button == MouseButton.LEFT:
                    self._pressed = index
                    return None
                pressed, self._pressed = self._pressed, None
                if (event.event_type == MouseEventType.MOUSE_UP and pressed == index and not event.modifiers
                        and event.button in (MouseButton.LEFT, MouseButton.NONE, MouseButton.UNKNOWN)
                        and self._reply is reply and self.prompt and not self.prompt.default_buffer.text):
                    self.selected = index
                    self.submit("")
                    return None
                return NotImplemented
            return click

        parts = FormattedText([("class:status.model bold", "  " + question.question)])
        for i, label in enumerate(question.options):
            handler = on_click(i)
            chosen = i == self.selected
            marker = "›" if chosen else " "
            style = "class:prompt" if chosen else "class:status.model"
            parts.append((style, f"\n  {marker} {i+1}. {label}", handler))
            if i + 1 == question.recommended:
                parts.append(("class:status", "  推荐", handler))
        return parts
