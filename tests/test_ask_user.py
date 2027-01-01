import asyncio
import json
import unittest
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from prompt_toolkit.application import create_app_session
from prompt_toolkit.data_structures import Point
from prompt_toolkit.formatted_text.utils import fragment_list_to_text
from prompt_toolkit.input import create_pipe_input
from prompt_toolkit.mouse_events import MouseButton, MouseEvent, MouseEventType
from prompt_toolkit.output import DummyOutput
from pydantic import ValidationError

from citrus_code.ai.events import DoneEvent
from citrus_code.ai.providers.fake import FakeProvider
from citrus_code.ai.types import AssistantMessage, ToolCall, TextContent, UserMessage
from citrus_code.cli.prompts import build_system_prompt
from citrus_code.cli.render import Console
from citrus_code.cli.terminal import InteractiveTerminal
from citrus_code.coding.ask_user import AskArguments, AskUserTool, QUESTION_TIMEOUT
from citrus_code.coding.coding_session import CodingSession
from citrus_code.coding.compaction.controller import select_retained_entries
from citrus_code.coding.session import SessionManager
from citrus_code.coding.session.recovery import recover_pending_tools

QUESTIONS = [
    {"question": "部署到哪里？", "options": ["本机", "测试环境"], "recommended": 2},
    {"question": "选择主题", "options": ["浅色", "深色"]},
    {"question": "输出目录？"},
]


class AskingProvider(FakeProvider):
    def __init__(self):
        super().__init__([])
        self.requests = []

    async def stream(self, model, context, options=None):
        self.requests.append(context)
        first = len(self.requests) == 1
        call = ToolCall(id="choice", name="ask_user", arguments={"questions": QUESTIONS})
        reason = "toolUse" if first else "stop"
        yield DoneEvent(reason=reason, message=AssistantMessage(
            content=[call] if first else [TextContent(text="已记录")],
            model=model.id, provider=model.provider, api=model.api, timestamp=0, usage=None, stop_reason=reason,
        ))


class AskTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        terminal_mode = patch("prompt_toolkit.shortcuts.prompt.is_dumb_terminal", return_value=False)
        terminal_mode.start()
        self.addCleanup(terminal_mode.stop)
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        root = Path(folder.name)
        self.path = root / "session.jsonl"
        self.console = Console()
        self.console.rich.file = StringIO()
        self.panel = self.console.questions
        self.tool = AskUserTool(self.panel.ask)
        self.provider = AskingProvider()
        self.session = CodingSession(self.provider, self.provider.get_models()[0], [self.tool],
                                     SessionManager.create(root, self.path))
        self.terminal = InteractiveTerminal(self.session, self.console)

    def test_schema_and_prompt(self):
        self.assertEqual(QUESTION_TIMEOUT, 150)
        definition = self.tool.get_definition()
        self.assertEqual(definition.parameters["properties"]["questions"]["maxItems"], 3)
        self.assertIn("ask_user", build_system_prompt(Path.cwd(), ["ask_user"], [], model_id="test"))
        self.assertNotIn("ask_user", build_system_prompt(Path.cwd(), [], [], model_id="test"))
        for items in ([], QUESTIONS * 2, [{"question": "  "}], [dict(QUESTIONS[0], recommended=3)],
                      [dict(QUESTIONS[1], options=["a", "a"])], [{"question": "x", "recommended": 1}]):
            with self.assertRaises(ValidationError):
                AskArguments(questions=items)

    async def test_each_question_gets_its_own_timeout(self):
        deadlines = []

        async def ask(question, number, total, deadline):
            self.assertEqual(total, 3)
            deadlines.append(deadline)
            if number < 3:
                await asyncio.Event().wait()
            return "last"

        with patch("citrus_code.coding.ask_user.QUESTION_TIMEOUT", 0.05):
            result = await AskUserTool(ask).execute("id", {"questions": QUESTIONS})
        self.assertGreaterEqual(deadlines[2] - deadlines[0], 0.09)
        data = json.loads(result.content[0].text)
        self.assertEqual([r["answer"] for r in data["responses"]], [None, None, "last"])
        self.assertEqual(data["responses"][0]["status"], "timed_out")
        self.assertIn("自行判断", data["instruction"])
        self.assertFalse(result.is_error)

    async def wait_for(self, condition):
        for _ in range(200):
            if condition():
                return
            await asyncio.sleep(0.02)
        self.fail(f"terminal timed out: {self.panel.current}, {self.session.session_manager.current_task()}")

    async def drive(self, interact, reason="stop"):
        with create_pipe_input() as pipe, create_app_session(input=pipe, output=DummyOutput()):
            runner = asyncio.create_task(self.terminal.run())
            try:
                await self.wait_for(lambda: self.panel.prompt and self.panel.prompt.app.is_running)
                pipe.send_text("configure\r")
                await self.wait_for(lambda: self.panel.active)
                await interact(pipe)
                await self.wait_for(lambda: self.terminal._active is None)
                self.assertEqual(self.session.session_manager.current_task(), ("configure", reason))
                self.assertFalse(self.panel.active)
            finally:
                pipe.send_text("/exit\r")
                self.assertEqual(await asyncio.wait_for(runner, 5), 0)

    async def test_keyboard_text_and_restore(self):
        async def interact(pipe):
            self.assertIn("1/3", self.console.activity)
            self.assertIn("测试环境  推荐", fragment_list_to_text(self.panel.fragments()))
            def screen_text():
                screen = self.panel.prompt.app.renderer.last_rendered_screen
                if screen is None:
                    return ""
                return "\n".join("".join(row[i].char for i in sorted(row)) for row in screen.data_buffer.values())

            await self.wait_for(lambda: "等待回答" in screen_text())
            self.assertIn("部署到哪里", screen_text())
            self.assertIn("推荐", screen_text())
            pipe.send_text("\r")
            await self.wait_for(lambda: self.panel.active and "2/3" in self.console.activity)
            pipe.send_text("\x1b[B\r")
            await self.wait_for(lambda: self.panel.active and "3/3" in self.console.activity)
            pipe.send_text("/tmp/custom\r")

        await self.drive(interact)
        context = self.provider.requests[-1]
        self.assertEqual([m.role for m in context.messages], ["user", "assistant", "toolResult"])
        result = context.messages[-1]
        self.assertEqual(result.tool_call_id, "choice")
        responses = json.loads(result.content[0].text)["responses"]
        self.assertEqual([r["answer"] for r in responses], ["测试环境", "深色", "/tmp/custom"])
        self.assertFalse(self.session.has_queued_messages())
        stored = SessionManager.load(self.path)
        restored = CodingSession(self.provider, self.session.model, [self.tool], stored)
        self.console.restore_last_turn(restored)
        self.assertIn("/tmp/custom", self.console.rich.file.getvalue())
        self.assertEqual(len(self.provider.requests), 2)

        # Even when only the final reply fits, keep this task's complete Q&A.
        entries = stored.get_context_entries()
        exchange = {entries[1].id, entries[2].id}
        self.assertTrue(exchange.issubset(select_retained_entries(entries, recent_budget=1)))
        stored.append_message(UserMessage(content="new task", timestamp=1), task_start=True)
        self.assertTrue(exchange.isdisjoint(select_retained_entries(stored.get_context_entries(), recent_budget=1)))

    async def test_click_timeout_then_text(self):
        async def interact(pipe):
            click = next(item[2] for item in self.panel.fragments() if "本机" in item[1])
            for action in [MouseEventType.MOUSE_DOWN, MouseEventType.MOUSE_UP]:
                click(MouseEvent(Point(3, 1), action, MouseButton.LEFT, frozenset()))
            await self.wait_for(lambda: self.panel.active and "2/3" in self.console.activity)
            pipe.send_text("unsubmitted")
            await self.wait_for(lambda: self.panel.active and "3/3" in self.console.activity)
            self.assertEqual(self.panel.prompt.default_buffer.text, "")
            pipe.send_text("out\r")

        with patch("citrus_code.coding.ask_user.QUESTION_TIMEOUT", 0.6):
            await self.drive(interact)
        result = self.provider.requests[-1].messages[-1]
        self.assertEqual([r["answer"] for r in json.loads(result.content[0].text)["responses"]],
                         ["本机", None, "out"])

    async def test_ctrl_c_cancels_question(self):
        async def interact(pipe):
            pipe.send_text("\x03")

        await self.drive(interact, "aborted")
        self.assertEqual(len(self.provider.requests), 1)
        self.assertTrue(self.session.session_manager.build_context().messages[-1].is_error)

    async def test_custom_answer_overrides_recommendation_and_restores_draft(self):
        with create_pipe_input() as pipe, create_app_session(input=pipe, output=DummyOutput()):
            runner = asyncio.create_task(self.terminal.run())
            try:
                await self.wait_for(lambda: self.panel.prompt and self.panel.prompt.app.is_running)
                pipe.send_text("draft")
                buffer = self.panel.prompt.default_buffer
                await self.wait_for(lambda: buffer.text == "draft")
                asking = asyncio.create_task(self.tool.execute("choice", {"questions": QUESTIONS[:2]}))
                await self.wait_for(lambda: self.panel.active)
                pipe.send_text("other environment\r")
                await self.wait_for(lambda: self.panel.current and self.panel.current.question == "选择主题")
                pipe.send_text("2\r")
                result = await asyncio.wait_for(asking, 3)
                self.assertEqual([r["answer"] for r in json.loads(result.content[0].text)["responses"]],
                                 ["other environment", "深色"])
                self.assertEqual(buffer.text, "draft")
                self.assertFalse(self.provider.requests)
            finally:
                self.panel.prompt.default_buffer.reset()
                pipe.send_text("/exit\r")
                self.assertEqual(await asyncio.wait_for(runner, 5), 0)

    async def test_crash_does_not_invent_consent(self):
        manager = self.session.session_manager
        event = await self.provider.stream(self.session.model, None).__anext__()
        manager.append_message(event.message)
        manager.append_runtime("tool_intent", call_id="choice")
        self.assertEqual(recover_pending_tools(manager), 1)
        result = manager.build_context().messages[-1]
        self.assertTrue(result.is_error)
        self.assertIn("未收到完整答复", result.content[0].text)
