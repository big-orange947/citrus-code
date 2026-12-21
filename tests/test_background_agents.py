import asyncio
import json
import sys
import tempfile
import unittest
from io import StringIO
from pathlib import Path
from unittest.mock import patch

from prompt_toolkit.application import create_app_session
from prompt_toolkit.completion import CompleteEvent
from prompt_toolkit.document import Document
from prompt_toolkit.input import create_pipe_input
from prompt_toolkit.output import DummyOutput

from citrus_code.agent.events import BackgroundWaitEvent, MessageAcceptedEvent
from citrus_code.ai.events import DoneEvent
from citrus_code.ai.providers.fake import FakeProvider
from citrus_code.ai.types import (
    AssistantMessage, NotificationMessage, TextContent, ToolCall, ToolResultMessage, Usage, UserMessage,
)
from citrus_code.cli.commands import SlashCommandCompleter
from citrus_code.cli.render import Console
from citrus_code.cli.terminal import InteractiveTerminal
from citrus_code.coding.coding_session import CodingSession
from citrus_code.coding.history import get_pending_tool_calls
from citrus_code.coding.session import SessionManager
from citrus_code.coding.session.recovery import recover_interrupted_task, recover_pending_tools
from citrus_code.coding.subagent import DelegateTool
from citrus_code.coding.tools import ReadTool


class Script(FakeProvider):
    """Child requests block until the test explicitly releases them."""

    def __init__(self, count=1, background=True):
        super().__init__([], delay_seconds=0)
        self.count = count
        self.background = background
        self.parents = []
        self.children = []
        self.ready = asyncio.Event()
        self.release = asyncio.Event()
        self.active = 0
        self.fail = False
        self.parent_read = False

    async def stream(self, model, context, options=None):
        if "agent" in {t.name for t in context.tools}:
            self.parents.append(context)
            if len(self.parents) == 1:
                blocks = [ToolCall(id=f"c{i}", name="agent", arguments={
                    "description": f"模块 {i}", "prompt": f"调查模块 {i}", "background": self.background,
                }) for i in range(self.count)]
                reason = "toolUse"
            elif self.parent_read and len(self.parents) == 2:
                blocks = [ToolCall(id="read", name="read", arguments={"path": "entry.py"})]
                reason = "toolUse"
            else:
                blocks = [TextContent(text="已经汇总" if "子智能体" in str(context.messages) else "暂时等待")]
                reason = "stop"
        else:
            self.children.append(context)
            self.active += 1
            if self.active == min(self.count, 5):
                self.ready.set()
            try:
                await self.release.wait()
                if self.fail:
                    raise RuntimeError("failed child")
            finally:
                self.active -= 1
            blocks = [TextContent(text="子任务证据 " + context.messages[-1].content)]
            reason = "stop"
        yield DoneEvent(reason=reason, message=AssistantMessage(
            content=blocks, api=model.api, provider=model.provider, model=model.id,
            usage=Usage(input_tokens=5, output_tokens=3, total_tokens=8), stop_reason=reason, timestamp=0,
        ))


class BackgroundTest(unittest.IsolatedAsyncioTestCase):
    def setup_session(self, count=1, background=True, max_turns=None):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.script = Script(count, background)
        self.manager = SessionManager.create(self.root, self.root / "main.jsonl")
        self.session = CodingSession(self.script, self.script.get_models()[0], [], self.manager,
                                     auto_compact=False, max_turns=max_turns)
        self.session.replace_tools([DelegateTool(self.session, self.root)])
        self.console = Console()
        self.output = StringIO()
        self.console.rich.file = self.output
        self.session.subagents.listener = self.console.child_changed
        self.ui = InteractiveTerminal(self.session, self.console)
        self.waiting = asyncio.Event()

    async def run_parent(self):
        events = []
        async for event in self.session.prompt("主任务"):
            self.console.event(event)
            events.append(event)
            if isinstance(event, BackgroundWaitEvent):
                self.waiting.set()
        return events

    async def start(self):
        task = asyncio.create_task(self.run_parent())
        await asyncio.wait_for(self.script.ready.wait(), 5)
        return task

    def check_history(self):
        loaded = SessionManager.load(self.manager.file_path)
        history = loaded.build_context().messages
        self.assertEqual(history, self.session.agent.state.messages)
        self.assertFalse(get_pending_tool_calls(history))
        self.assertFalse(self.session.subagents.pending())
        self.assertEqual(self.script.active, 0)
        return [m for m in history if isinstance(m, NotificationMessage)]

    async def test_parent_continues_while_children_are_blocked_then_joins_once(self):
        self.setup_session(2)
        task = await self.start()
        await asyncio.wait_for(self.waiting.wait(), 5)
        self.assertEqual(len(self.script.parents), 2)
        self.assertEqual(self.script.active, 2)
        self.assertFalse(task.done())
        self.assertEqual(self.console.subagent_status.count("运行中"), 2)
        self.assertNotIn("暂时等待", self.output.getvalue())
        for child in self.script.children:
            self.assertNotIn("主任务", str(child.messages))
            self.assertEqual({t.name for t in child.tools}, {"read", "find", "grep", "ls", "update_progress"})
        self.script.release.set()
        events = await asyncio.wait_for(task, 5)
        self.assertEqual(events[-1].reason, "stop")
        self.assertEqual(len(self.script.parents), 3)
        received = self.script.parents[-1].messages[-2:]
        self.assertTrue(all(isinstance(m, UserMessage) and "子任务证据" in m.content for m in received))
        self.assertEqual(len([e for e in events if isinstance(e, MessageAcceptedEvent) and e.source == "background"]), 2)
        self.assertEqual(len(self.check_history()), 2)
        self.assertEqual(self.manager.current_task(), ("主任务", "stop"))
        self.assertEqual(self.console.subagent_status, "")
        self.assertNotIn("子任务证据", self.output.getvalue())
        await self.ui._command("/agents 1")
        self.assertIn("子任务证据", self.output.getvalue())
        self.assertIn("8 tokens", self.output.getvalue())

    async def test_parent_reads_while_child_waits_and_follow_up_runs_last(self):
        self.setup_session()
        self.script.parent_read = True
        (self.root / "entry.py").write_text("entry_point = 42", encoding="utf-8")
        self.session.replace_tools([DelegateTool(self.session, self.root), ReadTool(self.root)])
        task = await self.start()
        await asyncio.wait_for(self.waiting.wait(), 5)
        self.assertEqual(self.script.active, 1)
        self.assertIn("entry_point = 42", str(self.script.parents[-1].messages[-1]))
        self.session.follow_up("下个任务")
        self.script.release.set()
        await asyncio.wait_for(task, 5)
        self.assertIn("子任务证据", self.script.parents[-2].messages[-1].content)
        self.assertEqual(self.script.parents[-1].messages[-1].content, "下个任务")
        self.assertEqual(len(self.check_history()), 1)

    async def test_interactive_agent_menu_opens_selected_details(self):
        self.setup_session()
        self.script.release.set()
        await self.run_parent()
        opened = asyncio.Event()
        display = self.console.child_details

        def show(record):
            display(record)
            opened.set()

        with create_pipe_input() as pipe, create_app_session(input=pipe, output=DummyOutput()), \
                patch.object(self.console, "child_details", side_effect=show), \
                patch("citrus_code.cli.terminal.is_dumb_terminal", return_value=False), \
                patch.object(sys.modules["prompt_toolkit.shortcuts.prompt"], "is_dumb_terminal", return_value=False):
            terminal = asyncio.create_task(self.ui.run())
            try:
                pipe.send_text("/agents\r")
                for _ in range(100):
                    await asyncio.sleep(0.02)
                    if terminal.done():
                        await terminal
                    if self.console.rich.file is not self.output:
                        state = self.console.rich.file.prompt.default_buffer.complete_state
                        if state and state.current_completion and state.current_completion.text == "1":
                            break
                else:
                    self.fail("No agent selected in the menu")
                pipe.send_text("\r")
                await asyncio.wait_for(opened.wait(), 5)
            finally:
                pipe.send_text("/quit\r")
                await asyncio.wait_for(terminal, 5)

    async def test_cancel_one_preserves_sibling_and_cap(self):
        self.setup_session(6)
        task = await self.start()
        await asyncio.wait_for(self.waiting.wait(), 5)
        receipts = [m for m in self.script.parents[1].messages if isinstance(m, ToolResultMessage)]
        self.assertEqual(len(receipts), 6)
        self.assertEqual(sum(m.is_error for m in receipts), 1)
        self.assertEqual(len(self.session.subagents.list()), 5)
        with patch("citrus_code.cli.terminal.is_dumb_terminal", return_value=True):
            await self.ui._command("/agents")
            self.assertIn("○  #02   运行中", self.output.getvalue())
        await self.ui._command("/agents cancel 2")
        self.assertEqual(self.script.active, 4)
        self.assertFalse(task.done())
        self.assertEqual(self.session.subagents.get(2).status, "cancelled")
        with self.assertRaises(ValueError):
            await self.ui._command("/agents cancel 2")
        self.script.release.set()
        await asyncio.wait_for(task, 5)
        notices = self.check_history()
        self.assertEqual(sum("cancelled" in m.content for m in notices), 1)
        self.assertEqual(sum("completed" in m.content for m in notices), 4)

    async def test_steering_wakes_join_and_abort_closes_children(self):
        self.setup_session(2)
        task = await self.start()
        await asyncio.wait_for(self.waiting.wait(), 5)
        self.waiting.clear()
        self.session.steer("补充说明")
        await asyncio.wait_for(self.waiting.wait(), 5)
        self.assertEqual(self.script.parents[-1].messages[-1].content, "补充说明")
        self.session.abort()
        events = await asyncio.wait_for(task, 5)
        self.assertEqual(events[-1].reason, "aborted")
        self.assertEqual(len(self.check_history()), 2)
        self.assertTrue(all(r.status == "cancelled" for r in self.session.subagents.list()))

    async def test_foreground_joins_without_duplicate_notification(self):
        self.setup_session(background=False)
        task = await self.start()
        self.assertEqual(len(self.script.parents), 1)
        self.script.release.set()
        await asyncio.wait_for(task, 5)
        self.assertEqual(self.check_history(), [])
        self.assertIn("子任务证据", str(self.script.parents[1].messages[-1]))

    async def test_foreground_cancel_returns_tool_error(self):
        self.setup_session(background=False)
        task = await self.start()
        await self.ui._command("/agents cancel 1")
        events = await asyncio.wait_for(task, 5)
        self.assertEqual(events[-1].reason, "stop")
        self.assertTrue(self.script.parents[1].messages[-1].is_error)
        self.assertEqual(self.check_history(), [])

    async def test_worker_error_and_no_notification_leak(self):
        self.setup_session()
        self.script.fail = True
        self.script.release.set()
        await asyncio.wait_for(self.run_parent(), 5)
        self.assertEqual(self.session.subagents.get(1).status, "failed")
        self.assertIn("failed", self.check_history()[0].content)
        await self.run_parent()
        self.assertEqual(len(self.check_history()), 1)

    async def test_max_turns_does_not_report_success_or_orphan_worker(self):
        self.setup_session(max_turns=2)
        events = await asyncio.wait_for(self.run_parent(), 5)
        self.assertEqual(events[-1].reason, "max_turns")
        self.assertEqual(self.check_history()[0].content.count("cancelled"), 1)

    async def test_recover_completed_child_after_receipt_before_delivery(self):
        self.setup_session()
        original = self.manager.append_message

        def fail_delivery(message, **kwargs):
            if isinstance(message, NotificationMessage):
                raise OSError("disk full")
            return original(message, **kwargs)

        with patch.object(self.manager, "append_message", side_effect=fail_delivery):
            task = await self.start()
            await asyncio.wait_for(self.waiting.wait(), 5)
            self.script.release.set()
            with self.assertRaises(OSError):
                await asyncio.wait_for(task, 5)
        loaded = SessionManager.load(self.manager.file_path)
        self.assertEqual(recover_pending_tools(loaded), 0)
        self.assertTrue(recover_interrupted_task(loaded))
        self.assertFalse(recover_interrupted_task(loaded))
        notices = [m for m in loaded.build_context().messages if isinstance(m, NotificationMessage)]
        self.assertEqual(len(notices), 1)
        self.assertIn("子任务证据", notices[0].content)
        self.assertEqual(loaded.current_task(), ("主任务", "interrupted"))
        self.assertEqual(len(self.script.children), 1)

    async def test_aclose_at_start_receipt_cancels_and_recovers_as_unknown(self):
        self.setup_session()
        stream = self.session.prompt("主任务")
        async for event in stream:
            if event.type == "tool_execution_end":
                self.assertEqual(json.loads(event.result.message.content[0].text)["status"], "running")
                break
        await stream.aclose()
        self.assertEqual(self.script.active, 0)
        self.assertFalse(self.session.subagents.pending())
        loaded = SessionManager.load(self.manager.file_path)
        self.assertTrue(recover_interrupted_task(loaded))
        self.assertIn("interrupted", loaded.build_context().messages[-1].content)

    def test_completion(self):
        completer = SlashCommandCompleter(agents=lambda action: [("1", "进行中")] if action == "cancel" else [("2", "完成")])
        for prefix, expected in (("/agents ", "2"), ("/agents cancel ", "1"), ("/agents diff ", "2"), ("/agents apply ", "2")):
            items = list(completer.get_completions(Document(prefix), CompleteEvent()))
            self.assertEqual([item.text for item in items], [expected])
