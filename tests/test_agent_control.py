import asyncio
import json
import sys
import tempfile
import unittest
from io import StringIO
from pathlib import Path
from unittest.mock import patch

from prompt_toolkit.completion import CompleteEvent
from prompt_toolkit.document import Document
from pydantic import ValidationError

from citrus_code.agent.events import ToolExecutionStartEvent
from citrus_code.ai.events import DoneEvent
from citrus_code.ai.providers.fake import FakeProvider
from citrus_code.ai.types import (
    AssistantMessage, NotificationMessage, TextContent, ToolCall, ToolResultMessage, Usage,
)
from citrus_code.cli.commands import SlashCommandCompleter
from citrus_code.cli.main import parse_options, run_application
from citrus_code.cli.render import Console
from citrus_code.cli.terminal import InteractiveTerminal
from citrus_code.coding.agent_control import AgentControlTool
from citrus_code.coding.coding_session import CodingSession
from citrus_code.coding.history import get_pending_tool_calls
from citrus_code.coding.session import SessionManager
from citrus_code.coding.subagent import DelegateTool


class ParentAndChild(FakeProvider):
    """The child blocks in its first response until both steering messages are queued."""

    def __init__(self):
        super().__init__([], delay_seconds=0)
        self.parents = []
        self.children = []
        self.started = asyncio.Event()
        self.release = asyncio.Event()
        self.waiting = asyncio.Event()

    async def stream(self, model, context, options=None):
        if "agent" in {tool.name for tool in context.tools}:
            self.parents.append(context.model_copy(deep=True))
            if len(self.parents) == 1:
                blocks = [ToolCall(id="child", name="agent", arguments={"prompt": "inspect", "context": "keep JWT"})]
            elif len(self.parents) == 2:
                await self.started.wait()
                blocks = [ToolCall(id="send", name="agent_control", arguments={
                    "action": "send", "agent_id": 1, "message": "keep CSS",
                }), ToolCall(id="wait", name="agent_control", arguments={
                    "action": "wait", "agent_ids": [1],
                })]
            elif len(self.parents) == 3:
                self.waiting.set()
                blocks = [ToolCall(id="query", name="agent_control", arguments={"action": "status", "agent_id": 1})]
            else:
                blocks = [TextContent(text="received")]
        else:
            self.children.append(context.model_copy(deep=True))
            if len(self.children) == 1:
                self.started.set()
                await self.release.wait()
                blocks = [ToolCall(id="progress", name="update_progress", arguments={"steps": [
                    {"description": "inspect", "status": "completed"},
                    {"description": "review", "status": "in_progress"},
                ]})]
            else:
                blocks = [TextContent(text="child result")]
        reason = "toolUse" if isinstance(blocks[0], ToolCall) else "stop"
        yield DoneEvent(reason=reason, message=AssistantMessage(
            content=blocks, api=model.api, provider=model.provider, model=model.id, stop_reason=reason,
            usage=Usage(input_tokens=5, output_tokens=4, total_tokens=9), timestamp=0))


class ControlTest(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.provider = ParentAndChild()
        self.history = SessionManager.create(self.root, self.root / "parent.jsonl")
        self.session = CodingSession(self.provider, self.provider.get_models()[0], [], self.history)
        self.manager = self.session.subagents
        self.tool = AgentControlTool(self.manager)
        self.session.replace_tools([DelegateTool(self.session, self.root), self.tool])
        self.console = Console()
        self.console.rich.file = StringIO()
        self.ui = InteractiveTerminal(self.session, self.console)
        self.addAsyncCleanup(self.manager.close)

    async def call(self, action, **args):
        result = await self.tool.execute("control", {"action": action, **args})
        return json.loads(result.content[0].text)

    async def test_cli_registers_only_parent_tools_and_delivers_once(self):
        options = parse_options(["--fake", "--cwd", str(self.root), "parent only"])
        output = self.console.rich.file
        cli = sys.modules["citrus_code.cli.main"]
        with patch.object(cli, "FakeProvider", return_value=self.provider), \
                patch.object(cli, "Console", return_value=self.console):
            run = asyncio.create_task(run_application(options))
            try:
                for _ in range(250):
                    if "补充要求 #01" in output.getvalue():
                        break
                    await asyncio.sleep(0.02)
                self.assertIn("补充要求 #01", output.getvalue())
            finally:
                self.provider.release.set()
                self.assertEqual(await asyncio.wait_for(run, 10), 0)
        self.assertIn("等待子任务 #01", output.getvalue())
        self.assertNotIn("delivered_through", output.getvalue())
        self.assertEqual(self.provider.children[1].messages[-1].content, "keep CSS")
        for request in self.provider.parents:
            self.assertEqual([t.name for t in request.tools if t.name.startswith("agent")], ["agent", "agent_control"])
        for request in self.provider.children:
            self.assertFalse({"agent", "agent_control"} & {t.name for t in request.tools})
            self.assertNotIn("parent only", str(request.messages))
            self.assertIn("keep JWT", request.messages[1].content)

    async def test_steering_interrupts_wait_without_interrupting_child(self):
        waiting = asyncio.Event()

        async def parent():
            async for event in self.session.prompt("parent only"):
                if isinstance(event, ToolExecutionStartEvent) and event.call.id == "wait":
                    waiting.set()

        task = asyncio.create_task(parent())
        try:
            await asyncio.wait_for(waiting.wait(), 5)
            await self.ui._command("/agents send 1 keep HTML")
            status = await self.call("status", agent_id=1)
            self.assertEqual(status["messages"], {"sent": 2, "delivered_through": 0, "queued": 2})
            self.assertEqual(status["phase"], "requesting")
            self.assertNotIn("progress", status)
            await self.ui._command("/agents 1")
            self.assertIn("已送达 0/2", self.console.rich.file.getvalue())
            self.session.steer("review now")
            await asyncio.wait_for(self.provider.waiting.wait(), 5)
            request = self.provider.parents[2]
            self.assertEqual(request.messages[-1].content, "review now")
            wait = next(m for m in request.messages if isinstance(m, ToolResultMessage) and m.tool_call_id == "wait")
            self.assertEqual(json.loads(wait.content[0].text)["reason"], "steered")
            self.assertEqual(self.manager.get(1).status, "running")
        finally:
            self.provider.release.set()
            await asyncio.wait_for(task, 5)
        status = await self.call("status", agent_id=1)
        self.assertEqual(status["messages"]["delivered_through"], 2)
        self.assertEqual(status["turns"], 3)
        self.assertEqual(status["tool_calls"], 1)
        self.assertEqual(status["usage"]["total_tokens"], 27)
        self.assertEqual(status["progress"]["current"], "review")
        self.assertEqual(status["progress"]["completed"], 1)
        self.assertEqual(self.provider.children[1].messages[-1].content, "keep CSS")
        self.assertEqual(self.provider.children[2].messages[-1].content, "keep HTML")
        child = SessionManager.load(self.manager.get(1).path).build_context().messages
        self.assertFalse(get_pending_tool_calls(child))
        self.assertEqual([m.content for m in child if m.role == "user"][1:], ["keep CSS", "keep HTML"])
        self.assertEqual(sum(isinstance(m, NotificationMessage) for m in self.history.build_context().messages), 1)
        with self.assertRaises(ValueError):
            await self.ui._command("/agents send 1 late")

    async def test_wait_any_all_cancel_timeout_and_early_send(self):
        gates = [asyncio.Event() for _ in range(3)]
        received = []

        async def worker(record):
            record.attach(received.append)
            await gates[record.number - 1].wait()
            return "ok"

        for i in range(3):
            self.manager.spawn(str(i), self.root / str(i), True, worker)
        queued = await self.call("send", agent_id=1, message="early")
        self.assertEqual(queued, {"status": "queued", "agent_id": 1, "message_id": 1})
        self.assertEqual(len((await self.call("list"))["agents"]), 3)
        any_task = asyncio.create_task(self.call("wait", agent_ids=[1, 2], mode="any"))
        all_task = asyncio.create_task(self.call("wait", agent_ids=[1, 2]))
        await asyncio.sleep(0)
        self.assertEqual(received, ["early"])
        gates[2].set()
        await self.manager.join(3)
        self.assertFalse(any_task.done())
        gates[1].set()
        self.assertEqual((await asyncio.wait_for(any_task, 3))["reason"], "ready")
        self.assertFalse(all_task.done())
        timeout = await self.call("wait", agent_ids=[1], timeout=1)
        self.assertEqual(timeout["reason"], "timeout")
        self.assertEqual(self.manager.get(1).status, "running")
        cancelled = await self.call("cancel", agent_id=1)
        self.assertEqual(cancelled["status"], "cancelled")
        self.assertEqual(cancelled["messages"]["undelivered"], 1)
        self.assertEqual((await asyncio.wait_for(all_task, 3))["reason"], "ready")
        self.assertEqual(len(self.manager.drain()), 3)
        with self.assertRaises(ValueError):
            await self.call("cancel", agent_id=1)

    async def test_flat_schema_and_strict_actions(self):
        schema = self.tool.get_definition().parameters
        self.assertNotIn("oneOf", schema)
        self.assertNotIn("$defs", schema)
        self.assertEqual(schema["properties"]["action"]["enum"], ["list", "status", "send", "cancel", "wait"])
        for args in ({"action": "send", "agent_id": 1, "message": "  "},
                     {"action": "wait", "agent_ids": [1, 1]}, {"action": "wait", "agent_ids": []},
                     {"action": "wait", "agent_ids": [1], "timeout": 0},
                     {"action": "cancel", "agent_id": 1, "message": "oops"},
                     {"action": "list", "agent_id": 1}, {"action": "status", "agent_id": True},
                     {"action": "apply", "agent_id": 2}):
            with self.subTest(args=args), self.assertRaises(ValidationError):
                await self.tool.execute("invalid", args)
        with self.assertRaises(ValueError):
            await self.call("wait", agent_ids=[999])
        completer = SlashCommandCompleter(agents=lambda action: [("1", "running")] if action == "send" else [])
        items = list(completer.get_completions(Document("/agents send "), CompleteEvent()))
        self.assertEqual([c.text for c in items], ["1 "])
