import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from citrus_code.agent.events import ToolExecutionEndEvent
from citrus_code.ai.events import DoneEvent
from citrus_code.ai.providers.fake import FakeProvider
from citrus_code.ai.types import AssistantMessage, TextContent, ToolCall, ToolResultMessage, UserMessage
from citrus_code.coding.coding_session import CodingSession
from citrus_code.coding.compaction.controller import select_retained_entries
from citrus_code.coding.progress import ProgressTool, parse_progress
from citrus_code.coding.session import ContextMessageEntry, SessionManager, SessionMessageEntry
from citrus_code.coding.session.recovery import recover_interrupted_task, recover_pending_tools
from citrus_code.coding.history import get_pending_tool_calls
from citrus_code.cli.render import Console
from citrus_code.cli.terminal import InteractiveTerminal


class ProgressProvider(FakeProvider):
    async def stream(self, model, context, options=None):
        message = AssistantMessage(
            content=[ToolCall(id="progress1", name="update_progress", arguments={"steps": [
                {"description": "定位问题", "status": "completed"},
                {"description": "修改代码", "status": "in_progress"},
                {"description": "运行测试", "status": "pending"},
            ]})], api=model.api, provider=model.provider, model=model.id,
            usage=None, stop_reason="toolUse", timestamp=0,
        )
        yield DoneEvent(reason="toolUse", message=message)


class TaskProgressTest(unittest.IsolatedAsyncioTestCase):
    async def test_failed_progress_result_write_never_updates_persisted_progress(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "session.jsonl"
            manager = SessionManager.create(Path(folder), path)
            provider = ProgressProvider([], delay_seconds=0)
            session = CodingSession(provider, provider.get_models()[0], [], manager, auto_compact=False)
            append = manager._store.append

            def fail_result(entry):
                if isinstance(entry, SessionMessageEntry) and isinstance(entry.message, ToolResultMessage):
                    raise OSError("storage failure")
                append(entry)

            with patch.object(manager._store, "append", side_effect=fail_result):
                with self.assertRaises(OSError):
                    async for _ in session.prompt("修复问题"):
                        pass
            restored = SessionManager.load(path)
            self.assertIsNone(restored.current_progress())
            self.assertEqual(recover_pending_tools(restored), 1)
            self.assertIsNone(restored.current_progress())

    async def test_progress_survives_interruption_and_continuation(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "session.jsonl"
            manager = SessionManager.create(Path(folder), path)
            provider = ProgressProvider([], delay_seconds=0)
            session = CodingSession(provider, provider.get_models()[0], [], manager, auto_compact=False)
            stream = session.prompt("修复问题")
            try:
                async for event in stream:
                    if isinstance(event, ToolExecutionEndEvent):
                        break
            finally:
                await stream.aclose()
            restored = SessionManager.load(path)
            self.assertEqual(restored.current_progress().steps[1].status, "in_progress")
            self.assertTrue(recover_interrupted_task(restored))
            fake = FakeProvider(["完成"], delay_seconds=0)
            continued = CodingSession(fake, fake.get_models()[0], [], restored, auto_compact=False)
            async for _ in continued.prompt("继续", continuation=True):
                pass
            again = SessionManager.load(path)
            self.assertEqual(again.current_task(), ("修复问题", "stop"))
            self.assertEqual(again.current_progress().steps[1].description, "修改代码")
            async for _ in continued.prompt("新的简单任务"):
                pass
            self.assertIsNone(SessionManager.load(path).current_progress())

    async def test_progress_validation_and_tool_result(self):
        tool = ProgressTool()
        result = await tool.execute("x", {"steps": [{"description": "测试", "status": "pending"}]})
        self.assertIn("pending", result.content[0].text)
        with self.assertRaises(ValueError):
            await tool.execute("x", {"steps": [
                {"description": "一", "status": "in_progress"},
                {"description": "二", "status": "in_progress"},
            ]})

    async def test_status_bar_displays_current_progress(self):
        with tempfile.TemporaryDirectory() as folder:
            manager = SessionManager.create(Path(folder), Path(folder) / "session.jsonl")
            provider = FakeProvider([], delay_seconds=0)
            session = CodingSession(provider, provider.get_models()[0], [], manager, auto_compact=False)
            console = Console()
            result = await ProgressTool().execute("x", {"steps": [
                {"description": "定位问题", "status": "completed"},
                {"description": "修改代码", "status": "in_progress"},
            ]})
            message = ToolResultMessage(tool_call_id="x", tool_name="update_progress", content=result.content,
                                        is_error=False, timestamp=1)
            console.set_progress(parse_progress(message))
            toolbar = InteractiveTerminal(session, console)._toolbar()
            text = "".join(fragment[1] for fragment in toolbar)
            self.assertIn("1/2", text)
            self.assertIn("修改代码", text)

    async def test_progress_is_scoped_to_branch(self):
        with tempfile.TemporaryDirectory() as folder:
            manager = SessionManager.create(Path(folder), Path(folder) / "session.jsonl")
            root = manager.append_message(UserMessage(content="任务", timestamp=1), task_start=True)
            result = await ProgressTool().execute("x", {"steps": [{"description": "检查", "status": "pending"}]})
            manager.append_message(ToolResultMessage(tool_call_id="x", tool_name="update_progress",
                                                     content=result.content, is_error=False, timestamp=2))
            self.assertIsNotNone(manager.current_progress())
            manager.checkout(root)
            self.assertIsNone(manager.current_progress())

    async def test_compaction_retains_complete_progress_tool_batch(self):
        result = await ProgressTool().execute("p", {"steps": [{"description": "检查", "status": "pending"}]})
        entries = [ContextMessageEntry(id="user", message=UserMessage(content="任务", timestamp=1), task_start=True)]
        entries.append(ContextMessageEntry(id="progress_call", message=AssistantMessage(
            content=[ToolCall(id="p", name="update_progress", arguments={}),
                     ToolCall(id="r", name="read", arguments={})], api="fake", provider="fake", model="fake-text",
            usage=None, stop_reason="toolUse", timestamp=2)))
        entries.append(ContextMessageEntry(id="progress_result", message=ToolResultMessage(
            tool_call_id="p", tool_name="update_progress", content=result.content, is_error=False, timestamp=3)))
        entries.append(ContextMessageEntry(id="other_result", message=ToolResultMessage(
            tool_call_id="r", tool_name="read", content=[TextContent(text="ok")], is_error=False, timestamp=4)))
        for index in range(7):
            entries.append(ContextMessageEntry(id=f"later{index}", message=AssistantMessage(
                content=[TextContent(text="内容")], api="fake", provider="fake", model="fake-text",
                usage=None, stop_reason="stop", timestamp=5 + index)))
        retained = select_retained_entries(entries)
        self.assertTrue({"progress_call", "progress_result", "other_result"}.issubset(retained))
        self.assertEqual(get_pending_tool_calls([item.message for item in entries if item.id in retained]), [])


if __name__ == "__main__":
    unittest.main()
