import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import AsyncMock, patch

from citrus_code.ai.providers.fake import FakeProvider
from citrus_code.ai.events import DoneEvent
from citrus_code.agent.tool_runner import ToolRunner
from citrus_code.ai.types import AssistantMessage, ToolCall, UserMessage
from citrus_code.coding.coding_session import CodingSession
from citrus_code.coding.session import SessionManager
from citrus_code.coding.session.recovery import recover_interrupted_task, recover_pending_tools


class DurableSessionTest(unittest.IsolatedAsyncioTestCase):
    async def test_failed_intent_write_stops_before_tool_execution(self):
        class ToolCallProvider(FakeProvider):
            async def stream(self, model, context, options=None):
                message = AssistantMessage(
                    content=[ToolCall(id="call1", name="write", arguments={})],
                    api=model.api, provider=model.provider, model=model.id,
                    usage=None, stop_reason="toolUse", timestamp=0,
                )
                yield DoneEvent(reason="toolUse", message=message)

        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "session.jsonl"
            manager = SessionManager.create(Path(folder), path)
            provider = ToolCallProvider([], delay_seconds=0)
            session = CodingSession(provider, provider.get_models()[0], [], manager, auto_compact=False)
            with patch.object(manager, "append_runtime", side_effect=OSError("disk failed")), \
                    patch.object(ToolRunner, "execute", new_callable=AsyncMock) as execute:
                with self.assertRaises(OSError):
                    async for _ in session.prompt("task"):
                        pass
                execute.assert_not_awaited()
            restored = SessionManager.load(path)
            self.assertEqual(recover_pending_tools(restored), 1)
            self.assertIn("not executed", restored.build_context().messages[-1].content[0].text)

    async def test_completed_task_survives_restart_without_changing_context(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "session.jsonl"
            manager = SessionManager.create(Path(folder), path)
            provider = FakeProvider(["ok"], delay_seconds=0)
            session = CodingSession(provider, provider.get_models()[0], [], manager, auto_compact=False)
            async for _ in session.prompt("hello"):
                pass
            restored = SessionManager.load(path)
            self.assertEqual(restored.current_task(), ("hello", "stop"))
            self.assertEqual(restored.build_context(), manager.build_context())
            self.assertFalse(recover_interrupted_task(restored))

    async def test_interrupted_intent_is_not_reexecuted_and_recovery_is_idempotent(self):
        for started in (False, True):
            with self.subTest(started=started), tempfile.TemporaryDirectory() as folder:
                path = Path(folder) / "session.jsonl"
                manager = SessionManager.create(Path(folder), path)
                manager.append_message(UserMessage(content="write file", timestamp=1), task_start=True)
                manager.append_message(AssistantMessage(
                    content=[ToolCall(id="call1", name="write", arguments={"path": "file"})],
                    api="fake", provider="fake", model="fake", usage=None,
                    stop_reason="toolUse", timestamp=2,
                ))
                if started:
                    manager.append_runtime("tool_intent", call_id="call1")
                restored = SessionManager.load(path)
                self.assertEqual(recover_pending_tools(restored), 1)
                result = restored.build_context().messages[-1]
                self.assertIn("unknown" if started else "not executed", result.content[0].text)
                self.assertTrue(recover_interrupted_task(restored))
                self.assertFalse(recover_interrupted_task(restored))
                self.assertEqual(recover_pending_tools(restored), 0)
                self.assertEqual(SessionManager.load(path).current_task(), ("write file", "interrupted"))

    async def test_failed_write_does_not_advance_session(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "session.jsonl"
            manager = SessionManager.create(Path(folder), path)
            manager.append_message(UserMessage(content="task", timestamp=1), task_start=True)
            before = manager.leaf_id
            with patch.object(manager._store, "append", side_effect=OSError("disk failed")):
                with self.assertRaises(OSError):
                    manager.append_runtime("tool_intent", call_id="call1")
            self.assertEqual(manager.leaf_id, before)
            self.assertEqual(SessionManager.load(path).current_task(), ("task", "running"))

    async def test_version_one_remains_readable_without_runtime_records(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "old.jsonl"
            path.write_text(json.dumps({"type": "session", "version": 1, "id": "old",
                                        "timestamp": 0, "cwd": folder}) + "\n", encoding="utf-8")
            manager = SessionManager.load(path)
            self.assertEqual(manager.header.version, 1)
            with self.assertRaises(ValueError):
                manager.append_runtime("task_end", reason="stop")


if __name__ == "__main__":
    unittest.main()
