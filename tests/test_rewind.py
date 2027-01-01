"""Exercise task checkpoints through real Agent events in a non-Git directory."""
import asyncio
import os
from io import StringIO
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from citrus_code.ai.events import DoneEvent
from citrus_code.ai.providers.fake import FakeProvider
from citrus_code.ai.types import AssistantMessage, NotificationMessage, TextContent, ToolCall, ToolResultMessage
from citrus_code.cli.render import Console
from citrus_code.cli.terminal import InteractiveTerminal
from citrus_code.coding.coding_session import CodingSession
from citrus_code.coding.session import SessionManager
from citrus_code.coding.session.recovery import recover_interrupted_task, recover_pending_tools
from citrus_code.coding.workspace import SharedWorkspace


def write(path, value):
    return ToolCall(id=path, name="write", arguments={"path": path, "content": value})


class Script(FakeProvider):
    def __init__(self):
        super().__init__([])
        self.steps = []

    async def stream(self, model, context, options=None):
        blocks = self.steps.pop(0) if self.steps else []
        reason = "toolUse" if blocks else "stop"
        yield DoneEvent(reason=reason, message=AssistantMessage(
            content=blocks or [TextContent(text="ok")], api=model.api, provider=model.provider, model=model.id,
            usage=None, stop_reason=reason, timestamp=2))


class RewindTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name).resolve()
        self.path = self.root / ".citrus-code/sessions/main.jsonl"
        self.a = self.root / "a.txt"
        self.b = self.root / "b.txt"
        self.original = b"\xef\xbb\xbforiginal\r\n"
        self.a.write_bytes(self.original)
        self.provider = Script()
        self.load(SessionManager.create(self.root, self.path))

    def load(self, manager):
        self.workspace = SharedWorkspace(self.root, ["read", "write", "edit"])
        self.manager = manager
        self.session = CodingSession(self.provider, self.provider.get_models()[0],
                                     self.workspace.tools(include_patch=True), manager, workspace=self.workspace,
                                     system_prompt="system", auto_compact=False)
        self.store = self.session.rewind_store
        self.console = Console()
        self.console.rich.file = StringIO()
        self.ui = InteractiveTerminal(self.session, self.console)
        self.addAsyncCleanup(self.session.subagents.close)

    async def turn(self, title, *calls, continuation=False):
        self.provider.steps = [list(calls)]
        async for _ in self.session.prompt(title, continuation=continuation):
            pass
        for message in self.manager.build_context().messages:
            if isinstance(message, ToolResultMessage):
                self.assertFalse(message.is_error, message)

    async def test_preview_files_chat_and_branch_reload(self):
        await self.turn("first", write("a.txt", "1"), write("b.txt", "new"))
        await self.turn("second", write("a.txt", "2"))
        self.load(SessionManager.load(self.path))
        tip = self.manager.leaf_id
        await self.ui._command("/rewind 2")
        text = self.console.rich.file.getvalue()
        self.assertIn("删除新增", text)
        self.assertIn("a.txt", text)
        self.assertEqual(self.manager.leaf_id, tip)
        self.assertEqual(self.a.read_bytes(), b"2")
        await self.ui._command("/rewind files")
        self.assertEqual(self.a.read_bytes(), b"1")
        self.assertEqual(self.manager.current_task(), ("second", "stop"))
        self.assertIsInstance(self.session.agent.state.messages[-1], NotificationMessage)
        self.load(SessionManager.load(self.path))
        self.assertFalse(self.store.plan(self.store.tasks()[0]).targets)
        await self.ui._command("/rewind chat 1")
        self.assertEqual(self.a.read_bytes(), b"1")
        self.assertEqual(self.manager.current_task(), ("first", "stop"))
        await self.ui._command("/rewind both")
        self.assertEqual(self.a.read_bytes(), self.original)
        self.assertFalse(self.b.exists())
        self.assertEqual(len(self.session.agent.state.messages), 1)
        self.assertIsNone(SessionManager.load(self.path).current_task())
        self.session.checkout(tip)
        self.assertEqual(self.manager.current_task(), ("second", "stop"))
        self.assertFalse(self.b.exists())

    async def test_patch_and_content_dedup(self):
        self.b.write_bytes(self.original)
        call = ToolCall(id="batch", name="apply_patch", arguments={"changes": [
            {"path": name, "edits": [{"oldText": "original", "newText": "updated"}]}
            for name in ("a.txt", "b.txt")] + [{"path": "new/x", "content": "x"}]})
        await self.turn("batch", call, ToolCall(id="rep", name="edit", arguments={
            "path": "a.txt", "edits": [{"oldText": "updated", "newText": "again"}]}))
        self.assertEqual(len(list(self.store.directory.glob("*.blob"))), 1)
        self.assertIn(b"again", self.a.read_bytes())
        await self.ui._command("/rewind both")
        self.assertEqual(self.a.read_bytes(), self.original)
        self.assertEqual(self.b.read_bytes(), self.original)
        self.assertFalse((self.root / "new/x").exists())
        await self.turn("recreate", write("new/x", "next"))
        self.assertEqual((self.root / "new/x").read_bytes(), b"next")

    async def test_conflict_blocks_all_files_and_cursor(self):
        await self.turn("first", write("a.txt", "a"), write("b.txt", "b"))
        self.b.write_bytes(b"manual")
        tip = self.manager.leaf_id
        await self.ui._command("/rewind")
        self.assertIn("冲突", self.console.rich.file.getvalue())
        with self.assertRaisesRegex(ValueError, "冲突"):
            await self.ui._command("/rewind both")
        self.assertEqual(self.a.read_bytes(), b"a")
        self.assertEqual(self.b.read_bytes(), b"manual")
        self.assertEqual(self.manager.leaf_id, tip)
        await self.ui._command("/rewind chat")
        self.assertEqual(self.b.read_bytes(), b"manual")
        self.assertEqual(self.a.read_bytes(), b"a")

    async def test_manual_change_between_tasks_preserved(self):
        await self.turn("first", write("a.txt", "one"))
        self.a.write_bytes(b"manual")
        await self.turn("second", ToolCall(id="read", name="read", arguments={"path": "a.txt"}),
                        write("a.txt", "two"))
        with self.assertRaisesRegex(ValueError, "冲突"):
            self.session.rewind("both", 2)
        self.session.rewind("files")
        self.assertEqual(self.a.read_bytes(), b"manual")
        with self.assertRaisesRegex(ValueError, "冲突"):
            self.session.rewind("files", 2)

    async def test_older_task_and_repeated_file_only_rewind(self):
        await self.turn("one", write("a.txt", "1"))
        await self.turn("two", write("a.txt", "2"))
        await self.turn("three", write("a.txt", "3"))
        self.session.rewind("files", 2)
        self.assertEqual(self.a.read_bytes(), b"1")
        self.assertFalse(self.session.rewind("files").targets)
        self.session.rewind("both", 3)
        self.assertEqual(self.a.read_bytes(), self.original)
        self.assertIsNone(self.manager.current_task())

    async def test_unrelated_file_and_links_are_not_replaced(self):
        await self.turn("first", write("a.txt", "one"))
        other = self.root / "other"
        other.write_bytes(b"external")
        os.link(self.a, self.b)
        with self.assertRaisesRegex(ValueError, "硬链接"):
            await self.ui._command("/rewind both")
        self.assertEqual(self.a.read_bytes(), b"one")
        self.b.unlink()
        self.session.rewind("both")
        self.assertEqual(other.read_bytes(), b"external")
        self.assertEqual(self.a.read_bytes(), self.original)

    async def test_manual_edit_during_a_task_is_not_erased(self):
        await self.turn("task", write("a.txt", "first"))
        self.a.write_bytes(b"manual")
        tools = {t.name: t for t in self.workspace.tools()}
        await tools["read"].execute("read", {"path": "a.txt"})
        await tools["write"].execute("write", {"path": "a.txt", "content": "manual and agent"})
        with self.assertRaisesRegex(ValueError, "冲突"):
            self.session.rewind("both")
        self.assertEqual(self.a.read_bytes(), b"manual and agent")

    async def test_invalid_request_and_read_only(self):
        await self.turn("first", write("a.txt", "one"))
        for command in ("/rewind 0", "/rewind both 2", "/rewind xyz", "/rewind files 1 2"):
            with self.assertRaises(ValueError):
                await self.ui._command(command)
        workspace = SharedWorkspace(self.root, ["read"])
        session = CodingSession(self.provider, self.provider.get_models()[0], workspace.tools(),
                                SessionManager.load(self.path), workspace=workspace)
        with self.assertRaisesRegex(ValueError, "写入权限"):
            session.rewind("both")
        session.rewind("chat")
        self.assertIsNone(session.session_manager.current_task())
        self.assertEqual(self.a.read_bytes(), b"one")

    async def test_failed_cursor_write_restores_workspace(self):
        await self.turn("first", write("a.txt", "a"), write("b.txt", "b"))
        with patch.object(self.manager, "checkout", side_effect=OSError("disk full")):
            with self.assertRaisesRegex(ValueError, "disk full"):
                await self.ui._command("/rewind both")
        self.assertEqual(self.a.read_bytes(), b"a")
        self.assertEqual(self.b.read_bytes(), b"b")
        self.assertEqual(self.manager.current_task(), ("first", "stop"))

    async def test_missing_or_corrupt_snapshot(self):
        await self.turn("task", write("b.txt", "b"), write("a.txt", "a"))
        blob = next(self.store.directory.glob("*.blob"))
        blob.write_bytes(b"corrupt")
        with self.assertRaisesRegex(ValueError, "损坏"):
            self.session.rewind("both")
        self.assertEqual(self.b.read_bytes(), b"b")
        self.assertEqual(self.a.read_bytes(), b"a")
        next(self.store.directory.glob("*.json")).unlink()
        with self.assertRaisesRegex(ValueError, "缺少"):
            self.session.rewind("files")
        self.session.rewind("chat")
        self.assertIsNone(self.manager.current_task())

    async def test_resume_interrupted_task_preserves_first_snapshot(self):
        append = self.manager.append_message

        def interrupt(message, **kwargs):
            if isinstance(message, ToolResultMessage):
                raise OSError("lost result")
            return append(message, **kwargs)

        with patch.object(self.manager, "append_message", interrupt), self.assertRaisesRegex(OSError, "lost result"):
            await self.turn("task", write("a.txt", "partial"))
        manager = SessionManager.load(self.path)
        self.assertEqual(recover_pending_tools(manager), 1)
        self.assertTrue(recover_interrupted_task(manager))
        self.load(manager)
        await self.turn("continue", write("a.txt", "done"), continuation=True)
        self.assertEqual(len(self.store.tasks()), 1)
        self.session.rewind("both")
        self.assertEqual(self.a.read_bytes(), self.original)

    async def test_follow_up_creates_a_new_checkpoint(self):
        self.provider.steps = [[write("a.txt", "one")], [], [write("a.txt", "two")], []]
        async for _ in self.session.prompt("first"):
            if not self.session.has_queued_messages() and len(self.provider.steps) == 4:
                self.session.follow_up("second")
        self.assertEqual(self.a.read_bytes(), b"two")
        self.session.rewind("both")
        self.assertEqual(self.a.read_bytes(), b"one")
        self.assertEqual(self.manager.current_task(), ("first", "stop"))

    async def test_concurrent_children_and_busy_state(self):
        await self.turn("task")
        self.workspace.claim(1, ("x",))
        self.workspace.claim(2, ("y",))
        try:
            async def create(number, path):
                tools = self.workspace.tools(number, [])
                tool = next(t for t in tools if t.name == "write")
                await tool.execute("write", {"path": path, "content": path})

            await asyncio.gather(create(1, "x"), create(2, "y"))
        finally:
            self.workspace.release(1)
            self.workspace.release(2)
        self.session.follow_up("queued")
        with self.assertRaisesRegex(ValueError, "排队"):
            self.session.rewind("both")
        self.session.agent.clear_all_queues()
        self.session.rewind("both")
        for name in ("x", "y"):
            self.assertFalse((self.root / name).exists())
