"""Kill a parent with a mix of completed, cancelled, shared and isolated children."""
import asyncio
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import patch

from citrus_code.ai.events import DoneEvent
from citrus_code.ai.providers.fake import FakeProvider
from citrus_code.ai.types import AssistantMessage, NotificationMessage, TextContent, ToolCall, ToolResultMessage
from citrus_code.coding.coding_session import CodingSession
from citrus_code.coding.session import SessionManager
from citrus_code.coding.session.checkpoints import ChildRun
from citrus_code.coding.session.lease import session_lease
from citrus_code.coding.session.recovery import pending_children, recover_interrupted_task, recover_pending_tools
from citrus_code.coding.subagent import DelegateTool
from citrus_code.coding.workspace import SharedWorkspace


class Dispatch(FakeProvider):
    def __init__(self, finish=False, foreground=False):
        super().__init__([], delay_seconds=0)
        self.finish = finish
        self.foreground = foreground
        self.blocked = set()
        self.histories = {}

    async def stream(self, model, context, options=None):
        results = [m for m in context.messages if isinstance(m, ToolResultMessage)]
        if "agent" in {t.name for t in context.tools}:
            if results:
                blocks = [TextContent(text="wait or review")]
            else:
                names = ["shared"] if self.foreground else ["shared", "isolated", "done", "cancel", "reader"]
                blocks = []
                for name in names:
                    args = {"prompt": name, "background": not self.foreground}
                    if name in ("shared", "isolated"):
                        args.update(subagent_type="general", write_paths=["file.txt"],
                                    isolation="shared" if name == "shared" else "worktree")
                    blocks.append(ToolCall(id=name, name="agent", arguments=args))
        else:
            name = context.messages[1].content
            self.histories[name] = context.messages
            if name in ("shared", "isolated") and not results:
                blocks = [ToolCall(id="same-id", name="write", arguments={"path": "file.txt", "content": name})]
            else:
                if not self.finish and name != "done":
                    self.blocked.add(name)
                    await asyncio.Event().wait()
                blocks = [TextContent(text=f"answer-{name}")]
        reason = "toolUse" if isinstance(blocks[0], ToolCall) else "stop"
        yield DoneEvent(reason=reason,
                        message=AssistantMessage(content=blocks, api=model.api, provider=model.provider,
                            model=model.id, usage=None, stop_reason=reason, timestamp=0))


def prepare(root, provider):
    path = root / ".citrus-code" / "parent.jsonl"
    if path.exists():
        manager = SessionManager.load(path)
        recover_pending_tools(manager)
        recover_interrupted_task(manager)
    else:
        manager = SessionManager.create(root, path)
    workspace = SharedWorkspace(root, ["read", "write", "edit"])
    session = CodingSession(provider, provider.get_models()[0], [], manager, workspace=workspace)
    session.replace_tools([*workspace.tools(), DelegateTool(session, root)])
    return session


async def run(session, continuation):
    async for _ in session.prompt("continue" if continuation else "start", continuation=continuation):
        pass


async def worker(root, stage):
    provider = Dispatch(foreground=stage == "foreground")
    with session_lease(root / ".citrus-code" / "parent.jsonl"):
        session = prepare(root, provider)
        task = asyncio.create_task(run(session, stage == "second"))
        expected = {"shared"} if provider.foreground else {"shared", "isolated", "reader"}
        if stage == "first":
            expected.add("cancel")
        while not expected.issubset(provider.blocked):
            if task.done():
                await task
                raise RuntimeError("worker exited early")
            await asyncio.sleep(0.01)
        if stage == "first":
            await session.subagents.join(3)
            await session.subagents.cancel(4)
        (root / stage).touch()
        await task


class ResumeTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name).resolve()

    def kill(self, stage):
        process = subprocess.Popen([sys.executable, __file__, "--worker", str(self.root), stage])
        try:
            deadline = time.monotonic() + 30
            while not (self.root / stage).exists():
                self.assertIsNone(process.poll())
                self.assertLess(time.monotonic(), deadline)
                time.sleep(0.05)
        finally:
            if process.poll() is None:
                process.kill()
            process.wait(timeout=10)

    async def test_two_crashes_resume_only_live_children_and_reuse_original_tree(self):
        def git(*args):
            subprocess.run(["git", *args], cwd=self.root, capture_output=True, check=True)

        git("init", "-q")
        git("-c", "user.name=Test", "-c", "user.email=test@example.invalid", "commit",
            "--allow-empty", "--no-gpg-sign", "-qm", "fixture")
        await asyncio.to_thread(self.kill, "first")
        session = prepare(self.root, Dispatch())
        self.assertFalse(session.subagents.pending())
        pending = pending_children(session.session_manager)
        self.assertEqual({v[0] for v in pending.values()}, {1, 2, 5})
        tree_path = next(path for n, _, path in pending.values() if n == 2)
        original = Path(ChildRun.load(tree_path).directory)
        self.assertEqual((original / "file.txt").read_bytes(), b"isolated")
        await asyncio.to_thread(self.kill, "second")
        self.assertEqual(ChildRun.load(tree_path).directory, str(original))
        provider = Dispatch(finish=True)
        session = prepare(self.root, provider)
        await asyncio.wait_for(run(session, True), 20)
        self.assertEqual(set(provider.histories), {"shared", "isolated", "reader"})
        for name in ("shared", "isolated"):
            results = [m for m in provider.histories[name] if isinstance(m, ToolResultMessage)]
            self.assertEqual(len(results), 1)
            self.assertFalse(results[0].is_error)
        self.assertEqual((self.root / "file.txt").read_bytes(), b"shared")
        self.assertFalse(original.exists())
        tree = session.subagents.get(2)
        self.assertEqual(tree.status, "completed", tree.result)
        self.assertIn(b"+isolated", tree.worktree.read_patch())
        self.assertEqual(tree.checkpoint.resumes, 2)
        self.assertFalse(pending_children(session.session_manager))
        history = session.session_manager.build_context().messages
        notices = [m for m in history if isinstance(m, NotificationMessage) and not m.source_id.startswith("resume-")]
        self.assertEqual(len(notices), 5)
        self.assertEqual(sum("answer-done" in n.content for n in notices), 1)
        self.assertEqual(sum("cancelled" in n.content for n in notices), 1)
        self.assertTrue(session.subagents.workspace.idle.is_set())

    async def test_foreground_without_receipt(self):
        await asyncio.to_thread(self.kill, "foreground")
        session = prepare(self.root, Dispatch(finish=True))
        await asyncio.wait_for(run(session, True), 10)
        record = session.subagents.get(1)
        self.assertEqual(record.status, "completed", record.result)
        self.assertEqual(record.changed_files, ["file.txt"])
        self.assertFalse(pending_children(session.session_manager))

    async def test_missing_child_log_cannot_restart_from_scratch(self):
        await asyncio.to_thread(self.kill, "foreground")
        provider = Dispatch(finish=True)
        session = prepare(self.root, provider)
        _, _, path = next(iter(pending_children(session.session_manager).values()))
        path.rename(path.with_suffix(".saved"))
        await asyncio.wait_for(run(session, True), 10)
        record = session.subagents.get(1)
        self.assertEqual(record.status, "failed")
        self.assertFalse(provider.histories)
        self.assertFalse(path.exists())
        self.assertTrue(session.subagents.workspace.idle.is_set())

    async def test_resume_rechecks_write_permission(self):
        await asyncio.to_thread(self.kill, "foreground")
        provider = Dispatch(finish=True)
        original = prepare(self.root, provider)
        space = SharedWorkspace(self.root, ["read"])
        session = CodingSession(provider, provider.get_models()[0], [], original.session_manager, workspace=space)
        session.replace_tools([DelegateTool(session, self.root)])
        await asyncio.wait_for(run(session, True), 10)
        self.assertFalse(provider.histories)
        self.assertFalse(session.subagents.list())
        self.assertFalse(pending_children(session.session_manager))
        self.assertEqual((self.root / "file.txt").read_bytes(), b"shared")

    async def test_file_effect_at_missing_result(self):
        class Writer(FakeProvider):
            async def stream(self, model, context, options=None):
                yield DoneEvent(reason="toolUse", message=AssistantMessage(
                    content=[call], api=model.api, provider=model.provider, model=model.id,
                    usage=None, stop_reason="toolUse", timestamp=0))

        for index, outcome in enumerate(("expected", "before", "diverged", "expected")):
            root = self.root / str(index)
            session = prepare(root, Writer([], delay_seconds=0))
            target = root / "a.txt"
            original = b"old\r\n"
            target.write_bytes(original)
            call = ToolCall(id="test", name="edit", arguments={
                "path": "a.txt", "edits": [{"oldText": "old", "newText": "new"}]})
            if index == 3:
                call = ToolCall(id="test", name="write", arguments={"path": "a.txt", "content": "new\r\n"})
            manager = session.session_manager
            append = manager.append_message

            def fail_result(message, **kwargs):
                if isinstance(message, ToolResultMessage):
                    raise OSError("result lost")
                return append(message, **kwargs)

            with patch.object(manager, "append_message", side_effect=fail_result), self.assertRaises(OSError):
                await run(session, False)
            self.assertEqual(target.read_bytes(), b"new\r\n")
            if outcome == "before":
                target.write_bytes(original)
            if outcome == "diverged":
                target.write_bytes(b"other")
            before_recovery = target.read_bytes()
            restored = SessionManager.load(manager.file_path)
            self.assertEqual(recover_pending_tools(restored), 1)
            self.assertEqual(recover_pending_tools(restored), 0)
            last = restored.build_context().messages[-1]
            self.assertEqual(last.is_error, outcome != "expected")
            self.assertIn({"expected": "结果一致", "before": "写入前", "diverged": "均不一致"}[outcome],
                          last.content[0].text)
            self.assertEqual(target.read_bytes(), before_recovery)


if __name__ == "__main__":
    if sys.argv[1:2] == ["--worker"]:
        asyncio.run(worker(Path(sys.argv[2]), sys.argv[3]))
    else:
        unittest.main()
