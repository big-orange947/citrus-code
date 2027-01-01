"""Exercise detached child checkouts in disposable repositories without API calls."""
import asyncio
import subprocess
import tempfile
import unittest
from io import StringIO
from pathlib import Path

from citrus_code.ai.events import DoneEvent
from citrus_code.ai.providers.fake import FakeProvider
from citrus_code.ai.types import AssistantMessage, TextContent, ToolCall, ToolResultMessage
from citrus_code.cli.render import Console
from citrus_code.cli.terminal import InteractiveTerminal
from citrus_code.coding.coding_session import CodingSession
from citrus_code.coding.session import SessionManager
from citrus_code.coding.subagent import DelegateTool, completed_child_result
from citrus_code.coding.workspace import SharedWorkspace
from citrus_code.coding.worktree import Worktree


class Alternatives(FakeProvider):
    def __init__(self):
        super().__init__([], delay_seconds=0)
        self.ready = asyncio.Event()
        self.release = asyncio.Event()
        self.waiting = set()

    async def stream(self, model, context, options=None):
        results = [m for m in context.messages if isinstance(m, ToolResultMessage)]
        if "agent" in {tool.name for tool in context.tools}:
            blocks = [TextContent(text="review")] if results else [
                ToolCall(id=name, name="agent", arguments={
                    "prompt": name, "subagent_type": "general", "isolation": "worktree",
                    "write_paths": ["app.py", "new file.py"],
                }) for name in ("first", "second")
            ]
        else:
            name = context.messages[1].content
            if any(m.is_error for m in results):
                raise ValueError(str(results))
            if not results:
                blocks = [ToolCall(id="read", name="read", arguments={"path": "app.py"})]
            elif len(results) == 1:
                if "original" not in results[0].content[0].text:
                    raise ValueError("child saw uncommitted changes")
                blocks = [ToolCall(id="change", name="write", arguments={
                    "path": "app.py", "content": f"value = '{name}'\n",
                })]
            elif len(results) == 2:
                blocks = [ToolCall(id="new", name="write", arguments={
                    "path": "new file.py", "content": f"# {name}\n",
                })]
            elif len(results) == 3:
                blocks = [ToolCall(id="check", name="run_command", arguments={
                    "command": "python-check", "path": "new file.py",
                })]
            else:
                self.waiting.add(name)
                if len(self.waiting) == 2:
                    self.ready.set()
                await self.release.wait()
                blocks = [TextContent(text="proposal " + name)]
        reason = "toolUse" if isinstance(blocks[0], ToolCall) else "stop"
        yield DoneEvent(reason=reason, message=AssistantMessage(
            content=blocks, api=model.api, provider=model.provider, model=model.id,
            usage=None, stop_reason=reason, timestamp=0))


class WorktreeTests(unittest.IsolatedAsyncioTestCase):
    def git(self, *args):
        return subprocess.run(["git", *args], cwd=self.root, capture_output=True, check=True).stdout

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve()
        self.target = self.root / "app.py"
        self.target.write_bytes(b"value = 'original'\n")
        self.git("init", "-q")
        self.git("config", "core.autocrlf", "false")
        self.git("add", "app.py")
        self.git("-c", "user.name=Test", "-c", "user.email=test@example.invalid",
                 "commit", "-q", "--no-gpg-sign", "-m", "fixture")
        self.space = SharedWorkspace(self.root, ["read", "write", "edit", "bash"])
        self.provider = Alternatives()
        self.manager = SessionManager.create(self.root, self.root / ".citrus-code" / "main.jsonl")
        self.session = CodingSession(self.provider, self.provider.get_models()[0], [],
                                     self.manager, workspace=self.space)
        self.tool = DelegateTool(self.session, self.root)
        self.session.replace_tools([*self.space.tools(), self.tool])
        self.console = Console()
        self.console.rich.file = StringIO()
        self.ui = InteractiveTerminal(self.session, self.console)

    async def run_parent(self):
        async for _ in self.session.prompt("compare two versions"):
            pass

    async def test_parallel_proposals_review_conflict_and_recovery(self):
        self.target.write_bytes(b"pending main edits\n")
        task = asyncio.create_task(self.run_parent())
        try:
            await asyncio.wait_for(self.provider.ready.wait(), 15)
            a, b = self.session.subagents.list()
            self.assertTrue(self.space.idle.is_set())
            self.assertNotEqual(a.worktree.directory, b.worktree.directory)
            self.assertEqual(self.target.read_bytes(), b"pending main edits\n")
            for record in (a, b):
                self.assertIn(record.description, (record.worktree.directory / "app.py").read_text())
        finally:
            self.provider.release.set()
            await asyncio.wait_for(task, 15)
        self.assertEqual(self.git("worktree", "list", "--porcelain").count(b"worktree "), 1)
        for record in (a, b):
            self.assertEqual(record.status, "completed", record.result)
            self.assertIn("未应用", record.result)
            self.assertIn(str(record.worktree.patch), completed_child_result(self.manager, record.description))
        await self.ui._command("/agents diff 1")
        self.assertEqual([n for n, _ in self.ui._agent_choices("apply")], ["2", "1"])
        self.assertIn("first", self.console.rich.file.getvalue())
        self.assertFalse((self.root / "new file.py").exists())
        with self.assertRaisesRegex(ValueError, "冲突"):
            await self.ui._command("/agents apply 1")
        self.assertFalse((self.root / "new file.py").exists())
        self.assertEqual(self.target.read_bytes(), b"pending main edits\n")
        self.target.write_bytes(b"value = 'original'\n")
        await self.ui._command("/agents apply 1")
        self.assertEqual([n for n, _ in self.ui._agent_choices("apply")], ["2"])
        restored = SessionManager.load(self.manager.file_path)
        self.assertEqual(restored.build_context().messages, self.session.agent.state.messages)
        self.assertIn("已将隔离补丁应用", restored.build_context().messages[-1].content)
        self.assertEqual(restored.current_task(), ("compare two versions", "stop"))
        self.assertEqual(self.target.read_text(), f"value = '{a.description}'\n")
        self.assertEqual((self.root / "new file.py").read_text(), f"# {a.description}\n")
        self.assertEqual(self.git("diff", "--cached"), b"")
        with self.assertRaisesRegex(ValueError, "已应用"):
            await self.ui._command("/agents apply 1")
        with self.assertRaisesRegex(ValueError, "冲突"):
            await self.ui._command("/agents apply 2")
        with self.assertRaisesRegex(RuntimeError, "read"):
            self.space.check(None, self.target)
        b.worktree.patch.write_bytes(b"changed")
        with self.assertRaisesRegex(ValueError, "变化"):
            await self.ui._command("/agents apply 2")
        b.worktree.patch.unlink()
        self.assertIsNone(completed_child_result(self.manager, b.description))
        await self.ui._command("/rewind files")
        self.assertEqual(self.target.read_bytes(), b"value = 'original'\n")
        self.assertFalse((self.root / "new file.py").exists())
        self.assertEqual(self.git("diff", "--cached"), b"")

    async def test_cancel_keeps_patch_without_applying(self):
        task = asyncio.create_task(self.run_parent())
        try:
            await asyncio.wait_for(self.provider.ready.wait(), 15)
            await self.ui._command("/agents cancel 1")
        finally:
            self.provider.release.set()
            await asyncio.wait_for(task, 15)
        record = self.session.subagents.get(1)
        self.assertEqual(record.status, "cancelled")
        self.assertTrue(record.worktree.read_patch())
        self.assertIsNone(record.worktree.directory)
        with self.assertRaisesRegex(ValueError, "成功完成"):
            await self.ui._command("/agents apply 1")
        self.assertEqual(self.target.read_bytes(), b"value = 'original'\n")

    async def test_worktree_requires_general_scoped_git_task(self):
        with self.assertRaisesRegex(ValueError, "explore"):
            await self.tool.execute("x", {"prompt": "research", "isolation": "worktree"})
        with self.assertRaisesRegex(ValueError, "write_paths"):
            await self.tool.execute("x", {"prompt": "implement", "subagent_type": "general",
                                          "isolation": "worktree"})
        with self.assertRaises(PermissionError):
            self.space.validate_paths((".git/config",))
        subdir = self.root / "subdir"
        subdir.mkdir()
        with self.assertRaisesRegex(ValueError, "根目录"):
            Worktree(subdir, self.root / "test.jsonl").create()

    async def test_empty_export_and_new_file_collision(self):
        tree = Worktree(self.root, self.root / "sample.jsonl")
        tree.create()
        tree.finish([])
        self.assertIsNone(tree.directory)
        self.assertFalse(tree.digest)
        tree = Worktree(self.root, self.root / "new.jsonl")
        tree.create()
        (tree.directory / "new.txt").write_bytes(b"proposal")
        tree.finish(["new.txt"])
        (self.root / "new.txt").write_bytes(b"local")
        with self.assertRaisesRegex(ValueError, "冲突"):
            tree.apply(self.space)
        self.assertEqual((self.root / "new.txt").read_bytes(), b"local")

    async def test_checkout_scope_and_unexpected_edits(self):
        tree = Worktree(self.root, self.root / "scope.jsonl")
        await tree.run(tree.create)
        directory = tree.directory
        extra = directory / "external.txt"
        try:
            isolated = SharedWorkspace(directory, list(self.space.names), isolated=True)
            isolated.claim(1, ("app.py",))
            tools = {tool.name: tool for tool in isolated.tools(1, [])}
            for tool, args in (("read", {"path": str(self.target)}),
                               ("grep", {"path": str(self.root), "pattern": "original"}),
                               ("write", {"path": "outside.txt", "content": "bad"})):
                with self.assertRaises(PermissionError):
                    await tools[tool].execute("test", args)
            extra.write_bytes(b"unrelated")
            with self.assertRaisesRegex(ValueError, "额外改动"):
                await tree.run(lambda: tree.finish([]))
            self.assertEqual(extra.read_bytes(), b"unrelated")
        finally:
            extra.unlink(missing_ok=True)
            await tree.run(lambda: tree.finish([]))
