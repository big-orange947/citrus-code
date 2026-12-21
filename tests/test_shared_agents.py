import asyncio
import os
import subprocess
import tempfile
import threading
import unittest
from io import StringIO
from pathlib import Path
from unittest.mock import patch

from prompt_toolkit.utils import get_cwidth

from citrus_code.ai.events import DoneEvent
from citrus_code.ai.providers.fake import FakeProvider
from citrus_code.ai.types import AssistantMessage, NotificationMessage, TextContent, ToolCall, ToolResultMessage
from citrus_code.cli.citrus import FRUITS, child_fragments, child_line
from citrus_code.cli.render import Console
from citrus_code.coding.check_command import CheckCommand
from citrus_code.coding.coding_session import CodingSession
from citrus_code.coding.session import SessionManager
from citrus_code.coding.subagent import DelegateTool, completed_child_result
from citrus_code.coding.subagent_manager import ChildTask, SubagentManager
from citrus_code.coding.tools.processes import spawn_process
from citrus_code.coding.workspace import SharedWorkspace, WorkspaceFiles


class SharedTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name).resolve()
        self.space = SharedWorkspace(self.root, ["read", "edit", "write", "powershell" if os.name == "nt" else "bash"])
        self.parent = {t.name: t for t in self.space.tools()}
        self.changed = []

    def worker(self, owner, *paths):
        self.space.claim(owner, paths)
        return {t.name: t for t in self.space.tools(owner, self.changed)}

    async def test_conflicts_and_parent_re_read(self):
        child = self.worker(1, "src/**")
        for path in ("src/**", "src/other.txt", "src/a/**", "src"):
            with self.assertRaises(PermissionError):
                self.worker(2, path)
        write = {"path": "src/file.py", "content": "n = 1"}
        with self.assertRaises(PermissionError):
            await self.parent["write"].execute("parent", write)
        await child["write"].execute("child", write)
        await self.parent["write"].execute("parent", {"path": "other.txt", "content": "allowed"})
        self.space.release(1)
        with self.assertRaises(RuntimeError):
            await self.parent["write"].execute("parent", write)
        await self.parent["read"].execute("read", {"path": "src/file.py"})
        await self.parent["write"].execute("parent", {**write, "content": "n = 2"})
        self.assertEqual(self.changed, ["src/file.py"])
        self.assertEqual((self.root / "src/file.py").read_text(), "n = 2")
        with self.assertRaises(PermissionError):
            await child["write"].execute("expired", write)

    async def test_version_guard_and_refresh(self):
        target = self.root / "a.py"
        target.write_bytes(b"x = 1\r\n")
        child = self.worker(1, "a.py")
        edit = {"path": "a.py", "edits": [{"oldText": "x = 1", "newText": "x = 3"}]}
        with self.assertRaisesRegex(RuntimeError, "read"):
            await child["edit"].execute("early", edit)
        await child["read"].execute("r", {"path": "a.py"})
        target.write_bytes(b"x = 1\r\n# external\r\n")
        with self.assertRaisesRegex(RuntimeError, "拒绝覆盖"):
            await child["edit"].execute("stale", edit)
        with self.assertRaisesRegex(RuntimeError, "拒绝覆盖"):
            await child["write"].execute("stale", {"path": "a.py", "content": "bad"})
        await child["read"].execute("r", {"path": "a.py"})
        await child["edit"].execute("ok", edit)
        self.assertEqual(target.read_bytes(), b"x = 3\r\n# external\r\n")
        await child["write"].execute("ok", {"path": "a.py", "content": "ok"})
        self.assertEqual(self.changed, ["a.py"])

    async def test_escape_overlap_and_reserved_paths(self):
        for path in ("", ".", "../a", "/tmp/file", "C:\\src", "C:temp", "a/*", "**", "**/**",
                     "a/**/x", ".git/config", ".citrus-code/**", "src/.git/**", "a/../b", "x:ads"):
            with self.subTest(path=path), self.assertRaises((PermissionError, ValueError)):
                self.worker(1, path)
        child = self.worker(1, "a/**")
        for path in ("a/../bad.txt", "ab/evil.txt", "a/.git/HEAD", "a/.citrus-code/settings.json"):
            with self.assertRaises(PermissionError):
                await child["write"].execute("bad", {"path": path, "content": "bad"})
        self.assertEqual(list(self.root.iterdir()), [])

    async def test_link_aliases_do_not_grant_write_permission(self):
        src = self.root / "a"
        src.mkdir()
        other = self.root / "other"
        other.write_text("unchanged", encoding="utf-8")
        os.link(other, src / "link")
        child = self.worker(1, "a/**")
        await child["read"].execute("r", {"path": "a/link"})
        with self.assertRaises(PermissionError):
            await child["write"].execute("w", {"path": "a/link", "content": "bad"})
        self.assertEqual(other.read_text(), "unchanged")

    async def test_parent_command_waits_for_writer(self):
        self.worker(1, "a.txt")
        shell = self.parent.get("powershell") or self.parent["bash"]
        pending = asyncio.create_task(shell.execute("p", {"command": "echo complete"}))
        await asyncio.sleep(0)
        self.assertFalse(pending.done())
        self.space.release(1)
        self.assertIn("complete", (await asyncio.wait_for(pending, 10)).content[0].text)

    async def test_cancel_does_not_release_lease_mid_write(self):
        running, finish = threading.Event(), threading.Event()
        original = WorkspaceFiles.write_bytes
        manager = SubagentManager(self.space)

        def hold(files, path, data):
            running.set()
            finish.wait(5)
            original(files, path, data)

        async def child(record):
            write = next(t for t in self.space.tools(record.number, record.changed_files) if t.name == "write")
            await write.execute("w", {"path": "a.txt", "content": "already started"})
            return "done"

        with patch.object(WorkspaceFiles, "write_bytes", hold):
            manager.spawn("write", self.root / "task.jsonl", True, child, kind="general", write_paths=("a.txt",))
            self.assertTrue(await asyncio.to_thread(running.wait, 3))
            cancel = asyncio.create_task(manager.cancel(1))
            try:
                await asyncio.sleep(0.03)
                self.assertFalse(cancel.done())
                with self.assertRaises(PermissionError):
                    self.space.claim(2, ("a.txt",))
            finally:
                finish.set()
                await cancel
        self.assertTrue(self.space.idle.is_set())
        self.assertEqual(manager.get(1).status, "cancelled")
        self.assertIn("a.txt", manager.drain()[0].content)

    async def test_fixed_commands_and_no_project_execution(self):
        subprocess.run(["git", "init", "-q"], cwd=self.root, check=True)
        command = CheckCommand(self.root)
        for cmd in ("git status", "git diff", "git diff --cached", "git ls-files"):
            result = await command.execute("c", {"command": cmd})
            self.assertFalse(result.is_error, result.content)
        for cmd in ("git status; echo invalid", "git status --short", "python -m unittest", "bash", "git add ."):
            with self.assertRaises(ValueError):
                await command.execute("c", {"command": cmd})
        for path in ("../no.py", str(self.root / "a.py")):
            with self.assertRaises(ValueError):
                await command.execute("c", {"command": "python-check", "path": path})
        args = {"command": "python-check", "path": "a.py"}
        (self.root / "a.py").write_text("raise RuntimeError('must not execute')", encoding="utf-8")
        result = await command.execute("c", args)
        self.assertFalse(result.is_error, result.content)
        self.assertFalse((self.root / "__pycache__").exists())
        (self.root / "a.py").write_text("1 +", encoding="utf-8")
        self.assertTrue((await command.execute("c", args)).is_error)

    async def test_read_only_mode_rejects_general_and_explore_write_paths(self):
        space = SharedWorkspace(self.root, ["read", "ls", "grep", "find"])
        provider = FakeProvider([], delay_seconds=0)
        main = CodingSession(provider, provider.get_models()[0], space.tools(), SessionManager(self.root), workspace=space)
        tool = DelegateTool(main, self.root)
        self.assertNotIn("write_paths", tool.get_definition().parameters["properties"])
        with self.assertRaises(PermissionError):
            await tool.execute("c", {"subagent_type": "general", "prompt": "write", "write_paths": ["a"]})
        with self.assertRaises(ValueError):
            await tool.execute("c", {"prompt": "write", "write_paths": ["a"]})
        self.assertFalse(space.can_run)

    async def test_slots_keep_separate_fruits_after_cancellation(self):
        manager = SubagentManager()
        async def wait(record):
            await asyncio.Event().wait()
            return "done"
        try:
            for n in range(5):
                manager.spawn(str(n), self.root / str(n), True, wait)
            await manager.cancel(3)
            manager.spawn("new", self.root / "6", True, wait)
            active = [r for r in manager.list() if r.status == "running"]
            self.assertEqual(len({r.slot for r in active}), 5)
            self.assertEqual(len({FRUITS[r.slot].icon for r in active}), 5)
            for record in active:
                fruit = FRUITS[record.slot]
                now = record.started + 10.3
                line = child_line(record, now=now)
                self.assertEqual(line.plain, "".join(t for _, t in child_fragments(record, now=now)))
                self.assertTrue(line.plain.startswith(f"{fruit.icon}  #{record.number:02d}"))
                self.assertEqual(get_cwidth(fruit.icon), 1)
                self.assertNotIn(fruit.name, line.plain)
        finally:
            await manager.close()

    def test_cursor_only_blinks_in_live_rows_without_shifting_columns(self):
        console = Console()
        console.rich.file = StringIO()
        record = ChildTask(1, "开发\nindex.html", self.root / "task", True, started=2.0)
        console.child_changed(record)
        frames = []
        for now in (12.1, 12.7, 13.3):
            with patch("citrus_code.cli.render.time.monotonic", return_value=now):
                frame = console.subagent_status.strip()
                self.assertEqual(console._live_content().renderables[-1].plain, frame)
                self.assertIn("开发 index.html", frame)
                self.assertNotIn("_", child_line(record).plain)
                self.assertNotIn("_", "".join(t for _, t in child_fragments(record)))
                frames.append(frame)
        self.assertEqual(["#01_" in frame for frame in frames], [True, False, True])
        self.assertEqual(len({get_cwidth(frame) for frame in frames}), 1)
        self.assertEqual(len({frame.index("开发") for frame in frames}), 1)
        record.ended = 13.4
        for status in ("completed", "failed", "cancelled"):
            record.status = status
            line = child_line(record, now=14.5).plain
            self.assertNotIn("_", line)
            self.assertIn("11.4s", line)
            self.assertEqual(get_cwidth(line), get_cwidth(frames[0]))
        console.child_changed(record)
        self.assertEqual(console.subagent_status, "")
        self.assertNotIn("_", console.rich.file.getvalue())

    async def test_parallel_general_children_write_and_run_real_checks(self):
        class Provider(FakeProvider):
            async def stream(self, model, context, options=None):
                tools = {t.name for t in context.tools}
                results = [m for m in context.messages if isinstance(m, ToolResultMessage)]
                if "agent" in tools:
                    if results:
                        blocks = [TextContent(text="done")]
                    else:
                        blocks = [ToolCall(id=name, name="agent", arguments={
                            "subagent_type": "general", "write_paths": [name], "prompt": name,
                        }) for name in ("a.py", "b.py")]
                else:
                    self.child_tools = tools
                    name = context.messages[1].content
                    if not results:
                        blocks = [ToolCall(id="write", name="write", arguments={"path": name, "content": "x = 1"})]
                    elif len(results) == 1:
                        blocks = [ToolCall(id="check", name="run_command", arguments={"command": "python-check", "path": name})]
                    else:
                        blocks = [TextContent(text="checks passed" if not any(r.is_error for r in results) else "failed")]
                reason = "toolUse" if isinstance(blocks[0], ToolCall) else "stop"
                yield DoneEvent(reason=reason, message=AssistantMessage(
                    content=blocks, api=model.api, provider=model.provider, model=model.id,
                    usage=None, stop_reason=reason, timestamp=0))

        provider = Provider([], delay_seconds=0)
        session = SessionManager.create(self.root, self.root / "main.jsonl")
        main = CodingSession(provider, provider.get_models()[0], [], session, workspace=self.space)
        main.replace_tools([*self.space.tools(), DelegateTool(main, self.root)])
        console = Console()
        console.rich.file = StringIO()
        main.subagents.listener = console.child_changed
        checks = asyncio.Event()
        started = []
        writes = threading.Barrier(2)
        original = WorkspaceFiles.write_bytes

        def concurrent_write(files, path, data):
            writes.wait(5)
            original(files, path, data)

        async def concurrent_check(*args, **kwargs):
            started.append(args[0])
            if len(started) == 2:
                checks.set()
            await asyncio.wait_for(checks.wait(), 5)
            return await spawn_process(*args, **kwargs)

        with patch.object(WorkspaceFiles, "write_bytes", concurrent_write), \
                patch("citrus_code.coding.check_command.spawn_process", concurrent_check):
            events = [e async for e in main.prompt("parallel")]
        self.assertEqual(events[-1].reason, "stop")
        self.assertEqual(len(started), 2)
        self.assertEqual(provider.child_tools, {"read", "find", "grep", "ls", "edit", "write", "run_command", "update_progress"})
        self.assertTrue(self.space.idle.is_set())
        self.assertIn("◇  #01", console.rich.file.getvalue())
        self.assertIn("○  #02", console.rich.file.getvalue())
        console.rich.file = StringIO()
        console.restore_last_turn(main)
        self.assertIn("◇  #01", console.rich.file.getvalue())
        self.assertIn("○  #02", console.rich.file.getvalue())
        messages = SessionManager.load(session.file_path).build_context().messages
        notices = [m.content for m in messages if isinstance(m, NotificationMessage)]
        self.assertEqual(len(notices), 2)
        for name in ("a.py", "b.py"):
            self.assertEqual((self.root / name).read_text(), "x = 1")
            self.assertTrue(any(name in n and "checks passed" in n for n in notices), notices)
            self.assertIn("Implementation result", completed_child_result(session, name))
