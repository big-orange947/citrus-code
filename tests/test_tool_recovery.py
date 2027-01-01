import asyncio
import os
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import patch

from citrus_code.ai.events import DoneEvent
from citrus_code.ai.providers.fake import FakeProvider
from citrus_code.ai.types import AssistantMessage, ToolCall, ToolResultMessage, UserMessage
from citrus_code.cli.process_guard import supervise_cli_processes
from citrus_code.coding.coding_session import CodingSession
from citrus_code.coding.memory import MemoryStore, save_memory
from citrus_code.coding.session import SessionManager
from citrus_code.coding.session.checkpoints import save_checkpoint
from citrus_code.coding.session.recovery import recover_pending_tools
from citrus_code.coding.session.shell_effect import ShellEffect, ShellJournal
from citrus_code.coding.tools.local_shell import LocalShellOperations
from citrus_code.coding.tools.operations import ShellResult
from citrus_code.coding.workspace import SharedWorkspace


def request(name, arguments):
    return AssistantMessage(content=[ToolCall(id="same", name=name, arguments=arguments)],
                            api="fake", provider="fake", model="fake-text", usage=None,
                            stop_reason="toolUse", timestamp=2)


class ShellProvider(FakeProvider):
    async def stream(self, model, context, options=None):
        yield DoneEvent(reason="toolUse", message=request(self.shell, {"command": self.command}))


async def run_interrupted_shell(folder):
    supervise_cli_processes()
    tempfile.tempdir = str(folder)
    manager = SessionManager.load(folder / "parent.jsonl")
    workspace = SharedWorkspace(folder, ["powershell"])
    provider = ShellProvider([], delay_seconds=0)
    provider.shell = "powershell"
    provider.command = "[Console]::WriteLine('download 42%'); Set-Content ready yes; Start-Sleep -Seconds 20"
    session = CodingSession(provider, provider.get_models()[0], workspace.tools(), manager,
                            max_turns=1, auto_compact=False, workspace=workspace)
    async for _ in session.prompt("download"):
        pass


class ToolRecoveryTest(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name).resolve()
        tmp = patch.object(tempfile, "tempdir", str(self.root))
        tmp.start()
        self.addCleanup(tmp.stop)
        self.path = self.root / "parent.jsonl"
        self.manager = SessionManager.create(self.root, self.path)

    def recover(self):
        manager = SessionManager.load(self.path)
        self.assertEqual(recover_pending_tools(manager), 1)
        self.assertEqual(recover_pending_tools(SessionManager.load(self.path)), 0)
        return manager.build_context().messages[-1]

    async def run_shell(self, command, fail_append=True):
        provider = ShellProvider([], delay_seconds=0)
        provider.shell = "powershell" if os.name == "nt" else "bash"
        provider.command = command
        workspace = SharedWorkspace(self.root, [provider.shell])
        session = CodingSession(provider, provider.get_models()[0], workspace.tools(), self.manager,
                                max_turns=1, auto_compact=False, workspace=workspace)
        append = self.manager.append_message

        def persist(message, **kwargs):
            if fail_append and isinstance(message, ToolResultMessage):
                raise OSError("lost result")
            return append(message, **kwargs)

        with patch.object(self.manager, "append_message", side_effect=persist):
            async for _ in session.prompt("run command"):
                pass

    async def test_real_shell_finishes_before_result_commit(self):
        command = ("Add-Content count.txt ran; Write-Output 'private-output'" if os.name == "nt"
                   else "echo ran >> count.txt; echo private-output")
        with self.assertRaisesRegex(OSError, "lost result"):
            await self.run_shell(command)
        result = self.recover()
        self.assertFalse(result.is_error)
        self.assertIn("退出码 0", result.content[0].text)
        log = next(self.root.glob("citrus-code-*.log"))
        self.assertIn(str(log), result.content[0].text)
        self.assertIn("private-output", log.read_text())
        self.assertNotIn("private-output", result.content[0].text)
        self.assertEqual((self.root / "count.txt").read_text().splitlines(), ["ran"])

    async def test_nonzero_and_missing_log(self):
        with self.assertRaisesRegex(OSError, "lost result"):
            await self.run_shell("exit 7")
        next(self.root.glob("citrus-code-*.log")).unlink()
        result = self.recover()
        self.assertTrue(result.is_error)
        self.assertIn("退出码 7", result.content[0].text)
        self.assertIn("不可用", result.content[0].text)

    async def test_timeout_takes_precedence_over_exit_code(self):
        with patch.object(LocalShellOperations, "execute", return_value=ShellResult(0, "shell", True)):
            with self.assertRaisesRegex(OSError, "lost result"):
                await self.run_shell("test")
        result = self.recover()
        self.assertTrue(result.is_error)
        self.assertIn("超时", result.content[0].text)

    async def test_receipt_failure_before_launch_blocks_command_but_after_exit_keeps_result(self):
        def save(path, effect):
            if effect.exit_code is not None:
                raise OSError("receipt failed")
            save_checkpoint(path, effect)

        target = "citrus_code.coding.session.shell_effect.save_checkpoint"
        with patch.object(LocalShellOperations, "execute", return_value=ShellResult(0, "shell")) as execute:
            with patch(target, side_effect=OSError("disk full")):
                await self.run_shell("blocked", fail_append=False)
            execute.assert_not_awaited()
            self.assertTrue(self.manager.build_context().messages[-1].is_error)
            with patch(target, side_effect=save):
                await self.run_shell("finished", fail_append=False)
            execute.assert_awaited_once()
            self.assertFalse(self.manager.build_context().messages[-1].is_error)

    async def test_normal_commit_reclaims_only_short_output(self):
        async def execute(*args, output, **kwargs):
            output.write(b"ok")
            return ShellResult(0, "shell")

        with patch.object(LocalShellOperations, "execute", execute):
            await self.run_shell("short", fail_append=False)
        self.assertEqual(list(self.root.glob("*.log")), [])
        self.assertEqual(list(self.root.rglob("*.shell.json")), [])
        self.assertEqual(recover_pending_tools(SessionManager.load(self.path)), 0)

    async def test_truncated_log_stays_readable(self):
        async def execute(*args, output, **kwargs):
            output.write(b"x" * 60000)
            return ShellResult(0, "shell")

        with patch.object(LocalShellOperations, "execute", execute):
            await self.run_shell("long", fail_append=False)
        log = next(self.root.glob("*.log"))
        self.assertEqual(log.stat().st_size, 60000)
        self.assertIn(str(log), self.manager.build_context().messages[-1].content[0].text)
        self.assertEqual(list(self.root.rglob("*.shell.json")), [])

    def test_incomplete_log_never_proves_success_or_running(self):
        self.manager.append_message(request("bash", {"command": "download"}))
        intent = self.manager.append_runtime("tool_intent", call_id="same")
        journal = ShellJournal(self.path, intent)
        log = self.root / f"citrus-code-bash-{journal.key}-abc.log"
        journal.prepare("bash", log)
        log.write_bytes(b"success 100%")
        result = self.recover()
        self.assertTrue(result.is_error)
        self.assertIn("unknown", result.content[0].text)
        self.assertIn(str(log), result.content[0].text)
        self.assertNotIn("success", result.content[0].text)

    @unittest.skipUnless(os.name == "nt", "Windows Job Objects")
    def test_forced_owner_exit_preserves_partial_shell_log(self):
        process = subprocess.Popen([sys.executable, __file__, "interrupt", str(self.root)],
                                   creationflags=subprocess.CREATE_NO_WINDOW)
        try:
            deadline = time.monotonic() + 15
            while not (self.root / "ready").exists():
                self.assertIsNone(process.poll())
                self.assertLess(time.monotonic(), deadline)
                time.sleep(0.05)
        finally:
            if process.poll() is None:
                process.kill()
            process.wait(timeout=5)
        result = self.recover()
        self.assertTrue(result.is_error)
        self.assertIn("unknown", result.content[0].text)
        log = next(self.root.glob("citrus-code-*.log"))
        self.assertIn(str(log), result.content[0].text)
        self.assertIn("download 42%", log.read_text(encoding="utf-8"))

    def test_corrupt_and_reused_receipts_are_ignored(self):
        self.manager.append_message(request("bash", {}))
        first = self.manager.append_runtime("tool_intent", call_id="same")
        journal = ShellJournal(self.path, first)
        journal.path.parent.mkdir()
        journal.path.write_text("{", encoding="utf-8")
        self.assertIn("unknown", self.recover().content[0].text)
        manager = SessionManager.load(self.path)
        manager.append_message(request("bash", {}))
        second = manager.append_runtime("tool_intent", call_id="same")
        wrong = ShellEffect(key=journal.key, tool="bash", log=f"citrus-code-bash-{journal.key}-a.log", exit_code=0)
        ShellJournal(self.path, second).path.write_text(wrong.model_dump_json(), encoding="utf-8")
        self.assertIn("unknown", self.recover().content[0].text)
        SessionManager.load(self.path).append_message(request("bash", {}))
        self.assertIn("not executed", self.recover().content[0].text)

    def test_read_and_external_call_have_distinct_recovery(self):
        for name in ("read", "ls", "grep", "find", "tool_search", "tool_call", "mcp_example", "other"):
            manager = SessionManager.load(self.path)
            manager.append_message(request(name, {}))
            manager.append_runtime("tool_intent", call_id="same")
            result = self.recover()
            self.assertTrue(result.is_error)
            self.assertIn("unknown" if name in ("mcp_example", "tool_call", "other") else "只读", result.content[0].text)

    def test_project_memory_requires_matching_source_and_content(self):
        user = self.manager.append_message(UserMessage(content="remember", timestamp=1), task_start=True)
        save_memory(MemoryStore(self.root), "project", "use uv", self.manager.header.id, user)
        for index, content in enumerate(("use uv", "something else", "use uv")):
            manager = SessionManager.load(self.path)
            if index == 2:
                manager.append_message(UserMessage(content="new request", timestamp=3), task_start=True)
            manager.append_message(request("remember", {"scope": "project", "content": content}))
            manager.append_runtime("tool_intent", call_id="same")
            self.assertEqual(self.recover().is_error, index != 0)


if __name__ == "__main__" and len(sys.argv) == 3 and sys.argv[1] == "interrupt":
    asyncio.run(run_interrupted_shell(Path(sys.argv[2])))
elif __name__ == "__main__":
    unittest.main()
