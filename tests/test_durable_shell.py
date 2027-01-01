import asyncio
import json
import os
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest.mock import patch

from citrus_code.agent.events import BackgroundWaitEvent
from citrus_code.ai.events import DoneEvent
from citrus_code.ai.providers.fake import FakeProvider
from citrus_code.ai.types import AssistantMessage, NotificationMessage, TextContent, ToolCall, ToolResultMessage
from citrus_code.cli.main import main
from citrus_code.cli.process_guard import supervise_cli_processes
from citrus_code.cli.render import Console
from citrus_code.cli.terminal import InteractiveTerminal
from citrus_code.coding.coding_session import CodingSession
from citrus_code.coding.background_shell import ControlRequest
from citrus_code.coding.session import SessionManager
from citrus_code.coding.session.recovery import pending_shells, recover_interrupted_task, recover_pending_tools
from citrus_code.coding.session.shell_effect import ShellJournal
from citrus_code.coding.worker import Worker, run_worker, worker_dir
from citrus_code.coding.workspace import SharedWorkspace

SHELL = "powershell" if os.name == "nt" else "bash"
COMMAND = (
    "Add-Content count ran; [Console]::WriteLine('progress'); Set-Content ready yes; "
    "while (!(Test-Path release)) { Start-Sleep -Milliseconds 50 }; Set-Content done yes"
    if os.name == "nt" else
    "echo ran >> count; echo progress; touch ready; while [ ! -f release ]; do sleep 0.05; done; touch done"
)


async def scripted(self, model, context, options=None):
    if any(isinstance(m, ToolResultMessage) for m in context.messages):
        block = TextContent(text="waiting")
        reason = "stop"
    else:
        block = ToolCall(id="start", name=SHELL, arguments={
            "command": COMMAND, "background": True, "timeout": 35,
        })
        reason = "toolUse"
    yield DoneEvent(reason=reason, message=AssistantMessage(
        content=[block], api=model.api, provider=model.provider, model=model.id,
        usage=None, stop_reason=reason, timestamp=0))


class DurableShellTest(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name).resolve()
        self.env = dict(os.environ, HOME=str(self.root), USERPROFILE=str(self.root), PYTHONUTF8="1")
        home = patch.object(Path, "home", return_value=self.root)
        home.start()
        self.addCleanup(home.stop)

    def session(self, manager):
        provider = FakeProvider(["hello"], delay_seconds=0)
        workspace = SharedWorkspace(self.root, [SHELL])
        session = CodingSession(provider, provider.get_models()[0], workspace.tools(), manager,
                                auto_compact=False, workspace=workspace, durable_shells=True)
        self.addAsyncCleanup(session.subagents.close)
        return session

    async def kill_cli(self):
        process = subprocess.Popen([sys.executable, __file__, "launch", str(self.root)],
                                   stdout=subprocess.PIPE, stderr=subprocess.STDOUT, env=self.env)
        try:
            deadline = time.monotonic() + 20
            while not (self.root / "ready").exists():
                if process.poll() is not None or time.monotonic() >= deadline:
                    (self.root / "crash").touch()
                    self.fail(process.communicate()[0].decode(errors="replace"))
                await asyncio.sleep(0.05)
        finally:
            (self.root / "crash").touch()
            process.wait(timeout=5)
            process.stdout.close()
        self.assertEqual(process.returncode, 17)
        path = next((self.root / ".citrus-code" / "sessions").glob("*.jsonl"))
        manager = SessionManager.load(path)
        recover_pending_tools(manager)
        self.assertTrue(recover_interrupted_task(manager))
        [(self.source, (call, intent))] = pending_shells(manager).items()
        self.worker = Worker.find(ShellJournal(path, intent.id), call.name)
        self.assertIsNotNone(self.worker)
        self.addAsyncCleanup(self.cleanup_worker)
        self.assertEqual(self.worker.poll().status, "running")
        return manager

    async def cleanup_worker(self):
        if self.worker.path.exists() and self.worker.poll().status == "running":
            await self.worker.cancel()

    async def test_forced_exit_then_reattach(self):
        manager = await self.kill_cli()
        session = self.session(manager)
        terminal = InteractiveTerminal(session, Console())
        with terminal.console.rich.capture():
            await terminal._command("/continue")
            try:
                for _ in range(100):
                    if session.subagents.shells.jobs:
                        break
                    await asyncio.sleep(0.02)
                job = session.subagents.shells.jobs[self.source]
                self.assertEqual(job.worker.state.pid, self.worker.state.pid)
                status = await session.subagents.shells.control(
                    SHELL, ControlRequest(action="status", task_id=self.source))
                self.assertIn("progress", json.loads(status.content[0].text)["output_tail"])
                (self.root / "release").touch()
                outcome = await asyncio.wait_for(terminal._active, 10)
                self.assertEqual(outcome.exit_code, 0)
            finally:
                await terminal._stop_active()
        self.assertTrue((self.root / "done").exists())
        self.assertEqual((self.root / "count").read_text().splitlines(), ["ran"])
        notices = [m for m in manager.build_context().messages if isinstance(m, NotificationMessage)]
        self.assertEqual(len(notices), 1)
        self.assertEqual(json.loads(notices[0].content.splitlines()[-1])["exit_code"], 0)
        self.assertFalse(pending_shells(manager))

    async def test_completed_while_detached(self):
        manager = await self.kill_cli()
        (self.root / "release").touch()
        for _ in range(100):
            if self.worker.poll().status != "running":
                break
            await asyncio.sleep(0.05)
        self.assertEqual(self.worker.state.status, "completed")
        session = self.session(manager)
        async for _ in session.prompt("continue", continuation=True):
            pass
        self.assertEqual((self.root / "count").read_text().splitlines(), ["ran"])
        self.assertEqual(sum(isinstance(m, NotificationMessage) for m in manager.build_context().messages), 1)

    async def test_graceful_exit_and_repeated_continue(self):
        manager = await self.kill_cli()
        session = self.session(manager)
        terminal = InteractiveTerminal(session, Console())
        with terminal.console.rich.capture():
            await terminal._command("/continue")
            for _ in range(100):
                if session.subagents.shells.jobs:
                    break
                await asyncio.sleep(0.02)
            self.assertTrue(await terminal._command("/exit"))
            self.assertEqual(await asyncio.wait_for(terminal._stop_active(), 5), 0)
        reopened = SessionManager.load(manager.file_path)
        self.assertEqual(reopened.current_task()[1], "interrupted")
        self.assertIn(self.source, pending_shells(reopened))
        self.assertEqual(self.worker.poll().status, "running")
        (self.root / "release").touch()
        async for _ in self.session(reopened).prompt("continue", continuation=True):
            pass
        self.assertEqual((self.root / "count").read_text().splitlines(), ["ran"])
        self.assertFalse(pending_shells(reopened))

    async def test_worker_expires_without_cli(self):
        await self.kill_cli()
        old = time.time() - 25 * 3600
        os.utime(self.worker.lease.with_suffix(".heartbeat"), (old, old))
        for _ in range(150):
            if self.worker.poll().status != "running":
                break
            await asyncio.sleep(0.05)
        self.assertEqual(self.worker.state.status, "expired")
        (self.root / "release").touch()
        await asyncio.sleep(0.4)
        self.assertFalse((self.root / "done").exists())

    async def test_stale_worker_record_cannot_cancel_by_pid(self):
        worker = Worker(ShellJournal(self.root / "test.jsonl", "intent"), SHELL)
        worker.directory.mkdir(parents=True)
        worker.path.write_text(json.dumps(dict(key=worker.key, tool=SHELL, pid=os.getpid(),
                                               started=time.time(), instance=worker.instance,
                                               status="running")), encoding="utf-8")
        self.assertEqual(worker.poll().status, "unknown")
        state = json.loads(worker.path.read_text())
        state["instance"] = "a" * 32
        worker.path.write_text(json.dumps(state), encoding="utf-8")
        with self.assertRaises(ValueError):
            worker.poll()

    async def test_no_launch_when_owner_disappears_before_handshake(self):
        worker = Worker(ShellJournal(self.root / "test.jsonl", "intent"), SHELL)
        process = await asyncio.to_thread(worker._spawn, self.root, None, COMMAND, 5)
        try:
            for _ in range(200):
                if worker.path.exists():
                    break
                await asyncio.sleep(0.05)
            self.assertEqual(worker.poll().status, "running")
            await worker.cancel()
            self.assertEqual(worker.state.status, "cancelled")
            self.assertFalse((self.root / "count").exists())
        finally:
            await asyncio.to_thread(process.wait, 10)

    async def test_worker_command_timeout(self):
        worker = Worker(ShellJournal(self.root / "test.jsonl", "intent"), SHELL)
        await worker.launch(self.root, None, COMMAND, 1)
        result = await asyncio.wait_for(worker.watch(), 10)
        self.assertEqual(result.status, "timed_out")
        self.assertIsNotNone(result.exit_code)

    @unittest.skipUnless(os.name == "nt", "Windows Job Objects")
    async def test_forced_worker_exit_collects_command(self):
        worker = Worker(ShellJournal(self.root / "test.jsonl", "intent"), SHELL)
        worker.directory.mkdir(parents=True)
        worker.lease.with_suffix(".start").touch()
        process = subprocess.Popen([sys.executable, __file__, "crash-worker", str(self.root), worker.instance],
                                   env=self.env)
        self.assertEqual(await asyncio.to_thread(process.wait, 30), 17)
        self.assertTrue((self.root / "ready").is_file())
        self.assertEqual(worker.poll().status, "unknown")
        (self.root / "release").touch()
        await asyncio.sleep(0.5)
        self.assertFalse((self.root / "done").is_file())

    async def test_abort_after_reattach(self):
        manager = await self.kill_cli()
        session = self.session(manager)
        async for event in session.prompt("continue", continuation=True):
            if isinstance(event, BackgroundWaitEvent):
                session.abort()
        self.assertEqual(event.reason, "aborted")
        self.assertIn("cancelled", str(manager.build_context().messages[-1]))
        (self.root / "release").touch()
        await asyncio.sleep(0.4)
        self.assertFalse((self.root / "done").exists())


def crash_when(marker):
    # A Windows venv may give Popen the launcher's PID. Exit the actual interpreter
    # without running any finally blocks, leaving no ambiguity about which process died.
    while not marker.exists():
        time.sleep(0.02)
    os._exit(17)


if __name__ == "__main__" and len(sys.argv) == 4 and sys.argv[1] == "crash-worker":
    root = Path(sys.argv[2])
    os.chdir(root)
    supervise_cli_processes(allow_workers=False)
    journal = ShellJournal(root / "test.jsonl", "intent")
    threading.Thread(target=crash_when, args=(root / "ready",), daemon=True).start()
    asyncio.run(run_worker(directory=str(worker_dir(journal)), cwd=str(root), key=journal.key, tool=SHELL, instance=sys.argv[3],
                           command=COMMAND, timeout=20, shell_path=None, detached_seconds=60))
elif __name__ == "__main__" and len(sys.argv) == 3 and sys.argv[1] == "launch":
    threading.Thread(target=crash_when, args=(Path(sys.argv[2]) / "crash",), daemon=True).start()
    with patch.object(FakeProvider, "stream", scripted):
        sys.exit(main(["--fake", "--cwd", sys.argv[2], "test"]))
elif __name__ == "__main__":
    unittest.main()
