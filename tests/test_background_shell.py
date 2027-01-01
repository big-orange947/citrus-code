import asyncio
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from citrus_code.ai.events import DoneEvent
from citrus_code.ai.providers.fake import FakeProvider
from citrus_code.ai.types import AssistantMessage, NotificationMessage, TextContent, ToolCall, ToolResultMessage
from citrus_code.cli.render import Console
from citrus_code.coding.coding_session import CodingSession
from citrus_code.coding.session import SessionManager
from citrus_code.coding.session.recovery import pending_shells, recover_interrupted_task, recover_pending_tools
from citrus_code.coding.tools.local_shell import LocalShellOperations
from citrus_code.coding.tools.operations import ShellResult
from citrus_code.coding.workspace import SharedWorkspace

SHELL = "powershell" if os.name == "nt" else "bash"


class Script(FakeProvider):
    def __init__(self):
        super().__init__([], delay_seconds=0)
        self.steps = []
        self.contexts = []
        self.results = {}
        self.task_id = None

    async def stream(self, model, context, options=None):
        self.contexts.append(context)
        for message in context.messages:
            if isinstance(message, ToolResultMessage):
                self.results[message.tool_call_id] = message
        if "launch" in self.results:
            self.task_id = self.data("launch")["task_id"]
        step = self.steps.pop(0) if self.steps else []
        blocks = []
        for call_id, name, args in step:
            if args.get("action") in ("status", "wait", "cancel"):
                args = dict(args, task_id=self.task_id)
            blocks.append(ToolCall(id=call_id, name=name, arguments=args))
        reason = "toolUse" if blocks else "stop"
        yield DoneEvent(reason=reason, message=AssistantMessage(
            content=blocks or [TextContent(text="done")], api=model.api, provider=model.provider,
            model=model.id, usage=None, stop_reason=reason, timestamp=0))

    def data(self, key):
        return json.loads(self.results[key].content[0].text)


class BackgroundShellTest(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name).resolve()
        self.manager = SessionManager.create(self.root, self.root / "parent.jsonl")
        self.provider = Script()
        self.workspace = SharedWorkspace(self.root, ["read", "write", SHELL])
        self.session = CodingSession(self.provider, self.provider.get_models()[0], self.workspace.tools(),
                                     self.manager, workspace=self.workspace, auto_compact=False)
        self.addAsyncCleanup(self.session.subagents.close)
        self.started = asyncio.Event()
        self.release = asyncio.Event()
        self.stopped = asyncio.Event()
        self.result = ShellResult(0, SHELL)
        self.executions = 0
        self.provider.steps = [[("launch", SHELL, {"command": "test", "background": True})]]

    def fake(self):
        async def execute(ops, command, cwd, *, output, **kwargs):
            self.executions += 1
            output.write(b"x" * 4200 if command == "large" else b"progress")
            output.flush()
            self.started.set()
            try:
                await self.release.wait()
                return self.result
            finally:
                self.stopped.set()
        return patch.object(LocalShellOperations, "execute", execute)

    async def drive(self, on_event=None):
        async for event in self.session.prompt("task"):
            if on_event:
                await on_event(event)
        return event.reason

    def notices(self, manager=None):
        return [m for m in (manager or self.manager).build_context().messages if isinstance(m, NotificationMessage)]

    async def test_slow_foreground_command_returns_control_and_next_call_runs(self):
        command = "Start-Sleep -Seconds 15" if os.name == "nt" else "sleep 15"
        self.provider.steps = [
            [("slow", SHELL, {"command": command})],
            [("next", "write", {"path": "after-timeout", "content": "ok"})],
        ]
        with patch("citrus_code.coding.background_shell.FOREGROUND_TIMEOUT", 0.5):
            self.assertEqual(await asyncio.wait_for(self.drive(), 10), "stop")
        self.assertTrue(self.provider.results["slow"].is_error)
        self.assertIn("timed out after 0.5 seconds", self.provider.results["slow"].content[0].text)
        self.assertEqual((self.root / "after-timeout").read_text(), "ok")
        self.assertFalse(pending_shells(self.manager))

    async def test_independent_write_status_interrupt_wait_then_consume(self):
        self.provider.steps.extend([
            [("progress", SHELL, {"action": "status"}), ("write", "write", {"path": "other", "content": "yes"})],
            [("short", SHELL, {"action": "wait", "timeout": 0.01})],
            [("pause", SHELL, {"action": "wait"})],
            [("join", SHELL, {"action": "wait"})],
        ])

        async def observe(event):
            if event.type == "tool_execution_start" and event.call.id == "pause":
                self.assertEqual((self.root / "other").read_text(), "yes")
                self.assertFalse(self.stopped.is_set())
                asyncio.get_running_loop().call_later(0.01, self.session.steer, "new instruction")
            if event.type == "tool_execution_start" and event.call.id == "join":
                self.assertIn("new instruction", str(self.provider.contexts[-1].messages[-1]))
                self.assertFalse(self.stopped.is_set())
                self.release.set()
        with self.fake():
            self.assertEqual(await asyncio.wait_for(self.drive(observe), 5), "stop")
        self.assertEqual(self.provider.data("progress")["output_tail"], "progress")
        self.assertEqual(self.provider.data("short")["reason"], "timeout")
        self.assertEqual(self.provider.data("pause")["reason"], "steered")
        self.assertEqual(self.provider.data("join")["exit_code"], 0)
        self.assertEqual(self.executions, 1)
        self.assertFalse(self.notices())
        self.assertFalse(pending_shells(self.manager))
        self.assertFalse(list(self.root.rglob("*.shell.json")))

    async def release_on_wait(self, event):
        if event.type == "background_wait":
            self.assertEqual(len(self.provider.contexts), 2)
            self.assertTrue(self.started.is_set())
            self.release.set()

    async def test_terminal_notification_then_explicit_status(self):
        self.provider.steps.extend([[], [("inspect", SHELL, {"action": "status"})]])
        console = Console()

        async def render(event):
            console.event(event)
            await self.release_on_wait(event)

        with self.fake(), console.rich.capture() as output:
            self.assertEqual(await asyncio.wait_for(self.drive(render), 5), "stop")
        self.assertIn("已调度", output.get())
        self.assertIn("退出码 0", output.get())
        self.assertNotIn("output_tail", output.get())
        self.assertEqual(len(self.notices()), 1)
        self.assertEqual(self.notices()[0].source_id, self.provider.task_id)
        self.assertNotIn("progress", self.notices()[0].content)
        self.assertIn(self.provider.task_id, str(self.provider.contexts[2].messages[-1]))
        self.assertEqual(self.provider.data("inspect")["output_tail"], "progress")
        self.assertFalse(pending_shells(self.manager))
        self.assertFalse(list(self.root.rglob("*.shell.json")))

    async def test_background_wait_deadline_returns_progress_and_keeps_command(self):
        self.provider.steps.extend([
            [("long", SHELL, {"action": "wait", "timeout": 600})],
            [("default", SHELL, {"action": "wait"})],
            [("finish", SHELL, {"action": "wait"})],
        ])

        async def observe(event):
            if event.type == "tool_execution_start" and event.call.id == "finish":
                self.release.set()

        with self.fake(), patch("citrus_code.coding.background_shell.WAIT_LIMIT", 0.05):
            self.assertEqual(await asyncio.wait_for(self.drive(observe), 5), "stop")
        for name in ("long", "default"):
            data = self.provider.data(name)
            self.assertEqual((data["reason"], data["status"], data["wait_seconds"]), ("timeout", "running", 0.05))
            self.assertIn("不要重复启动", data["hint"])
            self.assertEqual(data["output_tail"], "progress")
            self.assertIn("output_idle_seconds", data)
        self.assertEqual(self.provider.data("finish")["status"], "completed")
        self.assertEqual(self.executions, 1)

    async def test_idle_reminder_keeps_pending_receipt_and_does_not_leak_output(self):
        async def observe(event):
            if event.type == "message_accepted" and event.message.source_id.startswith("progress-"):
                self.assertIn(self.provider.task_id, pending_shells(self.manager))
                self.assertNotIn("output_tail", event.message.content)
                self.assertIn("output_bytes", event.message.content)
                self.release.set()

        with self.fake(), patch("citrus_code.coding.background_shell.WAIT_LIMIT", 0.05):
            self.assertEqual(await asyncio.wait_for(self.drive(observe), 5), "stop")
        self.assertEqual([m.source_id for m in self.notices()], ["progress-" + self.provider.task_id, self.provider.task_id])
        self.assertFalse(pending_shells(self.manager))
        self.assertEqual(self.executions, 1)

    async def test_five_background_slots_and_one_notification_per_job(self):
        self.provider.steps = [[(f"job{i}", SHELL, {"command": "test", "background": True})
                                for i in range(6)]]
        with self.fake():
            self.assertEqual(await asyncio.wait_for(self.drive(self.release_on_wait), 5), "stop")
        self.assertEqual(self.executions, 5)
        self.assertTrue(self.provider.results["job5"].is_error)
        self.assertEqual(len(self.notices()), 5)
        self.assertEqual({n.source_id for n in self.notices()},
                         {self.provider.data(f"job{i}")["task_id"] for i in range(5)})
        self.assertFalse(pending_shells(self.manager))

    async def test_terminal_wait_timeout_has_one_result_and_preserves_full_log(self):
        self.result = ShellResult(9, SHELL, timed_out=True)
        self.provider.steps[0][0][2]["command"] = "large"
        self.provider.steps.append([("join", SHELL, {"action": "wait"})])

        async def before_join(event):
            if event.type == "tool_execution_start" and event.call.id == "join":
                self.release.set()

        with self.fake():
            self.assertEqual(await asyncio.wait_for(self.drive(before_join), 5), "stop")
        self.assertTrue(self.provider.results["join"].is_error)
        data = self.provider.data("join")
        log = Path(data["full_output_path"])
        self.addCleanup(log.unlink, missing_ok=True)
        self.assertEqual(log.stat().st_size, 4200)
        self.assertEqual(len(data["output_tail"]), 4096)
        self.assertEqual(data["status"], "timed_out")
        self.assertFalse(self.notices())
        self.assertFalse(pending_shells(self.manager))

    async def test_cancel_and_validate_arguments(self):
        self.provider.steps.append([
            ("bad", SHELL, {"action": "status", "command": "must not execute"}),
            ("mixed", SHELL, {"action": "wait", "description": "查看", "background": False}),
            ("missing", SHELL, {"background": True}),
            ("cancel", SHELL, {"action": "cancel"}),
        ])
        with self.fake():
            self.assertEqual(await asyncio.wait_for(self.drive(), 5), "stop")
        self.assertTrue(self.provider.results["bad"].is_error)
        for key in ("bad", "mixed"):
            self.assertIn("只传 action 和 task_id", self.provider.results[key].content[0].text)
        self.assertTrue(self.provider.results["missing"].is_error)
        self.assertEqual(self.provider.data("cancel")["status"], "cancelled")
        self.assertEqual(self.executions, 1)
        self.assertTrue(self.stopped.is_set())
        self.assertFalse(self.notices())
        self.assertFalse(pending_shells(self.manager))

    async def test_abort_during_automatic_wait(self):
        async def abort(event):
            if event.type == "background_wait":
                self.session.abort()
        with self.fake():
            self.assertEqual(await asyncio.wait_for(self.drive(abort), 5), "aborted")
        self.assertTrue(self.stopped.is_set())
        self.assertFalse(self.session.subagents.pending())
        self.assertEqual(len(self.notices()), 1)
        self.assertIn("cancelled", self.notices()[0].content)

    async def test_recover_crash_after_exit_before_notice(self):
        self.result = ShellResult(7, SHELL)
        original = self.manager.append_message

        def fail_delivery(message, **kwargs):
            if isinstance(message, NotificationMessage):
                raise OSError("disk full")
            return original(message, **kwargs)

        with self.fake(), patch.object(self.manager, "append_message", side_effect=fail_delivery):
            with self.assertRaisesRegex(OSError, "disk full"):
                await asyncio.wait_for(self.drive(self.release_on_wait), 5)
        job = self.session.subagents.shells.jobs[self.provider.task_id]
        self.addCleanup(job.journal.committed)
        manager = SessionManager.load(self.manager.file_path)
        self.assertEqual(recover_pending_tools(manager), 0)
        self.assertTrue(recover_interrupted_task(manager))
        self.assertFalse(recover_interrupted_task(manager))
        self.assertEqual(len(self.notices(manager)), 1)
        self.assertIn("退出码 7", self.notices(manager)[0].content)
        self.assertNotIn("progress", self.notices(manager)[0].content)
        self.assertFalse(pending_shells(manager))
        self.assertEqual(self.executions, 1)

    async def test_crash_without_exit_never_restarts(self):
        stream = self.session.prompt("task")
        with self.fake():
            async for event in stream:
                if event.type == "background_wait":
                    break
            await stream.aclose()
        job = self.session.subagents.shells.jobs[self.provider.task_id]
        self.addCleanup(job.journal.committed)
        manager = SessionManager.load(self.manager.file_path)
        self.assertTrue(recover_interrupted_task(manager))
        self.assertIn("unknown", self.notices(manager)[0].content)
        self.assertTrue(self.stopped.is_set())
        self.assertEqual(self.executions, 1)

    async def test_real_shell_can_depend_on_later_parent_write(self):
        command = ("while (!(Test-Path ready)) { Start-Sleep -Milliseconds 50 }; Write-Output finished"
                   if os.name == "nt" else "while [ ! -f ready ]; do sleep 0.05; done; echo finished")
        self.provider.steps = [
            [("launch", SHELL, {"background": True, "command": command, "timeout": 10})],
            [("release", "write", {"path": "ready", "content": "yes"}), ("join", SHELL, {"action": "wait"})],
        ]
        self.assertEqual(await asyncio.wait_for(self.drive(), 15), "stop")
        self.assertIn("finished", self.provider.data("join")["output_tail"])
        self.assertEqual(self.provider.data("join")["status"], "completed")
        self.assertFalse(self.notices())
